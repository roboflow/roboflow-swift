//
//  UsageReporter.swift
//  Roboflow
//

import Foundation
import CryptoKit
import os
#if canImport(UIKit)
import UIKit
#elseif canImport(AppKit)
import AppKit
#endif

let SDK_VERSION = "roboflow-swift/1.3.0"

let roboflowLogger = Logger(subsystem: "com.roboflow.sdk", category: "Roboflow")

enum RoboflowEndpoint: String {
    case modelCheckIn = "model check-in"
    case usageReport = "usage report"
}

private let warnedEndpointsLock = NSLock()
private var warnedEndpoints = Set<RoboflowEndpoint>()

/// Logs once per endpoint per process, so a bad key doesn't flood the app's logs every flush.
func warnIfAPIKeyRejected(response: URLResponse?, data: Data?, endpoint: RoboflowEndpoint) {
    guard let http = response as? HTTPURLResponse, http.statusCode == 401 || http.statusCode == 403 else {
        return
    }
    warnedEndpointsLock.lock()
    let isFirst = warnedEndpoints.insert(endpoint).inserted
    warnedEndpointsLock.unlock()
    guard isFirst else { return }

    var serverMessage = ""
    if let data = data,
       let body = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
       let error = body["error"] as? [String: Any],
       let message = error["message"] as? String {
        serverMessage = " Server said: \(message)"
    }
    let consequence: String
    switch endpoint {
    case .modelCheckIn:
        consequence = "Cached and bundled models keep running, but model updates fail until the key is fixed."
    case .usageReport:
        consequence = "Usage stays on the device and is retried later."
    }
    roboflowLogger.error("[Roboflow] Roboflow rejected the API key for the \(endpoint.rawValue, privacy: .public) (HTTP \(http.statusCode, privacy: .public)). \(consequence, privacy: .public) Check the key passed to RoboflowMobile(apiKey:).\(serverMessage, privacy: .public)")
}

func sha256Hex(_ value: String) -> String {
    SHA256.hash(data: Data(value.utf8)).map { String(format: "%02x", $0) }.joined()
}

/// One row of `POST /usage/inference`, kept on the device until the server accepts it.
/// The API key is not stored: rows keep its hash and are sent once a model using that key runs again.
struct UsageRow: Codable, Equatable {
    let id: String
    let apiURL: String
    let keyHash: String
    let resourceId: String
    let modelType: String
    let deviceHash: String
    let sessionID: String
    let frames: Int
    let executionDuration: Double
    let startNanos: Int64
    let stopNanos: Int64
    let bundleId: String
    let appVersion: String
    let appBuild: String
    let osVersion: String
    let deviceModel: String

    func payload(apiKey: String) -> [String: Any] {
        let details: [String: Any] = [
            "source": "roboflow-swift",
            "model_type": modelType,
            "bundle_id": bundleId,
            "app_version": appVersion,
            "app_build": appBuild,
            "os_version": osVersion,
            "device_model": deviceModel
        ]
        let detailsJSON = (try? JSONSerialization.data(withJSONObject: details))
            .flatMap { String(data: $0, encoding: .utf8) } ?? "{}"
        return [
            "api_key": apiKey,
            "category": "model",
            "resource_id": resourceId,
            "resource_details": detailsJSON,
            "processed_frames": frames,
            "execution_duration": executionDuration,
            // The server and its BigQuery consumers read these as Unix nanoseconds.
            "timestamp_start": startNanos,
            "timestamp_stop": stopNanos,
            "exec_session_id": sessionID,
            "hostname": deviceHash,
            "inference_version": SDK_VERSION,
            "hosted": false,
            "fps": 0,
            "source_duration": 0
        ]
    }
}

/// Batches on-device inference counts per model and sends them to `POST /usage/inference`,
/// the endpoint the Python inference server reports to. One instance per process owns the
/// on-device queue, so several `RoboflowMobile` clients never race over the same rows.
final class UsageReporter {
    static let shared = UsageReporter()

    static let maxUnsentRows = 500
    static let maxRowsPerRequest = 100
    static let baseRetryDelay: TimeInterval = 60
    static let maxRetryDelay: TimeInterval = 3600

    private struct BucketKey: Hashable {
        let apiURL: String
        let keyHash: String
        let resourceId: String
    }

    private struct Bucket {
        var frames = 0
        var executionDuration: TimeInterval = 0
        var start: Date
        var stop: Date
        var modelType: String
        var deviceHash: String
    }

    enum SendOutcome: Equatable {
        case delivered
        case retry
        case drop
    }

    private let storageKey: String
    private let defaults: UserDefaults
    private let session: URLSession
    private let now: () -> Date
    private let flushInterval: TimeInterval
    private let sessionID = UUID().uuidString
    private let queue = DispatchQueue(label: "com.roboflow.usage")
    private var buckets: [BucketKey: Bucket] = [:]
    private var apiKeysByHash: [String: String] = [:]
    private var inFlight = Set<String>()
    private var consecutiveFailures = 0
    private var nextAttempt = Date.distantPast
    private var timer: DispatchSourceTimer?
    private var observers: [NSObjectProtocol] = []

    /// Called on the reporter's queue after each response is handled. Tests wait on it.
    var onSendComplete: ((Int) -> Void)?

    init(defaults: UserDefaults = .standard,
         session: URLSession = .shared,
         storageKey: String = "com.roboflow.usage.unsent",
         flushInterval: TimeInterval = 60,
         observeLifecycle: Bool = true,
         now: @escaping () -> Date = Date.init) {
        self.defaults = defaults
        self.session = session
        self.storageKey = storageKey
        self.flushInterval = flushInterval
        self.now = now
        if observeLifecycle {
            observeAppLifecycle()
        }
    }

    deinit {
        timer?.cancel()
        observers.forEach { NotificationCenter.default.removeObserver($0) }
    }

    func record(apiKey: String, apiURL: String, deviceID: String, resourceId: String, modelType: String, executionDuration: TimeInterval) {
        let timestamp = now()
        queue.async {
            let keyHash = sha256Hex(apiKey)
            self.apiKeysByHash[keyHash] = apiKey
            let key = BucketKey(apiURL: apiURL, keyHash: keyHash, resourceId: resourceId)
            var bucket = self.buckets[key] ?? Bucket(start: timestamp, stop: timestamp, modelType: modelType, deviceHash: String(sha256Hex(deviceID).prefix(16)))
            bucket.frames += 1
            bucket.executionDuration += executionDuration
            bucket.stop = timestamp
            self.buckets[key] = bucket
            self.startTimerIfNeeded()
        }
    }

    func flush() {
        queue.async { self.flushOnQueue() }
    }

    /// Writes in-memory counts to disk before the app is suspended or quits.
    func persistNow() {
        queue.sync { persistBuckets() }
    }

    static func outcome(forStatus status: Int) -> SendOutcome {
        switch status {
        case 200..<300:
            return .delivered
        // Offline, timeouts, throttling, server errors, and keys the server doesn't accept yet
        // (publishable keys before the backend supports them) can all succeed later.
        case 0, 401, 403, 408, 429, 500...:
            return .retry
        default:
            return .drop
        }
    }

    static func retryDelay(afterFailures failures: Int, jitter: Double = Double.random(in: 0.8...1.2)) -> TimeInterval {
        let exponent = Double(max(failures - 1, 0))
        return min(baseRetryDelay * pow(2, exponent), maxRetryDelay) * jitter
    }

    private func flushOnQueue() {
        persistBuckets()
        guard now() >= nextAttempt else { return }

        let sendable = loadUnsent().filter { !inFlight.contains($0.id) && apiKeysByHash[$0.keyHash] != nil }
        let groups = Dictionary(grouping: sendable) { "\($0.apiURL)\n\($0.keyHash)" }
        for rows in groups.values {
            send(Array(rows.prefix(Self.maxRowsPerRequest)))
        }
    }

    private func send(_ rows: [UsageRow]) {
        guard let first = rows.first,
              let apiKey = apiKeysByHash[first.keyHash],
              let request = makeRequest(apiURL: first.apiURL, apiKey: apiKey, rows: rows) else {
            return
        }
        let ids = Set(rows.map(\.id))
        inFlight.formUnion(ids)
        session.dataTask(with: request) { data, response, _ in
            warnIfAPIKeyRejected(response: response, data: data, endpoint: .usageReport)
            let status = (response as? HTTPURLResponse)?.statusCode ?? 0
            self.queue.async {
                self.inFlight.subtract(ids)
                switch Self.outcome(forStatus: status) {
                case .delivered:
                    self.consecutiveFailures = 0
                    self.nextAttempt = .distantPast
                    self.removeRows(ids)
                case .drop:
                    self.removeRows(ids)
                case .retry:
                    self.consecutiveFailures += 1
                    self.nextAttempt = self.now().addingTimeInterval(Self.retryDelay(afterFailures: self.consecutiveFailures))
                }
                self.onSendComplete?(status)
            }
        }.resume()
    }

    private func persistBuckets() {
        guard !buckets.isEmpty else { return }
        var rows = loadUnsent() + buckets.map { row(for: $0.key, bucket: $0.value) }
        buckets.removeAll()
        if rows.count > Self.maxUnsentRows {
            rows = Array(rows.suffix(Self.maxUnsentRows))
        }
        saveUnsent(rows)
    }

    private func removeRows(_ ids: Set<String>) {
        saveUnsent(loadUnsent().filter { !ids.contains($0.id) })
    }

    private func row(for key: BucketKey, bucket: Bucket) -> UsageRow {
        let info = Bundle.main.infoDictionary
        return UsageRow(
            id: UUID().uuidString,
            apiURL: key.apiURL,
            keyHash: key.keyHash,
            resourceId: key.resourceId,
            modelType: bucket.modelType,
            deviceHash: bucket.deviceHash,
            sessionID: sessionID,
            frames: bucket.frames,
            executionDuration: bucket.executionDuration,
            startNanos: Self.nanoseconds(bucket.start),
            stopNanos: Self.nanoseconds(bucket.stop),
            bundleId: Bundle.main.bundleIdentifier ?? "nobundle",
            appVersion: info?["CFBundleShortVersionString"] as? String ?? "",
            appBuild: info?["CFBundleVersion"] as? String ?? "",
            osVersion: ProcessInfo.processInfo.operatingSystemVersionString,
            deviceModel: Self.deviceModel()
        )
    }

    static func nanoseconds(_ date: Date) -> Int64 {
        Int64((date.timeIntervalSince1970 * 1_000_000_000).rounded())
    }

    private func makeRequest(apiURL: String, apiKey: String, rows: [UsageRow]) -> URLRequest? {
        guard var components = URLComponents(string: "\(apiURL)/usage/inference"),
              let body = try? JSONSerialization.data(withJSONObject: rows.map { $0.payload(apiKey: apiKey) }) else {
            return nil
        }
        components.queryItems = [URLQueryItem(name: "api_key", value: apiKey)]
        guard let url = components.url else { return nil }
        var request = URLRequest(url: url, timeoutInterval: 30)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = body
        return request
    }

    func loadUnsent() -> [UsageRow] {
        guard let data = defaults.data(forKey: storageKey),
              let rows = try? JSONDecoder().decode([UsageRow].self, from: data) else {
            return []
        }
        return rows
    }

    private func saveUnsent(_ rows: [UsageRow]) {
        if rows.isEmpty {
            defaults.removeObject(forKey: storageKey)
        } else if let data = try? JSONEncoder().encode(rows) {
            defaults.set(data, forKey: storageKey)
        }
    }

    private func startTimerIfNeeded() {
        guard timer == nil else { return }
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now() + flushInterval, repeating: flushInterval)
        timer.setEventHandler { [weak self] in self?.flushOnQueue() }
        timer.resume()
        self.timer = timer
    }

    private func observeAppLifecycle() {
        var names: [Notification.Name] = []
        #if canImport(UIKit) && !os(watchOS)
        names = [UIApplication.didEnterBackgroundNotification, UIApplication.willTerminateNotification]
        #elseif canImport(AppKit)
        names = [NSApplication.willTerminateNotification]
        #endif
        observers = names.map { name in
            NotificationCenter.default.addObserver(forName: name, object: nil, queue: nil) { [weak self] _ in
                self?.persistNow()
                self?.flush()
            }
        }
    }

    private static func deviceModel() -> String {
        var info = utsname()
        uname(&info)
        return withUnsafeBytes(of: &info.machine) { buffer in
            String(decoding: buffer.prefix(while: { $0 != 0 }), as: UTF8.self)
        }
    }
}
