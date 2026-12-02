//
//  UsageReporter.swift
//  Roboflow
//

import Foundation
import os
#if canImport(UIKit)
import UIKit
#endif

let SDK_VERSION = "roboflow-swift/1.3.0"

let roboflowLogger = Logger(subsystem: "com.roboflow.sdk", category: "Roboflow")

func warnIfAPIKeyRejected(response: URLResponse?, data: Data?) {
    guard let http = response as? HTTPURLResponse, http.statusCode == 401 || http.statusCode == 403 else {
        return
    }
    var serverMessage = ""
    if let data = data,
       let body = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
       let error = body["error"] as? [String: Any],
       let message = error["message"] as? String {
        serverMessage = " Server said: \(message)"
    }
    roboflowLogger.error("[Roboflow] The API key was rejected (HTTP \(http.statusCode, privacy: .public)). Cached models keep running, but model updates and usage reporting will fail until the key is fixed. Check the key passed to RoboflowMobile(apiKey:).\(serverMessage, privacy: .public)")
}

/// Batches on-device inference counts per model and sends them to `POST /usage/inference`,
/// the same endpoint and row shape the Python inference server uses.
final class UsageReporter {
    private struct Bucket {
        var frames = 0
        var executionDuration: TimeInterval = 0
        var start = Date()
        var stop = Date()
        var modelType = ""
    }

    private static let unsentKey = "com.roboflow.usage.unsent"
    private static let maxUnsentRows = 500

    private let apiKey: String
    private let apiURL: String
    private let deviceID: String
    private let sessionID = UUID().uuidString
    private let queue = DispatchQueue(label: "com.roboflow.usage")
    private var buckets: [String: Bucket] = [:]
    private var sending = false
    private var timer: DispatchSourceTimer?
    private var observer: NSObjectProtocol?

    init(apiKey: String, apiURL: String, deviceID: String, flushInterval: TimeInterval = 60) {
        self.apiKey = apiKey
        self.apiURL = apiURL
        self.deviceID = deviceID

        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now() + flushInterval, repeating: flushInterval)
        timer.setEventHandler { [weak self] in self?.flushOnQueue() }
        timer.resume()
        self.timer = timer

        #if canImport(UIKit) && !os(watchOS)
        observer = NotificationCenter.default.addObserver(
            forName: UIApplication.didEnterBackgroundNotification, object: nil, queue: nil
        ) { [weak self] _ in self?.flush() }
        #endif
    }

    deinit {
        timer?.cancel()
        if let observer = observer {
            NotificationCenter.default.removeObserver(observer)
        }
    }

    func record(resourceId: String, modelType: String, executionDuration: TimeInterval) {
        let now = Date()
        queue.async {
            var bucket = self.buckets[resourceId] ?? Bucket(start: now, modelType: modelType)
            bucket.frames += 1
            bucket.executionDuration += executionDuration
            bucket.stop = now
            self.buckets[resourceId] = bucket
        }
    }

    func flush() {
        queue.async { self.flushOnQueue() }
    }

    private func flushOnQueue() {
        // Rows are persisted before sending so an app suspended mid-request doesn't lose them.
        var rows = loadUnsent() + buckets.map { row(resourceId: $0.key, bucket: $0.value) }
        buckets.removeAll()
        if rows.count > Self.maxUnsentRows {
            rows = Array(rows.suffix(Self.maxUnsentRows))
        }
        saveUnsent(rows)
        guard !rows.isEmpty, !sending, let request = makeRequest(rows: rows) else { return }

        sending = true
        URLSession.shared.dataTask(with: request) { data, response, _ in
            warnIfAPIKeyRejected(response: response, data: data)
            let status = (response as? HTTPURLResponse)?.statusCode ?? 0
            self.queue.async {
                self.sending = false
                // A rejected key or malformed batch will never succeed, so drop it instead of retrying forever.
                if (200..<300).contains(status) || status == 400 || status == 401 || status == 403 {
                    let sentCount = rows.count
                    let remaining = self.loadUnsent().dropFirst(sentCount)
                    self.saveUnsent(Array(remaining))
                }
            }
        }.resume()
    }

    private func row(resourceId: String, bucket: Bucket) -> [String: Any] {
        let bundle = Bundle.main
        let details: [String: Any] = [
            "source": "roboflow-swift",
            "model_type": bucket.modelType,
            "bundle_id": bundle.bundleIdentifier ?? "nobundle",
            "app_version": bundle.infoDictionary?["CFBundleShortVersionString"] as? String ?? "",
            "app_build": bundle.infoDictionary?["CFBundleVersion"] as? String ?? "",
            "os_version": ProcessInfo.processInfo.operatingSystemVersionString,
            "device_model": deviceModel()
        ]
        let detailsJSON = (try? JSONSerialization.data(withJSONObject: details))
            .flatMap { String(data: $0, encoding: .utf8) } ?? "{}"
        return [
            "api_key": apiKey,
            "category": "model",
            "resource_id": resourceId,
            "resource_details": detailsJSON,
            "processed_frames": bucket.frames,
            "execution_duration": bucket.executionDuration,
            "timestamp_start": Int64(bucket.start.timeIntervalSince1970 * 1_000_000),
            "timestamp_stop": Int64(bucket.stop.timeIntervalSince1970 * 1_000_000),
            "exec_session_id": sessionID,
            "hostname": deviceID,
            "inference_version": SDK_VERSION,
            "hosted": false,
            "fps": 0,
            "source_duration": 0
        ]
    }

    private func makeRequest(rows: [[String: Any]]) -> URLRequest? {
        guard var components = URLComponents(string: "\(apiURL)/usage/inference"),
              let body = try? JSONSerialization.data(withJSONObject: rows) else {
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

    private func loadUnsent() -> [[String: Any]] {
        guard let data = UserDefaults.standard.data(forKey: Self.unsentKey),
              let rows = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]] else {
            return []
        }
        return rows
    }

    private func saveUnsent(_ rows: [[String: Any]]) {
        if rows.isEmpty {
            UserDefaults.standard.removeObject(forKey: Self.unsentKey)
        } else if let data = try? JSONSerialization.data(withJSONObject: rows) {
            UserDefaults.standard.set(data, forKey: Self.unsentKey)
        }
    }

    private func deviceModel() -> String {
        var info = utsname()
        uname(&info)
        return withUnsafeBytes(of: &info.machine) { buffer in
            String(decoding: buffer.prefix(while: { $0 != 0 }), as: UTF8.self)
        }
    }
}
