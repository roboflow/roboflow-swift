//
//  DeviceTelemetry.swift
//  Roboflow
//

import Foundation
import CoreVideo
#if canImport(UIKit)
import UIKit
#elseif canImport(AppKit)
import AppKit
#endif

public enum RFLogLevel: String {
    case debug
    case info
    case warning
    case error
}

func rfLog(_ message: Any, level: RFLogLevel = .info) {
    print(message)
    DeviceTelemetry.shared.log(String(describing: message), level: level, service: DeviceTelemetry.sdkService)
}

final class DeviceTelemetry {
    static let shared = DeviceTelemetry()
    static let deviceType = "swift-sdk"
    static let sdkService = "roboflow-sdk"
    static let appService = "app"
    static let maxLogLines = 2000
    static let maxLineLength = 16_384
    static let maxEvents = 500
    static let maxLiveSampleSeconds: TimeInterval = 300
    static let defaultLiveSampleSeconds: TimeInterval = 120
    static let errorEventInterval: TimeInterval = 60

    struct Intervals {
        var tick: TimeInterval = 5
        var healthcheck: TimeInterval = 30
        var telemetry: TimeInterval = 60
        var logs: TimeInterval = 10
        var pipelines: TimeInterval = 15
        var frame: TimeInterval = 60
        var liveFrame: TimeInterval = 2
        var commandRetry: TimeInterval = 10
        var commandWait: Int = 55
    }

    struct Registration: Codable, Equatable {
        let deviceID: String
        let workspace: String
    }

    private struct Credentials {
        let apiKey: String
        let apiURL: String
        let installID: String
    }

    private struct Pipeline {
        var modelType: String
        var frames = 0
        var duration: TimeInterval = 0
        var windowStart: Date
        var lastActive: Date
        var fps: Double = 0
        var latencyMs: Double = 0
        var reported = false
        var frameInFlight = false
        var lastFrameUpload = Date.distantPast
        var liveUntil = Date.distantPast
    }

    private struct Buffered: Codable {
        var logs: [String: [String]]
        var events: [Data]
    }

    private let defaults: UserDefaults
    private let session: URLSession
    private let now: () -> Date
    private let intervals: Intervals
    private let storageKey: String
    private let queue = DispatchQueue(label: "com.roboflow.telemetry")
    private let encodeQueue = DispatchQueue(label: "com.roboflow.telemetry.frames", qos: .utility)
    private let enabledLock = NSLock()
    private var enabled = false
    private var credentials: Credentials?
    private var registration: Registration?
    private var registering = false
    private var suspended = false
    private var startupSent = false
    private var failures = 0
    private var nextAttempt = Date.distantPast
    private var lastSent: [String: Date] = [:]
    private var inFlight = Set<String>()
    private var polling = false
    private var logLines: [String: [String]] = [:]
    private var logCount = 0
    private var events: [[String: Any]] = []
    private var pipelines: [String: Pipeline] = [:]
    private var lastErrorEvent: [String: Date] = [:]
    private var timer: DispatchSourceTimer?
    private var observers: [NSObjectProtocol] = []
    private var crashReporter: CrashReporter?
    private let crashDirectory: URL?
    private let startsTimer: Bool

    var onRequestComplete: ((String, Int) -> Void)?

    init(defaults: UserDefaults = .standard,
         session: URLSession = .shared,
         storageKey: String = "com.roboflow.telemetry",
         intervals: Intervals = Intervals(),
         crashDirectory: URL? = nil,
         startTimer: Bool = true,
         observeLifecycle: Bool = true,
         now: @escaping () -> Date = Date.init) {
        self.defaults = defaults
        self.session = session
        self.storageKey = storageKey
        self.intervals = intervals
        self.crashDirectory = crashDirectory
        self.now = now
        self.startsTimer = startTimer
        if observeLifecycle {
            observeAppLifecycle()
        }
    }

    deinit {
        timer?.cancel()
        observers.forEach { NotificationCenter.default.removeObserver($0) }
    }

    var isEnabled: Bool {
        enabledLock.lock()
        defer { enabledLock.unlock() }
        return enabled
    }

    private func setEnabled(_ value: Bool) {
        enabledLock.lock()
        enabled = value
        enabledLock.unlock()
    }

    func enable(apiKey: String, apiURL: String, installID: String) {
        setEnabled(true)
        queue.async {
            let changed = self.credentials?.apiKey != apiKey || self.credentials?.apiURL != apiURL
            self.credentials = Credentials(apiKey: apiKey, apiURL: apiURL, installID: installID)
            if changed {
                self.registration = nil
                self.startupSent = false
                self.lastSent = [:]
            }
            self.failures = 0
            self.nextAttempt = .distantPast
            if self.startsTimer && self.timer == nil {
                self.startTimerSource()
            }
            self.restoreBuffered()
            if self.crashReporter == nil {
                let reporter = self.crashDirectory.map { CrashReporter(directory: $0) { [weak self] in self?.recordEvent($0) } }
                    ?? CrashReporter { [weak self] in self?.recordEvent($0) }
                self.crashReporter = reporter
                reporter.start()
            }
            self.appendEvent(["entity_type": "device", "event": "online", "event_description": "\(DeviceMetrics.appInfo.name) started reporting"])
        }
    }

    func disable() {
        setEnabled(false)
        queue.async {
            self.timer?.cancel()
            self.timer = nil
            self.crashReporter?.stop()
            self.crashReporter = nil
            self.credentials = nil
            self.registration = nil
            self.logLines = [:]
            self.logCount = 0
            self.events = []
            self.pipelines = [:]
            self.defaults.removeObject(forKey: self.bufferKey)
        }
    }

    func log(_ message: String, level: RFLogLevel, service: String) {
        guard isEnabled else { return }
        let line = "\(DeviceMetrics.iso8601(now())) [\(level.rawValue)] \(message.prefix(Self.maxLineLength))"
        queue.async { self.appendLog(line, service: service) }
    }

    func reportError(_ error: Error, context: [String: String]) {
        guard isEnabled else { return }
        let nsError = error as NSError
        let type = "\(nsError.domain) \(nsError.code)"
        let message = error.localizedDescription
        var metadataContext = context
        metadataContext["kind"] = metadataContext["kind"] ?? "reported_error"
        let event = CrashReporter.exceptionEvent(type: type, message: message, frames: Thread.callStackSymbols, context: metadataContext)
        queue.async {
            self.appendLog("\(DeviceMetrics.iso8601(self.now())) [error] \(type): \(message)", service: Self.appService)
            self.appendEvent(event)
        }
    }

    func recordEvent(_ event: [String: Any]) {
        guard isEnabled else { return }
        queue.async { self.appendEvent(event) }
    }

    func recordDetection(resourceId: String, modelType: String, duration: TimeInterval, pixelBuffer: CVPixelBuffer, error: Error?) {
        guard isEnabled else { return }
        let date = now()
        queue.async {
            let pipelineID = Self.pipelineID(resourceId)
            if self.pipelines[pipelineID] == nil {
                self.lastSent["pipelines"] = nil
            }
            var pipeline = self.pipelines[pipelineID] ?? Pipeline(modelType: modelType, windowStart: date, lastActive: date)
            pipeline.lastActive = date
            if let error {
                self.pipelines[pipelineID] = pipeline
                self.recordDetectionError(error, resourceId: resourceId, date: date)
                return
            }
            pipeline.frames += 1
            pipeline.duration += duration
            let interval = date < pipeline.liveUntil ? self.intervals.liveFrame : self.intervals.frame
            let frameDue = pipeline.reported && !pipeline.frameInFlight && date.timeIntervalSince(pipeline.lastFrameUpload) >= interval
            if frameDue, self.registration != nil, !self.suspended {
                pipeline.frameInFlight = true
                pipeline.lastFrameUpload = date
                self.encodeQueue.async {
                    let frame = FrameEncoder.jpegDataURI(pixelBuffer)
                    self.queue.async { self.uploadFrame(frame, pipelineID: pipelineID) }
                }
            }
            self.pipelines[pipelineID] = pipeline
        }
    }

    func tick() {
        queue.async { self.tickOnQueue() }
    }

    func persistNow() {
        queue.sync { persistBuffered() }
    }

    func suspend() {
        queue.async {
            self.suspended = true
            self.appendEvent(["entity_type": "device", "event": "offline", "event_description": "\(DeviceMetrics.appInfo.name) moved to the background"])
            self.sendLogs()
            self.persistBuffered()
        }
    }

    func resume() {
        queue.async {
            guard self.suspended else { return }
            self.suspended = false
            self.lastSent["healthcheck"] = nil
            if self.credentials != nil {
                self.appendEvent(["entity_type": "device", "event": "online", "event_description": "\(DeviceMetrics.appInfo.name) returned to the foreground"])
            }
        }
    }

    func activeLiveSamples() -> [String] {
        queue.sync { pipelines.filter { now() < $0.value.liveUntil }.map(\.key).sorted() }
    }

    func bufferedLogCount() -> Int {
        queue.sync { logCount }
    }

    static func pipelineID(_ resourceId: String) -> String {
        resourceId.replacingOccurrences(of: "/", with: "-v")
    }

    static func registration(from data: Data?) -> Registration? {
        guard let data,
              let body = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let deviceID = body["device_id"] as? String,
              let workspace = body["workspace"] as? String else {
            return nil
        }
        return Registration(deviceID: deviceID, workspace: workspace)
    }

    private var bufferKey: String { "\(storageKey).buffer" }

    private func tickOnQueue() {
        guard let credentials, !suspended, now() >= nextAttempt else { return }
        guard let registration else {
            register(credentials)
            return
        }
        let date = now()
        if due("healthcheck", every: intervals.healthcheck, at: date) {
            send("healthcheck", path: "/device-healthcheck-v2", body: DeviceMetrics.healthcheck(deviceID: registration.deviceID, now: date))
        }
        if !startupSent {
            startupSent = true
            lastSent["telemetry"] = date
            send("telemetry", path: "/devices/\(registration.deviceID)/telemetry", body: DeviceMetrics.telemetry(type: "startup", now: date))
        } else if due("telemetry", every: intervals.telemetry, at: date) {
            send("telemetry", path: "/devices/\(registration.deviceID)/telemetry", body: DeviceMetrics.telemetry(type: "periodic", now: date))
        }
        if (!logLines.isEmpty || !events.isEmpty) && due("logs", every: intervals.logs, at: date) {
            sendLogs()
        }
        if !pipelines.isEmpty && due("pipelines", every: intervals.pipelines, at: date) {
            sendPipelines(registration, date: date)
        }
        if !polling && due("commands", every: intervals.commandRetry, at: date) {
            pollCommands(registration)
        }
    }

    private func due(_ name: String, every interval: TimeInterval, at date: Date) -> Bool {
        guard !inFlight.contains(name) else { return false }
        if let last = lastSent[name], date.timeIntervalSince(last) < interval {
            return false
        }
        lastSent[name] = date
        return true
    }

    private func register(_ credentials: Credentials) {
        guard !registering else { return }
        registering = true
        let app = DeviceMetrics.appInfo
        let body: [String: Any] = [
            "install_id": credentials.installID,
            "platform": DeviceMetrics.platform,
            "device_model": DeviceMetrics.machine,
            "os_version": DeviceMetrics.osVersion,
            "app_bundle_id": app.bundleId,
            "app_name": app.name,
            "app_version": app.version,
            "sdk_version": SDK_VERSION
        ]
        request("register", method: "POST", path: "/devices/sdk/register", body: body, credentials: credentials) { status, data in
            self.registering = false
            if (200..<300).contains(status), let registration = Self.registration(from: data) {
                self.registration = registration
                self.failures = 0
            } else if status == 401 || status == 403 {
                roboflowLogger.warning("[Roboflow] Device telemetry is off: Roboflow refused to register this device (HTTP \(status, privacy: .public)). Device telemetry needs an API key for a workspace with full device access.")
                self.setEnabled(false)
                self.credentials = nil
                self.timer?.cancel()
                self.timer = nil
            } else {
                self.backOff()
            }
        }
    }

    private func backOff() {
        failures += 1
        nextAttempt = now().addingTimeInterval(UsageReporter.retryDelay(afterFailures: failures))
    }

    private func send(_ name: String, method: String = "POST", path: String, body: Any?, timeout: TimeInterval = 30, completion: ((Int, Data?) -> Void)? = nil) {
        guard let credentials else { return }
        request(name, method: method, path: path, body: body, timeout: timeout, credentials: credentials) { status, data in
            switch status {
            case 401, 403, 404:
                self.forgetRegistration()
            case 0, 408, 429, 500...:
                self.backOff()
            default:
                self.failures = 0
            }
            completion?(status, data)
        }
    }

    private func forgetRegistration() {
        guard registration != nil else { return }
        registration = nil
        startupSent = false
        for key in pipelines.keys {
            pipelines[key]?.reported = false
        }
    }

    private func request(_ name: String, method: String, path: String, body: Any?, timeout: TimeInterval = 30, credentials: Credentials, completion: @escaping (Int, Data?) -> Void) {
        guard let url = URL(string: credentials.apiURL + path) else { return }
        var request = URLRequest(url: url, timeoutInterval: timeout)
        request.httpMethod = method
        request.setValue("Bearer \(credentials.apiKey)", forHTTPHeaderField: "Authorization")
        request.setValue(SDK_VERSION, forHTTPHeaderField: "User-Agent")
        if let body {
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            request.httpBody = try? JSONSerialization.data(withJSONObject: body)
        }
        inFlight.insert(name)
        session.dataTask(with: request) { data, response, _ in
            let status = (response as? HTTPURLResponse)?.statusCode ?? 0
            self.queue.async {
                self.inFlight.remove(name)
                completion(status, data)
                self.onRequestComplete?(name, status)
            }
        }.resume()
    }

    private func appendLog(_ line: String, service: String) {
        logLines[service, default: []].append(line)
        logCount += 1
        while logCount > Self.maxLogLines, let fullest = logLines.max(by: { $0.value.count < $1.value.count })?.key {
            logLines[fullest]?.removeFirst()
            logCount -= 1
        }
    }

    private func appendEvent(_ event: [String: Any]) {
        var event = event
        event["DEVICE_EVENT"] = true
        event["source"] = "roboflow-swift"
        event["device_timestamp"] = event["device_timestamp"] ?? DeviceMetrics.iso8601(now())
        events.append(event)
        if events.count > Self.maxEvents {
            events.removeFirst(events.count - Self.maxEvents)
        }
    }

    private func recordDetectionError(_ error: Error, resourceId: String, date: Date) {
        let message = "\(resourceId): \(error.localizedDescription)"
        appendLog("\(DeviceMetrics.iso8601(date)) [error] Detection failed for \(message)", service: Self.sdkService)
        if let last = lastErrorEvent[message], date.timeIntervalSince(last) < Self.errorEventInterval {
            return
        }
        lastErrorEvent[message] = date
        appendEvent(["entity_type": "stream", "entity_id": Self.pipelineID(resourceId), "event": "inference_error",
                     "event_description": message, "error_code": "detection_failed"])
    }

    private func sendLogs() {
        guard let registration, !inFlight.contains("logs"), !logLines.isEmpty || !events.isEmpty else { return }
        let lines = logLines
        let count = logCount
        let pending = events.map { event -> [String: Any] in
            var event = event
            if event["entity_id"] == nil {
                event["entity_id"] = (event["entity_type"] as? String) == "device" ? registration.deviceID : DeviceMetrics.appInfo.bundleId
            }
            return event
        }
        logLines = [:]
        logCount = 0
        events = []
        var body: [String: Any] = ["services": lines]
        if !pending.isEmpty {
            body["deviceEvents"] = pending
        }
        send("logs", path: "/devices/\(registration.deviceID)/logs", body: body) { status, _ in
            guard UsageReporter.outcome(forStatus: status) == .retry else { return }
            for (service, serviceLines) in lines {
                self.logLines[service] = serviceLines + (self.logLines[service] ?? [])
            }
            self.logCount += count
            self.events = pending + self.events
            while self.logCount > Self.maxLogLines, let fullest = self.logLines.max(by: { $0.value.count < $1.value.count })?.key {
                self.logLines[fullest]?.removeFirst()
                self.logCount -= 1
            }
            if self.events.count > Self.maxEvents {
                self.events.removeFirst(self.events.count - Self.maxEvents)
            }
        }
    }

    private func sendPipelines(_ registration: Registration, date: Date) {
        let app = DeviceMetrics.appInfo
        var reportedIDs: [String] = []
        let items = pipelines.sorted(by: { $0.key < $1.key }).map { id, pipeline -> [String: Any] in
            var pipeline = pipeline
            let elapsed = date.timeIntervalSince(pipeline.windowStart)
            pipeline.fps = elapsed > 0 ? Double(pipeline.frames) / elapsed : 0
            pipeline.latencyMs = pipeline.frames > 0 ? pipeline.duration / Double(pipeline.frames) * 1000 : pipeline.latencyMs
            pipeline.frames = 0
            pipeline.duration = 0
            pipeline.windowStart = date
            pipelines[id] = pipeline
            reportedIDs.append(id)
            return [
                "pipeline_id": id,
                "status": "running",
                "inference_fps": pipeline.fps,
                "camera_fps": pipeline.fps,
                "latency_ms": pipeline.latencyMs,
                "model_type": pipeline.modelType,
                "params": ["video_reference": "\(app.name) · \(id)", "workspace_name": registration.workspace]
            ]
        }
        send("pipelines", path: "/\(registration.workspace)/devices/v2/\(registration.deviceID)/pipelines-status",
             body: ["pipelines": items, "timestamp": DeviceMetrics.iso8601(date)]) { status, _ in
            guard (200..<300).contains(status) else { return }
            for id in reportedIDs {
                self.pipelines[id]?.reported = true
            }
        }
    }

    private func uploadFrame(_ frame: String?, pipelineID: String) {
        guard let frame, let registration, let pipeline = pipelines[pipelineID] else {
            pipelines[pipelineID]?.frameInFlight = false
            return
        }
        let body: [String: Any] = [
            "frame": frame,
            "pipeline_id": pipelineID,
            "camera_fps": pipeline.fps,
            "pipeline_fps": pipeline.fps,
            "image_type": "input"
        ]
        send("frame-\(pipelineID)", method: "PUT", path: "/\(registration.workspace)/devices/\(registration.deviceID)/stream", body: body) { _, _ in
            self.pipelines[pipelineID]?.frameInFlight = false
        }
    }

    private func pollCommands(_ registration: Registration) {
        polling = true
        send("commands", method: "GET", path: "/\(registration.workspace)/devices/v2/\(registration.deviceID)/commands?wait=\(intervals.commandWait)",
             body: nil, timeout: TimeInterval(intervals.commandWait + 15)) { status, data in
            self.polling = false
            guard (200..<300).contains(status),
                  let data,
                  let body = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let commands = body["commands"] as? [[String: Any]] else {
                return
            }
            if !commands.isEmpty {
                self.lastSent["commands"] = nil
            }
            commands.forEach { self.handle($0, registration: registration) }
        }
    }

    private func handle(_ command: [String: Any], registration: Registration) {
        guard let id = command["id"] as? String else { return }
        let action = command["action"] as? String ?? ""
        let data = command["data"] as? [String: Any] ?? [:]
        var result: [String: Any]
        if action == "livesample" {
            let target = (data["pipelineId"] ?? data["pipeline_id"]) as? String
            let ids = target.map { [$0] } ?? Array(pipelines.keys)
            let stop = (data["enabled"] as? Bool) == false
            let seconds = min(max((data["duration_seconds"] as? NSNumber)?.doubleValue ?? Self.defaultLiveSampleSeconds, 1), Self.maxLiveSampleSeconds)
            for pipelineID in ids {
                pipelines[pipelineID]?.liveUntil = stop ? .distantPast : now().addingTimeInterval(seconds)
                if !stop {
                    pipelines[pipelineID]?.lastFrameUpload = .distantPast
                }
            }
            result = ["status": stop ? "stopped" : "started", "outcome": "success"]
            if let target {
                result["pipeline_id"] = target
            }
        } else {
            result = ["status": "unsupported", "outcome": "failure", "retryable": false,
                      "error": "iOS and macOS SDK devices are view-only and do not accept \(action) commands"]
        }
        send("ack-\(id)", path: "/\(registration.workspace)/devices/\(registration.deviceID)/commands/\(id)/ack",
             body: ["data": ["device_id": registration.deviceID, "action": action, "data": result]])
    }

    private func persistBuffered() {
        guard credentials != nil else { return }
        let encodedEvents = events.compactMap { try? JSONSerialization.data(withJSONObject: $0) }
        guard !logLines.isEmpty || !encodedEvents.isEmpty,
              let data = try? JSONEncoder().encode(Buffered(logs: logLines, events: encodedEvents)) else {
            defaults.removeObject(forKey: bufferKey)
            return
        }
        defaults.set(data, forKey: bufferKey)
    }

    private func restoreBuffered() {
        guard let data = defaults.data(forKey: bufferKey),
              let buffered = try? JSONDecoder().decode(Buffered.self, from: data) else {
            return
        }
        defaults.removeObject(forKey: bufferKey)
        for (service, lines) in buffered.logs {
            lines.forEach { appendLog($0, service: service) }
        }
        buffered.events
            .compactMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
            .forEach { events.append($0) }
    }

    private func startTimerSource() {
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now() + intervals.tick, repeating: intervals.tick, leeway: .milliseconds(250))
        timer.setEventHandler { [weak self] in self?.tickOnQueue() }
        timer.resume()
        self.timer = timer
    }

    private func observeAppLifecycle() {
        var background: [Notification.Name] = []
        var foreground: [Notification.Name] = []
        #if canImport(UIKit) && !os(watchOS)
        background = [UIApplication.didEnterBackgroundNotification, UIApplication.willTerminateNotification]
        foreground = [UIApplication.willEnterForegroundNotification]
        #elseif canImport(AppKit)
        background = [NSApplication.willTerminateNotification]
        #endif
        observers = background.map { name in
            NotificationCenter.default.addObserver(forName: name, object: nil, queue: nil) { [weak self] _ in
                guard let self, self.isEnabled else { return }
                self.suspend()
                self.persistNow()
            }
        } + foreground.map { name in
            NotificationCenter.default.addObserver(forName: name, object: nil, queue: nil) { [weak self] _ in
                self?.resume()
            }
        }
    }
}
