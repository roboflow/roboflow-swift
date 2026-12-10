import XCTest
import CoreVideo
@testable import Roboflow

final class DeviceTelemetryTests: XCTestCase {
    private struct Sent {
        let method: String
        let path: String
        let headers: [String: String]
        let body: [String: Any]
    }

    private let lock = NSLock()
    private var sent: [Sent] = []
    private var statuses: [String: Int] = [:]
    private var pendingCommands: [[String: Any]] = []
    private var defaults: UserDefaults!
    private var suiteName = ""
    private var crashDirectory: URL!
    private var clock: TestClock!
    private var telemetry: DeviceTelemetry!

    override func setUp() {
        suiteName = "DeviceTelemetryTests-\(UUID().uuidString)"
        defaults = UserDefaults(suiteName: suiteName)
        crashDirectory = FileManager.default.temporaryDirectory.appendingPathComponent(suiteName)
        try? FileManager.default.createDirectory(at: crashDirectory, withIntermediateDirectories: true)
        clock = TestClock()
        StubURLProtocol.handler = { [unowned self] request, body in
            let path = request.url!.path
            lock.lock()
            defer { lock.unlock() }
            sent.append(Sent(method: request.httpMethod ?? "",
                             path: path,
                             headers: request.allHTTPHeaderFields ?? [:],
                             body: (try? JSONSerialization.jsonObject(with: body) as? [String: Any]) ?? [:]))
            return (statuses.first { path.hasSuffix($0.key) }?.value ?? 200, 0)
        }
        StubURLProtocol.responseBody = { [unowned self] request in
            let path = request.url!.path
            if path.hasSuffix("/devices/sdk/register") {
                return Data(#"{"device_id":"sdk-abc","workspace":"my-ws"}"#.utf8)
            }
            if path.hasSuffix("/commands") {
                lock.lock()
                defer { lock.unlock() }
                let commands = pendingCommands
                pendingCommands = []
                return try! JSONSerialization.data(withJSONObject: ["commands": commands])
            }
            return Data("{}".utf8)
        }
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [StubURLProtocol.self]
        let clock = self.clock!
        telemetry = DeviceTelemetry(defaults: defaults, session: URLSession(configuration: configuration),
                                    crashDirectory: crashDirectory, startTimer: false, observeLifecycle: false,
                                    now: { clock.date })
    }

    override func tearDown() {
        telemetry.disable()
        _ = telemetry.bufferedLogCount()
        StubURLProtocol.handler = nil
        StubURLProtocol.responseBody = nil
        defaults.removePersistentDomain(forName: suiteName)
        try? FileManager.default.removeItem(at: crashDirectory)
    }

    private func requests(_ suffix: String) -> [Sent] {
        lock.lock()
        defer { lock.unlock() }
        return sent.filter { $0.path.hasSuffix(suffix) }
    }

    private func setStatus(_ status: Int?, for suffix: String) {
        lock.lock()
        statuses[suffix] = status
        lock.unlock()
    }

    private func tick(expecting names: [String], perform: (() -> Void)? = nil) {
        let done = expectation(description: "requests complete")
        done.expectedFulfillmentCount = names.count
        var remaining = names
        telemetry.onRequestComplete = { name, _ in
            if let index = remaining.firstIndex(of: name) {
                remaining.remove(at: index)
                done.fulfill()
            }
        }
        (perform ?? telemetry.tick)()
        wait(for: [done], timeout: 5)
        telemetry.onRequestComplete = nil
    }

    private func enableAndRegister() {
        telemetry.enable(apiKey: "rf_test", apiURL: "https://api.example.com", installID: "install-1")
        tick(expecting: ["register"])
    }

    private func pixelBuffer() throws -> CVPixelBuffer {
        var buffer: CVPixelBuffer?
        CVPixelBufferCreate(nil, 8, 8, kCVPixelFormatType_32BGRA, nil, &buffer)
        return try XCTUnwrap(buffer)
    }

    func testSendsNothingUntilEnabled() throws {
        telemetry.log("hello", level: .info, service: DeviceTelemetry.appService)
        telemetry.recordDetection(resourceId: "my-model/3", modelType: "yolov11s", duration: 0.02, pixelBuffer: try pixelBuffer(), error: nil)
        telemetry.tick()
        XCTAssertEqual(telemetry.bufferedLogCount(), 0)
        XCTAssertTrue(sent.isEmpty)
    }

    func testRegistersThenReportsStatusTelemetryAndLogs() throws {
        enableAndRegister()
        let register = try XCTUnwrap(requests("/devices/sdk/register").first)
        XCTAssertEqual(register.body["install_id"] as? String, "install-1")
        XCTAssertEqual(register.headers["Authorization"], "Bearer rf_test")
        XCTAssertEqual(register.headers["User-Agent"], SDK_VERSION)

        telemetry.log("hello", level: .warning, service: DeviceTelemetry.appService)
        tick(expecting: ["healthcheck", "telemetry", "logs", "commands"])

        let health = try XCTUnwrap(requests("/device-healthcheck-v2").first)
        XCTAssertEqual(health.body["device_id"] as? String, "sdk-abc")
        XCTAssertEqual(health.body["type"] as? String, "swift-sdk")

        let telemetryBody = try XCTUnwrap(requests("/devices/sdk-abc/telemetry").first).body
        XCTAssertEqual(telemetryBody["telemetry_type"] as? String, "startup")
        XCTAssertGreaterThan(telemetryBody["total_memory_mb"] as? Int ?? 0, 0)

        let logs = try XCTUnwrap(requests("/devices/sdk-abc/logs").first).body
        let lines = (logs["services"] as? [String: [String]])?[DeviceTelemetry.appService] ?? []
        XCTAssertTrue(lines.first?.hasSuffix("[warning] hello") ?? false)
        let events = logs["deviceEvents"] as? [[String: Any]] ?? []
        XCTAssertEqual(events.first?["event"] as? String, "online")
        XCTAssertEqual(events.first?["entity_id"] as? String, "sdk-abc")
        XCTAssertEqual(events.first?["DEVICE_EVENT"] as? Bool, true)

        XCTAssertEqual(requests("/my-ws/devices/v2/sdk-abc/commands").first?.method, "GET")
    }

    func testRefusedRegistrationTurnsTelemetryOff() {
        setStatus(403, for: "/devices/sdk/register")
        enableAndRegister()
        XCTAssertFalse(telemetry.isEnabled)
        telemetry.tick()
        _ = telemetry.bufferedLogCount()
        XCTAssertEqual(requests("/device-healthcheck-v2").count, 0)
    }

    func testDeletedDeviceRegistersAgain() {
        enableAndRegister()
        setStatus(404, for: "/device-healthcheck-v2")
        tick(expecting: ["healthcheck", "telemetry", "logs", "commands"])
        setStatus(nil, for: "/device-healthcheck-v2")
        tick(expecting: ["register"])
        XCTAssertEqual(requests("/devices/sdk/register").count, 2)
    }

    func testLogsAreKeptWhenSendingFails() {
        enableAndRegister()
        telemetry.log("first", level: .info, service: DeviceTelemetry.appService)
        setStatus(503, for: "/logs")
        tick(expecting: ["healthcheck", "telemetry", "logs", "commands"])
        setStatus(nil, for: "/logs")
        clock.date.addTimeInterval(7200)
        tick(expecting: ["healthcheck", "telemetry", "logs", "commands"])
        let retried = requests("/logs").last?.body["services"] as? [String: [String]]
        XCTAssertTrue(retried?[DeviceTelemetry.appService]?.contains { $0.hasSuffix("first") } ?? false)
    }

    func testLiveSampleUploadsFramesEveryTwoSeconds() throws {
        let buffer = try pixelBuffer()
        enableAndRegister()
        telemetry.recordDetection(resourceId: "my-model/3", modelType: "yolov11s", duration: 0.02, pixelBuffer: buffer, error: nil)
        tick(expecting: ["healthcheck", "telemetry", "logs", "pipelines", "commands"])
        let pipeline = try XCTUnwrap((requests("/pipelines-status").first?.body["pipelines"] as? [[String: Any]])?.first)
        XCTAssertEqual(pipeline["pipeline_id"] as? String, "my-model-v3")

        tick(expecting: ["frame-my-model-v3"]) {
            self.telemetry.recordDetection(resourceId: "my-model/3", modelType: "yolov11s", duration: 0.02, pixelBuffer: buffer, error: nil)
        }
        clock.date.addTimeInterval(5)
        telemetry.recordDetection(resourceId: "my-model/3", modelType: "yolov11s", duration: 0.02, pixelBuffer: buffer, error: nil)
        _ = telemetry.bufferedLogCount()
        XCTAssertEqual(requests("/stream").count, 1)

        lock.lock()
        pendingCommands = [["id": "c1", "action": "livesample", "data": ["pipelineId": "my-model-v3", "duration_seconds": 120]]]
        lock.unlock()
        clock.date.addTimeInterval(60)
        tick(expecting: ["healthcheck", "telemetry", "pipelines", "commands", "ack-c1"])
        XCTAssertEqual(telemetry.activeLiveSamples(), ["my-model-v3"])
        let ack = try XCTUnwrap(requests("/commands/c1/ack").first?.body["data"] as? [String: Any])
        XCTAssertEqual((ack["data"] as? [String: Any])?["status"] as? String, "started")

        for _ in 0..<2 {
            clock.date.addTimeInterval(2)
            tick(expecting: ["frame-my-model-v3"]) {
                self.telemetry.recordDetection(resourceId: "my-model/3", modelType: "yolov11s", duration: 0.02, pixelBuffer: buffer, error: nil)
            }
        }
        let frame = try XCTUnwrap(requests("/my-ws/devices/sdk-abc/stream").last)
        XCTAssertEqual(frame.method, "PUT")
        XCTAssertTrue((frame.body["frame"] as? String)?.hasPrefix("data:image/jpeg;base64,") ?? false)

        clock.date.addTimeInterval(121)
        XCTAssertEqual(telemetry.activeLiveSamples(), [])
    }

    func testOtherCommandsAreRefused() throws {
        enableAndRegister()
        lock.lock()
        pendingCommands = [["id": "c2", "action": "restart", "data": [:]]]
        lock.unlock()
        tick(expecting: ["healthcheck", "telemetry", "logs", "commands", "ack-c2"])
        let ack = try XCTUnwrap(requests("/commands/c2/ack").first?.body["data"] as? [String: Any])
        XCTAssertEqual(ack["action"] as? String, "restart")
        XCTAssertEqual((ack["data"] as? [String: Any])?["status"] as? String, "unsupported")
    }

    func testPendingExceptionIsSentAsExceptionEvent() throws {
        let report = CrashReporter.exceptionEvent(type: "NSRangeException", message: "index 3 beyond bounds",
                                                  frames: ["0   CoreFoundation   0x0000000180  __exceptionPreprocess + 164"],
                                                  context: ["kind": "uncaught_exception"])
        try JSONSerialization.data(withJSONObject: report)
            .write(to: crashDirectory.appendingPathComponent("com.roboflow.pending-exception.json"))
        enableAndRegister()
        tick(expecting: ["healthcheck", "telemetry", "logs", "commands"])
        let events = requests("/logs").first?.body["deviceEvents"] as? [[String: Any]] ?? []
        let exception = try XCTUnwrap(events.first { $0["event"] as? String == "exception" })
        XCTAssertEqual(exception["entity_type"] as? String, "container")
        let metadata = try XCTUnwrap(exception["metadata"] as? [String: Any])
        XCTAssertEqual((metadata["fingerprint"] as? String)?.count, 16)
        let frames = (metadata["exception"] as? [String: Any])?["frames"] as? [[String: Any]]
        XCTAssertEqual(frames?.first?["function"] as? String, "__exceptionPreprocess")
    }

    func testDetectionErrorsBecomeRateLimitedEvents() throws {
        let buffer = try pixelBuffer()
        enableAndRegister()
        let error = NSError(domain: "Test", code: 1, userInfo: [NSLocalizedDescriptionKey: "bad input"])
        for _ in 0..<3 {
            telemetry.recordDetection(resourceId: "my-model/3", modelType: "yolov11s", duration: 0.02, pixelBuffer: buffer, error: error)
        }
        tick(expecting: ["healthcheck", "telemetry", "logs", "pipelines", "commands"])
        let events = requests("/logs").first?.body["deviceEvents"] as? [[String: Any]] ?? []
        XCTAssertEqual(events.filter { $0["event"] as? String == "inference_error" }.count, 1)
    }

    func testMetricsAreSane() {
        let payload = DeviceMetrics.telemetry(type: "periodic", now: Date())
        let cpu = payload["cpu_pct"] as? Double ?? -1
        XCTAssertTrue((0...100).contains(cpu))
        XCTAssertGreaterThan(payload["used_memory_mb"] as? Int ?? 0, 0)
        XCTAssertGreaterThan(payload["total_disk_space_mb"] as? Int ?? 0, 0)
        XCTAssertNotNil(payload["additional"] as? [String: Any])
    }
}
