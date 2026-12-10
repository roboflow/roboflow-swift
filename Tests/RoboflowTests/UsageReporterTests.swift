import XCTest
import CoreVideo
@testable import Roboflow

final class StubURLProtocol: URLProtocol {
    static var handler: ((URLRequest, Data) -> (status: Int, delay: TimeInterval))?
    static var responseBody: ((URLRequest) -> Data)?

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        var body = request.httpBody ?? Data()
        if body.isEmpty, let stream = request.httpBodyStream {
            stream.open()
            var buffer = [UInt8](repeating: 0, count: 4096)
            while stream.hasBytesAvailable {
                let read = stream.read(&buffer, maxLength: buffer.count)
                if read <= 0 { break }
                body.append(buffer, count: read)
            }
            stream.close()
        }
        let (status, delay) = StubURLProtocol.handler?(request, body) ?? (200, 0)
        let url = request.url!
        DispatchQueue.global().asyncAfter(deadline: .now() + delay) {
            let response = HTTPURLResponse(url: url, statusCode: status, httpVersion: nil, headerFields: nil)!
            self.client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            self.client?.urlProtocol(self, didLoad: StubURLProtocol.responseBody?(self.request) ?? Data("{}".utf8))
            self.client?.urlProtocolDidFinishLoading(self)
        }
    }

    override func stopLoading() {}
}

final class TestClock {
    var date = Date()
}

final class StubModel: RFModel {
    var nextError: Error?

    override func runDetection(pixelBuffer: CVPixelBuffer, completion: @escaping (([RFPrediction]?, Error?) -> Void)) {
        completion(nextError == nil ? [] : nil, nextError)
    }
}

final class UsageReporterTests: XCTestCase {
    private var defaults: UserDefaults!
    private var suiteName = ""
    private var clock: TestClock!
    private var reporter: UsageReporter!

    override func setUp() {
        suiteName = "UsageReporterTests-\(UUID().uuidString)"
        defaults = UserDefaults(suiteName: suiteName)
        clock = TestClock()
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [StubURLProtocol.self]
        let clock = self.clock!
        reporter = UsageReporter(defaults: defaults, session: URLSession(configuration: configuration),
                                 flushInterval: 3600, observeLifecycle: false, now: { clock.date })
    }

    override func tearDown() {
        StubURLProtocol.handler = nil
        StubURLProtocol.responseBody = nil
        defaults.removePersistentDomain(forName: suiteName)
    }

    private func record(key: String = "rf_test", model: String = "my-model/3", times: Int = 1) {
        for _ in 0..<times {
            reporter.record(apiKey: key, apiURL: "https://api.example.com", deviceID: "device-1",
                            resourceId: model, modelType: "yolov11s", executionDuration: 0.1)
        }
    }

    /// Flushes and waits until `expected` responses have been handled by the reporter.
    private func flushAndWait(responses expected: Int) {
        let handled = expectation(description: "responses handled")
        handled.expectedFulfillmentCount = expected
        reporter.onSendComplete = { _ in handled.fulfill() }
        reporter.flush()
        wait(for: [handled], timeout: 5)
        reporter.onSendComplete = nil
    }

    private func rows(in body: Data) -> [[String: Any]] {
        (try? JSONSerialization.jsonObject(with: body) as? [[String: Any]]) ?? []
    }

    func testBatchesPerModelWithNanosecondTimestampsAndClearsRowsOnceDelivered() throws {
        var sent: [[String: Any]] = []
        var query = ""
        StubURLProtocol.handler = { request, body in
            query = request.url?.query ?? ""
            sent = self.rows(in: body)
            return (200, 0)
        }

        record(times: 2)
        record(model: "other-model/1")
        reporter.persistNow()
        let stored = String(data: try XCTUnwrap(defaults.data(forKey: "com.roboflow.usage.unsent")), encoding: .utf8) ?? ""
        XCTAssertFalse(stored.contains("rf_test"), "the API key must not be stored on the device")

        flushAndWait(responses: 1)

        XCTAssertEqual(query, "api_key=rf_test")
        XCTAssertEqual(sent.count, 2)
        let row = try XCTUnwrap(sent.first { $0["resource_id"] as? String == "my-model/3" })
        XCTAssertEqual(row["api_key"] as? String, "rf_test")
        XCTAssertEqual(row["category"] as? String, "model")
        XCTAssertEqual(row["processed_frames"] as? Int, 2)
        XCTAssertEqual(row["hosted"] as? Bool, false)
        XCTAssertEqual(try XCTUnwrap(row["execution_duration"] as? Double), 0.2, accuracy: 0.0001)
        let start = try XCTUnwrap(row["timestamp_start"] as? Int64)
        XCTAssertEqual(Double(start), clock.date.timeIntervalSince1970 * 1e9, accuracy: 1e6, "timestamps are Unix nanoseconds")
        XCTAssertEqual(row["hostname"] as? String, "device-1", "matches the device ID the model check-in sends")
        XCTAssertTrue(reporter.loadUnsent().isEmpty)
    }

    func testSendsEachKeysRowsWithThatKey() {
        var keysByRequest: [String: [String]] = [:]
        let lock = NSLock()
        StubURLProtocol.handler = { request, body in
            let queryKey = URLComponents(url: request.url!, resolvingAgainstBaseURL: false)?
                .queryItems?.first { $0.name == "api_key" }?.value ?? ""
            lock.lock()
            keysByRequest[queryKey] = self.rows(in: body).compactMap { $0["api_key"] as? String }
            lock.unlock()
            return (200, 0)
        }

        record(key: "rf_one")
        record(key: "rf_two")
        flushAndWait(responses: 2)

        XCTAssertEqual(keysByRequest, ["rf_one": ["rf_one"], "rf_two": ["rf_two"]])
    }

    func testRejectedKeyKeepsRowsAndBacksOffBeforeRetrying() {
        var requests = 0
        var status = 401
        StubURLProtocol.handler = { _, _ in
            requests += 1
            return (status, 0)
        }

        record()
        flushAndWait(responses: 1)
        XCTAssertEqual(reporter.loadUnsent().count, 1, "a key the server rejects today may be accepted later")

        clock.date.addTimeInterval(10)
        reporter.flush()
        reporter.persistNow()
        XCTAssertEqual(requests, 1, "no retry before the backoff delay")

        clock.date.addTimeInterval(UsageReporter.maxRetryDelay * 2)
        status = 200
        flushAndWait(responses: 1)
        XCTAssertEqual(requests, 2)
        XCTAssertTrue(reporter.loadUnsent().isEmpty)
    }

    func testMalformedBatchIsDropped() {
        StubURLProtocol.handler = { _, _ in (400, 0) }
        record()
        flushAndWait(responses: 1)
        XCTAssertTrue(reporter.loadUnsent().isEmpty)
    }

    func testRowsRecordedDuringASendAreSentOnceAndNotDeletedByItsAcknowledgment() throws {
        var rowsPerRequest: [Int] = []
        let lock = NSLock()
        StubURLProtocol.handler = { _, body in
            lock.lock()
            rowsPerRequest.append(self.rows(in: body).count)
            lock.unlock()
            return (200, 0.3)
        }

        record()
        let handled = expectation(description: "both responses handled")
        handled.expectedFulfillmentCount = 2
        reporter.onSendComplete = { _ in handled.fulfill() }
        reporter.flush()
        record(model: "other-model/1")
        reporter.flush()
        wait(for: [handled], timeout: 5)

        XCTAssertEqual(rowsPerRequest, [1, 1], "the in-flight row is not sent again")
        XCTAssertTrue(reporter.loadUnsent().isEmpty)
    }

    func testRetryDelayDoublesUpToAnHour() {
        XCTAssertEqual(UsageReporter.retryDelay(afterFailures: 1, jitter: 1), 60)
        XCTAssertEqual(UsageReporter.retryDelay(afterFailures: 2, jitter: 1), 120)
        XCTAssertEqual(UsageReporter.retryDelay(afterFailures: 20, jitter: 1), 3600)
    }

    func testOutcomeForStatus() {
        XCTAssertEqual(UsageReporter.outcome(forStatus: 200), .delivered)
        for status in [0, 401, 403, 429, 500, 503] {
            XCTAssertEqual(UsageReporter.outcome(forStatus: status), .retry, "\(status)")
        }
        for status in [400, 404, 413] {
            XCTAssertEqual(UsageReporter.outcome(forStatus: status), .drop, "\(status)")
        }
    }

    func testDetectRecordsSuccessfulInferencesOnly() throws {
        let model = StubModel()
        model.usageReporter = reporter
        model.usageContext = UsageContext(apiKey: "rf_test", apiURL: "https://api.example.com", deviceID: "device-1",
                                          resourceId: "my-model/3", modelType: "yolov11s")
        var buffer: CVPixelBuffer?
        CVPixelBufferCreate(nil, 4, 4, kCVPixelFormatType_32BGRA, nil, &buffer)
        let pixelBuffer = try XCTUnwrap(buffer)

        model.detect(pixelBuffer: pixelBuffer) { _, _ in }
        model.detect(pixelBuffer: pixelBuffer) { _, _ in }
        model.nextError = NSError(domain: "test", code: 1)
        model.detect(pixelBuffer: pixelBuffer) { _, _ in }
        reporter.persistNow()

        XCTAssertEqual(reporter.loadUnsent().map(\.frames), [2])
    }

    func testSDKVersionMatchesPodspec() throws {
        let podspec = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Roboflow.podspec")
        let text = try String(contentsOf: podspec, encoding: .utf8)
        let versionLine = try XCTUnwrap(text.split(separator: "\n").first {
            $0.trimmingCharacters(in: .whitespaces).hasPrefix("spec.version ")
        })
        let sdkVersion = SDK_VERSION.replacingOccurrences(of: "roboflow-swift/", with: "")
        XCTAssertTrue(versionLine.contains("\"\(sdkVersion)\"") || versionLine.contains("'\(sdkVersion)'"),
                      "SDK_VERSION \(SDK_VERSION) does not match: \(versionLine)")
    }
}
