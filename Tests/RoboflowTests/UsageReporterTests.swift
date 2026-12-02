import XCTest
@testable import Roboflow

final class StubURLProtocol: URLProtocol {
    static var statusCode = 200
    static var onRequest: ((URLRequest, Data) -> Void)?

    override class func canInit(with request: URLRequest) -> Bool {
        request.url?.path == "/usage/inference"
    }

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
        StubURLProtocol.onRequest?(request, body)
        let response = HTTPURLResponse(url: request.url!, statusCode: StubURLProtocol.statusCode, httpVersion: nil, headerFields: nil)!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: Data("{}".utf8))
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}

final class UsageReporterTests: XCTestCase {
    private let unsentKey = "com.roboflow.usage.unsent"

    override func setUp() {
        UserDefaults.standard.removeObject(forKey: unsentKey)
        URLProtocol.registerClass(StubURLProtocol.self)
    }

    override func tearDown() {
        URLProtocol.unregisterClass(StubURLProtocol.self)
        StubURLProtocol.onRequest = nil
        StubURLProtocol.statusCode = 200
        UserDefaults.standard.removeObject(forKey: unsentKey)
    }

    func testBatchesInferencesPerModelIntoOneUsageRow() throws {
        let sent = expectation(description: "usage sent")
        var rows: [[String: Any]] = []
        var query = ""
        StubURLProtocol.onRequest = { request, body in
            query = request.url?.query ?? ""
            rows = (try? JSONSerialization.jsonObject(with: body) as? [[String: Any]]) ?? []
            sent.fulfill()
        }

        let reporter = UsageReporter(apiKey: "rf_test", apiURL: "https://api.example.com", deviceID: "device-1", flushInterval: 3600)
        reporter.record(resourceId: "my-model/3", modelType: "yolov11s", executionDuration: 0.1)
        reporter.record(resourceId: "my-model/3", modelType: "yolov11s", executionDuration: 0.2)
        reporter.flush()
        wait(for: [sent], timeout: 5)

        XCTAssertEqual(query, "api_key=rf_test")
        XCTAssertEqual(rows.count, 1)
        let row = try XCTUnwrap(rows.first)
        XCTAssertEqual(row["api_key"] as? String, "rf_test")
        XCTAssertEqual(row["category"] as? String, "model")
        XCTAssertEqual(row["resource_id"] as? String, "my-model/3")
        XCTAssertEqual(row["processed_frames"] as? Int, 2)
        XCTAssertEqual(row["hostname"] as? String, "device-1")
        XCTAssertEqual(row["hosted"] as? Bool, false)
        XCTAssertEqual(try XCTUnwrap(row["execution_duration"] as? Double), 0.3, accuracy: 0.0001)
    }

    func testKeepsUnsentRowsWhenOfflineAndDropsThemWhenKeyIsRejected() throws {
        StubURLProtocol.statusCode = 503
        let failed = expectation(description: "first send")
        StubURLProtocol.onRequest = { _, _ in failed.fulfill() }

        let reporter = UsageReporter(apiKey: "rf_test", apiURL: "https://api.example.com", deviceID: "device-1", flushInterval: 3600)
        reporter.record(resourceId: "my-model/3", modelType: "yolov11s", executionDuration: 0.1)
        reporter.flush()
        wait(for: [failed], timeout: 5)
        waitForReporterQueue()
        XCTAssertNotNil(UserDefaults.standard.data(forKey: unsentKey), "rows must survive a failed send")

        StubURLProtocol.statusCode = 401
        let rejected = expectation(description: "second send")
        StubURLProtocol.onRequest = { _, _ in rejected.fulfill() }
        reporter.flush()
        wait(for: [rejected], timeout: 5)
        waitForReporterQueue()
        XCTAssertNil(UserDefaults.standard.data(forKey: unsentKey), "a rejected key never succeeds, so its rows are dropped")
    }

    private func waitForReporterQueue() {
        let settled = expectation(description: "settled")
        DispatchQueue.global().asyncAfter(deadline: .now() + 0.5) { settled.fulfill() }
        wait(for: [settled], timeout: 2)
    }
}
