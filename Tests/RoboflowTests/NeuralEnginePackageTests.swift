import XCTest
@testable import Roboflow

final class NeuralEnginePackageTests: XCTestCase {
    func testCheckInAsksForTheNeuralEnginePackageByDefault() throws {
        let rf = RoboflowMobile(apiKey: "key", apiURL: "https://api.example.com")

        let url = try XCTUnwrap(rf.checkInURL(modelName: "cars", modelVersion: 3, deviceID: "d", bundle: "b"))

        XCTAssertEqual(url.absoluteString, "https://api.example.com/coreml/cars/3?api_key=key&device=d&bundle=b&neural_engine=true")
    }

    func testCheckInWithTheOptOutAsksForTheDefaultPackage() throws {
        let rf = RoboflowMobile(apiKey: "key", apiURL: "https://api.example.com", useNeuralEnginePackage: false)

        let url = try XCTUnwrap(rf.checkInURL(modelName: "cars", modelVersion: 3, deviceID: "d", bundle: "b"))

        XCTAssertEqual(url.absoluteString, "https://api.example.com/coreml/cars/3?api_key=key&device=d&bundle=b")
    }

    func testEachPackageHasItsOwnCacheKey() {
        let neuralEngine = RoboflowMobile(apiKey: "key")
        let standard = RoboflowMobile(apiKey: "key", useNeuralEnginePackage: false)

        XCTAssertEqual(standard.modelCacheKey(modelName: "cars", modelVersion: 3), "cars-3")
        XCTAssertEqual(neuralEngine.modelCacheKey(modelName: "cars", modelVersion: 3), "cars-3-neural-engine")
    }

    func testCachedPackageIsStaleWhenTheCheckInServesTheOtherPackage() {
        let rf = RoboflowMobile(apiKey: "key")
        let cachedDefault: [String: Any] = ["neuralEngine": false]
        let cachedNeuralEngine: [String: Any] = ["neuralEngine": true]
        let servesNeuralEngine: [String: Any] = ["coreml": ["neuralEngine": true]]
        let servesDefault: [String: Any] = ["coreml": ["neuralEngine": false]]

        XCTAssertTrue(rf.cachedPackageIsStale(cachedModelInfo: cachedDefault, checkIn: servesNeuralEngine))
        XCTAssertTrue(rf.cachedPackageIsStale(cachedModelInfo: cachedNeuralEngine, checkIn: servesDefault))
        XCTAssertFalse(rf.cachedPackageIsStale(cachedModelInfo: cachedNeuralEngine, checkIn: servesNeuralEngine))
        XCTAssertFalse(rf.cachedPackageIsStale(cachedModelInfo: cachedDefault, checkIn: servesDefault))
    }

    func testCachedPackageWithoutAFlagIsTheDefaultPackage() {
        let rf = RoboflowMobile(apiKey: "key")

        XCTAssertTrue(rf.cachedPackageIsStale(cachedModelInfo: [:], checkIn: ["coreml": ["neuralEngine": true]]))
        XCTAssertFalse(rf.cachedPackageIsStale(cachedModelInfo: [:], checkIn: ["coreml": ["neuralEngine": false]]))
    }

    func testCheckInThatDoesNotSayWhichPackageKeepsTheCache() {
        let rf = RoboflowMobile(apiKey: "key")

        XCTAssertFalse(rf.cachedPackageIsStale(cachedModelInfo: ["neuralEngine": false], checkIn: ["coreml": ["model": "url"]]))
        XCTAssertFalse(rf.cachedPackageIsStale(cachedModelInfo: ["neuralEngine": false], checkIn: [:]))
    }

    func testClearModelCacheRemovesBothPackages() {
        let rf = RoboflowMobile(apiKey: "key")
        for key in ["cars-3", "cars-3-neural-engine"] {
            UserDefaults.standard.set(Data([1]), forKey: key)
        }

        rf.clearModelCache(modelName: "cars", modelVersion: 3)

        XCTAssertNil(UserDefaults.standard.data(forKey: "cars-3"))
        XCTAssertNil(UserDefaults.standard.data(forKey: "cars-3-neural-engine"))
    }
}
