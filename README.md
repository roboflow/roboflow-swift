# roboflow-swift-sdk	

<p align="center">
    </br>
    <img width="100" src="https://github.com/roboflow-ai/notebooks/raw/main/assets/roboflow_logomark_color.svg" alt="roboflow logo">
    </br>
</p>

This is the source code for the Roboflow Swift SDK. It allows you to run [Object Detection](https://blog.roboflow.com/object-detection/) or [Instance Segmentation](https://blog.roboflow.com/instance-segmentation/) models locally on your iOS device that you have trained or have been trained on [Roboflow Universe](https://universe.roboflow.com) by others. The SDK pulls down the CoreML version of the trained model and caches it lcoally for running inference on the edge. 



## Getting Started 

To get started, import Roboflow into your project: 

`import Roboflow`

and create an instance of `RoboflowMobile` that's initialzied with your API key: 

`let rf = RoboflowMobile(apiKey: API_KEY)`

You can find out how to access your API key [here](https://docs.roboflow.com/rest-api).



## Loading a CoreML Model 

Once you've initialized the SDK, you can load your model and configure it with the following code. 

```
rf.load(model: model, modelVersion: modelVersion) { [self] model, error, modelName, modelType in
    mlModel = model
    if error != nil {
        print(error?.localizedDescription as Any)
    } else {
        model?.configure(threshold: threshold, overlap: overlap, maxObjects: maxObjects) // object detection models
        model?.configure(threshold: threshold, overlap: overlap, maxObjects: maxObjects, processingMode: .performance or .balanced or .quality, maxNumberPoints: maximum number of output polygon points) // instance segmentation models
    }
}
```

### Shipping a Model Inside Your App

If your app bundles the CoreML model instead of downloading it, load it with `loadBundled`. Pass the Roboflow model ID and version the file came from, so usage is attributed to the right model.

```
let url = Bundle.main.url(forResource: "my-model-3", withExtension: "mlmodelc")!
let (model, error) = rf.loadBundled(model: "my-model", modelVersion: 3, modelURL: url, modelType: "yolov11s", classes: ["widget"])
```

For a classification model, also pass the contents of the version's `environment.json` as `environment:`, since it says whether the model is multi-label (`MULTICLASS`).

### Usage Reporting and API Key Warnings

The SDK reports on-device usage to Roboflow. It never sends images or predictions. Each report covers one model over about a minute and contains:

- the model ID and version, model type, number of inferences and their total run time
- start and end time, and a random ID for the app session
- the device identifier (the same one the model check-in sends: `identifierForVendor` on iOS)
- the app's bundle ID, version and build, the OS version and the device model

Reports are sent about once a minute and when the app goes to the background or quits. Unsent reports are kept on the device (up to 500, oldest dropped first) and retried with exponential backoff, from 1 minute up to 1 hour. Your API key is not stored with them.

If Roboflow rejects your API key, the SDK logs an error once (subsystem `com.roboflow.sdk`). Cached and bundled models keep running; model updates fail and usage reports wait on the device until the key is fixed.



## Running Inference ## 



### Image Inference ### 

To run inference on a single image, call: 

```
mlModel.detect(image: imageToDetect) { detections, errorr in
    let detectionResults: [RFObjectDetectionPrediction] = detections!
}
```



### Video Frame Inference ###

To run inference on a video stream, you'll want to call the `detect(pixelBuffer: CVPixelBuffer, completion: **@escaping** (([RFObjectDetectionPrediction]?, Error?) -> Void))` function inside of your app's `AVCaptureVideoDataOutputSampleBufferDelegate` `captureOutput` delegate method: 

```
func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
    guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
        return
    }
    currentPixelBuffer = pixelBuffer

    mlModel?.detect(pixelBuffer: pixelBuffer, completion: { detections, error in
        if error != nil {
            print(error!)
        } else {
            let detectionResults: [RFObjectDetectionPrediction] = detections!
            ...
        }
    })
}
```

The included example app shows a complete implemention illustrating this process of setting up and running an `AVCaptureSession`. 



## Inference Results ###

You'll have noticed that when an inference is complete, the SDK returns an array of `RFObjectDetectionPrediction` or `RFInstanceSegmentationPrediction` results. These are structs that contain data on what object was detected in the image, as well as information on the bounding box that encapsulates that object: 

```
x: Float
y: Float
width: Float
height: Float
className: String
confdience: Float 
color: UIColor
box: CGRect
points: [CGPoint] // only on instance segmentation models
```

Call `getValues` on the returned `RFObjectDetectionPrediction` or `RFInstanceSegmentationPrediction` to get these results. 



## Image Uploading 

If you want to upload an image to a project for improving future versions of your model, you can do so with the `uploadImage` method. 

```
rf.uploadImage(image: image, project: project) { result in

    switch result {
        case .Success:
		print("Image uploaded successfully.")
        case .Duplicate:
        	print("You attempted to upload a duplicate image.")
        case .Error:
		print("You attempted to upload a duplicate image.")
        @unknown default:
            return
    }
}
```



## Example App ##

An example app can be found [here](https://github.com/roboflow/roboflow-swift-examples) that illusrates how to use the Roboflow SDK on an iOS app. The app uses apre-trained model hosted on Roboflow Universe for detecting the actions in a round of rock-paper-scissors. You'll have to provide your own API key. 



## Installation 

You can install the SDK either via Swift Package Manager or Cocoapods. 



#### Swift Package Manager ####

The [Swift Package Manager](https://swift.org/package-manager/) is a tool for automating the distribution of Swift code and is integrated into the `swift` compiler.

To install the Roboflow Swift SDK package into your packages, add a reference to the Roboflow Swift SDK and a targeting release version in the dependencies section in `Package.swift` file:

```
import PackageDescription

let package = Package(
    name: "YOUR_PROJECT_NAME",
    products: [],
    dependencies: [
        .package(url: "https://github.com/roboflow/swift-sdk", from: "1.0.0")
    ]
)
```

To install the package via Xcode

- Go to File -> Swift Packages -> Add Package Dependency...
- Then add https://github.com/roboflow/swift-sdk



#### Cocoapods ####

To install with Cocoapods, make sure you have Cocoapods already installed and added to your project, and then run `pod Roboflow` to your podfile: 

Then, run `pod install` in the root directory of your project. 

If you've previously installed the Roboflow SDK via Cocoapods, you'll need to update your podfile to have an entry of `pod Roboflow`. 



## Running Tests

The SDK includes a comprehensive test suite that validates model loading and inference functionality. To run the tests:

```bash
# for swift only tests
swift test

# for iOS simulator tests
xcodebuild test -scheme RoboflowTests -destination 'platform=macOS,variant=Mac Catalyst,arch=arm64'
```

The test suite includes:
- **Model Loading Tests**: Validates that object detection and segmentation models load correctly from the Roboflow API
- **Inference Tests**: Tests inference on real images using both object detection and instance segmentation models
- **Cross-platform Compatibility**: All tests run without UIKit dependencies, ensuring compatibility across Apple platforms

Test images are located in `Tests/assets/` and the tests automatically download and cache models for testing. All tests are designed to run without requiring additional setup or configuration.



## Publishing a New Version

To publish a new version to CocoaPods:

1. Update the version number in `Roboflow.podspec`
2. Issue a pull request and merge to the `main` branch
3. The GitHub Action will automatically:
   - Validate the podspec
   - Create and push a git tag for the version
   - Publish to CocoaPods trunk
