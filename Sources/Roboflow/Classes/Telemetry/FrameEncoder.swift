//
//  FrameEncoder.swift
//  Roboflow
//

import CoreImage
import CoreVideo
import ImageIO
import UniformTypeIdentifiers

enum FrameEncoder {
    private static let context = CIContext(options: [.cacheIntermediates: false])

    static func jpegDataURI(_ pixelBuffer: CVPixelBuffer, maxDimension: CGFloat = 640, quality: CGFloat = 0.6) -> String? {
        var image = CIImage(cvPixelBuffer: pixelBuffer)
        let longest = max(image.extent.width, image.extent.height)
        if longest > maxDimension {
            let scale = maxDimension / longest
            image = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        }
        guard let cgImage = context.createCGImage(image, from: image.extent) else { return nil }
        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(data, UTType.jpeg.identifier as CFString, 1, nil) else { return nil }
        CGImageDestinationAddImage(destination, cgImage, [kCGImageDestinationLossyCompressionQuality: quality] as CFDictionary)
        guard CGImageDestinationFinalize(destination) else { return nil }
        return "data:image/jpeg;base64," + (data as Data).base64EncodedString()
    }
}
