import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// A plain 8-bit RGBA image in memory (sRGB). The fourth byte is not
/// transparency: the cleanup uses it to carry a "this is a picture, not paper"
/// weight through the geometric steps, so pictures keep their look.
struct Raster {
    var width: Int
    var height: Int
    var data: [UInt8]

    init(width: Int, height: Int, fill: UInt8 = 255) {
        self.width = width
        self.height = height
        self.data = [UInt8](repeating: fill, count: width * height * 4)
    }

    init(width: Int, height: Int, data: [UInt8]) {
        self.width = width
        self.height = height
        self.data = data
    }

    static let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!

    /// Draws a CGImage into a new raster, optionally scaled so its long side is at most maxSide.
    init?(cgImage: CGImage, maxSide: Int? = nil) {
        var w = cgImage.width, h = cgImage.height
        if let m = maxSide, max(w, h) > m {
            let s = Double(m) / Double(max(w, h))
            w = max(1, Int((Double(w) * s).rounded()))
            h = max(1, Int((Double(h) * s).rounded()))
        }
        var buf = [UInt8](repeating: 255, count: w * h * 4)
        let ok: Bool = buf.withUnsafeMutableBytes { ptr -> Bool in
            guard let ctx = CGContext(data: ptr.baseAddress, width: w, height: h, bitsPerComponent: 8,
                                      bytesPerRow: w * 4, space: Raster.colorSpace,
                                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
            ctx.interpolationQuality = .high
            ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard ok else { return nil }
        self.init(width: w, height: h, data: buf)
        // noneSkipLast leaves the 4th byte undefined: clear it (0 = paper)
        clearAlpha()
    }

    mutating func clearAlpha() {
        data.withUnsafeMutableBufferPointer { p in
            var i = 3
            while i < p.count { p[i] = 0; i += 4 }
        }
    }

    /// CGImage with the 4th byte ignored.
    func cgImage() -> CGImage? {
        let cfData = Data(data) as CFData
        guard let provider = CGDataProvider(data: cfData) else { return nil }
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                       bytesPerRow: width * 4, space: Raster.colorSpace,
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }

    func resized(maxSide: Int) -> Raster {
        if max(width, height) <= maxSide { return self }
        guard let cg = cgImage(), let r = Raster(cgImage: cg, maxSide: maxSide) else { return self }
        return r
    }

    func resized(width w: Int, height h: Int) -> Raster {
        guard let cg = cgImage() else { return self }
        var buf = [UInt8](repeating: 255, count: w * h * 4)
        buf.withUnsafeMutableBytes { ptr in
            if let ctx = CGContext(data: ptr.baseAddress, width: w, height: h, bitsPerComponent: 8,
                                   bytesPerRow: w * 4, space: Raster.colorSpace,
                                   bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) {
                ctx.interpolationQuality = .high
                ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
            }
        }
        var r = Raster(width: w, height: h, data: buf)
        r.clearAlpha()
        return r
    }

    /// Rotates clockwise by quarter turns (0...3).
    func rotatedQuarterTurns(_ q: Int) -> Raster {
        let turns = ((q % 4) + 4) % 4
        if turns == 0 { return self }
        let nw = turns == 2 ? width : height
        let nh = turns == 2 ? height : width
        var out = Raster(width: nw, height: nh)
        let W = width, H = height
        data.withUnsafeBufferPointer { src in
            out.data.withUnsafeMutableBufferPointer { dst in
                let s = src.baseAddress!, d = dst.baseAddress!
                DispatchQueue.concurrentPerform(iterations: nh) { y in
                    for x in 0..<nw {
                        // source pixel for destination (x, y)
                        let sx: Int, sy: Int
                        switch turns {
                        case 1: sx = y; sy = H - 1 - x          // 90° clockwise
                        case 2: sx = W - 1 - x; sy = H - 1 - y
                        default: sx = W - 1 - y; sy = x          // 270° clockwise
                        }
                        let si = (sy * W + sx) * 4, di = (y * nw + x) * 4
                        d[di] = s[si]; d[di + 1] = s[si + 1]; d[di + 2] = s[si + 2]; d[di + 3] = s[si + 3]
                    }
                }
            }
        }
        return out
    }

    func cropped(x0: Int, y0: Int, x1: Int, y1: Int) -> Raster {
        let a = max(0, min(width, x0)), b = max(a + 1, min(width, x1))
        let c = max(0, min(height, y0)), e = max(c + 1, min(height, y1))
        let nw = b - a, nh = e - c
        var out = Raster(width: nw, height: nh)
        for y in 0..<nh {
            let si = ((y + c) * width + a) * 4
            let di = y * nw * 4
            out.data.replaceSubrange(di..<(di + nw * 4), with: data[si..<(si + nw * 4)])
        }
        return out
    }

    /// Luminance in 0...1.
    func gray() -> [Float] {
        var g = [Float](repeating: 0, count: width * height)
        data.withUnsafeBufferPointer { s in
            g.withUnsafeMutableBufferPointer { d in
                for i in 0..<(width * height) {
                    let r = Float(s[i * 4]), gg = Float(s[i * 4 + 1]), b = Float(s[i * 4 + 2])
                    d[i] = (0.299 * r + 0.587 * gg + 0.114 * b) / 255
                }
            }
        }
        return g
    }

    // MARK: files

    static func load(url: URL, maxSide: Int = 6000) -> Raster? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,   // applies the EXIF rotation
            kCGImageSourceThumbnailMaxPixelSize: maxSide,
            kCGImageSourceShouldCacheImmediately: true,
        ]
        guard let cg = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) else { return nil }
        return Raster(cgImage: cg)
    }

    static func loadCGImage(url: URL, maxSide: Int) -> CGImage? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maxSide,
        ]
        return CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary)
    }

    @discardableResult
    func write(to url: URL, type: UTType, quality: Double = 0.92, dpi: Double = 300) -> Bool {
        guard let cg = cgImage(),
              let dest = CGImageDestinationCreateWithURL(url as CFURL, type.identifier as CFString, 1, nil) else { return false }
        let props: [CFString: Any] = [
            kCGImageDestinationLossyCompressionQuality: quality,
            kCGImagePropertyDPIWidth: dpi,
            kCGImagePropertyDPIHeight: dpi,
        ]
        CGImageDestinationAddImage(dest, cg, props as CFDictionary)
        return CGImageDestinationFinalize(dest)
    }
}

/// A single-channel float image.
struct GrayImage {
    var width: Int
    var height: Int
    var data: [Float]

    subscript(x: Int, y: Int) -> Float {
        get { data[y * width + x] }
        set { data[y * width + x] = newValue }
    }
}

extension Raster {
    func grayImage() -> GrayImage { GrayImage(width: width, height: height, data: gray()) }
}
