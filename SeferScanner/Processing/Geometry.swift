import CoreGraphics
import Foundation

/// A quadrilateral in normalized image coordinates (0...1, origin top-left):
/// top-left, top-right, bottom-right, bottom-left.
struct Quad: Codable, Equatable {
    var tl: CGPoint, tr: CGPoint, br: CGPoint, bl: CGPoint

    static let full = Quad(tl: CGPoint(x: 0, y: 0), tr: CGPoint(x: 1, y: 0),
                           br: CGPoint(x: 1, y: 1), bl: CGPoint(x: 0, y: 1))

    var points: [CGPoint] { [tl, tr, br, bl] }

    var isFull: Bool {
        let e = 0.005
        return abs(tl.x) < e && abs(tl.y) < e && abs(tr.x - 1) < e && abs(tr.y) < e
            && abs(br.x - 1) < e && abs(br.y - 1) < e && abs(bl.x) < e && abs(bl.y - 1) < e
    }

    /// Area in normalized units (shoelace formula).
    var area: Double {
        let p = points
        var s = 0.0
        for i in 0..<4 {
            let a = p[i], b = p[(i + 1) % 4]
            s += Double(a.x * b.y - b.x * a.y)
        }
        return abs(s) / 2
    }
}

enum Geometry {
    /// Bilinear sample of all four bytes; outside the image gives white paper.
    @inline(__always)
    static func sample(_ s: UnsafePointer<UInt8>, _ W: Int, _ H: Int, _ x: Float, _ y: Float,
                       _ d: UnsafeMutablePointer<UInt8>, _ di: Int) {
        if x < -0.5 || y < -0.5 || x > Float(W) - 0.5 || y > Float(H) - 0.5 {
            d[di] = 255; d[di + 1] = 255; d[di + 2] = 255; d[di + 3] = 0
            return
        }
        let xf = max(0, min(Float(W - 1), x)), yf = max(0, min(Float(H - 1), y))
        let x0 = Int(xf), y0 = Int(yf)
        let x1 = min(W - 1, x0 + 1), y1 = min(H - 1, y0 + 1)
        let tx = xf - Float(x0), ty = yf - Float(y0)
        let i00 = (y0 * W + x0) * 4, i01 = (y0 * W + x1) * 4, i10 = (y1 * W + x0) * 4, i11 = (y1 * W + x1) * 4
        for k in 0..<4 {
            let a = Float(s[i00 + k]) * (1 - tx) + Float(s[i01 + k]) * tx
            let b = Float(s[i10 + k]) * (1 - tx) + Float(s[i11 + k]) * tx
            d[di + k] = UInt8(max(0, min(255, a * (1 - ty) + b * ty + 0.5)))
        }
    }

    /// Generic inverse mapping: for every output pixel, `map` gives the source position.
    static func remap(_ src: Raster, width: Int, height: Int,
                      map: @escaping (Int, Int) -> (Float, Float)) -> Raster {
        var out = Raster(width: width, height: height)
        let W = src.width, H = src.height
        src.data.withUnsafeBufferPointer { sp in
            out.data.withUnsafeMutableBufferPointer { dp in
                let s = sp.baseAddress!, d = dp.baseAddress!
                DispatchQueue.concurrentPerform(iterations: height) { y in
                    for x in 0..<width {
                        let (sx, sy) = map(x, y)
                        sample(s, W, H, sx, sy, d, (y * width + x) * 4)
                    }
                }
            }
        }
        return out
    }

    /// Perspective-corrects the quad (normalized coordinates) to a rectangle.
    static func perspectiveCrop(_ src: Raster, quad: Quad) -> Raster {
        let W = Double(src.width), H = Double(src.height)
        let p = quad.points.map { CGPoint(x: $0.x * W, y: $0.y * H) }
        func dist(_ a: CGPoint, _ b: CGPoint) -> Double { Double(hypot(a.x - b.x, a.y - b.y)) }
        let ow = Int(max(dist(p[0], p[1]), dist(p[3], p[2])).rounded())
        let oh = Int(max(dist(p[0], p[3]), dist(p[1], p[2])).rounded())
        guard ow > 10, oh > 10,
              let h = homography(from: [CGPoint(x: 0, y: 0), CGPoint(x: ow, y: 0), CGPoint(x: ow, y: oh), CGPoint(x: 0, y: oh)],
                                 to: p) else { return src }
        let hf = h.map { Float($0) }
        return remap(src, width: ow, height: oh) { x, y in
            let fx = Float(x) + 0.5, fy = Float(y) + 0.5
            let w = hf[6] * fx + hf[7] * fy + 1
            return ((hf[0] * fx + hf[1] * fy + hf[2]) / w - 0.5, (hf[3] * fx + hf[4] * fy + hf[5]) / w - 0.5)
        }
    }

    /// 3x3 homography (h33 = 1) mapping 4 points `from` to 4 points `to`.
    static func homography(from a: [CGPoint], to b: [CGPoint]) -> [Double]? {
        var M = [Double](repeating: 0, count: 64), v = [Double](repeating: 0, count: 8)
        for i in 0..<4 {
            let x = Double(a[i].x), y = Double(a[i].y), u = Double(b[i].x), w = Double(b[i].y)
            let r1 = [x, y, 1, 0, 0, 0, -u * x, -u * y]
            let r2 = [0, 0, 0, x, y, 1, -w * x, -w * y]
            for k in 0..<8 { M[(2 * i) * 8 + k] = r1[k]; M[(2 * i + 1) * 8 + k] = r2[k] }
            v[2 * i] = u; v[2 * i + 1] = w
        }
        return ImageMath.solve(M, v, n: 8)
    }

    /// Rotates the content by `degrees` about the centre, keeping the size.
    static func rotate(_ src: Raster, degrees: Double) -> Raster {
        if abs(degrees) < 0.05 { return src }
        let t = Float(degrees * .pi / 180)
        let c = cos(t), s = sin(t)
        let cx = Float(src.width) / 2, cy = Float(src.height) / 2
        return remap(src, width: src.width, height: src.height) { x, y in
            // inverse rotation of the output position
            let dx = Float(x) + 0.5 - cx, dy = Float(y) + 0.5 - cy
            return (c * dx + s * dy + cx - 0.5, -s * dx + c * dy + cy - 0.5)
        }
    }

    /// Small rotation (degrees) that makes text lines horizontal: the angle at which the
    /// row profile of the ink is sharpest. Same sign convention as `rotate`.
    static func skewAngle(_ gray: GrayImage, maxDegrees: Double = 10) -> Double {
        var xs = [Float](), ys = [Float]()
        let cx = Float(gray.width) / 2, cy = Float(gray.height) / 2
        for y in Swift.stride(from: 0, to: gray.height, by: 1) {
            for x in Swift.stride(from: 0, to: gray.width, by: 1) where gray[x, y] < 0.6 {
                xs.append(Float(x) - cx); ys.append(Float(y) - cy)
            }
        }
        if xs.count < 200 { return 0 }
        let bins = Int(Float(max(gray.width, gray.height)) * 1.5) + 2
        let off = Float(bins / 2)
        func score(_ deg: Double) -> Double {
            let t = Float(deg * .pi / 180)
            let c = cos(t), s = sin(t)
            var hist = [Int32](repeating: 0, count: bins)
            for k in 0..<xs.count {
                // y of the point after rotating the content by +deg
                let yr = s * xs[k] + c * ys[k] + off
                let b = Int(yr)
                if b >= 0 && b < bins { hist[b] += 1 }
            }
            var sc = 0.0
            for b in 1..<bins { let d = Double(hist[b] - hist[b - 1]); sc += d * d }
            return sc
        }
        var best = 0.0, bestScore = -1.0
        var deg = -maxDegrees
        while deg <= maxDegrees + 1e-9 {
            let sc = score(deg)
            if sc > bestScore { bestScore = sc; best = deg }
            deg += 0.5
        }
        var fine = best - 0.5
        let center = best
        while fine <= center + 0.5 + 1e-9 {
            let sc = score(fine)
            if sc > bestScore { bestScore = sc; best = fine }
            fine += 0.1
        }
        return best
    }
}
