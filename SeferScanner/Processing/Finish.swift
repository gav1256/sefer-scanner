import Foundation

/// How the cleaned page should look.
enum FinishStyle: String, Codable, CaseIterable, Identifiable {
    /// Even lighting and white paper, otherwise as photographed.
    case natural
    /// Looks freshly printed: pure white paper, crisp black text, faint
    /// bleed-through from the other side gone. Pen notes and pictures keep their colours.
    case freshPrint

    var id: String { rawValue }
    var title: String { self == .natural ? "Natural" : "Fresh print" }
}

enum Finish {
    static let naturalLUT: [UInt8] = {
        let xs: [Float] = [0, 0.25, 0.5, 0.75, 0.9, 1.0]
        let ys: [Float] = [0, 0.17, 0.43, 0.74, 1.0, 1.0]
        return (0..<256).map { i in
            let x = Float(i) / 255
            var k = 0
            while k < xs.count - 2 && x > xs[k + 1] { k += 1 }
            let t = (x - xs[k]) / (xs[k + 1] - xs[k])
            let y = ys[k] + t * (ys[k + 1] - ys[k])
            return UInt8(max(0, min(255, y * 255 + 0.5)))
        }
    }()

    static func apply(_ src: Raster, style: FinishStyle, grayscale: Bool) -> Raster {
        var img = style == .natural ? natural(src) : freshPrint(src)
        if grayscale { toGray(&img) }
        return img
    }

    static func natural(_ src: Raster) -> Raster {
        var out = src
        let lut = naturalLUT
        out.data.withUnsafeMutableBufferPointer { p in
            let n = src.width * src.height
            for i in 0..<n {
                p[i * 4] = lut[Int(p[i * 4])]
                p[i * 4 + 1] = lut[Int(p[i * 4 + 1])]
                p[i * 4 + 2] = lut[Int(p[i * 4 + 2])]
            }
        }
        return out
    }

    /// White paper, black neutral ink, then a light unsharp mask on text (not on pictures).
    static func freshPrint(_ src: Raster) -> Raster {
        let W = src.width, H = src.height
        var mid = [Float](repeating: 1, count: W * H * 3)
        var figW = [Float](repeating: 0, count: W * H)
        src.data.withUnsafeBufferPointer { s in
            mid.withUnsafeMutableBufferPointer { m in
                figW.withUnsafeMutableBufferPointer { fw in
                    let sp = s.baseAddress!, mp = m.baseAddress!, fp = fw.baseAddress!
                    DispatchQueue.concurrentPerform(iterations: H) { y in
                        for x in 0..<W {
                            let i = y * W + x
                            let r = min(1, Float(sp[i * 4]) / 255 / 0.82)
                            let g = min(1, Float(sp[i * 4 + 1]) / 255 / 0.82)
                            let b = min(1, Float(sp[i * 4 + 2]) / 255 / 0.82)
                            let fig = Float(sp[i * 4 + 3]) / 255
                            let sat = max(r, g, b) - min(r, g, b)
                            let neutral = max(0, min(1, 1 - sat / 0.18)) * (1 - fig)
                            mp[i * 3] = r * (1 - neutral) + pow(r, 1.6) * neutral
                            mp[i * 3 + 1] = g * (1 - neutral) + pow(g, 1.6) * neutral
                            mp[i * 3 + 2] = b * (1 - neutral) + pow(b, 1.6) * neutral
                            fp[i] = fig
                        }
                    }
                }
            }
        }
        var out = Raster(width: W, height: H)
        mid.withUnsafeBufferPointer { m in
            figW.withUnsafeBufferPointer { fw in
                out.data.withUnsafeMutableBufferPointer { d in
                    let mp = m.baseAddress!, fp = fw.baseAddress!, dp = d.baseAddress!
                    DispatchQueue.concurrentPerform(iterations: H) { y in
                        for x in 0..<W {
                            let i = y * W + x
                            let amount = 0.6 * (1 - fp[i])
                            for k in 0..<3 {
                                var v = mp[i * 3 + k]
                                if amount > 0.01 && x > 0 && y > 0 && x < W - 1 && y < H - 1 {
                                    var s: Float = 0
                                    for dy in -1...1 { for dx in -1...1 { s += mp[((y + dy) * W + x + dx) * 3 + k] } }
                                    v += amount * (v - s / 9)
                                }
                                dp[i * 4 + k] = UInt8(max(0, min(255, v * 255 + 0.5)))
                            }
                            dp[i * 4 + 3] = 0
                        }
                    }
                }
            }
        }
        return out
    }

    static func toGray(_ img: inout Raster) {
        let n = img.width * img.height
        img.data.withUnsafeMutableBufferPointer { p in
            for i in 0..<n {
                let v = 0.299 * Float(p[i * 4]) + 0.587 * Float(p[i * 4 + 1]) + 0.114 * Float(p[i * 4 + 2])
                let b = UInt8(max(0, min(255, v + 0.5)))
                p[i * 4] = b; p[i * 4 + 1] = b; p[i * 4 + 2] = b
            }
        }
    }
}
