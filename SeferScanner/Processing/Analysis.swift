import CoreGraphics
import Foundation
import Vision

/// Detection steps: which way is up, where the book is, where the fold is,
/// where fingers are, and whether the photo is good enough.
enum Analysis {

    // MARK: orientation

    /// Clockwise quarter turns that make the text upright.
    static func quarterTurns(_ small: Raster) -> Int {
        let needsSideways = textRunsVertically(small.grayImage())
        let candidates = needsSideways ? [1, 3] : [0, 2]
        guard let cg = small.resized(maxSide: 1400).cgImage() else { return candidates[0] }
        let orientations: [Int: CGImagePropertyOrientation] = [0: .up, 1: .right, 2: .down, 3: .left]
        var scores = [Int: Double]()
        for q in candidates {
            scores[q] = textScore(cg, orientation: orientations[q]!)
        }
        let a = scores[candidates[0]] ?? 0, b = scores[candidates[1]] ?? 0
        if b > 10 && b > 1.3 * a { return candidates[1] }
        return candidates[0]
    }

    /// Language-independent: do text lines run up and down instead of across?
    /// Votes over small tiles by comparing row and column ink profiles.
    static func textRunsVertically(_ gIn: GrayImage) -> Bool {
        let g = gIn
        let med = ImageMath.median(Array(g.data.enumerated().filter { $0.offset % 7 == 0 }.map { $0.element }))
        let thr = med - 0.16
        let tile = max(48, max(g.width, g.height) / 17)
        var horizontal = 0, vertical = 0
        var y = 0
        while y + tile <= g.height {
            var x = 0
            while x + tile <= g.width {
                var rows = [Double](repeating: 0, count: tile), cols = [Double](repeating: 0, count: tile)
                var inkCount = 0
                for yy in 0..<tile {
                    for xx in 0..<tile where g[x + xx, y + yy] < thr {
                        rows[yy] += 1; cols[xx] += 1; inkCount += 1
                    }
                }
                let f = Double(inkCount) / Double(tile * tile)
                if f >= 0.04 && f <= 0.35 {
                    func variance(_ v: [Double]) -> Double {
                        let m = v.reduce(0, +) / Double(v.count)
                        return v.reduce(0) { $0 + ($1 - m) * ($1 - m) } / Double(v.count)
                    }
                    let a = variance(rows), b = variance(cols)
                    if a > 1.5 * b { horizontal += 1 } else if b > 1.5 * a { vertical += 1 }
                }
                x += tile / 2
            }
            y += tile / 2
        }
        return vertical > horizontal
    }

    static func recognitionLanguages() -> [String] {
        var langs = ["en-US"]
        let req = VNRecognizeTextRequest()
        req.recognitionLevel = .accurate
        if let supported = try? req.supportedRecognitionLanguages() {
            if let he = supported.first(where: { $0.hasPrefix("he") }) { langs.insert(he, at: 0) }
        }
        return langs
    }

    static let languages: [String] = recognitionLanguages()

    /// Sum over recognised words of confidence x letters, with the image read in the given orientation.
    static func textScore(_ cg: CGImage, orientation: CGImagePropertyOrientation) -> Double {
        let req = VNRecognizeTextRequest()
        req.recognitionLevel = .fast
        req.usesLanguageCorrection = false
        req.recognitionLanguages = languages
        let handler = VNImageRequestHandler(cgImage: cg, orientation: orientation, options: [:])
        do { try handler.perform([req]) } catch { return 0 }
        var score = 0.0
        for obs in req.results ?? [] {
            guard let top = obs.topCandidates(1).first else { continue }
            let letters = top.string.unicodeScalars.filter { CharacterSet.letters.contains($0) }.count
            score += Double(top.confidence) * Double(letters)
        }
        return score
    }

    // MARK: where the book is

    /// The page or open book in the photo, or nil to keep the whole photo.
    static func pageRegion(_ small: Raster) -> Quad? {
        let mask = paperBox(small)
        var vision: Quad? = nil
        if let cg = small.cgImage() {
            let req = VNDetectDocumentSegmentationRequest()
            let handler = VNImageRequestHandler(cgImage: cg, options: [:])
            if (try? handler.perform([req])) != nil, let r = req.results?.first, r.confidence > 0.5 {
                func flip(_ p: CGPoint) -> CGPoint { CGPoint(x: p.x, y: 1 - p.y) }
                vision = Quad(tl: flip(r.topLeft), tr: flip(r.topRight), br: flip(r.bottomRight), bl: flip(r.bottomLeft))
            }
        }
        var chosen: Quad?
        if let v = vision, let m = mask {
            // Vision sometimes finds only one page of a spread: prefer the bigger paper area then
            chosen = v.area >= 0.6 * m.area ? v : m
        } else {
            chosen = vision ?? mask
        }
        if let c = chosen, c.area > 0.95 || c.area < 0.1 { return nil }
        return chosen
    }

    /// Bounding box of the bright, low-saturation paper area (all big pieces together).
    static func paperBox(_ smallIn: Raster) -> Quad? {
        let small = smallIn.resized(maxSide: 600)
        let w = small.width, h = small.height
        let L = small.gray()
        let p40 = ImageMath.percentile(Array(L.enumerated().filter { $0.offset % 5 == 0 }.map { $0.element }), 40)
        var m = [UInt8](repeating: 0, count: w * h)
        for i in 0..<(w * h) {
            let r = Float(small.data[i * 4]), g = Float(small.data[i * 4 + 1]), b = Float(small.data[i * 4 + 2])
            let sat = (max(r, g, b) - min(r, g, b)) / 255
            m[i] = (L[i] > p40 && sat < 0.25) ? 1 : 0
        }
        let mask = BinaryMask(width: w, height: h, data: m).closed(7).openedSquare(4)
        let (_, comps) = mask.components()
        let big = comps.dropFirst().filter { Double($0.area) > 0.05 * Double(w * h) }
        let total = big.reduce(0) { $0 + $1.area }
        if big.isEmpty || Double(total) < 0.15 * Double(w * h) { return nil }
        let x0 = Double(big.map { $0.x0 }.min()!) / Double(w), y0 = Double(big.map { $0.y0 }.min()!) / Double(h)
        let x1 = Double(big.map { $0.x1 + 1 }.max()!) / Double(w), y1 = Double(big.map { $0.y1 + 1 }.max()!) / Double(h)
        return Quad(tl: CGPoint(x: x0, y: y0), tr: CGPoint(x: x1, y: y0), br: CGPoint(x: x1, y: y1), bl: CGPoint(x: x0, y: y1))
    }

    // MARK: the fold of a two-page spread

    /// x of the fold (0...1), or nil for a single page.
    /// `raw` is the photo before lighting correction (the fold casts a shadow there);
    /// `clean` is after it (the fold is a blank band between text blocks).
    static func fold(raw: GrayImage, clean: GrayImage) -> Double? {
        let valley = shadowValley(raw)
        let band = blankBand(clean)
        let aspect = Double(raw.width) / Double(raw.height)
        if let v = valley, v.depth >= 0.08 {
            if let b = band, abs(b - v.x) < 0.05 { return b }
            return v.x
        }
        if aspect > 1.15, let b = band { return b }
        return nil
    }

    /// The darkest paper column in the middle of the image, and how much darker it is than its sides.
    static func shadowValley(_ g: GrayImage) -> (x: Double, depth: Double)? {
        let nx = 60
        var cols = [Double](repeating: 0, count: nx)
        let y0 = g.height / 10, y1 = g.height * 9 / 10
        for i in 0..<nx {
            let x0 = i * g.width / nx, x1 = max(x0 + 1, (i + 1) * g.width / nx)
            var bands = [Double]()
            var y = y0
            while y + 20 <= y1 {
                var v = [Float]()
                for yy in y..<(y + 20) { for xx in x0..<x1 { v.append(g[xx, yy]) } }
                bands.append(Double(ImageMath.percentile(v, 90)))
                y += 20
            }
            cols[i] = bands.isEmpty ? 1 : ImageMath.median(bands)
        }
        var best: (x: Double, depth: Double)? = nil
        for i in Int(Double(nx) * 0.3)..<Int(Double(nx) * 0.7) {
            let l = cols[max(0, i - 8)..<max(1, i - 2)].max() ?? cols[i]
            let r = cols[min(nx - 1, i + 3)..<min(nx, i + 9)].max() ?? cols[i]
            let depth = min(l, r) - cols[i]
            if best == nil || depth > best!.depth { best = ((Double(i) + 0.5) / Double(nx), depth) }
        }
        return best
    }

    /// Middle of the widest blank column band near the centre with text on both sides.
    static func blankBand(_ gIn: GrayImage) -> Double? {
        let w0 = 800
        let g: GrayImage
        if gIn.width != w0 {
            let h0 = max(1, Int(Double(w0) * Double(gIn.height) / Double(gIn.width)))
            var d = [Float](repeating: 1, count: w0 * h0)
            for y in 0..<h0 {
                let sy = min(gIn.height - 1, y * gIn.height / h0)
                for x in 0..<w0 { d[y * w0 + x] = gIn[min(gIn.width - 1, x * gIn.width / w0), sy] }
            }
            g = GrayImage(width: w0, height: h0, data: d)
        } else { g = gIn }
        let w = g.width, h = g.height
        let ya = Int(Double(h) * 0.08), yb = Int(Double(h) * 0.92)
        var ink = [Double](repeating: 0, count: w)
        for x in 0..<w {
            var c = 0
            for y in ya..<yb where g[x, y] < 0.55 { c += 1 }
            ink[x] = Double(c) / Double(max(1, yb - ya))
        }
        var sm = ink
        for x in 0..<w {
            var s = 0.0
            for t in -4...4 { let xx = x + t; if xx >= 0 && xx < w { s += ink[xx] } }
            sm[x] = s / 9
        }
        let lo = Int(Double(w) * 0.35), hi = Int(Double(w) * 0.65)
        var runs: [(len: Int, centre: Double, a: Int, b: Int)] = []
        var start: Int? = nil
        for i in 0...(hi - lo) {
            let e = i < (hi - lo) && sm[lo + i] <= 0.02
            if e && start == nil { start = i }
            if !e, let s = start {
                runs.append((i - s, -abs(Double(s + i) / 2 + Double(lo) - Double(w) / 2), s, i))
                start = nil
            }
        }
        guard let best = runs.max(by: { ($0.len, $0.centre) < ($1.len, $1.centre) }) else { return nil }
        let x = lo + (best.a + best.b) / 2
        let left = sm[Int(Double(w) * 0.05)..<max(Int(Double(w) * 0.05) + 1, x - 10)]
        let right = sm[min(w - 1, x + 10)..<max(min(w, x + 11), Int(Double(w) * 0.95))]
        if (left.max() ?? 0) < 0.05 || (right.max() ?? 0) < 0.05 { return nil }
        return Double(x) / Double(w)
    }

    // MARK: fingers

    /// Points of hands Vision finds in the image (normalized, origin top-left).
    static func handPoints(_ small: Raster) -> [CGPoint] {
        guard let cg = small.cgImage() else { return [] }
        let req = VNDetectHumanHandPoseRequest()
        req.maximumHandCount = 4
        let handler = VNImageRequestHandler(cgImage: cg, options: [:])
        guard (try? handler.perform([req])) != nil else { return [] }
        var pts = [CGPoint]()
        for obs in req.results ?? [] {
            guard let all = try? obs.recognizedPoints(.all) else { continue }
            for (_, p) in all where p.confidence > 0.3 {
                pts.append(CGPoint(x: p.location.x, y: 1 - p.location.y))
            }
        }
        return pts
    }

    /// Skin-coloured areas that belong to a detected hand (small-image mask).
    static func fingerMask(_ small: Raster, hands: [CGPoint]) -> BinaryMask? {
        if hands.isEmpty { return nil }
        let w = small.width, h = small.height
        var m = [UInt8](repeating: 0, count: w * h)
        for i in 0..<(w * h) {
            let r = Float(small.data[i * 4]) / 255, g = Float(small.data[i * 4 + 1]) / 255, b = Float(small.data[i * 4 + 2]) / 255
            let mx = max(r, g, b), mn = min(r, g, b)
            let skin = r > g && g >= b * 0.9 && (r - b) > 0.10 && (mx - mn) / max(mx, 1e-3) > 0.12 && r > 0.25 && (r - g) > 0.04
            m[i] = skin ? 1 : 0
        }
        let mask = BinaryMask(width: w, height: h, data: m).openedSquare(2).closed(4)
        let (lab, comps) = mask.components()
        var keep = Set<Int32>()
        let reach = 0.03 * Double(max(w, h))
        for (idx, c) in comps.enumerated() where idx > 0 {
            let a = Double(c.area) / Double(w * h)
            if a < 0.0005 || a > 0.2 { continue }
            for p in hands {
                let px = Double(p.x) * Double(w), py = Double(p.y) * Double(h)
                if px >= Double(c.x0) - reach && px <= Double(c.x1) + reach && py >= Double(c.y0) - reach && py <= Double(c.y1) + reach {
                    keep.insert(Int32(idx)); break
                }
            }
        }
        if keep.isEmpty { return nil }
        let out = lab.map { keep.contains($0) ? UInt8(1) : UInt8(0) }
        return BinaryMask(width: w, height: h, data: out).dilated(3)
    }

    /// Whether printed text runs right up to the finger (so the finger probably hides some).
    static func fingerTouchesText(_ mask: BinaryMask, clean: GrayImage) -> Bool {
        let ring = mask.dilated(max(6, mask.width / 100))
        var ink = 0, total = 0
        for i in 0..<ring.data.count where ring.data[i] != 0 && mask.data[i] == 0 {
            total += 1
            if clean.data[i] < Dewarp.inkThreshold { ink += 1 }
        }
        return total > 0 && Double(ink) / Double(total) > 0.06
    }

    // MARK: sharpness

    /// 99.5th percentile of the absolute Laplacian (0-255 scale) of a ~1200 px image.
    static func sharpness(_ g: GrayImage) -> Double {
        var v = [Float]()
        v.reserveCapacity(g.width * g.height / 4)
        for y in Swift.stride(from: 1, to: g.height - 1, by: 1) {
            for x in Swift.stride(from: 1, to: g.width - 1, by: 2) {
                let c = g[x, y] * 4 - g[x - 1, y] - g[x + 1, y] - g[x, y - 1] - g[x, y + 1]
                v.append(abs(c) * 255)
            }
        }
        return Double(ImageMath.percentile(v, 99.5))
    }
}
