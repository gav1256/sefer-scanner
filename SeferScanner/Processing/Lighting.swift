import Foundation

/// Evens out lighting, shadows (including the gutter shadow) and glare.
///
/// The page is divided into cells. In each cell the paper brightness (a high
/// percentile) and colour are measured; cells that are not paper (pictures,
/// coloured diagrams, the table around the book) are found and given the paper
/// level of their neighbours, so pictures are lit like the paper around them
/// instead of being flattened. Glare (light reflected off the paper) adds a
/// veil that washes out the ink: it shows up as cells whose darkest ink is
/// much lighter than the smooth trend of the page, and is subtracted.
/// Output = (input - glare) / paper, per colour channel. Nothing is binarized,
/// so pen notes, pencil and pictures keep their tones.
struct LightingModel {
    let nx: Int, ny: Int
    var paper: [Float]      // RGB per cell, after glare removal
    var glare: [Float]      // per cell
    var figure: [Float]     // 0 = paper, 1 = picture / not paper
    var glareCells = 0
    var maxGlare: Float = 0

    /// Fraction of cells where glare washes out text.
    var glareFraction: Float { Float(glareCells) / Float(max(1, nx * ny)) }

    static func measure(_ small: Raster, fixGlare: Bool) -> LightingModel {
        let w = small.width, h = small.height
        let L = small.gray()
        var rgb = [Float](repeating: 0, count: w * h * 3)
        for i in 0..<(w * h) {
            rgb[i * 3] = Float(small.data[i * 4]) / 255
            rgb[i * 3 + 1] = Float(small.data[i * 4 + 1]) / 255
            rgb[i * 3 + 2] = Float(small.data[i * 4 + 2]) / 255
        }
        let cs = Double(max(w, h)) / 40
        let ny = max(2, Int((Double(h) / cs).rounded()))
        let nx = max(2, Int((Double(w) / cs).rounded()))
        let n = nx * ny
        var P = [Float](repeating: 0, count: n), MED = P, D1 = P, COV = P
        var Prgb = [Float](repeating: 0, count: n * 3)

        for j in 0..<ny {
            let y0 = j * h / ny, y1 = (j + 1) * h / ny
            for i in 0..<nx {
                let x0 = i * w / nx, x1 = (i + 1) * w / nx
                var vals = [Float]()
                vals.reserveCapacity((y1 - y0) * (x1 - x0))
                for y in y0..<y1 { for x in x0..<x1 { vals.append(L[y * w + x]) } }
                if vals.isEmpty { continue }
                let sorted = vals.sorted()
                func pct(_ p: Double) -> Float { sorted[min(sorted.count - 1, Int(Double(sorted.count - 1) * p / 100))] }
                let c = j * nx + i
                P[c] = pct(90); MED[c] = pct(50); D1[c] = pct(1)
                let p80 = pct(80)
                var cnt: Float = 0, r: Float = 0, g: Float = 0, b: Float = 0, dark = 0
                for y in y0..<y1 {
                    for x in x0..<x1 {
                        let k = y * w + x
                        if L[k] < 0.7 * P[c] { dark += 1 }
                        if L[k] >= p80 { r += rgb[k * 3]; g += rgb[k * 3 + 1]; b += rgb[k * 3 + 2]; cnt += 1 }
                    }
                }
                COV[c] = Float(dark) / Float(vals.count)
                Prgb[c * 3] = r / max(cnt, 1); Prgb[c * 3 + 1] = g / max(cnt, 1); Prgb[c * 3 + 2] = b / max(cnt, 1)
            }
        }

        // which cells are paper
        var good = [Bool](repeating: true, count: n)
        for _ in 0..<2 {
            var next = good
            for j in 0..<ny {
                for i in 0..<nx {
                    var nb = [Float]()
                    for jj in max(0, j - 2)...min(ny - 1, j + 2) {
                        for ii in max(0, i - 2)...min(nx - 1, i + 2) where good[jj * nx + ii] { nb.append(P[jj * nx + ii]) }
                    }
                    let ref = nb.isEmpty ? P[j * nx + i] : ImageMath.median(nb)
                    next[j * nx + i] = P[j * nx + i] >= 0.72 * ref
                }
            }
            good = next
            var chrom = [Float](repeating: 0, count: n * 3)
            var cr = [Float](), cg = [Float](), cb = [Float]()
            for c in 0..<n {
                let s = max(Prgb[c * 3] + Prgb[c * 3 + 1] + Prgb[c * 3 + 2], 1e-3)
                for k in 0..<3 { chrom[c * 3 + k] = Prgb[c * 3 + k] / s }
                if good[c] { cr.append(chrom[c * 3]); cg.append(chrom[c * 3 + 1]); cb.append(chrom[c * 3 + 2]) }
            }
            if !cr.isEmpty {
                let ref = [ImageMath.median(cr), ImageMath.median(cg), ImageMath.median(cb)]
                for c in 0..<n {
                    let dev = max(abs(chrom[c * 3] - ref[0]), abs(chrom[c * 3 + 1] - ref[1]), abs(chrom[c * 3 + 2] - ref[2]))
                    if dev >= 0.035 { good[c] = false }
                }
            }
            for c in 0..<n where MED[c] < 0.82 * P[c] { good[c] = false }
        }

        let Pf = fill(Prgb, channels: 3, good: good, nx: nx, ny: ny)

        // glare: ink much lighter than the smooth trend of the page
        var B = [Float](repeating: 0, count: n)
        var glareCells = 0
        var maxGlare: Float = 0
        let ink = (0..<n).map { good[$0] && COV[$0] > 0.04 }
        if fixGlare && ink.filter({ $0 }).count > 12 {
            var A = [[Double]](), d = [Double]()
            func basis(_ i: Int, _ j: Int) -> [Double] {
                let u = Double(i) / Double(nx - 1) * 2 - 1, v = Double(j) / Double(ny - 1) * 2 - 1
                return [1, u, v, u * u, u * v, v * v]
            }
            for j in 0..<ny { for i in 0..<nx where ink[j * nx + i] { A.append(basis(i, j)); d.append(Double(D1[j * nx + i])) } }
            if let coef = ImageMath.robustFit(A, d, iterations: 5, downweightHigh: true) {
                var trend = [Float](repeating: 0, count: n)
                var R = [Float?](repeating: nil, count: n)
                var absRes = [Double]()
                var trendInk = [Float]()
                for j in 0..<ny {
                    for i in 0..<nx {
                        let bvec = basis(i, j)
                        var t = 0.0
                        for k in 0..<6 { t += bvec[k] * coef[k] }
                        trend[j * nx + i] = Float(t)
                        if ink[j * nx + i] {
                            R[j * nx + i] = D1[j * nx + i] - Float(t)
                            absRes.append(abs(Double(D1[j * nx + i]) - t))
                            trendInk.append(Float(t))
                        }
                    }
                }
                let sig = Float(1.4826 * ImageMath.median(absRes))
                let k = trendInk.isEmpty ? 0.2 : ImageMath.median(trendInk)
                let thr = max(0.12, 4 * sig)
                var bb = [Float](repeating: 0, count: n)
                for j in 0..<ny {
                    for i in 0..<nx {
                        var s: Float = 0, cnt = 0
                        for jj in max(0, j - 1)...min(ny - 1, j + 1) {
                            for ii in max(0, i - 1)...min(nx - 1, i + 1) {
                                if let r = R[jj * nx + ii] { s += r; cnt += 1 }
                            }
                        }
                        let rs: Float = cnt >= 3 ? s / Float(cnt) : 0
                        if rs > thr {
                            bb[j * nx + i] = min(max(rs / max(1 - k, 0.2), 0), 0.8)
                            glareCells += 1
                            maxGlare = max(maxGlare, bb[j * nx + i])
                        }
                    }
                }
                B = blur(bb, channels: 1, nx: nx, ny: ny, kernel: [1, 4, 6, 4, 1])
            }
        }

        var paper = blur(Pf, channels: 3, nx: nx, ny: ny, kernel: [1, 2, 1])
        B = blur(B, channels: 1, nx: nx, ny: ny, kernel: [1, 2, 1])
        for c in 0..<n {
            for k in 0..<3 { paper[c * 3 + k] = max(paper[c * 3 + k] - B[c], 0.15) }
        }
        let fig = blur(good.map { $0 ? Float(0) : Float(1) }, channels: 1, nx: nx, ny: ny, kernel: [1, 2, 1])
        var m = LightingModel(nx: nx, ny: ny, paper: paper, glare: B, figure: fig)
        m.glareCells = glareCells
        m.maxGlare = maxGlare
        return m
    }

    /// Replaces values of non-paper cells by the mean of their paper neighbours, growing inwards.
    static func fill(_ M: [Float], channels ch: Int, good: [Bool], nx: Int, ny: Int) -> [Float] {
        var M = M, ok = good
        if !ok.contains(true) { return M }
        while ok.contains(false) {
            var nm = M, nok = ok
            for j in 0..<ny {
                for i in 0..<nx where !ok[j * nx + i] {
                    var s = [Float](repeating: 0, count: ch), cnt: Float = 0
                    for jj in max(0, j - 1)...min(ny - 1, j + 1) {
                        for ii in max(0, i - 1)...min(nx - 1, i + 1) where ok[jj * nx + ii] {
                            for k in 0..<ch { s[k] += M[(jj * nx + ii) * ch + k] }
                            cnt += 1
                        }
                    }
                    if cnt > 0 {
                        for k in 0..<ch { nm[(j * nx + i) * ch + k] = s[k] / cnt }
                        nok[j * nx + i] = true
                    }
                }
            }
            M = nm; ok = nok
        }
        return M
    }

    /// Separable blur of a cell map with edge clamping.
    static func blur(_ M: [Float], channels ch: Int, nx: Int, ny: Int, kernel: [Float]) -> [Float] {
        let r = kernel.count / 2
        let norm = kernel.reduce(0, +)
        var tmp = M, out = M
        for j in 0..<ny {
            for i in 0..<nx {
                for k in 0..<ch {
                    var s: Float = 0
                    for (t, kv) in kernel.enumerated() {
                        let ii = min(nx - 1, max(0, i + t - r))
                        s += kv * M[(j * nx + ii) * ch + k]
                    }
                    tmp[(j * nx + i) * ch + k] = s / norm
                }
            }
        }
        for j in 0..<ny {
            for i in 0..<nx {
                for k in 0..<ch {
                    var s: Float = 0
                    for (t, kv) in kernel.enumerated() {
                        let jj = min(ny - 1, max(0, j + t - r))
                        s += kv * tmp[(jj * nx + i) * ch + k]
                    }
                    out[(j * nx + i) * ch + k] = s / norm
                }
            }
        }
        return out
    }

    /// Applies the model to the full-resolution image. The 4th byte of the result
    /// carries the picture weight (255 = picture).
    func apply(to src: Raster) -> Raster {
        let W = src.width, H = src.height
        var out = Raster(width: W, height: H)
        // per-column and per-row interpolation positions between cell centres
        func axis(_ size: Int, _ cells: Int) -> ([Int], [Int], [Float]) {
            var a = [Int](repeating: 0, count: size), b = a, t = [Float](repeating: 0, count: size)
            for p in 0..<size {
                let f = (Float(p) + 0.5) / Float(size) * Float(cells) - 0.5
                let f0 = max(0, min(Float(cells - 1), f))
                let i0 = min(cells - 1, Int(f0.rounded(.down)))
                a[p] = i0; b[p] = min(cells - 1, i0 + 1); t[p] = f0 - Float(i0)
            }
            return (a, b, t)
        }
        let (xa, xb, xt) = axis(W, nx)
        let (ya, yb, yt) = axis(H, ny)
        let paper = self.paper, glare = self.glare, figure = self.figure, nx = self.nx
        src.data.withUnsafeBufferPointer { sp in
            out.data.withUnsafeMutableBufferPointer { dp in
                let s = sp.baseAddress!, d = dp.baseAddress!
                DispatchQueue.concurrentPerform(iterations: H) { y in
                    let r0 = ya[y] * nx, r1 = yb[y] * nx, ty = yt[y]
                    for x in 0..<W {
                        let c00 = r0 + xa[x], c01 = r0 + xb[x], c10 = r1 + xa[x], c11 = r1 + xb[x]
                        let tx = xt[x]
                        let w00 = (1 - tx) * (1 - ty), w01 = tx * (1 - ty), w10 = (1 - tx) * ty, w11 = tx * ty
                        let g = glare[c00] * w00 + glare[c01] * w01 + glare[c10] * w10 + glare[c11] * w11
                        let f = figure[c00] * w00 + figure[c01] * w01 + figure[c10] * w10 + figure[c11] * w11
                        let i = (y * W + x) * 4
                        for k in 0..<3 {
                            let a = paper[c00 * 3 + k] * w00 + paper[c01 * 3 + k] * w01
                                + paper[c10 * 3 + k] * w10 + paper[c11 * 3 + k] * w11
                            let v = (Float(s[i + k]) / 255 - g) / a
                            d[i + k] = UInt8(max(0, min(255, v * 255 + 0.5)))
                        }
                        d[i + 3] = UInt8(max(0, min(255, f * 255 + 0.5)))
                    }
                }
            }
        }
        return out
    }
}
