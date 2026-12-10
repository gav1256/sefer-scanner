import Foundation

/// Straightens text lines that curve towards the spine and undoes the squeeze of
/// letters next to the binding.
///
/// Vertical: the centre lines of the detected text lines are fitted with a smooth
/// polynomial surface (degree 5 across, 3 down) by robust least squares, and each
/// column is shifted so the lines become straight. The fit is checked: if the
/// lines are not clearly straighter afterwards, the page is left as it was.
/// Horizontal: letters near the spine look narrower because the paper turns away
/// from the camera. Letter widths are measured across the page; if they shrink
/// steadily towards the spine, the page is stretched there to even them out.
enum Dewarp {
    struct Lines {
        var xs: [Double], ys: [Double], ds: [Double]
        var xHeight: Double
    }

    struct Result {
        var image: Raster
        var curl: Double
        var stretched: Bool
        var changed: Bool
    }

    enum Spine { case left, right }

    static let inkThreshold: Float = 0.63

    static func textLines(_ g: GrayImage) -> Lines? {
        let m = BinaryMask(gray: g, below: inkThreshold)
        let (_, comps) = m.components()
        var hs = [Double]()
        for c in comps.dropFirst() where c.h > 3 && Double(c.h) < Double(g.height) / 20 { hs.append(Double(c.h)) }
        if hs.count < 50 { return nil }
        let xh = ImageMath.median(hs)
        let closed = m.closedHorizontally(Int(xh * 2.5) | 1)
        let sm = closed.opened(kx: Int(xh) | 1, ky: max(1, Int(xh * 0.4)))
        let (lab, lines) = sm.components()
        var xs = [Double](), ys = [Double](), ds = [Double]()
        let step = max(4, Int(xh))
        for (idx, c) in lines.enumerated() where idx > 0 {
            if Double(c.w) < 12 * xh || Double(c.h) > 3.2 * xh || Double(c.h) < 0.5 * xh { continue }
            var cx = [Double](), cy = [Double]()
            var col = 0
            while col < c.w {
                var first = -1, last = -1
                for yy in c.y0...c.y1 {
                    let row = yy * g.width
                    var hit = false
                    for xx in (c.x0 + col)..<min(c.x1 + 1, c.x0 + col + step) where lab[row + xx] == Int32(idx) { hit = true; break }
                    if hit { if first < 0 { first = yy }; last = yy }
                }
                if first >= 0 {
                    cx.append(Double(c.x0 + col) + Double(step) / 2)
                    cy.append(Double(first + last) / 2)
                }
                col += step
            }
            if cy.count < 6 { continue }
            let k = min(cy.count / 2 * 2 - 1, 7)
            if k >= 3 {
                let r = k / 2
                var smooth = cy
                for i in 0..<cy.count {
                    var s = 0.0
                    for t in -r...r { s += cy[min(cy.count - 1, max(0, i + t))] }
                    smooth[i] = s / Double(k)
                }
                cy = smooth
            }
            let med = ImageMath.median(cy)
            xs += cx; ys += cy; ds += cy.map { $0 - med }
        }
        if xs.count < 40 { return nil }
        return Lines(xs: xs, ys: ys, ds: ds, xHeight: xh)
    }

    /// Median distance of line points from their line's centre, in letter heights.
    static func straightness(_ g: GrayImage) -> Double? {
        guard let l = textLines(g) else { return nil }
        return ImageMath.median(l.ds.map { abs($0) }) / l.xHeight
    }

    static func basis(_ x: Double, _ y: Double, _ W: Double, _ H: Double) -> [Double] {
        let u = x / W * 2 - 1, v = y / H * 2 - 1
        var out = [Double]()
        out.reserveCapacity(24)
        var ui = 1.0
        for _ in 0...5 {
            var vj = 1.0
            for _ in 0...3 { out.append(ui * vj); vj *= v }
            ui *= u
        }
        return out
    }

    /// Letter centres and widths, for the squeeze towards the spine.
    static func letterWidths(_ g: GrayImage, xh: Double) -> (cx: [Double], w: [Double]) {
        let (_, comps) = BinaryMask(gray: g, below: inkThreshold).components()
        var cx = [Double](), ww = [Double]()
        for c in comps.dropFirst() {
            let h = Double(c.h), w = Double(c.w)
            if h > 0.7 * xh && h < 1.5 * xh && w > 0.25 * xh && w < 2 * xh {
                cx.append(Double(c.x0) + w / 2); ww.append(w)
            }
        }
        return (cx, ww)
    }

    /// k of the squeeze model width = 1 - k t^3 (t = 0 far from the spine, 1 at it), or nil.
    static func squeeze(_ g: GrayImage, xh: Double, spine: Spine) -> Double? {
        let (cx, ww) = letterWidths(g, xh: xh)
        let nb = 12
        let W = Double(g.width)
        var med = [Double?](repeating: nil, count: nb)
        for i in 0..<nb {
            let a = W * Double(i) / Double(nb), b = W * Double(i + 1) / Double(nb)
            var sel = [Double]()
            for k in 0..<cx.count where cx[k] >= a && cx[k] < b { sel.append(ww[k]) }
            if sel.count >= 40 { med[i] = ImageMath.median(sel) }
        }
        var ts = [Double](), ms = [Double]()
        for i in 0..<nb {
            guard let m = med[i] else { continue }
            let centre = (Double(i) + 0.5) / Double(nb)
            ts.append(spine == .right ? centre : 1 - centre)
            ms.append(m)
        }
        if ms.count < 8 { return nil }
        let far = zip(ts, ms).filter { $0.0 < 0.6 }.map { $0.1 }
        if far.count < 3 { return nil }
        let ref = ImageMath.median(far)
        let c = ms.map { $0 / ref }
        let T = ts.map { $0 * $0 * $0 }
        var num = 0.0, den = 0.0
        for i in 0..<T.count { num += (1 - c[i]) * T[i]; den += T[i] * T[i] }
        let k = min(0.45, max(0, num / max(den, 1e-9)))
        var r2 = 0.0
        for i in 0..<T.count { let e = 1 - k * T[i] - c[i]; r2 += e * e }
        let resid = (r2 / Double(T.count)).squareRoot()
        return (k > 0.12 && resid < 0.12) ? k : nil
    }

    static func apply(_ page: Raster, spine: Spine?, minCurl: Double = 0.25) -> Result {
        let small = page.resized(maxSide: 1600)
        let s = Double(small.width) / Double(page.width)
        let g = small.grayImage()
        guard let lines = textLines(g) else { return Result(image: page, curl: 0, stretched: false, changed: false) }
        let Ws = Double(g.width), Hs = Double(g.height), xh = lines.xHeight

        // vertical displacement surface
        let A = zip(lines.xs, lines.ys).map { basis($0.0, $0.1, Ws, Hs) }
        var coef = ImageMath.robustFit(A, lines.ds, iterations: 4)
        var curl = 0.0
        if let c = coef {
            var fitted = [Double]()
            for row in A { var p = 0.0; for i in 0..<24 { p += row[i] * c[i] }; fitted.append(abs(p)) }
            curl = ImageMath.percentile(fitted, 95) / xh
        }
        if curl < minCurl { coef = nil }

        func field(_ x: Double, _ y: Double) -> Double {
            guard let c = coef else { return 0 }
            let b = basis(x, y, Ws, Hs)
            var p = 0.0
            for i in 0..<24 { p += b[i] * c[i] }
            return max(-3 * xh, min(3 * xh, p))
        }

        // check that straightening really straightens (small scale)
        if coef != nil {
            let before = ImageMath.median(lines.ds.map { abs($0) }) / xh
            var test = GrayImage(width: g.width, height: g.height, data: g.data)
            let st = 4, fw = g.width / st + 1, fh = g.height / st + 1
            var fgrid = [Double](repeating: 0, count: fw * fh)
            for j in 0..<fh { for i in 0..<fw { fgrid[j * fw + i] = field(Double(i * st), Double(j * st)) } }
            for y in 0..<g.height {
                for x in 0..<g.width {
                    let sy = Double(y) + fgrid[(y / st) * fw + x / st]
                    let y0 = max(0, min(g.height - 1, Int(sy.rounded())))
                    test[x, y] = g[x, y0]
                }
            }
            let after = straightness(test) ?? before
            if after > 0.8 * before { coef = nil; curl = 0 }
        }

        // squeeze towards the spine
        var srcX: [Double]? = nil
        var Wn = g.width
        if let sp = spine, let k = squeeze(g, xh: xh, spine: sp) {
            var xp = [Double](repeating: 0, count: g.width + 1)
            for x in 0..<g.width {
                let t0 = Double(x) / Ws
                let t = sp == .right ? t0 : 1 - t0
                xp[x + 1] = xp[x] + 1 / (1 - k * t * t * t)
            }
            Wn = Int(xp[g.width])
            var table = [Double](repeating: 0, count: Wn)
            var j = 0
            for xo in 0..<Wn {
                let target = Double(xo)
                while j < g.width - 1 && xp[j + 1] < target { j += 1 }
                let span = xp[j + 1] - xp[j]
                table[xo] = Double(j) + (span > 0 ? (target - xp[j]) / span : 0)
            }
            srcX = table
        }

        if coef == nil && srcX == nil { return Result(image: page, curl: curl, stretched: false, changed: false) }

        // full resolution: evaluate the mapping on a coarse grid, interpolate in between
        let outW = Int((Double(Wn) / s).rounded()), outH = page.height
        let stepPx = 16
        let gw = outW / stepPx + 2, gh = outH / stepPx + 2
        var gx = [Float](repeating: 0, count: gw * gh), gy = gx
        for j in 0..<gh {
            for i in 0..<gw {
                let X = Double(i * stepPx), Y = Double(j * stepPx)
                let xs = (X + 0.5) * s - 0.5, ys = (Y + 0.5) * s - 0.5
                var sxs = xs
                if let t = srcX {
                    let p = max(0, min(Double(t.count - 1), xs))
                    let a = Int(p), b = min(t.count - 1, a + 1), f = p - Double(a)
                    sxs = t[a] * (1 - f) + t[b] * f
                }
                let sys = ys + field(sxs, ys)
                gx[j * gw + i] = Float((sxs + 0.5) / s - 0.5)
                gy[j * gw + i] = Float((sys + 0.5) / s - 0.5)
            }
        }
        let gridW = gw, sp = Float(stepPx)
        let out = Geometry.remap(page, width: outW, height: outH) { x, y in
            let fx = Float(x) / sp, fy = Float(y) / sp
            let i0 = min(gridW - 2, Int(fx)), j0 = min(gh - 2, Int(fy))
            let tx = fx - Float(i0), ty = fy - Float(j0)
            let a = j0 * gridW + i0
            let sx = (gx[a] * (1 - tx) + gx[a + 1] * tx) * (1 - ty) + (gx[a + gridW] * (1 - tx) + gx[a + gridW + 1] * tx) * ty
            let sy = (gy[a] * (1 - tx) + gy[a + 1] * tx) * (1 - ty) + (gy[a + gridW] * (1 - tx) + gy[a + gridW + 1] * tx) * ty
            return (sx, sy)
        }
        return Result(image: out, curl: curl, stretched: srcX != nil, changed: true)
    }
}
