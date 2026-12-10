import Foundation

/// Small numeric helpers used by the cleanup steps.
enum ImageMath {
    static func percentile(_ values: [Float], _ p: Double) -> Float {
        if values.isEmpty { return 0 }
        let s = values.sorted()
        let pos = Double(s.count - 1) * p / 100
        let lo = Int(pos.rounded(.down)), hi = min(s.count - 1, lo + 1)
        let t = Float(pos - Double(lo))
        return s[lo] * (1 - t) + s[hi] * t
    }

    static func percentile(_ values: [Double], _ p: Double) -> Double {
        if values.isEmpty { return 0 }
        let s = values.sorted()
        let pos = Double(s.count - 1) * p / 100
        let lo = Int(pos.rounded(.down)), hi = min(s.count - 1, lo + 1)
        let t = pos - Double(lo)
        return s[lo] * (1 - t) + s[hi] * t
    }

    static func median(_ values: [Float]) -> Float { percentile(values, 50) }
    static func median(_ values: [Double]) -> Double { percentile(values, 50) }

    /// Solves the square system M x = b (n x n, row major) by Gaussian elimination
    /// with partial pivoting. Returns nil when the system is singular.
    static func solve(_ M: [Double], _ b: [Double], n: Int) -> [Double]? {
        var a = M, y = b
        for col in 0..<n {
            var piv = col
            var best = abs(a[col * n + col])
            for r in (col + 1)..<max(col + 1, n) where abs(a[r * n + col]) > best {
                best = abs(a[r * n + col]); piv = r
            }
            if best < 1e-12 { return nil }
            if piv != col {
                for c in 0..<n { a.swapAt(col * n + c, piv * n + c) }
                y.swapAt(col, piv)
            }
            let d = a[col * n + col]
            for r in (col + 1)..<max(col + 1, n) {
                let f = a[r * n + col] / d
                if f == 0 { continue }
                for c in col..<n { a[r * n + c] -= f * a[col * n + c] }
                y[r] -= f * y[col]
            }
        }
        var x = [Double](repeating: 0, count: n)
        for r in stride(from: n - 1, through: 0, by: -1) {
            var s = y[r]
            for c in (r + 1)..<max(r + 1, n) { s -= a[r * n + c] * x[c] }
            x[r] = s / a[r * n + r]
        }
        return x
    }

    /// Weighted least squares: rows of A (m x n), targets d, weights w.
    static func weightedLeastSquares(_ A: [[Double]], _ d: [Double], _ w: [Double]) -> [Double]? {
        guard let n = A.first?.count else { return nil }
        var M = [Double](repeating: 0, count: n * n)
        var b = [Double](repeating: 0, count: n)
        for (k, row) in A.enumerated() {
            let ww = w[k] * w[k]
            for i in 0..<n {
                let ri = row[i] * ww
                b[i] += ri * d[k]
                for j in i..<n { M[i * n + j] += ri * row[j] }
            }
        }
        var trace = 0.0
        for i in 0..<n {
            for j in 0..<i { M[i * n + j] = M[j * n + i] }
            trace += M[i * n + i]
        }
        let ridge = 1e-9 * max(trace, 1e-9)
        for i in 0..<n { M[i * n + i] += ridge }
        return solve(M, b, n: n)
    }

    /// Robust fit (iteratively reweighted least squares), as numpy lstsq + Huber-like weights.
    /// `downweightHigh` treats large positive residuals as outliers (used for glare bumps).
    static func robustFit(_ A: [[Double]], _ d: [Double], iterations: Int = 4,
                          downweightHigh: Bool = false) -> [Double]? {
        var w = [Double](repeating: 1, count: d.count)
        var coef: [Double]? = nil
        for _ in 0..<iterations {
            guard let c = weightedLeastSquares(A, d, w) else { return coef }
            coef = c
            var r = [Double](repeating: 0, count: d.count)
            for k in 0..<d.count {
                var p = 0.0
                for i in 0..<c.count { p += A[k][i] * c[i] }
                r[k] = d[k] - p
            }
            let sig = 1.4826 * median(r.map { abs($0) }) + 1e-6
            for k in 0..<d.count {
                if downweightHigh && r[k] > 2 * sig { w[k] = 0.05 } else {
                    w[k] = 1 / max(1, abs(r[k]) / (2.5 * sig))
                }
            }
        }
        return coef
    }
}

/// Binary masks (0/1 bytes) and connected components.
struct BinaryMask {
    var width: Int
    var height: Int
    var data: [UInt8]

    init(width: Int, height: Int, data: [UInt8]) {
        self.width = width; self.height = height; self.data = data
    }

    init(gray: GrayImage, below threshold: Float) {
        width = gray.width; height = gray.height
        data = gray.data.map { $0 < threshold ? 1 : 0 }
    }

    /// Fills horizontal gaps shorter than k between two set pixels (a 1-D closing).
    func closedHorizontally(_ k: Int) -> BinaryMask {
        var out = self
        for y in 0..<height {
            let row = y * width
            var lastOn = -1
            for x in 0..<width where data[row + x] != 0 {
                if lastOn >= 0 && x - lastOn - 1 > 0 && x - lastOn - 1 < k {
                    for f in (lastOn + 1)..<x { out.data[row + f] = 1 }
                }
                lastOn = x
            }
        }
        return out
    }

    /// Morphological opening with a kx x ky rectangle (erode then dilate).
    func opened(kx: Int, ky: Int) -> BinaryMask {
        let e = filtered(kx: kx, ky: ky, erode: true)
        return e.filtered(kx: kx, ky: ky, erode: false)
    }

    /// Separable erosion/dilation by sliding-window counts.
    func filtered(kx: Int, ky: Int, erode: Bool) -> BinaryMask {
        let hx = kx / 2, hy = ky / 2
        var tmp = [UInt8](repeating: 0, count: width * height)
        var prefix = [Int](repeating: 0, count: max(width, height) + 1)
        for y in 0..<height {
            let row = y * width
            for x in 0..<width { prefix[x + 1] = prefix[x] + Int(data[row + x]) }
            for x in 0..<width {
                let a = max(0, x - hx), b = min(width - 1, x + hx)
                let c = prefix[b + 1] - prefix[a]
                tmp[row + x] = erode ? (c == b - a + 1 ? 1 : 0) : (c > 0 ? 1 : 0)
            }
        }
        var out = [UInt8](repeating: 0, count: width * height)
        for x in 0..<width {
            for y in 0..<height { prefix[y + 1] = prefix[y] + Int(tmp[y * width + x]) }
            for y in 0..<height {
                let a = max(0, y - hy), b = min(height - 1, y + hy)
                let c = prefix[b + 1] - prefix[a]
                out[y * width + x] = erode ? (c == b - a + 1 ? 1 : 0) : (c > 0 ? 1 : 0)
            }
        }
        return BinaryMask(width: width, height: height, data: out)
    }

    func dilated(_ r: Int) -> BinaryMask { filtered(kx: 2 * r + 1, ky: 2 * r + 1, erode: false) }

    struct Component {
        var x0: Int, y0: Int, x1: Int, y1: Int   // inclusive bounds
        var area: Int
        var w: Int { x1 - x0 + 1 }
        var h: Int { y1 - y0 + 1 }
    }

    /// 8-connected component labelling. Labels are 1-based; index 0 of `components` is unused.
    func components() -> (labels: [Int32], components: [Component]) {
        var labels = [Int32](repeating: 0, count: width * height)
        var parent: [Int32] = [0]
        func find(_ a: Int32) -> Int32 {
            var a = a
            while parent[Int(a)] != a {
                parent[Int(a)] = parent[Int(parent[Int(a)])]
                a = parent[Int(a)]
            }
            return a
        }
        func union(_ a: Int32, _ b: Int32) {
            let ra = find(a), rb = find(b)
            if ra != rb { if ra < rb { parent[Int(rb)] = ra } else { parent[Int(ra)] = rb } }
        }
        // neighbours already visited: W, NW, N, NE
        let nbs: [(Int, Int)] = [(-1, 0), (-1, -1), (0, -1), (1, -1)]
        for y in 0..<height {
            for x in 0..<width where data[y * width + x] != 0 {
                var l: Int32 = 0
                for (dx, dy) in nbs {
                    let nx = x + dx, ny = y + dy
                    if nx < 0 || ny < 0 || nx >= width { continue }
                    let nl = labels[ny * width + nx]
                    if nl == 0 { continue }
                    if l == 0 { l = nl } else if nl != l { union(l, nl) }
                }
                if l == 0 {
                    l = Int32(parent.count)
                    parent.append(l)
                }
                labels[y * width + x] = l
            }
        }
        // flatten to consecutive labels
        var remap = [Int32](repeating: 0, count: parent.count)
        var next: Int32 = 0
        for i in 1..<max(1, parent.count) {
            let r = find(Int32(i))
            if remap[Int(r)] == 0 { next += 1; remap[Int(r)] = next }
            remap[i] = remap[Int(r)]
        }
        var comps = [Component](repeating: Component(x0: Int.max, y0: Int.max, x1: -1, y1: -1, area: 0),
                                count: Int(next) + 1)
        for y in 0..<height {
            for x in 0..<width {
                let i = y * width + x
                let l = labels[i]
                if l == 0 { continue }
                let n = remap[Int(l)]
                labels[i] = n
                var c = comps[Int(n)]
                c.x0 = min(c.x0, x); c.y0 = min(c.y0, y)
                c.x1 = max(c.x1, x); c.y1 = max(c.y1, y)
                c.area += 1
                comps[Int(n)] = c
            }
        }
        return (labels, comps)
    }
}

extension BinaryMask {
    func eroded(_ r: Int) -> BinaryMask { filtered(kx: 2 * r + 1, ky: 2 * r + 1, erode: true) }
    func closed(_ r: Int) -> BinaryMask { dilated(r).eroded(r) }
    func openedSquare(_ r: Int) -> BinaryMask { eroded(r).dilated(r) }
    var count: Int { data.reduce(0) { $0 + Int($1) } }
}
