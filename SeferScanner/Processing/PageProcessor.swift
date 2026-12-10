import CoreGraphics
import Foundation

/// Turns one photo into clean, flat pages.
///
/// Order: turn upright, crop to the book (with perspective correction), even out
/// lighting and glare, remove fingers, find the fold and split, then for each
/// page straighten small tilts and curved lines, and finally apply the look.
enum PageProcessor {
    /// Bump when the processing changes, so pages are made again.
    static let version = 1

    struct Output {
        var pages: [Raster]
        var report: QualityReport
        var detectedSplitX: Double?
    }

    /// First look at a new photo: which way is up and where the book is.
    static func analyze(_ original: Raster, fromDocumentCamera: Bool) -> CaptureSettings {
        var s = CaptureSettings()
        let small = original.resized(maxSide: 1600)
        s.quarterTurns = Analysis.quarterTurns(small)
        if !fromDocumentCamera {
            let upright = small.rotatedQuarterTurns(s.quarterTurns)
            s.quad = Analysis.pageRegion(upright)
        }
        return s
    }

    static func process(_ original: Raster, settings: CaptureSettings, book: Book,
                        quick: Bool = false) -> Output {
        var report = QualityReport()
        var img = original.rotatedQuarterTurns(settings.quarterTurns)
        if let q = settings.quad, !q.isFull { img = Geometry.perspectiveCrop(img, quad: q) }

        let small = img.resized(maxSide: 1200)
        let rawGray = small.grayImage()
        if Analysis.sharpness(rawGray) < 80 { report.issues.append(.blurry) }

        let model = LightingModel.measure(small, fixGlare: settings.fixGlare)
        if model.glareFraction > 0.04 && model.maxGlare > 0.25 { report.issues.append(.strongGlare) }
        var clean = model.apply(to: img)
        var smallClean = clean.resized(width: small.width, height: small.height)
        var cleanGray = smallClean.grayImage()

        if settings.removeFingers {
            let hands = Analysis.handPoints(small)
            if let mask = Analysis.fingerMask(small, hands: hands) {
                if Analysis.fingerTouchesText(mask, clean: cleanGray) { report.issues.append(.fingerOverText) }
                fillMask(&clean, mask: mask)
                report.issues.append(.fingerRemoved)
                smallClean = clean.resized(width: small.width, height: small.height)
                cleanGray = smallClean.grayImage()
            }
        }
        if Dewarp.textLines(cleanGray) == nil { report.issues.append(.noText) }

        // split
        let detected = Analysis.fold(raw: rawGray, clean: cleanGray)
        var split: Double? = nil
        switch settings.spread {
        case .auto: split = settings.splitX ?? detected
        case .single: split = nil
        case .spread: split = settings.splitX ?? detected ?? 0.5
        }
        var halves: [(Raster, Dewarp.Spine?)] = []
        if let sx = split {
            let x = Int(Double(clean.width) * sx)
            halves.append((clean.cropped(x0: 0, y0: 0, x1: x, y1: clean.height), .right))
            halves.append((clean.cropped(x0: x, y0: 0, x1: clean.width, y1: clean.height), .left))
        } else {
            halves.append((clean, nil))
        }

        var pages: [Raster] = []
        for (half, spine) in halves {
            var page = half
            if !quick {
                let sk = Geometry.skewAngle(page.resized(maxSide: 1000).grayImage())
                if abs(sk) >= 0.3 { page = Geometry.rotate(page, degrees: sk) }
                if settings.flatten {
                    let r = Dewarp.apply(page, spine: spine)
                    page = r.image
                    report.curl.append((r.curl * 100).rounded() / 100)
                }
                page = Finish.apply(page, style: book.finish, grayscale: book.grayscale)
            }
            if min(page.width, page.height) < 1000 && !report.issues.contains(.lowResolution) {
                report.issues.append(.lowResolution)
            }
            pages.append(page)
        }
        // reading order: a Hebrew book's right-hand page comes first
        if pages.count == 2 && book.direction == .rightToLeft { pages.reverse() }
        if pages.count == 2 {
            switch settings.keep {
            case .both: break
            case .first: pages = [pages[0]]
            case .second: pages = [pages[1]]
            }
        }
        return Output(pages: pages, report: report, detectedSplitX: detected)
    }

    /// Paints masked areas (small-image mask, scaled up) white.
    static func fillMask(_ img: inout Raster, mask: BinaryMask) {
        let W = img.width, H = img.height
        let mw = mask.width, mh = mask.height
        let md = mask.data
        img.data.withUnsafeMutableBufferPointer { p in
            for y in 0..<H {
                let my = min(mh - 1, y * mh / H)
                for x in 0..<W {
                    let mx = min(mw - 1, x * mw / W)
                    if md[my * mw + mx] != 0 {
                        let i = (y * W + x) * 4
                        p[i] = 255; p[i + 1] = 255; p[i + 2] = 255; p[i + 3] = 0
                    }
                }
            }
        }
    }
}
