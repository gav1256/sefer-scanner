import CoreGraphics
import Foundation

enum ReadingDirection: String, Codable, CaseIterable, Identifiable {
    case rightToLeft, leftToRight
    var id: String { rawValue }
    var title: String { self == .rightToLeft ? "Hebrew (right to left)" : "English (left to right)" }
}

enum SpreadMode: String, Codable, CaseIterable, Identifiable {
    case auto, single, spread
    var id: String { rawValue }
    var title: String {
        switch self {
        case .auto: return "Auto"
        case .single: return "One page"
        case .spread: return "Two pages"
        }
    }
}

/// Which pages of a two-page photo to keep, in reading order.
enum KeepPages: String, Codable, CaseIterable, Identifiable {
    case both, first, second
    var id: String { rawValue }
    var title: String {
        switch self {
        case .both: return "Both"
        case .first: return "First only"
        case .second: return "Second only"
        }
    }
}

/// How one photo is turned into pages. Everything is re-done from the original
/// photo whenever a setting changes, so every edit can be undone.
struct CaptureSettings: Codable, Equatable {
    var quarterTurns = 0
    var quad: Quad? = nil
    var spread: SpreadMode = .auto
    var splitX: Double? = nil      // user's fold position (0...1), overrides detection
    var flatten = true
    var removeFingers = true
    var fixGlare = true
    var keep: KeepPages = .both
}

enum QualityIssue: String, Codable, CaseIterable {
    case blurry, noText, fingerOverText, strongGlare, lowResolution, fingerRemoved, notFlattened

    /// A problem worth retaking the photo for (versus a note).
    var needsRetake: Bool {
        switch self {
        case .blurry, .fingerOverText, .strongGlare: return true
        default: return false
        }
    }

    var message: String {
        switch self {
        case .blurry: return "Blurry. Hold still and retake."
        case .noText: return "No text found. Check the photo shows the page."
        case .fingerOverText: return "A finger covers some text. Move your fingers to the edge and retake."
        case .strongGlare: return "Strong glare washes out some text. Tilt the phone or turn off the flash and retake."
        case .lowResolution: return "Low resolution. Move closer so the page fills the frame."
        case .fingerRemoved: return "Fingers removed from the margin."
        case .notFlattened: return "Lines could not be straightened automatically."
        }
    }
}

struct QualityReport: Codable, Equatable {
    var issues: [QualityIssue] = []
    var curl: [Double] = []
    var needsRetake: Bool { issues.contains { $0.needsRetake } }
}

/// One photo (usually a two-page spread) and the pages made from it.
struct Capture: Codable, Identifiable, Equatable {
    var id = UUID()
    var originalFile: String
    var fromDocumentCamera = false
    var settings = CaptureSettings()
    var analyzed = false
    /// Processed page images (file names), in reading order.
    var pageFiles: [String] = []
    /// The settings/book look that `pageFiles` were made with; nil = needs processing.
    var processedKey: String? = nil
    var report = QualityReport()
    var detectedSplitX: Double? = nil
}

struct Book: Codable, Identifiable, Equatable {
    var id = UUID()
    var title: String
    var direction: ReadingDirection = .rightToLeft
    var finish: FinishStyle = .natural
    var grayscale = false
    var created = Date()
    var captures: [Capture] = []

    var pageCount: Int { captures.reduce(0) { $0 + $1.pageFiles.count } }

    /// A key that changes whenever the result for this capture would change.
    func processingKey(for c: Capture) -> String {
        let s = c.settings
        var parts = [String(s.quarterTurns), s.spread.rawValue, s.keep.rawValue,
                     String(s.flatten), String(s.removeFingers), String(s.fixGlare),
                     direction.rawValue, finish.rawValue, String(grayscale), String(PageProcessor.version)]
        if let q = s.quad { parts.append(q.points.map { String(format: "%.4f,%.4f", $0.x, $0.y) }.joined(separator: ";")) }
        if let x = s.splitX { parts.append(String(format: "%.4f", x)) }
        return parts.joined(separator: "|")
    }

    /// File-name friendly name used for exports (ASCII, sorts well).
    var slug: String {
        let ascii = title.lowercased().unicodeScalars.map { ($0.isASCII && (CharacterSet.alphanumerics.contains($0))) ? Character($0) : "_" }
        var s = String(ascii)
        while s.contains("__") { s = s.replacingOccurrences(of: "__", with: "_") }
        s = s.trimmingCharacters(in: CharacterSet(charactersIn: "_"))
        if s.count < 2 {
            let f = DateFormatter()
            f.dateFormat = "yyyyMMdd_HHmm"
            s = "book_" + f.string(from: created)
        }
        return s
    }
}
