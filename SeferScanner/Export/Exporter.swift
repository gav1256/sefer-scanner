import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// Writes a book as a folder that Preserved-Translations can use directly:
///
///     <slug>/
///       <slug>.pdf                 all pages, one page per PDF page, 300 DPI
///       pages/<slug>_001.png ...   every page at full resolution, in reading order
///       book.json                  title, reading direction, page list
///       HOW-TO-TRANSLATE.txt       the command to run
///
/// The folder is itself a Preserved-Translations work folder (its `pages/`
/// folder is where the pipeline looks for page images).
enum Exporter {
    static let dpi = 300.0

    struct Options {
        var pdf = true
        var png = true
    }

    static var exportsRoot: URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        return docs.appendingPathComponent("Exports", isDirectory: true)
    }

    /// Builds the export folder (in the app's Documents, visible in the Files app) and returns it.
    static func export(book: Book, pageURLs: [URL], options: Options = Options(),
                       progress: ((Double) -> Void)? = nil) throws -> URL {
        let fm = FileManager.default
        let slug = book.slug
        let folder = exportsRoot.appendingPathComponent(slug, isDirectory: true)
        if fm.fileExists(atPath: folder.path) { try fm.removeItem(at: folder) }
        let pagesDir = folder.appendingPathComponent("pages", isDirectory: true)
        try fm.createDirectory(at: pagesDir, withIntermediateDirectories: true)

        var entries: [[String: Any]] = []
        let total = Double(max(1, pageURLs.count)) * ((options.pdf ? 1 : 0) + (options.png ? 1 : 0))
        var done = 0.0
        for (i, url) in pageURLs.enumerated() {
            let name = String(format: "%@_%03d.png", slug, i + 1)
            if options.png {
                autoreleasepool {
                    if let src = CGImageSourceCreateWithURL(url as CFURL, nil),
                       let img = CGImageSourceCreateImageAtIndex(src, 0, nil),
                       let dest = CGImageDestinationCreateWithURL(pagesDir.appendingPathComponent(name) as CFURL,
                                                                  UTType.png.identifier as CFString, 1, nil) {
                        CGImageDestinationAddImage(dest, img, [kCGImagePropertyDPIWidth: dpi, kCGImagePropertyDPIHeight: dpi] as CFDictionary)
                        CGImageDestinationFinalize(dest)
                    }
                }
                done += 1
                progress?(done / total)
            }
            var entry: [String: Any] = ["page": i + 1]
            if options.png { entry["file"] = "pages/\(name)" }
            entries.append(entry)
        }

        if options.pdf {
            let pdfURL = folder.appendingPathComponent("\(slug).pdf")
            try writePDF(pageURLs, to: pdfURL, title: book.title) {
                done += 1
                progress?(done / total)
            }
        }

        let info: [String: Any] = [
            "format": "sefer-book",
            "format_version": 1,
            "language": book.direction == .rightToLeft ? "he" : "en",
            "title": book.title,
            "slug": slug,
            "reading_direction": book.direction == .rightToLeft ? "rtl" : "ltr",
            "page_count": pageURLs.count,
            "dpi": dpi,
            "pages_are_single": true,
            "look": book.finish.rawValue,
            "grayscale": book.grayscale,
            "made_by": "Sefer Scanner (iOS)",
            "exported": ISO8601DateFormatter().string(from: Date()),
            "pages": entries,
        ]
        let json = try JSONSerialization.data(withJSONObject: info, options: [.prettyPrinted, .sortedKeys])
        try json.write(to: folder.appendingPathComponent("book.json"))
        try howTo(slug: slug).write(to: folder.appendingPathComponent("HOW-TO-TRANSLATE.txt"), atomically: true, encoding: .utf8)
        return folder
    }

    static func howTo(slug: String) -> String {
        """
        Translating this book with Preserved-Translations
        ==================================================

        This folder is ready to use as a Preserved-Translations work folder.
        Copy the whole folder to the computer that has Preserved-Translations, then,
        from inside the Preserved-Translations folder, run:

            python -m preserved_translations run "\(slug)/pages/"*.png -o "\(slug)" --pdf "\(slug)-translated.pdf"

        (Windows PowerShell: replace the "\(slug)/pages/"*.png part with
         (Get-ChildItem "\(slug)\\pages\\*.png").FullName )

        Or give it the PDF instead (use --dpi 300 to keep full resolution):

            python -m preserved_translations run "\(slug)/\(slug).pdf" -o work-\(slug) --dpi 300 --pdf "\(slug)-translated.pdf"

        Each image is one page, in reading order, already flattened and split,
        so every page goes through the translator on its own.
        """
    }

    /// One PDF page per image, sized so the image is 300 DPI. The JPEG pages are
    /// embedded as they are (no second compression).
    static func writePDF(_ urls: [URL], to out: URL, title: String, onPage: () -> Void) throws {
        var box = CGRect(x: 0, y: 0, width: 612, height: 792)
        let info: [CFString: Any] = [kCGPDFContextTitle: title, kCGPDFContextCreator: "Sefer Scanner"]
        guard let ctx = CGContext(out as CFURL, mediaBox: &box, info as CFDictionary) else {
            throw CocoaError(.fileWriteUnknown)
        }
        for url in urls {
            autoreleasepool {
                var img: CGImage? = nil
                if let provider = CGDataProvider(url: url as CFURL), url.pathExtension.lowercased() == "jpg" {
                    img = CGImage(jpegDataProviderSource: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
                }
                if img == nil, let src = CGImageSourceCreateWithURL(url as CFURL, nil) {
                    img = CGImageSourceCreateImageAtIndex(src, 0, nil)
                }
                guard let image = img else { return }
                var page = CGRect(x: 0, y: 0, width: Double(image.width) * 72 / dpi, height: Double(image.height) * 72 / dpi)
                let pageInfo = [kCGPDFContextMediaBox: Data(bytes: &page, count: MemoryLayout<CGRect>.size)] as CFDictionary
                ctx.beginPDFPage(pageInfo)
                ctx.draw(image, in: page)
                ctx.endPDFPage()
            }
            onPage()
        }
        ctx.closePDF()
    }

    /// A .zip of the folder (made by the system), for sharing.
    static func zip(_ folder: URL) throws -> URL {
        var result: URL? = nil
        var coordError: NSError? = nil
        var copyError: Error? = nil
        NSFileCoordinator().coordinate(readingItemAt: folder, options: .forUploading, error: &coordError) { tmp in
            let dest = FileManager.default.temporaryDirectory.appendingPathComponent(folder.lastPathComponent + ".zip")
            do {
                try? FileManager.default.removeItem(at: dest)
                try FileManager.default.copyItem(at: tmp, to: dest)
                result = dest
            } catch { copyError = error }
        }
        if let e = coordError { throw e }
        if let e = copyError { throw e }
        guard let r = result else { throw CocoaError(.fileWriteUnknown) }
        return r
    }

    // MARK: the translator folder (chosen once, e.g. in iCloud Drive)

    static let bookmarkKey = "translatorFolderBookmark"

    static func saveTranslatorFolder(_ url: URL) throws {
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        let data = try url.bookmarkData(options: [], includingResourceValuesForKeys: nil, relativeTo: nil)
        UserDefaults.standard.set(data, forKey: bookmarkKey)
    }

    static func translatorFolder() -> URL? {
        guard let data = UserDefaults.standard.data(forKey: bookmarkKey) else { return nil }
        var stale = false
        let url = try? URL(resolvingBookmarkData: data, options: [], relativeTo: nil, bookmarkDataIsStale: &stale)
        if stale, let u = url { try? saveTranslatorFolder(u) }
        return url
    }

    /// Copies the export folder into the translator folder (replacing an older copy).
    static func send(_ folder: URL, to target: URL) throws {
        let scoped = target.startAccessingSecurityScopedResource()
        defer { if scoped { target.stopAccessingSecurityScopedResource() } }
        let dest = target.appendingPathComponent(folder.lastPathComponent, isDirectory: true)
        var coordError: NSError? = nil
        var err: Error? = nil
        NSFileCoordinator().coordinate(writingItemAt: dest, options: .forReplacing, error: &coordError) { d in
            do {
                if FileManager.default.fileExists(atPath: d.path) { try FileManager.default.removeItem(at: d) }
                try FileManager.default.copyItem(at: folder, to: d)
            } catch { err = error }
        }
        if let e = coordError { throw e }
        if let e = err { throw e }
    }
}
