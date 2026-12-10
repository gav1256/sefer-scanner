import CoreGraphics
import Foundation
import Observation
import UniformTypeIdentifiers

/// All books, saved as JSON in Application Support with their photos and pages.
/// Pages are (re)made in the background, one photo at a time.
@MainActor
@Observable
final class Library {
    var books: [Book] = []
    /// Capture currently being processed.
    var processingCapture: UUID? = nil
    var pendingCount = 0

    let root: URL
    private var worker: Task<Void, Never>? = nil

    init() {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        root = base.appendingPathComponent("Books", isDirectory: true)
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        if let data = try? Data(contentsOf: indexURL),
           let list = try? JSONDecoder().decode([Book].self, from: data) {
            books = list
        }
        kick()
    }

    private var indexURL: URL { root.appendingPathComponent("library.json") }

    func save() {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted]
        if let data = try? enc.encode(books) { try? data.write(to: indexURL, options: .atomic) }
    }

    // MARK: paths

    nonisolated func folder(for bookID: UUID) -> URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        let u = base.appendingPathComponent("Books", isDirectory: true).appendingPathComponent(bookID.uuidString, isDirectory: true)
        try? FileManager.default.createDirectory(at: u, withIntermediateDirectories: true)
        return u
    }

    nonisolated func fileURL(_ bookID: UUID, _ name: String) -> URL {
        folder(for: bookID).appendingPathComponent(name)
    }

    func book(_ id: UUID) -> Book? { books.first { $0.id == id } }

    private func index(_ id: UUID) -> Int? { books.firstIndex { $0.id == id } }

    // MARK: editing

    @discardableResult
    func createBook(title: String, direction: ReadingDirection) -> Book {
        let b = Book(title: title.isEmpty ? "Untitled book" : title, direction: direction)
        books.insert(b, at: 0)
        save()
        return b
    }

    func updateBook(_ b: Book) {
        guard let i = index(b.id) else { return }
        books[i] = b
        save()
        kick()
    }

    func deleteBook(_ id: UUID) {
        books.removeAll { $0.id == id }
        try? FileManager.default.removeItem(at: folder(for: id))
        save()
    }

    @discardableResult
    func addCapture(to bookID: UUID, imageData: Data, fileExtension: String,
                    fromDocumentCamera: Bool = false, at position: Int? = nil) -> UUID? {
        guard let i = index(bookID) else { return nil }
        let id = UUID()
        let name = "orig_\(id.uuidString).\(fileExtension)"
        do { try imageData.write(to: fileURL(bookID, name)) } catch { return nil }
        var c = Capture(originalFile: name)
        c.id = id
        c.fromDocumentCamera = fromDocumentCamera
        if let p = position, p <= books[i].captures.count {
            books[i].captures.insert(c, at: p)
        } else {
            books[i].captures.append(c)
        }
        save()
        kick()
        return id
    }

    /// Retake: new photo, same place in the book. Settings are detected again.
    func replaceOriginal(bookID: UUID, captureID: UUID, imageData: Data, fileExtension: String,
                         fromDocumentCamera: Bool = false) {
        guard let i = index(bookID), let j = books[i].captures.firstIndex(where: { $0.id == captureID }) else { return }
        let old = books[i].captures[j]
        let name = "orig_\(UUID().uuidString).\(fileExtension)"
        guard (try? imageData.write(to: fileURL(bookID, name))) != nil else { return }
        try? FileManager.default.removeItem(at: fileURL(bookID, old.originalFile))
        var c = old
        c.originalFile = name
        c.fromDocumentCamera = fromDocumentCamera
        c.analyzed = false
        c.settings = CaptureSettings()
        c.processedKey = nil
        c.report = QualityReport()
        books[i].captures[j] = c
        save()
        kick()
    }

    func updateSettings(bookID: UUID, captureID: UUID, _ s: CaptureSettings) {
        guard let i = index(bookID), let j = books[i].captures.firstIndex(where: { $0.id == captureID }) else { return }
        books[i].captures[j].settings = s
        save()
        kick()
    }

    func moveCaptures(bookID: UUID, from: IndexSet, to: Int) {
        guard let i = index(bookID) else { return }
        books[i].captures.move(fromOffsets: from, toOffset: to)
        save()
    }

    func deleteCapture(bookID: UUID, captureID: UUID) {
        guard let i = index(bookID), let j = books[i].captures.firstIndex(where: { $0.id == captureID }) else { return }
        let c = books[i].captures.remove(at: j)
        for f in [c.originalFile] + c.pageFiles { try? FileManager.default.removeItem(at: fileURL(bookID, f)) }
        save()
    }

    /// All page image URLs of a book in reading order.
    func pageURLs(_ b: Book) -> [URL] {
        b.captures.flatMap { c in c.pageFiles.map { fileURL(b.id, $0) } }
    }

    var isWorking: Bool { processingCapture != nil || pendingCount > 0 }

    // MARK: background processing

    func kick() {
        pendingCount = books.reduce(0) { n, b in n + b.captures.filter { !$0.analyzed || $0.processedKey != b.processingKey(for: $0) }.count }
        guard worker == nil else { return }
        worker = Task { [weak self] in
            await self?.runQueue()
            self?.worker = nil
        }
    }

    private func nextPending() -> (Book, Capture)? {
        for b in books {
            if let c = b.captures.first(where: { !$0.analyzed || $0.processedKey != b.processingKey(for: $0) }) {
                return (b, c)
            }
        }
        return nil
    }

    private struct WorkResult {
        var settings: CaptureSettings
        var pageFiles: [String]
        var report: QualityReport
        var detectedSplitX: Double?
        var failed: Bool
    }

    private func runQueue() async {
        while let next = nextPending() {
            let (book, capture) = next
            processingCapture = capture.id
            pendingCount = books.reduce(0) { n, b in n + b.captures.filter { !$0.analyzed || $0.processedKey != b.processingKey(for: $0) }.count }
            let lib = self
            let bookID = book.id
            let result: WorkResult = await Task.detached(priority: .userInitiated) { () -> WorkResult in
                let url = lib.fileURL(bookID, capture.originalFile)
                guard let original = Raster.load(url: url) else {
                    return WorkResult(settings: capture.settings, pageFiles: [], report: QualityReport(), detectedSplitX: nil, failed: true)
                }
                var settings = capture.settings
                if !capture.analyzed {
                    settings = PageProcessor.analyze(original, fromDocumentCamera: capture.fromDocumentCamera)
                }
                let out = PageProcessor.process(original, settings: settings, book: book)
                var files = [String]()
                let stamp = String(Int(Date().timeIntervalSince1970 * 1000) % 100_000_000)
                for (n, page) in out.pages.enumerated() {
                    let name = "page_\(capture.id.uuidString)_\(n)_\(stamp).jpg"
                    if page.write(to: lib.fileURL(bookID, name), type: .jpeg, quality: 0.95) { files.append(name) }
                }
                return WorkResult(settings: settings, pageFiles: files, report: out.report,
                                  detectedSplitX: out.detectedSplitX, failed: false)
            }.value

            guard let i = index(bookID), let j = books[i].captures.firstIndex(where: { $0.id == capture.id }) else {
                for f in result.pageFiles { try? FileManager.default.removeItem(at: fileURL(bookID, f)) }
                continue
            }
            var c = books[i].captures[j]
            // the photo may have been retaken or edited meanwhile: only take the result if it still applies
            if c.originalFile == capture.originalFile && (c.analyzed ? c.settings == capture.settings : true) {
                let oldFiles = c.pageFiles
                c.settings = result.settings
                c.analyzed = true
                c.pageFiles = result.pageFiles
                c.report = result.report
                c.detectedSplitX = result.detectedSplitX
                var b = books[i]
                b.captures[j] = c
                c.processedKey = result.failed ? b.processingKey(for: c) : b.processingKey(for: c)
                books[i].captures[j] = c
                for f in oldFiles where !result.pageFiles.contains(f) { try? FileManager.default.removeItem(at: fileURL(bookID, f)) }
                save()
            } else {
                for f in result.pageFiles { try? FileManager.default.removeItem(at: fileURL(bookID, f)) }
            }
        }
        processingCapture = nil
        pendingCount = 0
    }

    /// Fast check of a fresh photo (for the camera's retake warning).
    nonisolated static func quickCheck(imageData: Data, fromDocumentCamera: Bool) async -> QualityReport {
        await Task.detached(priority: .userInitiated) { () -> QualityReport in
            let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("check_\(UUID().uuidString)")
            guard (try? imageData.write(to: tmp)) != nil else { return QualityReport() }
            defer { try? FileManager.default.removeItem(at: tmp) }
            guard let img = Raster.load(url: tmp, maxSide: 2400) else { return QualityReport() }
            let s = PageProcessor.analyze(img, fromDocumentCamera: fromDocumentCamera)
            let book = Book(title: "check")
            var r = PageProcessor.process(img, settings: s, book: book, quick: true).report
            r.issues.removeAll { $0 == .lowResolution || $0 == .fingerRemoved }
            return r
        }.value
    }
}
