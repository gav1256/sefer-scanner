import PDFKit
import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

/// Adds existing photos or PDFs (for example earlier phone scans) to a book.
enum Importer {
    @MainActor
    static func importPhotos(_ items: [PhotosPickerItem], into bookID: UUID, library: Library) async {
        for item in items {
            guard let data = try? await item.loadTransferable(type: Data.self) else { continue }
            let ext = item.supportedContentTypes.first?.preferredFilenameExtension ?? "jpg"
            library.addCapture(to: bookID, imageData: data, fileExtension: ext)
        }
    }

    @MainActor
    static func importFiles(_ urls: [URL], into bookID: UUID, library: Library) async {
        for url in urls {
            let scoped = url.startAccessingSecurityScopedResource()
            defer { if scoped { url.stopAccessingSecurityScopedResource() } }
            let type = UTType(filenameExtension: url.pathExtension.lowercased())
            if type?.conforms(to: .pdf) == true {
                let pages = await Task.detached { () -> [Data] in renderPDF(url) }.value
                for d in pages { library.addCapture(to: bookID, imageData: d, fileExtension: "jpg") }
            } else if let data = try? Data(contentsOf: url) {
                library.addCapture(to: bookID, imageData: data, fileExtension: url.pathExtension.isEmpty ? "jpg" : url.pathExtension.lowercased())
            }
        }
    }

    /// Each PDF page as a JPEG, about 4000 px on the long side.
    static func renderPDF(_ url: URL) -> [Data] {
        guard let doc = PDFDocument(url: url) else { return [] }
        var out = [Data]()
        for i in 0..<doc.pageCount {
            guard let page = doc.page(at: i) else { continue }
            let b = page.bounds(for: .mediaBox)
            let rotated = page.rotation % 180 != 0
            let w = rotated ? b.height : b.width, h = rotated ? b.width : b.height
            let s = 4000 / max(w, h, 1)
            let img = page.thumbnail(of: CGSize(width: w * s, height: h * s), for: .mediaBox)
            if let d = img.jpegData(compressionQuality: 0.95) { out.append(d) }
        }
        return out
    }
}
