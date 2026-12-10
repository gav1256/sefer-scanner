import SwiftUI
import UniformTypeIdentifiers

struct ExportView: View {
    let bookID: UUID
    @Environment(Library.self) private var library
    @Environment(\.dismiss) private var dismiss

    @State private var makePDF = true
    @State private var makePNG = true
    @State private var working = false
    @State private var progress = 0.0
    @State private var folder: URL? = nil
    @State private var zipURL: URL? = nil
    @State private var message: String? = nil
    @State private var pickFolder = false
    @State private var translatorFolderName: String? = Exporter.translatorFolder()?.lastPathComponent

    var body: some View {
        NavigationStack {
            Form {
                if let book = library.book(bookID) {
                    Section {
                        Toggle("PDF of the whole book", isOn: $makePDF)
                        Toggle("Each page as a full-resolution PNG", isOn: $makePNG)
                    } footer: {
                        Text("\(library.pageURLs(book).count) pages, at 300 DPI. The PNG pages are what the translator reads.")
                    }
                    if library.isWorking {
                        Label("Some pages are still being cleaned. Wait for them to finish first.", systemImage: "hourglass")
                            .foregroundStyle(.orange)
                    }
                    Section {
                        Button {
                            run(book)
                        } label: {
                            if working { ProgressView(value: progress) { Text("Exporting…") } } else {
                                Label("Export", systemImage: "square.and.arrow.down")
                            }
                        }
                        .disabled(working || (!makePDF && !makePNG) || library.pageURLs(book).isEmpty)
                    } footer: {
                        Text("Saved in the Files app under On My iPhone › Sefer Scanner › Exports.")
                    }
                    if let zipURL {
                        Section("Share") {
                            ShareLink(item: zipURL) { Label("Share as .zip (AirDrop, email, Drive…)", systemImage: "square.and.arrow.up") }
                            if let f = folder, makePDF {
                                ShareLink(item: f.appendingPathComponent("\(book.slug).pdf")) { Label("Share the PDF", systemImage: "doc.richtext") }
                            }
                        }
                        Section {
                            if let name = translatorFolderName {
                                Button { sendToTranslator() } label: { Label("Send to \"\(name)\"", systemImage: "paperplane") }
                                Button("Choose a different folder") { pickFolder = true }.font(.footnote)
                            } else {
                                Button { pickFolder = true } label: { Label("Choose the translator folder", systemImage: "folder.badge.plus") }
                            }
                        } header: { Text("Send to translator") } footer: {
                            Text("Pick a folder once, for example in iCloud Drive or Google Drive, that the computer running Preserved-Translations syncs. Each book is copied there as a ready-to-translate folder.")
                        }
                    }
                    if let message { Text(message).font(.footnote) }
                }
            }
            .navigationTitle("Export")
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
            .fileImporter(isPresented: $pickFolder, allowedContentTypes: [.folder]) { result in
                if case .success(let url) = result {
                    do {
                        try Exporter.saveTranslatorFolder(url)
                        translatorFolderName = url.lastPathComponent
                        sendToTranslator()
                    } catch { message = "Could not use that folder: \(error.localizedDescription)" }
                }
            }
        }
    }

    private func run(_ book: Book) {
        working = true
        message = nil
        let urls = library.pageURLs(book)
        let opts = Exporter.Options(pdf: makePDF, png: makePNG)
        Task {
            let result: Result<(URL, URL), Error> = await Task.detached { () -> Result<(URL, URL), Error> in
                do {
                    let f = try Exporter.export(book: book, pageURLs: urls, options: opts) { p in
                        Task { @MainActor in progress = p }
                    }
                    let z = try Exporter.zip(f)
                    return .success((f, z))
                } catch { return .failure(error) }
            }.value
            working = false
            switch result {
            case .success(let (f, z)):
                folder = f; zipURL = z
                message = "Exported \(urls.count) pages."
            case .failure(let e):
                message = "Export failed: \(e.localizedDescription)"
            }
        }
    }

    private func sendToTranslator() {
        guard let f = folder, let target = Exporter.translatorFolder() else { return }
        Task {
            let err: String? = await Task.detached { () -> String? in
                do { try Exporter.send(f, to: target); return nil } catch { return error.localizedDescription }
            }.value
            message = err.map { "Sending failed: \($0)" } ?? "Sent to \(target.lastPathComponent)/\(f.lastPathComponent)."
        }
    }
}
