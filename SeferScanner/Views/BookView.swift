import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

struct BookView: View {
    let bookID: UUID
    @Environment(Library.self) private var library

    @State private var showCamera = false
    @State private var showDocCamera = false
    @State private var showPhotos = false
    @State private var photoItems: [PhotosPickerItem] = []
    @State private var showFiles = false
    @State private var showArrange = false
    @State private var showExport = false
    @State private var showSettings = false
    @State private var importing = false
    @State private var editing: EditTarget? = nil

    struct EditTarget: Identifiable { let id: UUID }

    private var book: Book? { library.book(bookID) }

    var body: some View {
        Group {
            if let book {
                content(book)
            } else {
                Text("This book was deleted.")
            }
        }
        .navigationTitle(book?.title ?? "")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItemGroup(placement: .primaryAction) {
                Menu {
                    Button { showCamera = true } label: { Label("Scan (auto-capture)", systemImage: "camera") }
                    Button { showDocCamera = true } label: { Label("Apple document camera", systemImage: "doc.viewfinder") }
                    Button { showPhotos = true } label: { Label("Import from Photos", systemImage: "photo.on.rectangle") }
                    Button { showFiles = true } label: { Label("Import PDF or images from Files", systemImage: "folder") }
                } label: { Label("Add pages", systemImage: "plus") }
                Menu {
                    Button { showExport = true } label: { Label("Export / send to translator", systemImage: "square.and.arrow.up") }
                    Button { showArrange = true } label: { Label("Reorder or delete photos", systemImage: "arrow.up.arrow.down") }
                    Button { showSettings = true } label: { Label("Book settings and look", systemImage: "slider.horizontal.3") }
                } label: { Label("More", systemImage: "ellipsis.circle") }
            }
        }
        .fullScreenCover(isPresented: $showCamera) { CameraView(bookID: bookID).environment(library) }
        .fullScreenCover(isPresented: $showDocCamera) {
            DocumentScannerView { images in
                for img in images {
                    if let d = img.jpegData(compressionQuality: 0.95) {
                        library.addCapture(to: bookID, imageData: d, fileExtension: "jpg", fromDocumentCamera: true)
                    }
                }
            }
            .ignoresSafeArea()
        }
        .photosPicker(isPresented: $showPhotos, selection: $photoItems, maxSelectionCount: nil,
                      selectionBehavior: .ordered, matching: .images)
        .onChange(of: photoItems) { _, items in
            guard !items.isEmpty else { return }
            importing = true
            Task {
                await Importer.importPhotos(items, into: bookID, library: library)
                photoItems = []
                importing = false
            }
        }
        .fileImporter(isPresented: $showFiles, allowedContentTypes: [.pdf, .image], allowsMultipleSelection: true) { result in
            guard case .success(let urls) = result else { return }
            importing = true
            Task {
                await Importer.importFiles(urls, into: bookID, library: library)
                importing = false
            }
        }
        .sheet(isPresented: $showArrange) { ArrangeView(bookID: bookID).environment(library) }
        .sheet(isPresented: $showExport) { ExportView(bookID: bookID).environment(library) }
        .sheet(isPresented: $showSettings) { BookSettingsView(bookID: bookID).environment(library) }
        .sheet(item: $editing) { t in
            NavigationStack { CaptureEditorView(bookID: bookID, captureID: t.id) }.environment(library)
        }
    }

    @ViewBuilder
    private func content(_ book: Book) -> some View {
        if book.captures.isEmpty {
            ContentUnavailableView {
                Label("No pages yet", systemImage: "doc.text.viewfinder")
            } description: {
                Text("Scan with auto-capture: hold the phone over the open book, and it takes each photo when you turn the page and hold still.")
            } actions: {
                Button("Start scanning") { showCamera = true }.buttonStyle(.borderedProminent)
            }
        } else {
            ScrollView {
                if library.isWorking || importing {
                    HStack(spacing: 8) {
                        ProgressView()
                        Text(importing ? "Importing…" : "Cleaning pages… \(library.pendingCount) left")
                            .font(.footnote).foregroundStyle(.secondary)
                    }
                    .padding(.top, 8)
                }
                let retakes = book.captures.filter { $0.report.needsRetake }.count
                if retakes > 0 {
                    Label("\(retakes) photo\(retakes == 1 ? "" : "s") may need a retake (red marks).", systemImage: "exclamationmark.triangle.fill")
                        .font(.footnote).foregroundStyle(.red).padding(.top, 4)
                }
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 104), spacing: 12)], spacing: 16) {
                    ForEach(pageCells(book), id: \.key) { cell in
                        Button { editing = EditTarget(id: cell.captureID) } label: {
                            VStack(spacing: 4) {
                                ZStack(alignment: .topTrailing) {
                                    AsyncPageImage(url: cell.url, maxSide: 360)
                                        .frame(height: 140)
                                        .background(Color.white)
                                        .clipShape(RoundedRectangle(cornerRadius: 6))
                                        .overlay(RoundedRectangle(cornerRadius: 6).stroke(cell.retake ? Color.red : Color.secondary.opacity(0.3), lineWidth: cell.retake ? 3 : 1))
                                    if cell.retake {
                                        Image(systemName: "exclamationmark.circle.fill").foregroundStyle(.white, .red).padding(4)
                                    }
                                }
                                Text(cell.label).font(.caption).foregroundStyle(.secondary)
                            }
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding()
            }
        }
    }

    struct Cell { let key: String; let captureID: UUID; let url: URL?; let label: String; let retake: Bool }

    private func pageCells(_ book: Book) -> [Cell] {
        var cells = [Cell]()
        var n = 1
        for c in book.captures {
            if c.pageFiles.isEmpty {
                cells.append(Cell(key: c.id.uuidString, captureID: c.id, url: nil, label: "…", retake: c.report.needsRetake))
            }
            for f in c.pageFiles {
                cells.append(Cell(key: f, captureID: c.id, url: library.fileURL(book.id, f), label: "\(n)", retake: c.report.needsRetake))
                n += 1
            }
        }
        return cells
    }
}

struct ArrangeView: View {
    let bookID: UUID
    @Environment(Library.self) private var library
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List {
                if let book = library.book(bookID) {
                    ForEach(Array(book.captures.enumerated()), id: \.element.id) { i, c in
                        HStack {
                            AsyncPageImage(url: library.fileURL(book.id, c.originalFile), maxSide: 200)
                                .frame(width: 60, height: 60)
                            Text("Photo \(i + 1)")
                            Spacer()
                            Text("\(c.pageFiles.count) page\(c.pageFiles.count == 1 ? "" : "s")").foregroundStyle(.secondary)
                        }
                    }
                    .onMove { from, to in library.moveCaptures(bookID: bookID, from: from, to: to) }
                    .onDelete { idx in
                        let ids = idx.map { book.captures[$0].id }
                        for id in ids { library.deleteCapture(bookID: bookID, captureID: id) }
                    }
                }
            }
            .environment(\.editMode, .constant(.active))
            .navigationTitle("Reorder photos")
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
        }
    }
}

struct BookSettingsView: View {
    let bookID: UUID
    @Environment(Library.self) private var library
    @Environment(\.dismiss) private var dismiss
    @State private var draft: Book? = nil

    var body: some View {
        NavigationStack {
            Form {
                if let b = Binding($draft) {
                    TextField("Title", text: b.title)
                    Picker("Language of the book", selection: b.direction) {
                        ForEach(ReadingDirection.allCases) { Text($0.title).tag($0) }
                    }
                    Section {
                        Picker("Look", selection: b.finish) {
                            ForEach(FinishStyle.allCases) { Text($0.title).tag($0) }
                        }
                        .pickerStyle(.segmented)
                        Toggle("Black and white (grayscale)", isOn: b.grayscale)
                    } header: { Text("Cleanup") } footer: {
                        Text("Natural: even lighting and white paper, otherwise as photographed. Fresh print: pure white paper and crisp black text, so it looks newly printed; show-through from the other side disappears. Pen notes and pictures keep their colours in both.")
                    }
                }
            }
            .navigationTitle("Book settings")
            .onAppear { draft = library.book(bookID) }
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Save") {
                        if let d = draft { library.updateBook(d) }
                        dismiss()
                    }
                }
            }
        }
    }
}
