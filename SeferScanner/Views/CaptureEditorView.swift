import SwiftUI

/// One photo: its pages, what was found wrong, and every setting used to make them.
struct CaptureEditorView: View {
    let bookID: UUID
    let captureID: UUID
    @Environment(Library.self) private var library
    @Environment(\.dismiss) private var dismiss
    @State private var showCrop = false
    @State private var showRetake = false
    @State private var showOriginal = false
    @State private var foldDraft: Double = 0.5

    private var book: Book? { library.book(bookID) }
    private var capture: Capture? { book?.captures.first { $0.id == captureID } }

    var body: some View {
        Group {
            if let book, let capture {
                form(book, capture)
            } else {
                Text("This photo was deleted.")
            }
        }
        .navigationTitle("Photo")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
        .sheet(isPresented: $showCrop) {
            if let capture {
                QuadEditorView(bookID: bookID, capture: capture).environment(library)
            }
        }
        .fullScreenCover(isPresented: $showRetake) {
            CameraView(bookID: bookID, replacing: captureID).environment(library)
        }
    }

    private func update(_ change: (inout CaptureSettings) -> Void) {
        guard var s = capture?.settings else { return }
        change(&s)
        library.updateSettings(bookID: bookID, captureID: captureID, s)
    }

    @ViewBuilder
    private func form(_ book: Book, _ c: Capture) -> some View {
        let processing = library.processingCapture == c.id || c.processedKey != book.processingKey(for: c)
        List {
            Section {
                if showOriginal {
                    AsyncPageImage(url: library.fileURL(book.id, c.originalFile), maxSide: 1600)
                        .frame(height: 380)
                } else if c.pageFiles.isEmpty {
                    HStack { Spacer(); ProgressView("Cleaning…"); Spacer() }.frame(height: 200)
                } else {
                    TabView {
                        ForEach(c.pageFiles, id: \.self) { f in
                            AsyncPageImage(url: library.fileURL(book.id, f), maxSide: 1600)
                                .padding(.bottom, 30)
                        }
                    }
                    .tabViewStyle(.page)
                    .indexViewStyle(.page(backgroundDisplayMode: .always))
                    .frame(height: 440)
                }
                Toggle("Show original photo", isOn: $showOriginal)
                if processing && !c.pageFiles.isEmpty {
                    Label("Updating…", systemImage: "hourglass").foregroundStyle(.secondary)
                }
            }

            if !c.report.issues.isEmpty {
                Section("Check") {
                    ForEach(c.report.issues, id: \.self) { issue in
                        Label(issue.message, systemImage: issue.needsRetake ? "exclamationmark.triangle.fill" : "info.circle")
                            .foregroundStyle(issue.needsRetake ? .red : .secondary)
                    }
                    if c.report.needsRetake {
                        Button { showRetake = true } label: { Label("Retake this photo", systemImage: "camera") }
                    }
                }
            }

            Section("Page") {
                HStack {
                    Button { update { $0.quarterTurns = ($0.quarterTurns + 3) % 4 } } label: {
                        Label("Rotate left", systemImage: "rotate.left")
                    }
                    .buttonStyle(.bordered)
                    Spacer()
                    Button { update { $0.quarterTurns = ($0.quarterTurns + 2) % 4 } } label: { Text("Upside down") }
                        .buttonStyle(.bordered)
                    Spacer()
                    Button { update { $0.quarterTurns = ($0.quarterTurns + 1) % 4 } } label: {
                        Label("Right", systemImage: "rotate.right")
                    }
                    .buttonStyle(.bordered)
                }
                Button { showCrop = true } label: { Label("Adjust crop corners", systemImage: "crop") }
                Picker("Pages in this photo", selection: Binding(get: { c.settings.spread }, set: { v in update { $0.spread = v } })) {
                    ForEach(SpreadMode.allCases) { Text($0.title).tag($0) }
                }
                if c.settings.spread == .spread || (c.settings.spread == .auto && c.pageFiles.count == 2) || c.settings.splitX != nil {
                    VStack(alignment: .leading) {
                        Text("Fold position")
                        Slider(value: $foldDraft, in: 0.25...0.75, onEditingChanged: { editing in
                            if !editing { update { $0.splitX = foldDraft; if $0.spread == .auto { $0.spread = .spread } } }
                        })
                        if c.settings.splitX != nil {
                            Button("Use the detected fold") { update { $0.splitX = nil } }.font(.footnote)
                        }
                    }
                    Picker("Keep", selection: Binding(get: { c.settings.keep }, set: { v in update { $0.keep = v } })) {
                        ForEach(KeepPages.allCases) { Text($0.title).tag($0) }
                    }
                }
            }

            Section("Cleanup") {
                Toggle("Flatten curved lines", isOn: Binding(get: { c.settings.flatten }, set: { v in update { $0.flatten = v } }))
                Toggle("Remove fingers", isOn: Binding(get: { c.settings.removeFingers }, set: { v in update { $0.removeFingers = v } }))
                Toggle("Fix glare", isOn: Binding(get: { c.settings.fixGlare }, set: { v in update { $0.fixGlare = v } }))
                Text("The look (natural or fresh print) is set for the whole book under Book settings.")
                    .font(.footnote).foregroundStyle(.secondary)
            }

            Section {
                Button { showRetake = true } label: { Label("Retake", systemImage: "camera") }
                Button(role: .destructive) {
                    library.deleteCapture(bookID: bookID, captureID: captureID)
                    dismiss()
                } label: { Label("Delete this photo", systemImage: "trash") }
            }
        }
        .onAppear { foldDraft = c.settings.splitX ?? c.detectedSplitX ?? 0.5 }
    }
}

/// Drag the four corners of the page (or open book) on the upright photo.
struct QuadEditorView: View {
    let bookID: UUID
    let capture: Capture
    @Environment(Library.self) private var library
    @Environment(\.dismiss) private var dismiss
    @State private var image: UIImage? = nil
    @State private var pts: [CGPoint] = Quad.full.points

    var body: some View {
        NavigationStack {
            VStack {
                if let image {
                    GeometryReader { geo in
                        let fit = fitted(image.size, in: geo.size)
                        ZStack(alignment: .topLeading) {
                            Image(uiImage: image).resizable().frame(width: fit.width, height: fit.height)
                            Path { p in
                                p.addLines(pts.map { CGPoint(x: $0.x * fit.width, y: $0.y * fit.height) })
                                p.closeSubpath()
                            }
                            .stroke(Color.accentColor, lineWidth: 2)
                            ForEach(0..<4, id: \.self) { i in
                                Circle().fill(Color.accentColor.opacity(0.35))
                                    .overlay(Circle().stroke(Color.accentColor, lineWidth: 2))
                                    .frame(width: 36, height: 36)
                                    .position(x: pts[i].x * fit.width, y: pts[i].y * fit.height)
                                    .gesture(DragGesture().onChanged { g in
                                        pts[i] = CGPoint(x: min(1, max(0, g.location.x / fit.width)),
                                                         y: min(1, max(0, g.location.y / fit.height)))
                                    })
                            }
                        }
                        .frame(width: fit.width, height: fit.height)
                        .position(x: geo.size.width / 2, y: geo.size.height / 2)
                    }
                    .padding()
                    HStack {
                        Button("Whole photo") { pts = Quad.full.points }
                        Spacer()
                        Button("Detect again") {
                            Task {
                                let q = await detect()
                                pts = (q ?? Quad.full).points
                            }
                        }
                    }
                    .padding(.horizontal)
                } else {
                    ProgressView()
                }
            }
            .navigationTitle("Crop")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Save") {
                        var s = capture.settings
                        let q = Quad(tl: pts[0], tr: pts[1], br: pts[2], bl: pts[3])
                        s.quad = q.isFull ? nil : q
                        library.updateSettings(bookID: bookID, captureID: capture.id, s)
                        dismiss()
                    }
                }
            }
            .task {
                if let q = capture.settings.quad { pts = q.points }
                let url = library.fileURL(bookID, capture.originalFile)
                let turns = capture.settings.quarterTurns
                image = await Task.detached { () -> UIImage? in
                    guard let r = Raster.load(url: url, maxSide: 1600)?.rotatedQuarterTurns(turns),
                          let cg = r.cgImage() else { return nil }
                    return UIImage(cgImage: cg)
                }.value
            }
        }
    }

    private func detect() async -> Quad? {
        let url = library.fileURL(bookID, capture.originalFile)
        let turns = capture.settings.quarterTurns
        return await Task.detached { () -> Quad? in
            guard let r = Raster.load(url: url, maxSide: 1600)?.rotatedQuarterTurns(turns) else { return nil }
            return Analysis.pageRegion(r)
        }.value
    }

    private func fitted(_ size: CGSize, in box: CGSize) -> CGSize {
        let s = min(box.width / max(size.width, 1), box.height / max(size.height, 1))
        return CGSize(width: size.width * s, height: size.height * s)
    }
}
