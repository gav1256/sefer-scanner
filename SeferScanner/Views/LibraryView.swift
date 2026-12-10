import SwiftUI

struct LibraryView: View {
    @Environment(Library.self) private var library
    @State private var showNew = false

    var body: some View {
        NavigationStack {
            Group {
                if library.books.isEmpty {
                    ContentUnavailableView {
                        Label("No books yet", systemImage: "books.vertical")
                    } description: {
                        Text("Make a book, then scan its pages. Pages are flattened, split and cleaned on your phone.")
                    } actions: {
                        Button("New book") { showNew = true }.buttonStyle(.borderedProminent)
                    }
                } else {
                    List {
                        ForEach(library.books) { book in
                            NavigationLink(value: book.id) {
                                HStack(spacing: 12) {
                                    AsyncPageImage(url: library.pageURLs(book).first, maxSide: 200)
                                        .frame(width: 48, height: 64)
                                        .clipShape(RoundedRectangle(cornerRadius: 4))
                                    VStack(alignment: .leading) {
                                        Text(book.title).font(.headline)
                                        Text("\(book.pageCount) pages").font(.subheadline).foregroundStyle(.secondary)
                                    }
                                }
                            }
                        }
                        .onDelete { idx in
                            for i in idx { library.deleteBook(library.books[i].id) }
                        }
                    }
                }
            }
            .navigationTitle("Sefer Scanner")
            .navigationDestination(for: UUID.self) { id in BookView(bookID: id) }
            .toolbar {
                ToolbarItem(placement: .primaryAction) {
                    Button { showNew = true } label: { Label("New book", systemImage: "plus") }
                }
            }
            .sheet(isPresented: $showNew) { NewBookView() }
        }
    }
}

struct NewBookView: View {
    @Environment(Library.self) private var library
    @Environment(\.dismiss) private var dismiss
    @State private var title = ""
    @State private var direction: ReadingDirection = .rightToLeft

    var body: some View {
        NavigationStack {
            Form {
                TextField("Title", text: $title)
                Picker("Language of the book", selection: $direction) {
                    ForEach(ReadingDirection.allCases) { Text($0.title).tag($0) }
                }
                Section {
                    Text("This sets the page order of two-page photos: in a Hebrew book the right-hand page comes first.")
                        .font(.footnote).foregroundStyle(.secondary)
                }
            }
            .navigationTitle("New book")
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Create") {
                        library.createBook(title: title, direction: direction)
                        dismiss()
                    }
                }
            }
        }
    }
}
