import SwiftUI
import UIKit

/// Loads a downscaled image off the main thread, with a small shared cache.
final class ThumbnailCache {
    static let shared = ThumbnailCache()
    private let cache = NSCache<NSString, UIImage>()

    func cached(_ url: URL, _ side: Int) -> UIImage? { cache.object(forKey: "\(url.path)#\(side)" as NSString) }

    func load(_ url: URL, maxSide: Int) async -> UIImage? {
        if let c = cached(url, maxSide) { return c }
        let img: UIImage? = await Task.detached(priority: .utility) { () -> UIImage? in
            guard let cg = Raster.loadCGImage(url: url, maxSide: maxSide) else { return nil }
            return UIImage(cgImage: cg)
        }.value
        if let i = img { cache.setObject(i, forKey: "\(url.path)#\(maxSide)" as NSString) }
        return img
    }
}

struct AsyncPageImage: View {
    let url: URL?
    var maxSide = 400
    @State private var image: UIImage? = nil

    var body: some View {
        ZStack {
            if let i = image {
                Image(uiImage: i).resizable().scaledToFit()
            } else {
                Rectangle().fill(Color.secondary.opacity(0.15))
                    .overlay(ProgressView())
            }
        }
        .task(id: url) {
            guard let u = url else { image = nil; return }
            image = await ThumbnailCache.shared.load(u, maxSide: maxSide)
        }
    }
}
