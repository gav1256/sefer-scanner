import AVFoundation
import SwiftUI

struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession

    final class PreviewView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    }

    func makeUIView(context: Context) -> PreviewView {
        let v = PreviewView()
        v.previewLayer.session = session
        v.previewLayer.videoGravity = .resizeAspect
        v.backgroundColor = .black
        return v
    }

    func updateUIView(_ uiView: PreviewView, context: Context) {}
}

/// Scanning screen. Each photo is checked right away; if it needs a retake the
/// camera stops and says why before you turn to the next page.
struct CameraView: View {
    let bookID: UUID
    /// When set, the first photo replaces this capture (a retake) and the camera closes.
    var replacing: UUID? = nil

    @Environment(Library.self) private var library
    @Environment(\.dismiss) private var dismiss
    @StateObject private var camera = CameraModel()

    @State private var shots = 0
    @State private var lastCaptureID: UUID? = nil
    @State private var checking = false
    @State private var lastReport: QualityReport? = nil
    @State private var retakeTarget: UUID? = nil

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            CameraPreview(session: camera.session).ignoresSafeArea()
            VStack(spacing: 12) {
                topBar
                if camera.glareWarning {
                    banner("Glare on the page. Tilt the phone a little or turn off the flash.", color: .orange)
                }
                Spacer()
                statusArea
                bottomBar
            }
            .padding()
            if camera.phase == .denied {
                VStack(spacing: 12) {
                    Text("Camera access is off").font(.headline)
                    Text("Turn it on in Settings > Sefer Scanner > Camera.").multilineTextAlignment(.center)
                    Button("Open Settings") {
                        if let u = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(u) }
                    }
                }
                .padding().background(.regularMaterial, in: RoundedRectangle(cornerRadius: 16))
            }
        }
        .statusBarHidden()
        .onAppear {
            camera.autoCapture = replacing == nil
            retakeTarget = replacing
            camera.onPhoto = { data in handle(data) }
            camera.start()
        }
        .onDisappear { camera.stop() }
    }

    private var topBar: some View {
        HStack {
            Button { dismiss() } label: {
                Text("Done").bold().padding(.horizontal, 14).padding(.vertical, 8)
                    .background(.ultraThinMaterial, in: Capsule())
            }
            Spacer()
            Toggle(isOn: $camera.autoCapture) { Text("Auto") }
                .toggleStyle(.button)
                .padding(4).background(.ultraThinMaterial, in: Capsule())
            Button { camera.flashOn.toggle() } label: {
                Image(systemName: camera.flashOn ? "bolt.fill" : "bolt.slash")
                    .padding(10).background(.ultraThinMaterial, in: Circle())
            }
        }
        .foregroundStyle(.white)
    }

    @ViewBuilder private var statusArea: some View {
        if checking {
            banner("Checking the photo…", color: .gray)
        } else if let r = lastReport, r.needsRetake {
            VStack(alignment: .leading, spacing: 8) {
                Text("Retake this page?").font(.headline)
                ForEach(r.issues.filter { $0.needsRetake }, id: \.self) { Text("• " + $0.message) }
                HStack {
                    Button("Retake") {
                        retakeTarget = lastCaptureID
                        lastReport = nil
                        camera.resume(expectPageTurn: false)
                    }
                    .buttonStyle(.borderedProminent)
                    Button("Keep it") {
                        lastReport = nil
                        camera.resume(expectPageTurn: true)
                    }
                    .buttonStyle(.bordered)
                }
            }
            .padding().frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.red.opacity(0.85), in: RoundedRectangle(cornerRadius: 14))
            .foregroundStyle(.white)
        } else if shots > 0, lastReport != nil {
            banner("Page \(shots) looks good. Turn the page.", color: .green)
        } else if camera.autoCapture && shots == 0 {
            banner("Hold the phone over the open book. It takes the photo when steady.", color: .gray)
        }
    }

    private var bottomBar: some View {
        HStack {
            Text(shots == 1 ? "1 photo" : "\(shots) photos")
                .foregroundStyle(.white).frame(width: 90, alignment: .leading)
            Spacer()
            Button { camera.shoot() } label: {
                ZStack {
                    Circle().stroke(.white, lineWidth: 4).frame(width: 74, height: 74)
                    Circle().fill(.white).frame(width: 62, height: 62)
                    if camera.autoCapture {
                        Circle().trim(from: 0, to: camera.steadiness)
                            .stroke(.green, style: StrokeStyle(lineWidth: 4, lineCap: .round))
                            .rotationEffect(.degrees(-90)).frame(width: 74, height: 74)
                    }
                }
            }
            .disabled(camera.phase == .capturing || camera.phase == .paused || checking)
            Spacer()
            Color.clear.frame(width: 90, height: 1)
        }
    }

    private func banner(_ text: String, color: Color) -> some View {
        Text(text).font(.callout).padding(10).frame(maxWidth: .infinity)
            .background(color.opacity(0.8), in: RoundedRectangle(cornerRadius: 12))
            .foregroundStyle(.white)
    }

    private func handle(_ data: Data) {
        let ext = "heic"
        if let target = retakeTarget {
            library.replaceOriginal(bookID: bookID, captureID: target, imageData: data, fileExtension: ext)
            lastCaptureID = target
            retakeTarget = nil
        } else {
            lastCaptureID = library.addCapture(to: bookID, imageData: data, fileExtension: ext)
            shots += 1
        }
        camera.pause()
        checking = true
        lastReport = nil
        Task {
            let r = await Library.quickCheck(imageData: data, fromDocumentCamera: false)
            checking = false
            lastReport = r
            if r.needsRetake {
                UINotificationFeedbackGenerator().notificationOccurred(.warning)
            } else {
                UINotificationFeedbackGenerator().notificationOccurred(.success)
                if replacing != nil { dismiss() } else { camera.resume(expectPageTurn: true) }
            }
        }
    }
}
