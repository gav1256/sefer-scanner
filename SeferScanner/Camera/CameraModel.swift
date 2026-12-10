import AVFoundation
import Combine
import UIKit

/// Camera with automatic capture: it takes the photo by itself when the page has
/// been turned and the book is held still again, so you can scan a whole book by
/// just turning pages. It also warns about glare while you aim.
final class CameraModel: NSObject, ObservableObject {
    enum Phase: Equatable { case starting, waitingForStill, waitingForPageTurn, settling, capturing, paused, denied }

    @Published var phase: Phase = .starting
    @Published var autoCapture = true
    @Published var flashOn = false
    @Published var glareWarning = false
    @Published var steadiness: Double = 0   // 0...1 progress towards an automatic shot

    let session = AVCaptureSession()
    private let photoOutput = AVCapturePhotoOutput()
    private let videoOutput = AVCaptureVideoDataOutput()
    private let sessionQueue = DispatchQueue(label: "camera.session")
    private let videoQueue = DispatchQueue(label: "camera.frames")

    /// Called on the main thread with the photo's file data.
    var onPhoto: ((Data) -> Void)?

    // motion detection state (video queue)
    private var lastFrame: [Float] = []
    private var stillSince: Date? = nil
    private var sawChange = false
    private var lastShot = Date.distantPast

    func start() {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized: configure()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { ok in
                if ok { self.configure() } else { DispatchQueue.main.async { self.phase = .denied } }
            }
        default: phase = .denied
        }
    }

    func stop() {
        sessionQueue.async { if self.session.isRunning { self.session.stopRunning() } }
    }

    private func configure() {
        sessionQueue.async {
            if !self.session.inputs.isEmpty {
                if !self.session.isRunning { self.session.startRunning() }
                DispatchQueue.main.async { self.phase = .waitingForStill }
                return
            }
            self.session.beginConfiguration()
            self.session.sessionPreset = .photo
            guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
                  let input = try? AVCaptureDeviceInput(device: device),
                  self.session.canAddInput(input) else {
                self.session.commitConfiguration()
                DispatchQueue.main.async { self.phase = .denied }
                return
            }
            self.session.addInput(input)
            if self.session.canAddOutput(self.photoOutput) { self.session.addOutput(self.photoOutput) }
            self.photoOutput.maxPhotoQualityPrioritization = .quality
            if let maxDim = device.activeFormat.supportedMaxPhotoDimensions.last {
                self.photoOutput.maxPhotoDimensions = maxDim
            }
            self.videoOutput.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange]
            self.videoOutput.alwaysDiscardsLateVideoFrames = true
            self.videoOutput.setSampleBufferDelegate(self, queue: self.videoQueue)
            if self.session.canAddOutput(self.videoOutput) { self.session.addOutput(self.videoOutput) }
            if let conn = self.photoOutput.connection(with: .video), conn.isVideoRotationAngleSupported(90) {
                conn.videoRotationAngle = 90
            }
            try? device.lockForConfiguration()
            if device.isFocusModeSupported(.continuousAutoFocus) { device.focusMode = .continuousAutoFocus }
            if device.isExposureModeSupported(.continuousAutoExposure) { device.exposureMode = .continuousAutoExposure }
            device.unlockForConfiguration()
            self.session.commitConfiguration()
            self.session.startRunning()
            DispatchQueue.main.async { self.phase = .waitingForStill }
        }
    }

    func shoot() {
        guard phase != .capturing else { return }
        phase = .capturing
        sessionQueue.async {
            let settings = AVCapturePhotoSettings()
            settings.maxPhotoDimensions = self.photoOutput.maxPhotoDimensions
            settings.photoQualityPrioritization = .balanced
            if self.photoOutput.supportedFlashModes.contains(.on) {
                settings.flashMode = self.flashOn ? .on : .off
            }
            if let conn = self.photoOutput.connection(with: .video), conn.isVideoRotationAngleSupported(90) {
                conn.videoRotationAngle = 90
            }
            self.photoOutput.capturePhoto(with: settings, delegate: self)
        }
    }

    /// Stop automatic shots until `resume()` (used while a retake question is open).
    func pause() { phase = .paused }

    func resume(expectPageTurn: Bool = true) {
        videoQueue.async {
            self.sawChange = false
            self.stillSince = nil
        }
        phase = expectPageTurn ? .waitingForPageTurn : .waitingForStill
    }
}

extension CameraModel: AVCapturePhotoCaptureDelegate {
    func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) {
        let data = photo.fileDataRepresentation()
        DispatchQueue.main.async {
            if let d = data { self.onPhoto?(d) }
            if self.phase == .capturing { self.resume(expectPageTurn: true) }
        }
    }
}

extension CameraModel: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let pb = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddressOfPlane(pb, 0) else { return }
        let w = CVPixelBufferGetWidthOfPlane(pb, 0), h = CVPixelBufferGetHeightOfPlane(pb, 0)
        let stride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        let y = base.assumingMemoryBound(to: UInt8.self)

        // 32 x 24 brightness grid for motion; glare = blown-out pixels in the middle
        let gx = 32, gy = 24
        var grid = [Float](repeating: 0, count: gx * gy)
        var clipped = 0, sampled = 0
        for j in 0..<gy {
            for i in 0..<gx {
                var s = 0
                for dy in 0..<3 {
                    for dx in 0..<3 {
                        let px = (i * w / gx) + dx * w / gx / 3, py = (j * h / gy) + dy * h / gy / 3
                        let v = Int(y[min(h - 1, py) * stride + min(w - 1, px)])
                        s += v
                        if i > 3 && i < gx - 4 && j > 2 && j < gy - 3 {
                            sampled += 1
                            if v >= 250 { clipped += 1 }
                        }
                    }
                }
                grid[j * gx + i] = Float(s) / 9
            }
        }
        var diff: Float = 0
        if lastFrame.count == grid.count {
            for k in 0..<grid.count { diff += abs(grid[k] - lastFrame[k]) }
            diff /= Float(grid.count)
        }
        lastFrame = grid
        let glare = sampled > 0 && Double(clipped) / Double(sampled) > 0.015

        let now = Date()
        var fire = false
        var progress = 0.0
        let phaseNow = DispatchQueue.main.sync { self.phase }
        let auto = DispatchQueue.main.sync { self.autoCapture }
        if auto && (phaseNow == .waitingForStill || phaseNow == .waitingForPageTurn) {
            if diff > 10 { sawChange = true }
            let ready = phaseNow == .waitingForStill || sawChange
            if diff < 2.5 {
                if stillSince == nil { stillSince = now }
            } else {
                stillSince = nil
            }
            if ready, let since = stillSince {
                let held = now.timeIntervalSince(since)
                progress = min(1, held / 0.8)
                if held >= 0.8 && now.timeIntervalSince(lastShot) > 1.2 {
                    fire = true
                    sawChange = false
                    stillSince = nil
                    lastShot = now
                }
            }
        }
        DispatchQueue.main.async {
            if self.glareWarning != glare { self.glareWarning = glare }
            self.steadiness = progress
            if fire && (self.phase == .waitingForStill || self.phase == .waitingForPageTurn) {
                self.shoot()
            }
        }
    }
}
