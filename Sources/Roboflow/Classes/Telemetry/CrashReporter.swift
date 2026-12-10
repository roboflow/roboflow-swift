//
//  CrashReporter.swift
//  Roboflow
//

import Foundation
#if canImport(MetricKit)
import MetricKit
#endif

private var previousExceptionHandler: (@convention(c) (NSException) -> Void)?
private var pendingExceptionURL: URL?

private func handleUncaughtException(_ exception: NSException) {
    let report = CrashReporter.exceptionEvent(
        type: exception.name.rawValue,
        message: exception.reason ?? "",
        frames: exception.callStackSymbols,
        context: ["kind": "uncaught_exception"]
    )
    if let url = pendingExceptionURL, let data = try? JSONSerialization.data(withJSONObject: report) {
        try? data.write(to: url, options: .atomic)
    }
    previousExceptionHandler?(exception)
}

final class CrashReporter: NSObject {
    private let sink: ([String: Any]) -> Void
    private let pendingURL: URL

    init(directory: URL = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0],
         sink: @escaping ([String: Any]) -> Void) {
        self.sink = sink
        self.pendingURL = directory.appendingPathComponent("com.roboflow.pending-exception.json")
        super.init()
    }

    func start() {
        sendPendingException()
        if pendingExceptionURL == nil {
            pendingExceptionURL = pendingURL
            previousExceptionHandler = NSGetUncaughtExceptionHandler()
            NSSetUncaughtExceptionHandler(handleUncaughtException)
        }
        #if canImport(MetricKit) && !os(tvOS)
        MXMetricManager.shared.add(self)
        #endif
    }

    func stop() {
        #if canImport(MetricKit) && !os(tvOS)
        MXMetricManager.shared.remove(self)
        #endif
    }

    func sendPendingException() {
        guard let data = try? Data(contentsOf: pendingURL),
              let event = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return
        }
        try? FileManager.default.removeItem(at: pendingURL)
        sink(event)
    }

    static func exceptionEvent(type: String, message: String, frames: [String], context: [String: String]) -> [String: Any] {
        let parsedFrames = frames.prefix(64).map(frame)
        let signature = ([type] + parsedFrames.prefix(8).map { "\($0["filename"] ?? "")|\($0["function"] ?? "")" }).joined(separator: "\n")
        return [
            "entity_type": "container",
            "event": "exception",
            "event_description": message.isEmpty ? type : "\(type): \(message)",
            "metadata": [
                "fingerprint": String(sha256Hex(signature).prefix(16)),
                "exception": [
                    "type": type,
                    "module": "",
                    "message": String(message.prefix(4096)),
                    "frames": Array(parsedFrames)
                ],
                "context": context
            ] as [String: Any]
        ]
    }

    static func frame(_ symbol: String) -> [String: Any] {
        let parts = symbol.split(separator: " ", omittingEmptySubsequences: true).map(String.init)
        guard parts.count >= 4 else {
            return ["filename": "", "lineno": 0, "function": symbol, "line": ""]
        }
        let function = parts[3...].joined(separator: " ").components(separatedBy: " + ").first ?? ""
        return ["filename": parts[1], "lineno": 0, "function": function, "line": symbol]
    }
}

#if canImport(MetricKit) && !os(tvOS)
extension CrashReporter: MXMetricManagerSubscriber {
    func didReceive(_ payloads: [MXDiagnosticPayload]) {
        for payload in payloads {
            for crash in payload.crashDiagnostics ?? [] {
                let type = crash.exceptionType.map { "EXC \($0)" } ?? crash.signal.map { "Signal \($0)" } ?? "Crash"
                var context = ["kind": "crash", "app_version": crash.applicationVersion]
                if let reason = crash.terminationReason {
                    context["termination_reason"] = reason
                }
                sink(Self.exceptionEvent(type: type, message: crash.terminationReason ?? "", frames: Self.frames(crash.callStackTree), context: context))
            }
            for hang in payload.hangDiagnostics ?? [] {
                let duration = hang.hangDuration.converted(to: .seconds).value
                sink(Self.exceptionEvent(type: "Hang", message: "Main thread unresponsive for \(String(format: "%.1f", duration))s",
                                         frames: Self.frames(hang.callStackTree), context: ["kind": "hang", "app_version": hang.applicationVersion]))
            }
        }
    }

    private static func frames(_ tree: MXCallStackTree) -> [String] {
        guard let root = try? JSONSerialization.jsonObject(with: tree.jsonRepresentation()) as? [String: Any],
              let stacks = root["callStacks"] as? [[String: Any]] else {
            return []
        }
        let stack = stacks.first { ($0["threadAttributed"] as? Bool) == true } ?? stacks.first
        var symbols: [String] = []
        var node = (stack?["callStackRootFrames"] as? [[String: Any]])?.first
        while let current = node, symbols.count < 64 {
            let binary = current["binaryName"] as? String ?? "?"
            let offset = current["offsetIntoBinaryTextSegment"] as? Int ?? 0
            symbols.append("\(symbols.count) \(binary) 0x0 \(String(format: "0x%llx", offset))")
            node = (current["subFrames"] as? [[String: Any]])?.first
        }
        return symbols
    }
}
#endif
