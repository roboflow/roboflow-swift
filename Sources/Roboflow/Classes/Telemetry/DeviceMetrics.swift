//
//  DeviceMetrics.swift
//  Roboflow
//

import Foundation
#if canImport(UIKit)
import UIKit
#endif

enum DeviceMetrics {
    static var osName: String {
        #if targetEnvironment(macCatalyst)
        return "macOS"
        #elseif os(iOS)
        return "iOS"
        #elseif os(macOS)
        return "macOS"
        #else
        return "unknown"
        #endif
    }

    static var platform: String {
        #if os(macOS) || targetEnvironment(macCatalyst)
        return "macos"
        #else
        return "ios"
        #endif
    }

    static var osVersion: String {
        let version = ProcessInfo.processInfo.operatingSystemVersion
        return "\(version.majorVersion).\(version.minorVersion).\(version.patchVersion)"
    }

    static var machine: String {
        var info = utsname()
        uname(&info)
        return withUnsafeBytes(of: &info.machine) { buffer in
            String(decoding: buffer.prefix(while: { $0 != 0 }), as: UTF8.self)
        }
    }

    static var architecture: String {
        #if arch(arm64)
        return "arm64"
        #elseif arch(x86_64)
        return "x86_64"
        #else
        return "unknown"
        #endif
    }

    static var appInfo: (bundleId: String, name: String, version: String, build: String) {
        let info = Bundle.main.infoDictionary
        let name = (info?["CFBundleDisplayName"] as? String) ?? (info?["CFBundleName"] as? String) ?? ProcessInfo.processInfo.processName
        return (Bundle.main.bundleIdentifier ?? "nobundle", name,
                info?["CFBundleShortVersionString"] as? String ?? "",
                info?["CFBundleVersion"] as? String ?? "")
    }

    static var totalMemoryMB: Int {
        Int(ProcessInfo.processInfo.physicalMemory / 1_048_576)
    }

    static func appMemoryMB() -> Int? {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return result == KERN_SUCCESS ? Int(info.phys_footprint / 1_048_576) : nil
    }

    static func appCPUPercent() -> Double? {
        var threads: thread_act_array_t?
        var threadCount = mach_msg_type_number_t(0)
        guard task_threads(mach_task_self_, &threads, &threadCount) == KERN_SUCCESS, let threads else { return nil }
        defer {
            vm_deallocate(mach_task_self_, vm_address_t(UInt(bitPattern: threads)), vm_size_t(Int(threadCount) * MemoryLayout<thread_t>.stride))
        }
        var total = 0.0
        for index in 0..<Int(threadCount) {
            var info = thread_basic_info()
            var count = mach_msg_type_number_t(THREAD_INFO_MAX)
            let result = withUnsafeMutablePointer(to: &info) {
                $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                    thread_info(threads[index], thread_flavor_t(THREAD_BASIC_INFO), $0, &count)
                }
            }
            if result == KERN_SUCCESS && info.flags & TH_FLAGS_IDLE == 0 {
                total += Double(info.cpu_usage) / Double(TH_USAGE_SCALE) * 100
            }
        }
        return min(total / Double(max(ProcessInfo.processInfo.activeProcessorCount, 1)), 100)
    }

    static func disk() -> (totalMB: Int, freeMB: Int)? {
        let url = URL(fileURLWithPath: NSHomeDirectory())
        guard let values = try? url.resourceValues(forKeys: [.volumeTotalCapacityKey, .volumeAvailableCapacityForImportantUsageKey]),
              let total = values.volumeTotalCapacity,
              let free = values.volumeAvailableCapacityForImportantUsage else {
            return nil
        }
        return (total / 1_048_576, Int(free / 1_048_576))
    }

    static func thermalState() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    static func additional() -> [String: Any] {
        let app = appInfo
        var values: [String: Any] = [
            "thermal_state": thermalState(),
            "low_power_mode": ProcessInfo.processInfo.isLowPowerModeEnabled,
            "app_bundle_id": app.bundleId,
            "app_name": app.name,
            "app_version": app.version,
            "app_build": app.build,
            "sdk_version": SDK_VERSION
        ]
        if let memory = appMemoryMB() {
            values["app_memory_mb"] = memory
        }
        #if os(iOS) && !targetEnvironment(macCatalyst)
        let battery = batteryLevel()
        if battery >= 0 {
            values["battery_pct"] = Int(battery * 100)
        }
        #endif
        return values
    }

    #if os(iOS) && !targetEnvironment(macCatalyst)
    private static func batteryLevel() -> Float {
        let read = {
            UIDevice.current.isBatteryMonitoringEnabled = true
            return UIDevice.current.batteryLevel
        }
        return Thread.isMainThread ? read() : DispatchQueue.main.sync(execute: read)
    }
    #endif

    static func telemetry(type: String, now: Date) -> [String: Any] {
        var payload: [String: Any] = [
            "device_timestamp": iso8601(now),
            "telemetry_type": type,
            "total_memory_mb": totalMemoryMB,
            "os_name": osName,
            "os_version": osVersion,
            "cpu_model": machine,
            "cpu_cores": ProcessInfo.processInfo.processorCount,
            "accelerator": "apple-neural-engine",
            "additional": additional()
        ]
        if type == "startup" {
            payload["system_uptime_seconds"] = ProcessInfo.processInfo.systemUptime
        }
        if let memory = appMemoryMB() {
            payload["used_memory_mb"] = memory
        }
        if let cpu = appCPUPercent() {
            payload["cpu_pct"] = cpu
        }
        if let disk = disk() {
            payload["total_disk_space_mb"] = disk.totalMB
            payload["disk_used"] = disk.totalMB - disk.freeMB
        }
        return payload
    }

    static func healthcheck(deviceID: String, now: Date) -> [String: Any] {
        var payload: [String: Any] = [
            "device_id": deviceID,
            "type": DeviceTelemetry.deviceType,
            "version": SDK_VERSION,
            "timestamp": now.timeIntervalSince1970,
            "timezone": TimeZone.current.identifier,
            "system_info": [
                "platform": osName,
                "platform_release": osVersion,
                "platform_version": ProcessInfo.processInfo.operatingSystemVersionString,
                "architecture": architecture,
                "hostname": machine,
                "processor": machine
            ]
        ]
        if let disk = disk() {
            let used = disk.totalMB - disk.freeMB
            payload["disk_usage"] = [
                "total": disk.totalMB * 1_048_576,
                "used": used * 1_048_576,
                "free": disk.freeMB * 1_048_576,
                "usage_percent": disk.totalMB > 0 ? Double(used) / Double(disk.totalMB) * 100 : 0
            ]
        }
        return payload
    }

    static func iso8601(_ date: Date) -> String {
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return formatter.string(from: date)
    }
}
