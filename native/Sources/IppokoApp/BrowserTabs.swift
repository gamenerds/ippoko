// Adapted from Benson (MIT, Kenvero): Sources/Jarvis/Hands/SystemToolsEngine.swift
import AppKit

/// Windows and tabs count from 1, front window first, as AppleScript counts them.
enum BrowserTabAction: Equatable {
    case focus(window: Int, tab: Int, expectedURL: String, navigateTo: String?), replaceActive(expectedURL: String, url: String), openNew
}

enum BrowserTabMatcher {
    private static let blankPages = ["about:blank", "chrome://newtab", "brave://newtab", "arc://newtab", "favorites://"]

    /// A tab that already shows the address, else a blank tab in front. Asking for a whole site takes any tab on it and keeps
    /// the page that is there; asking for one page never replaces another.
    static func chooseAction(windows: [[String]], activeURL: String, targetURL: URL) -> BrowserTabAction {
        guard !windows.isEmpty else { return .openNew }
        let target = targetURL.absoluteString, targetSite = site(targetURL)
        let isRoot = ["", "/"].contains(targetURL.path) && targetURL.query == nil && targetURL.fragment == nil
        func find(_ matches: (String) -> Bool) -> (window: Int, tab: Int, url: String)? {
            for (window, tabs) in windows.enumerated() {
                if let tab = tabs.firstIndex(where: matches) { return (window + 1, tab + 1, tabs[tab]) }
            }
            return nil
        }
        if let (window, tab, foundURL) = find({ $0 == target }) ?? (isRoot ? find({ URL(string: $0).flatMap(site) == targetSite }) : nil) {
            return .focus(window: window, tab: tab, expectedURL: foundURL, navigateTo: isRoot ? nil : target)
        }
        let active = activeURL.lowercased()
        return active.isEmpty || blankPages.contains(where: active.hasPrefix) ? .replaceActive(expectedURL: activeURL, url: target) : .openNew
    }

    /// The host without `www.`, and the port, which tells two local servers apart.
    private static func site(_ url: URL) -> String? {
        guard let host = url.host?.lowercased(), !host.isEmpty else { return nil }
        return (host.hasPrefix("www.") ? String(host.dropFirst(4)) : host) + (url.port.map { ":\($0)" } ?? "")
    }
}

/// Goes to a tab that is already open instead of opening another one.
final class BrowserTabs {
    enum Browser: String, CaseIterable {
        case safari = "com.apple.Safari", chrome = "com.google.Chrome", brave = "com.brave.Browser", arc = "company.thebrowser.Browser"

        private var activeTab: String { self == .safari ? "current tab" : "active tab" }

        private var selectTab: String {
            switch self {
            case .safari: "set current tab of w to tab tabIndex of w"
            case .chrome, .brave: "set active tab index of w to tabIndex"
            case .arc: "tell tab tabIndex of w to select"
            }
        }

        /// Addresses reach the handlers as arguments, never as part of the source.
        var source: String {
            """
            on listtabs()
                with timeout of 2 seconds
                    tell application id "\(rawValue)"
                        if (count of windows) is 0 then return {{}, ""}
                        return {URL of every tab of every window, URL of \(activeTab) of front window}
                    end tell
                end timeout
            end listtabs

            on focustab(windowIndex, tabIndex, expectedURL, target)
                with timeout of 2 seconds
                    tell application id "\(rawValue)"
                        if (count of windows) < windowIndex then return "MISMATCH"
                        set w to window windowIndex
                        if (count of tabs of w) < tabIndex then return "MISMATCH"
                        set currentURL to URL of tab tabIndex of w
                        if currentURL is missing value then set currentURL to ""
                        if (currentURL as text) is not expectedURL then return "MISMATCH"
                        \(selectTab)
                        if target is not "" and (currentURL as text) is not target then set URL of tab tabIndex of w to target
                        my bringforward(w)
                        return "OK"
                    end tell
                end timeout
            end focustab

            on replaceactive(expectedURL, target)
                with timeout of 2 seconds
                    tell application id "\(rawValue)"
                        if (count of windows) is 0 then return "MISMATCH"
                        set w to front window
                        set currentURL to URL of \(activeTab) of w
                        if currentURL is missing value then set currentURL to ""
                        if (currentURL as text) is not expectedURL then return "MISMATCH"
                        set URL of \(activeTab) of w to target
                        my bringforward(w)
                        return "OK"
                    end tell
                end timeout
            end replaceactive

            on bringforward(w)
                tell application id "\(rawValue)"
                    try
                        set \(self == .safari || self == .arc ? "miniaturized" : "minimized") of w to false
                    end try
                    set index of w to 1
                    activate
                end tell
            end bringforward
            """
        }
    }

    /// AppleScript may run on one thread at a time.
    private let queue = DispatchQueue(label: "com.ippoko.applescript", qos: .userInitiated)
    private var scripts: [Browser: NSAppleScript] = [:]
    private var asked: Set<Browser> = []

    /// False when no tab was found or the browser didn't do it, so macOS should open the address itself.
    func openOrReuse(_ url: URL, front: NSRunningApplication? = NSWorkspace.shared.frontmostApplication) -> Bool {
        queue.sync {
            guard let browser = Self.preferred(for: url, front: front), mayControl(browser), let (windows, active) = tabs(in: browser) else { return false }
            switch BrowserTabMatcher.chooseAction(windows: windows, activeURL: active, targetURL: url) {
            case .focus(let window, let tab, let expectedURL, let address):
                let arguments = [
                    NSAppleEventDescriptor(int32: Int32(window)), .init(int32: Int32(tab)),
                    .init(string: expectedURL), .init(string: address ?? ""),
                ]
                return call("focustab", arguments, in: browser)?.stringValue == "OK"
            case .replaceActive(let expectedURL, let address):
                return call("replaceactive", [.init(string: expectedURL), .init(string: address)], in: browser)?.stringValue == "OK"
            case .openNew: return false
            }
        }
    }

    /// Only a running one: naming another in a script makes macOS start it, or ask the user where it is.
    private static func preferred(for url: URL, front: NSRunningApplication?) -> Browser? {
        func browser(_ bundle: String?) -> Browser? { bundle.flatMap(Browser.init) }
        let usual = NSWorkspace.shared.urlForApplication(toOpen: url).flatMap(Bundle.init)?.bundleIdentifier
        guard let chosen = browser(front?.bundleIdentifier) ?? browser(usual),
              !NSRunningApplication.runningApplications(withBundleIdentifier: chosen.rawValue).isEmpty else { return nil }
        return chosen
    }

    /// macOS holds up the first script until the user answers its Automation prompt. That prompt is shown once per launch,
    /// from another thread, so this address opens the usual way meanwhile.
    private func mayControl(_ browser: Browser) -> Bool {
        @discardableResult func permission(ask: Bool) -> OSStatus {
            AEDeterminePermissionToAutomateTarget(NSAppleEventDescriptor(bundleIdentifier: browser.rawValue).aeDesc, typeWildCard, typeWildCard, ask)
        }
        let status = permission(ask: false)
        if status == errAEEventWouldRequireUserConsent, asked.insert(browser).inserted {
            DispatchQueue.global(qos: .userInitiated).async { permission(ask: true) }
        }
        return status == noErr
    }

    private func tabs(in browser: Browser) -> (windows: [[String]], active: String)? {
        func items(_ list: NSAppleEventDescriptor) -> [NSAppleEventDescriptor] {
            list.numberOfItems == 0 ? [] : (1...list.numberOfItems).compactMap(list.atIndex)
        }
        /// A blank Safari tab has `missing value` for an address.
        func address(_ value: NSAppleEventDescriptor) -> String { value.descriptorType == typeType ? "" : value.stringValue ?? "" }
        guard let reply = call("listtabs", [], in: browser).map(items), reply.count == 2 else { return nil }
        return (items(reply[0]).map { items($0).map(address) }, address(reply[1]))
    }

    private func call(_ handler: String, _ arguments: [NSAppleEventDescriptor], in browser: Browser) -> NSAppleEventDescriptor? {
        guard let script = scripts[browser] ?? NSAppleScript(source: browser.source) else { return nil }
        scripts[browser] = script
        return Self.call(handler, arguments, in: script)
    }

    /// Handler names are lowercase in a compiled script, so `handler` must be too.
    static func call(_ handler: String, _ arguments: [NSAppleEventDescriptor], in script: NSAppleScript) -> NSAppleEventDescriptor? {
        func code(_ four: String) -> FourCharCode { four.utf8.reduce(0) { $0 << 8 | FourCharCode($1) } }
        let event = NSAppleEventDescriptor(eventClass: code("ascr"), eventID: code("psbr"), targetDescriptor: nil,  // run a handler
                                           returnID: AEReturnID(kAutoGenerateReturnID), transactionID: AETransactionID(kAnyTransactionID))
        let list = NSAppleEventDescriptor.list()
        for argument in arguments { list.insert(argument, at: 0) }  // 0 appends
        event.setParam(.init(string: handler), forKeyword: code("snam"))
        event.setParam(list, forKeyword: keyDirectObject)
        var error: NSDictionary?
        let result = script.executeAppleEvent(event, error: &error)
        if let error { NSLog("[IppokoMac] %@ failed: error %@", handler, "\(error[NSAppleScript.errorNumber] ?? "?")") }
        return error == nil ? result : nil
    }
}
