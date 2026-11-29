#include <windows.h>

#include "platform/windows/window_selection.hpp"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <exception>

namespace pubg_vision::platform::windows {
namespace {

std::optional<WindowGeometry> try_inspect_geometry(HWND handle, DWORD expected_pid = 0) noexcept {
    if (!IsWindowVisible(handle) || IsIconic(handle) || GetWindow(handle, GW_OWNER) != nullptr) {
        return std::nullopt;
    }
    DWORD pid{};
    GetWindowThreadProcessId(handle, &pid);
    if (expected_pid != 0 && pid != expected_pid) {
        return std::nullopt;
    }

    RECT client{};
    if (!GetClientRect(handle, &client) || client.right <= client.left || client.bottom <= client.top) {
        return std::nullopt;
    }

    POINT top_left{client.left, client.top};
    POINT bottom_right{client.right, client.bottom};
    if (!ClientToScreen(handle, &top_left) || !ClientToScreen(handle, &bottom_right)) {
        return std::nullopt;
    }

    const core::Rect client_screen{
        top_left.x,
        top_left.y,
        bottom_right.x - top_left.x,
        bottom_right.y - top_left.y,
    };
    if (!client_screen.valid()) {
        return std::nullopt;
    }

    return WindowGeometry{
        handle,
        pid,
        client_screen,
        MonitorFromWindow(handle, MONITOR_DEFAULTTONEAREST),
    };
}

BOOL append_window(HWND handle, std::vector<WindowInfo>& windows) {
    const auto geometry = try_inspect_geometry(handle);
    if (!geometry) {
        return TRUE;
    }

    const int title_length = GetWindowTextLengthW(handle);
    if (title_length <= 0) {
        return TRUE;
    }

    std::wstring title(static_cast<std::size_t>(title_length) + 1U, L'\0');
    const int copied = GetWindowTextW(handle, title.data(), title_length + 1);
    if (copied <= 0) {
        return TRUE;
    }
    title.resize(static_cast<std::size_t>(copied));

    windows.push_back(WindowInfo{
        geometry->handle,
        geometry->process_id,
        std::move(title),
        geometry->client_screen,
        geometry->monitor,
    });
    return TRUE;
}

struct EnumerationContext {
    std::vector<WindowInfo> windows;
    std::exception_ptr error;
};
BOOL CALLBACK collect_window(HWND handle, LPARAM parameter) noexcept {
    auto& context = *reinterpret_cast<EnumerationContext*>(parameter);
    try { return append_window(handle, context.windows); }
    catch (...) { context.error = std::current_exception(); return FALSE; }
}
struct MonitorContext {
    std::vector<HMONITOR> monitors;
    std::exception_ptr error;
};
BOOL CALLBACK collect_monitor(HMONITOR monitor, HDC, LPRECT, LPARAM parameter) noexcept {
    auto& context = *reinterpret_cast<MonitorContext*>(parameter);
    try { context.monitors.push_back(monitor); return TRUE; }
    catch (...) { context.error = std::current_exception(); return FALSE; }
}

} // namespace

void set_per_monitor_dpi_awareness() {
    if (!SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)) {
        const auto error = GetLastError();
        // An executable manifest or an already-created window may have set the mode first.
        const auto current = GetThreadDpiAwarenessContext();
        if (!AreDpiAwarenessContextsEqual(current, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)) {
            throw std::runtime_error("could not enable per-monitor DPI awareness (Win32 error " +
                                     std::to_string(error) + ")");
        }
    }
}

std::vector<WindowInfo> visible_windows() {
    EnumerationContext context;
    const auto enumerated = EnumWindows(collect_window, reinterpret_cast<LPARAM>(&context));
    if (context.error) std::rethrow_exception(context.error);
    if (!enumerated) {
        throw std::runtime_error("EnumWindows failed");
    }
    auto windows = std::move(context.windows);
    std::sort(windows.begin(), windows.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.title < rhs.title;
    });
    return windows;
}
std::vector<HMONITOR> display_monitors() {
    MonitorContext context;
    const auto success = EnumDisplayMonitors(nullptr, nullptr, collect_monitor, reinterpret_cast<LPARAM>(&context));
    if (context.error) std::rethrow_exception(context.error);
    if (!success) throw std::runtime_error("EnumDisplayMonitors failed");
    return std::move(context.monitors);
}

WindowInfo find_unique_window(std::wstring_view title_substring) {
    if (title_substring.empty()) {
        throw std::invalid_argument("window title substring must not be empty");
    }

    auto windows = visible_windows();
    std::vector<WindowInfo> matches;
    for (auto& window : windows) {
        if (window.title.find(title_substring) != std::wstring::npos) {
            matches.push_back(std::move(window));
        }
    }

    if (matches.empty()) {
        throw std::runtime_error("no visible window title contains the requested text; run --list-windows");
    }
    if (matches.size() > 1U) {
        throw std::runtime_error("window title matches more than one window; use --list-windows and a more specific title");
    }
    return std::move(matches.front());
}

WindowInfo inspect_window(HWND handle) {
    std::vector<WindowInfo> windows;
    if (!IsWindow(handle)) throw std::runtime_error("selected window no longer exists");
    append_window(handle, windows);
    if (windows.empty()) throw std::runtime_error("selected window is minimized or unavailable");
    return std::move(windows.front());
}

WindowGeometry inspect_window_geometry(HWND handle, DWORD expected_pid) {
    if (!IsWindow(handle)) throw std::runtime_error("selected window no longer exists");
    if (expected_pid != 0) {
        DWORD pid{};
        GetWindowThreadProcessId(handle, &pid);
        if (pid != expected_pid) throw std::runtime_error("selected window no longer exists");
    }
    const auto geometry = try_inspect_geometry(handle, expected_pid);
    if (!geometry) throw std::runtime_error("selected window is minimized or unavailable");
    return *geometry;
}

std::wstring wide_from_utf8(std::string_view text) {
    if (text.empty()) return {};
    const int count = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(),
                                        static_cast<int>(text.size()), nullptr, 0);
    if (count <= 0) throw std::invalid_argument("window title is not valid UTF-8");
    std::wstring result(static_cast<std::size_t>(count), L'\0');
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(),
                            static_cast<int>(text.size()), result.data(), count) != count)
        throw std::runtime_error("could not convert window title from UTF-8");
    return result;
}

std::string utf8_from_wide(std::wstring_view text) {
    if (text.empty()) return {};
    const int required = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, text.data(),
                                             static_cast<int>(text.size()), nullptr, 0,
                                             nullptr, nullptr);
    if (required <= 0) throw std::runtime_error("could not convert UTF-16 text to UTF-8");
    std::string converted(static_cast<std::size_t>(required), '\0');
    if (WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, text.data(),
                            static_cast<int>(text.size()), converted.data(), required,
                            nullptr, nullptr) != required)
        throw std::runtime_error("could not convert UTF-16 text to UTF-8");
    return converted;
}

} // namespace pubg_vision::platform::windows
