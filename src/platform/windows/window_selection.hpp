#pragma once

#include <windows.h>

#include <string>
#include <string_view>
#include <vector>

#include "core/geometry.hpp"

namespace pubg_vision::platform::windows {

struct WindowInfo {
    HWND handle{};
    std::wstring title;
    core::Rect client_screen;
    HMONITOR monitor{};
};

struct WindowGeometry {
    HWND handle{};
    core::Rect client_screen;
    HMONITOR monitor{};
};

void set_per_monitor_dpi_awareness();
[[nodiscard]] std::vector<WindowInfo> visible_windows();
[[nodiscard]] std::vector<HMONITOR> display_monitors();
[[nodiscard]] WindowInfo find_unique_window(std::wstring_view title_substring);
[[nodiscard]] WindowInfo inspect_window(HWND handle);
[[nodiscard]] WindowGeometry inspect_window_geometry(HWND handle);
[[nodiscard]] std::wstring wide_from_utf8(std::string_view text);

} // namespace pubg_vision::platform::windows
