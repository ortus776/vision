#include "render/windows_overlay.hpp"
#include <windows.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace pubg_vision::render {
namespace {
constexpr wchar_t overlay_class[] = L"PubgVisionDetectionOverlay";
struct DirtyRect { std::int32_t left{}, top{}, right{}, bottom{}; };
LRESULT CALLBACK procedure(HWND window, UINT message, WPARAM wp, LPARAM lp) noexcept {
    if (message == WM_NCHITTEST) return HTTRANSPARENT;
    if (message == WM_MOUSEACTIVATE) return MA_NOACTIVATE;
    if (message == WM_ERASEBKGND) return 1;
    if (message == WM_CLOSE) { ShowWindow(window, SW_HIDE); return 0; }
    return DefWindowProcW(window, message, wp, lp);
}
void check(bool success, const char* action) {
    if (!success) throw std::runtime_error(std::string(action) + " (Win32 error " + std::to_string(GetLastError()) + ")");
}
}
struct WindowsOverlay::Impl {
    HWND window{};
    HDC dc{};
    HBITMAP bitmap{};
    HGDIOBJ previous{};
    void* bits{};
    core::Size size;
    bool visible{};
    std::vector<DirtyRect> dirty;
    ~Impl() {
        if (window) DestroyWindow(window);
        release_bitmap();
        if (dc) DeleteDC(dc);
    }
    void release_bitmap() noexcept {
        if (previous && dc) SelectObject(dc, previous);
        if (bitmap) DeleteObject(bitmap);
        previous = nullptr; bitmap = nullptr; bits = nullptr; size = {};
        dirty.clear();
    }
    void resize(core::Size next) {
        if (size.width == next.width && size.height == next.height) return;
        release_bitmap();
        BITMAPINFO info{};
        info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        info.bmiHeader.biWidth = next.width; info.bmiHeader.biHeight = -next.height;
        info.bmiHeader.biPlanes = 1; info.bmiHeader.biBitCount = 32; info.bmiHeader.biCompression = BI_RGB;
        bitmap = CreateDIBSection(dc, &info, DIB_RGB_COLORS, &bits, nullptr, 0);
        check(bitmap != nullptr && bits != nullptr, "CreateDIBSection");
        previous = SelectObject(dc, bitmap);
        check(previous && previous != HGDI_ERROR, "SelectObject");
        size = next;
        // CreateDIBSection returns zero-initialized memory.
    }
    void clear_dirty() noexcept {
        if (!bits || dirty.empty()) return;
        auto* bytes = static_cast<std::uint8_t*>(bits);
        const auto stride = static_cast<std::size_t>(size.width) * 4U;
        for (const auto& r : dirty) {
            const auto row_bytes = static_cast<std::size_t>(r.right - r.left) * 4U;
            const auto x_offset = static_cast<std::size_t>(r.left) * 4U;
            for (std::int32_t y = r.top; y < r.bottom; ++y)
                std::memset(bytes + static_cast<std::size_t>(y) * stride + x_offset, 0, row_bytes);
        }
        dirty.clear();
    }
    void record_dirty(core::Size dims, std::span<const inference::Detection> detections, Style style) {
        dirty.clear();
        for (const auto& d : detections) {
            const auto b = d.box;
            if (!std::isfinite(b.left) || !std::isfinite(b.top) || !std::isfinite(b.right) ||
                !std::isfinite(b.bottom) || b.right <= b.left || b.bottom <= b.top) continue;
            const auto left = static_cast<std::int32_t>(std::floor(std::clamp(b.left, 0.F, static_cast<float>(dims.width))));
            const auto top = static_cast<std::int32_t>(std::floor(std::clamp(b.top, 0.F, static_cast<float>(dims.height))));
            const auto right = static_cast<std::int32_t>(std::ceil(std::clamp(b.right, 0.F, static_cast<float>(dims.width))));
            const auto bottom = static_cast<std::int32_t>(std::ceil(std::clamp(b.bottom, 0.F, static_cast<float>(dims.height))));
            if (right <= left || bottom <= top) continue;
            if (style == Style::point) {
                const auto cx = left + (right - left) / 2, cy = top + (bottom - top) / 2;
                const auto rl = std::clamp(cx - 3, 0, dims.width);
                const auto rt = std::clamp(cy - 3, 0, dims.height);
                const auto rr = std::clamp(cx + 4, 0, dims.width);
                const auto rb = std::clamp(cy + 4, 0, dims.height);
                if (rr > rl && rb > rt) dirty.push_back({rl, rt, rr, rb});
            } else {
                const auto h_stroke = (std::min)(2, bottom - top);
                const auto v_stroke = (std::min)(2, right - left);
                dirty.push_back({left, top, right, top + h_stroke});
                if (bottom - h_stroke > top) dirty.push_back({left, bottom - h_stroke, right, bottom});
                dirty.push_back({left, top, left + v_stroke, bottom});
                if (right - v_stroke > left) dirty.push_back({right - v_stroke, top, right, bottom});
            }
        }
    }
};
WindowsOverlay::WindowsOverlay() : impl_(std::make_unique<Impl>()) {
    WNDCLASSW wc{};
    wc.lpfnWndProc = procedure; wc.hInstance = GetModuleHandleW(nullptr); wc.lpszClassName = overlay_class;
    if (!RegisterClassW(&wc) && GetLastError() != ERROR_CLASS_ALREADY_EXISTS) check(false, "RegisterClassW");
    impl_->window = CreateWindowExW(WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
        overlay_class, L"PUBG Vision mock overlay", WS_POPUP, 0, 0, 1, 1, nullptr, nullptr, wc.hInstance, nullptr);
    check(impl_->window != nullptr, "CreateWindowExW overlay");
    // Require capture exclusion instead of silently feeding the drawn boxes back to the model.
    check(SetWindowDisplayAffinity(impl_->window, WDA_EXCLUDEFROMCAPTURE) != FALSE,
          "SetWindowDisplayAffinity; live overlay requires Windows 10 2004+ with DWM");
    DWORD affinity{};
    check(GetWindowDisplayAffinity(impl_->window, &affinity) != FALSE && affinity == WDA_EXCLUDEFROMCAPTURE,
          "GetWindowDisplayAffinity");
    impl_->dc = CreateCompatibleDC(nullptr);
    check(impl_->dc != nullptr, "CreateCompatibleDC");
}
WindowsOverlay::~WindowsOverlay() = default;
void WindowsOverlay::show(const inference::DetectionResult& result, Style style) {
    if (result.detections.empty()) { hide(); return; }
    const core::Size size{result.roi.width, result.roi.height};
    impl_->resize(size);
    impl_->clear_dirty();
    const auto bytes = static_cast<std::size_t>(size.width) * size.height * 4U;
    rasterize_into(size, result.detections,
                   std::span<std::uint8_t>(static_cast<std::uint8_t*>(impl_->bits), bytes),
                   style, false);
    impl_->record_dirty(size, result.detections, style);
    POINT position{result.roi.left, result.roi.top}, origin{};
    SIZE dimensions{size.width, size.height};
    BLENDFUNCTION blend{AC_SRC_OVER, 0, 255, AC_SRC_ALPHA};
    check(UpdateLayeredWindow(impl_->window, nullptr, &position, &dimensions, impl_->dc,
        &origin, 0, &blend, ULW_ALPHA) != FALSE, "UpdateLayeredWindow");
    if (!impl_->visible) {
        check(SetWindowPos(impl_->window, HWND_TOPMOST, 0, 0, 0, 0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW) != FALSE, "SetWindowPos overlay");
        impl_->visible = true;
    }
}
void WindowsOverlay::hide() noexcept {
    if (!impl_->visible) return;
    ShowWindow(impl_->window, SW_HIDE);
    impl_->visible = false;
}
} // namespace pubg_vision::render
