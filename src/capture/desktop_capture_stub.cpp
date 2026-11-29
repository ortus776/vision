#include "capture/desktop_capture.hpp"

#include <stdexcept>

namespace pubg_vision::capture {

void list_windows() {
    throw std::runtime_error("window selection is available only on Windows");
}

void capture_once(const config::AppConfig&, const core::Logger&) {
    throw std::runtime_error("desktop capture is available only on Windows");
}

struct DesktopCapture::Impl {};
DesktopCapture::DesktopCapture(bool, bool, bool) : impl_(std::make_unique<Impl>()) {}
DesktopCapture::~DesktopCapture() = default;
bool DesktopCapture::prepare(std::uintptr_t, core::Size, std::uint32_t) {
    throw std::runtime_error("desktop capture is available only on Windows");
}
void DesktopCapture::set_minimum_present_qpc(std::int64_t) noexcept {}
void DesktopCapture::reset() {}
CaptureStats DesktopCapture::stats() const { return {}; }
CaptureTimings DesktopCapture::last_timings() const { return {}; }
std::optional<core::Frame> DesktopCapture::next(std::uint32_t, std::vector<std::uint8_t>*) {
    throw std::runtime_error("desktop capture is available only on Windows");
}
void encode_png(const std::filesystem::path&, core::Size, const std::vector<std::uint8_t>&) {
    throw std::runtime_error("PNG encoding is available only on Windows");
}
void encode_png_no_filter(const std::filesystem::path&, core::Size, const std::vector<std::uint8_t>&) {
    throw std::runtime_error("PNG encoding is available only on Windows");
}
core::Frame load_png(const std::filesystem::path&) {
    throw std::runtime_error("PNG decoding is available only on Windows");
}

} // namespace pubg_vision::capture
