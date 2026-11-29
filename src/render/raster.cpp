#include "render/raster.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace pubg_vision::render {
void rasterize_into(core::Size size, std::span<const inference::Detection> detections,
                    std::span<std::uint8_t> pixels, Style style, bool clear,
                    std::vector<core::Rect>* dirty_out) {
    if (!size.valid() || static_cast<std::uint64_t>(size.width) * size.height > 16U * 1024U * 1024U)
        throw std::invalid_argument("invalid or excessive raster dimensions");
    const auto required = static_cast<std::size_t>(size.width) * size.height * 4U;
    if (pixels.size() != required)
        throw std::invalid_argument("raster target buffer size does not match dimensions");
    if (clear) std::memset(pixels.data(), 0, required);
    if (dirty_out) dirty_out->clear();
    const auto paint = [&](std::int32_t x, std::int32_t y) {
        if (x < 0 || y < 0 || x >= size.width || y >= size.height) return;
        const auto offset = (static_cast<std::size_t>(y) * size.width + x) * 4U;
        pixels[offset + 1] = 255; pixels[offset + 3] = 255;
    };
    for (const auto& d : detections) {
        const auto b = d.box;
        if (!std::isfinite(b.left) || !std::isfinite(b.top) || !std::isfinite(b.right) ||
            !std::isfinite(b.bottom) || b.right <= b.left || b.bottom <= b.top) continue;
        const auto left = static_cast<std::int32_t>(std::floor(std::clamp(b.left, 0.F, static_cast<float>(size.width))));
        const auto top = static_cast<std::int32_t>(std::floor(std::clamp(b.top, 0.F, static_cast<float>(size.height))));
        const auto right = static_cast<std::int32_t>(std::ceil(std::clamp(b.right, 0.F, static_cast<float>(size.width))));
        const auto bottom = static_cast<std::int32_t>(std::ceil(std::clamp(b.bottom, 0.F, static_cast<float>(size.height))));
        if (right <= left || bottom <= top) continue;
        if (style == Style::point) {
            const auto cx = left + (right - left) / 2, cy = top + (bottom - top) / 2;
            for (std::int32_t y = -3; y <= 3; ++y)
                for (std::int32_t x = -3; x <= 3; ++x) if (x*x + y*y <= 9) paint(cx + x, cy + y);
            if (dirty_out) {
                const auto rl = std::clamp(cx - 3, 0, size.width);
                const auto rt = std::clamp(cy - 3, 0, size.height);
                const auto rr = std::clamp(cx + 4, 0, size.width);
                const auto rb = std::clamp(cy + 4, 0, size.height);
                if (rr > rl && rb > rt) dirty_out->push_back({rl, rt, rr - rl, rb - rt});
            }
        } else {
            const auto h_stroke = (std::min)(2, bottom - top);
            const auto v_stroke = (std::min)(2, right - left);
            for (auto x = left; x < right; ++x)
                for (std::int32_t stroke = 0; stroke < h_stroke; ++stroke) {
                    paint(x, top + stroke); paint(x, bottom - 1 - stroke);
                }
            for (auto y = top; y < bottom; ++y)
                for (std::int32_t stroke = 0; stroke < v_stroke; ++stroke) {
                    paint(left + stroke, y); paint(right - 1 - stroke, y);
                }
            if (dirty_out) {
                dirty_out->push_back({left, top, right - left, h_stroke});
                if (bottom - h_stroke > top) dirty_out->push_back({left, bottom - h_stroke, right - left, h_stroke});
                dirty_out->push_back({left, top, v_stroke, bottom - top});
                if (right - v_stroke > left) dirty_out->push_back({right - v_stroke, top, v_stroke, bottom - top});
            }
        }
    }
}
std::vector<std::uint8_t> rasterize(core::Size size, std::span<const inference::Detection> detections, Style style) {
    if (!size.valid() || static_cast<std::uint64_t>(size.width) * size.height > 16U * 1024U * 1024U)
        throw std::invalid_argument("invalid or excessive raster dimensions");
    std::vector<std::uint8_t> pixels(static_cast<std::size_t>(size.width) * size.height * 4U, 0);
    rasterize_into(size, detections, pixels, style, false);
    return pixels;
}
void composite(core::Frame& frame, std::span<const std::uint8_t> surface) {
    if (!frame.size.valid() || frame.pixels.size() != static_cast<std::uint64_t>(frame.size.width) * frame.size.height * 4U ||
        frame.pixels.size() != surface.size()) throw std::invalid_argument("surface dimensions do not match frame");
    for (std::size_t i = 0; i < surface.size(); i += 4U)
        if (surface[i + 3] != 0) std::copy_n(surface.begin() + static_cast<std::ptrdiff_t>(i), 4, frame.pixels.begin() + static_cast<std::ptrdiff_t>(i));
}
} // namespace pubg_vision::render
