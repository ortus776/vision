#pragma once
#include "inference/model.hpp"
#include "core/frame.hpp"
#include <span>

namespace pubg_vision::render {
enum class Style { box, point };
// Transparent premultiplied BGRA surface; detections are local to the ROI.
// If dirty_out is provided, appends pixel rectangles touched by rasterization for incremental clearing.
void rasterize_into(core::Size size, std::span<const inference::Detection> detections,
                    std::span<std::uint8_t> pixels, Style style = Style::box, bool clear = true,
                    std::vector<core::Rect>* dirty_out = nullptr);
[[nodiscard]] std::vector<std::uint8_t> rasterize(core::Size size,
    std::span<const inference::Detection> detections, Style style = Style::box);
void composite(core::Frame& frame, std::span<const std::uint8_t> surface);
} // namespace pubg_vision::render
