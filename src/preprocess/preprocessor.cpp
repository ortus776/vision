#include "preprocess/preprocessor.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace pubg_vision::preprocess {
namespace {
void fill_letterbox_padding(float* tensor, core::Size input, core::Size resized,
                            std::int32_t left, std::int32_t top, float pad_value) noexcept {
    const auto width = static_cast<std::size_t>(input.width);
    const auto height = static_cast<std::size_t>(input.height);
    const auto plane = width * height;
    const auto top_u = static_cast<std::size_t>(top);
    const auto bottom_start = top_u + static_cast<std::size_t>(resized.height);
    const auto left_u = static_cast<std::size_t>(left);
    const auto right_start = left_u + static_cast<std::size_t>(resized.width);
    const bool has_top = top_u > 0;
    const bool has_bottom = bottom_start < height;
    const bool has_left = left_u > 0;
    const bool has_right = right_start < width;
    if (!has_top && !has_bottom && !has_left && !has_right) return;

    for (std::size_t c = 0; c < 3; ++c) {
        float* channel = tensor + c * plane;
        if (has_top) std::fill(channel, channel + top_u * width, pad_value);
        if (has_bottom) std::fill(channel + bottom_start * width, channel + plane, pad_value);
        if (has_left || has_right) {
            for (std::size_t y = top_u; y < bottom_start; ++y) {
                float* row = channel + y * width;
                if (has_left) std::fill(row, row + left_u, pad_value);
                if (has_right) std::fill(row + right_start, row + width, pad_value);
            }
        }
    }
}
} // namespace

void prepare(const core::Frame& frame, const inference::ModelSpec& spec,
             inference::PreparedInput& output) {
    spec.validate();
    if (!frame.size.valid()) throw std::invalid_argument("invalid frame dimensions");
    const auto pixels = static_cast<std::uint64_t>(frame.size.width) * frame.size.height;
    if (pixels > 16U * 1024U * 1024U || frame.pixels.size() != pixels * 4U)
        throw std::invalid_argument("frame must contain a bounded packed BGRA buffer");
    const auto input = spec.input_size;
    const double ratio = std::min(static_cast<double>(input.width) / frame.size.width,
                                  static_cast<double>(input.height) / frame.size.height);
    const core::Size resized{
        std::clamp(static_cast<std::int32_t>(std::lround(frame.size.width * ratio)), 1, input.width),
        std::clamp(static_cast<std::int32_t>(std::lround(frame.size.height * ratio)), 1, input.height)};
    const auto left = (input.width - resized.width) / 2;
    const auto top = (input.height - resized.height) / 2;
    output.transform = {frame.size, input, resized, left, top,
        static_cast<float>(resized.width) / static_cast<float>(frame.size.width),
        static_cast<float>(resized.height) / static_cast<float>(frame.size.height)};
    output.shape = {1, 3, input.height, input.width};

    const auto in_w = static_cast<std::size_t>(input.width);
    const auto plane = in_w * static_cast<std::size_t>(input.height);
    output.tensor.resize(plane * 3U);

    constexpr float inv255 = 1.0F / 255.0F;
    const float pad_value = static_cast<float>(spec.padding_value) * inv255;
    fill_letterbox_padding(output.tensor.data(), input, resized, left, top, pad_value);

    const auto src_w = static_cast<std::size_t>(frame.size.width);
    const auto src_stride = src_w * 4U;
    const auto* src_base = frame.pixels.data();
    float* const dst_r_base = output.tensor.data() + static_cast<std::size_t>(left);
    float* const dst_g_base = dst_r_base + plane;
    float* const dst_b_base = dst_g_base + plane;

    // Fast path: 1:1 copy + BGRA->RGB planar deinterleave + normalize (no bilinear interpolation).
    if (frame.size.width == resized.width && frame.size.height == resized.height) {
        const auto w = static_cast<std::size_t>(resized.width);
#if defined(__AVX2__)
        const __m256i mask_ff = _mm256_set1_epi32(0xFF);
        const __m256 v_inv255 = _mm256_set1_ps(inv255);
#endif
        for (std::int32_t y = 0; y < resized.height; ++y) {
            const auto* src_row = src_base + static_cast<std::size_t>(y) * src_stride;
            const auto dst_row_off = static_cast<std::size_t>(y + top) * in_w;
            float* dst_r = dst_r_base + dst_row_off;
            float* dst_g = dst_g_base + dst_row_off;
            float* dst_b = dst_b_base + dst_row_off;
            std::size_t x = 0;
#if defined(__AVX2__)
            for (; x + 8U <= w; x += 8U) {
                const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_row + x * 4U));
                const __m256i vb = _mm256_and_si256(v, mask_ff);
                const __m256i vg = _mm256_and_si256(_mm256_srli_epi32(v, 8), mask_ff);
                const __m256i vr = _mm256_and_si256(_mm256_srli_epi32(v, 16), mask_ff);
                _mm256_storeu_ps(dst_b + x, _mm256_mul_ps(_mm256_cvtepi32_ps(vb), v_inv255));
                _mm256_storeu_ps(dst_g + x, _mm256_mul_ps(_mm256_cvtepi32_ps(vg), v_inv255));
                _mm256_storeu_ps(dst_r + x, _mm256_mul_ps(_mm256_cvtepi32_ps(vr), v_inv255));
            }
#endif
            for (; x < w; ++x) {
                const auto off = x * 4U;
                dst_b[x] = static_cast<float>(src_row[off]) * inv255;
                dst_g[x] = static_cast<float>(src_row[off + 1U]) * inv255;
                dst_r[x] = static_cast<float>(src_row[off + 2U]) * inv255;
            }
        }
        return;
    }

    // Cache horizontal bilinear sampling map across frames of identical geometry.
    auto& cache = output.resize_cache;
    if (cache.source_size.width != frame.size.width || cache.source_size.height != frame.size.height ||
        cache.resized_size.width != resized.width || cache.resized_size.height != resized.height) {
        const auto rw = static_cast<std::size_t>(resized.width);
        cache.x0_offset.resize(rw);
        cache.x1_offset.resize(rw);
        cache.wx.resize(rw);
        const double scale_x = static_cast<double>(frame.size.width) / static_cast<double>(resized.width);
        const double max_x = static_cast<double>(frame.size.width - 1);
        for (std::int32_t x = 0; x < resized.width; ++x) {
            const double sx = std::clamp((x + 0.5) * scale_x - 0.5, 0.0, max_x);
            const auto x0 = static_cast<std::int32_t>(sx);
            const auto x1 = (std::min)(x0 + 1, frame.size.width - 1);
            cache.x0_offset[static_cast<std::size_t>(x)] = static_cast<std::size_t>(x0) * 4U;
            cache.x1_offset[static_cast<std::size_t>(x)] = static_cast<std::size_t>(x1) * 4U;
            cache.wx[static_cast<std::size_t>(x)] = static_cast<float>(sx - x0);
        }
        cache.source_size = frame.size;
        cache.resized_size = resized;
    }

    const auto* x0_offsets = cache.x0_offset.data();
    const auto* x1_offsets = cache.x1_offset.data();
    const auto* wx_table = cache.wx.data();
    const auto rw = static_cast<std::size_t>(resized.width);
    const double scale_y = static_cast<double>(frame.size.height) / static_cast<double>(resized.height);
    const double max_y = static_cast<double>(frame.size.height - 1);

    for (std::int32_t y = 0; y < resized.height; ++y) {
        const double sy = std::clamp((y + 0.5) * scale_y - 0.5, 0.0, max_y);
        const auto y0 = static_cast<std::int32_t>(sy);
        const auto y1 = (std::min)(y0 + 1, frame.size.height - 1);
        const float wy = static_cast<float>(sy - y0);
        const float wy0 = (1.0F - wy) * inv255;
        const float wy1 = wy * inv255;

        const auto* row0 = src_base + static_cast<std::size_t>(y0) * src_stride;
        const auto* row1 = src_base + static_cast<std::size_t>(y1) * src_stride;
        const auto dst_row_off = static_cast<std::size_t>(y + top) * in_w;
        float* dst_r = dst_r_base + dst_row_off;
        float* dst_g = dst_g_base + dst_row_off;
        float* dst_b = dst_b_base + dst_row_off;

        std::size_t x = 0;
#if defined(__AVX2__)
        const __m128 v_wy0 = _mm_set1_ps(wy0);
        const __m128 v_wy1 = _mm_set1_ps(wy1);
        const auto load_bgra = [](const std::uint8_t* ptr) noexcept -> __m128 {
            std::uint32_t px{};
            std::memcpy(&px, ptr, sizeof(px));
            return _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(px))));
        };
        const auto interp_pixel = [&](std::size_t idx) noexcept -> __m128 {
            const auto o0 = x0_offsets[idx];
            const auto o1 = x1_offsets[idx];
            const float wx1 = wx_table[idx];
            const __m128 v_wx1 = _mm_set1_ps(wx1);
            const __m128 v_wx0 = _mm_set1_ps(1.0F - wx1);
            const __m128 top_px = _mm_fmadd_ps(load_bgra(row0 + o1), v_wx1, _mm_mul_ps(load_bgra(row0 + o0), v_wx0));
            const __m128 bot_px = _mm_fmadd_ps(load_bgra(row1 + o1), v_wx1, _mm_mul_ps(load_bgra(row1 + o0), v_wx0));
            return _mm_fmadd_ps(bot_px, v_wy1, _mm_mul_ps(top_px, v_wy0));
        };
        // Process 4 pixels at once: compute all 4 BGRA channels via FMA, then transpose to planar stores.
        for (; x + 4U <= rw; x += 4U) {
            __m128 p0 = interp_pixel(x);
            __m128 p1 = interp_pixel(x + 1U);
            __m128 p2 = interp_pixel(x + 2U);
            __m128 p3 = interp_pixel(x + 3U);
            _MM_TRANSPOSE4_PS(p0, p1, p2, p3);
            _mm_storeu_ps(dst_b + x, p0);
            _mm_storeu_ps(dst_g + x, p1);
            _mm_storeu_ps(dst_r + x, p2);
        }
#endif
        for (; x < rw; ++x) {
            const auto o0 = x0_offsets[x];
            const auto o1 = x1_offsets[x];
            const float wx1 = wx_table[x];
            const float wx0 = 1.0F - wx1;

            const float b0 = static_cast<float>(row0[o0]) * wx0 + static_cast<float>(row0[o1]) * wx1;
            const float b1 = static_cast<float>(row1[o0]) * wx0 + static_cast<float>(row1[o1]) * wx1;
            dst_b[x] = b0 * wy0 + b1 * wy1;

            const float g0 = static_cast<float>(row0[o0 + 1U]) * wx0 + static_cast<float>(row0[o1 + 1U]) * wx1;
            const float g1 = static_cast<float>(row1[o0 + 1U]) * wx0 + static_cast<float>(row1[o1 + 1U]) * wx1;
            dst_g[x] = g0 * wy0 + g1 * wy1;

            const float r0 = static_cast<float>(row0[o0 + 2U]) * wx0 + static_cast<float>(row0[o1 + 2U]) * wx1;
            const float r1 = static_cast<float>(row1[o0 + 2U]) * wx0 + static_cast<float>(row1[o1 + 2U]) * wx1;
            dst_r[x] = r0 * wy0 + r1 * wy1;
        }
    }
}
} // namespace pubg_vision::preprocess
