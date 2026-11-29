#include "dataset/png_encoder.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>
#if defined(__AVX2__) || defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace pubg_vision::dataset {
namespace {
constexpr auto crc_table = [] {
    std::array<std::array<std::uint32_t, 256>, 8> table{};
    for (std::uint32_t i = 0; i < 256; ++i) {
        auto value = i;
        for (int bit = 0; bit < 8; ++bit)
            value = (value >> 1) ^ ((value & 1) ? 0xedb88320U : 0U);
        table[0][i] = value;
    }
    for (std::size_t slice = 1; slice < table.size(); ++slice)
        for (std::size_t i = 0; i < 256; ++i) {
            const auto previous = table[slice - 1][i];
            table[slice][i] = table[0][previous & 255U] ^ (previous >> 8);
        }
    return table;
}();

std::uint32_t crc_update_slice8(std::uint32_t crc, std::span<const std::uint8_t> bytes) noexcept {
    // Fallback: eight independent table lookups avoid a per-byte dependency chain.
    if constexpr (std::endian::native == std::endian::little) {
        while (bytes.size() >= 8) {
            std::uint64_t word{};
            std::memcpy(&word, bytes.data(), sizeof(word));
            word ^= crc;
            crc = crc_table[7][word & 255U] ^ crc_table[6][(word >> 8) & 255U] ^
                  crc_table[5][(word >> 16) & 255U] ^ crc_table[4][(word >> 24) & 255U] ^
                  crc_table[3][(word >> 32) & 255U] ^ crc_table[2][(word >> 40) & 255U] ^
                  crc_table[1][(word >> 48) & 255U] ^ crc_table[0][word >> 56];
            bytes = bytes.subspan(8);
        }
    }
    for (const auto byte : bytes) crc = crc_table[0][(crc ^ byte) & 255U] ^ (crc >> 8);
    return crc;
}

#if defined(__AVX2__)
bool cpu_has_pclmulqdq() noexcept {
    static const bool supported = [] {
        int info[4]{};
#ifdef _MSC_VER
        __cpuid(info, 1);
#else
        __cpuid(1, info[0], info[1], info[2], info[3]);
#endif
        return (info[2] & (1 << 1)) != 0;
    }();
    return supported;
}

// Hardware-accelerated reflected IEEE 802.3 CRC32 using 4-way PCLMULQDQ folding
// and Barrett reduction (Intel "Fast CRC Computation for Generic Polynomials").
std::uint32_t crc_update_pclmul(std::uint32_t crc, std::span<const std::uint8_t> bytes) noexcept {
    const auto* ptr = bytes.data();
    std::size_t n = bytes.size();
    if (n < 64U) return crc_update_slice8(crc, bytes);

    const __m128i k1k2 = _mm_set_epi64x(0x1c6e41596LL, 0x154442bd4LL);
    const __m128i k3k4 = _mm_set_epi64x(0x0ccaa009eLL, 0x1751997d0LL);
    const __m128i k5k6 = _mm_set_epi64x(0x163cd6124LL, 0x0ccaa009eLL);
    const __m128i poly_mu = _mm_set_epi64x(0x1f7011641LL, 0x1db710641LL);
    const __m128i mask32 = _mm_set_epi32(0, 0, 0, -1);

    const auto fold = [](__m128i v, __m128i k, __m128i next) noexcept {
        return _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(v, k, 0x00),
                                           _mm_clmulepi64_si128(v, k, 0x11)), next);
    };

    __m128i x0 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr)),
                               _mm_cvtsi32_si128(static_cast<int>(crc)));
    __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr + 16));
    __m128i x2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr + 32));
    __m128i x3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr + 48));
    ptr += 64;
    n -= 64;

    while (n >= 64U) {
        x0 = fold(x0, k1k2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr)));
        x1 = fold(x1, k1k2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr + 16)));
        x2 = fold(x2, k1k2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr + 32)));
        x3 = fold(x3, k1k2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr + 48)));
        ptr += 64;
        n -= 64;
    }

    // Fold 4 lanes -> 1 lane (128-bit steps).
    x1 = fold(x0, k3k4, x1);
    x2 = fold(x1, k3k4, x2);
    __m128i x = fold(x2, k3k4, x3);

    while (n >= 16U) {
        x = fold(x, k3k4, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr)));
        ptr += 16;
        n -= 16;
    }

    // Fold 128 bits -> 64 bits -> 32-bit Barrett reduction.
    const __m128i t = _mm_xor_si128(_mm_clmulepi64_si128(x, k3k4, 0x10), _mm_srli_si128(x, 8));
    const __m128i u = _mm_xor_si128(_mm_clmulepi64_si128(_mm_and_si128(t, mask32), k5k6, 0x10),
                                    _mm_srli_si128(t, 4));
    const __m128i q = _mm_and_si128(_mm_clmulepi64_si128(_mm_and_si128(u, mask32), poly_mu, 0x10), mask32);
    const __m128i r = _mm_xor_si128(_mm_clmulepi64_si128(q, poly_mu, 0x00), u);
    const auto reduced = static_cast<std::uint32_t>(_mm_extract_epi32(r, 1));
    return n > 0 ? crc_update_slice8(reduced, {ptr, n}) : reduced;
}
#endif

std::uint32_t crc_update(std::uint32_t crc, std::span<const std::uint8_t> bytes) noexcept {
#if defined(__AVX2__)
    if (bytes.size() >= 64U && cpu_has_pclmulqdq()) return crc_update_pclmul(crc, bytes);
#endif
    return crc_update_slice8(crc, bytes);
}

void adler32_update_scalar(std::uint32_t& a, std::uint32_t& b, std::span<const std::uint8_t> bytes) noexcept {
    while (!bytes.empty()) {
        const auto length = std::min<std::size_t>(5552, bytes.size());
        const auto* ptr = bytes.data();
        for (std::size_t i = 0; i < length; ++i) {
            a += ptr[i];
            b += a;
        }
        a %= 65521U;
        b %= 65521U;
        bytes = bytes.subspan(length);
    }
}

#if defined(__AVX2__)
std::uint32_t hsum_epi32(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2)));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1)));
    return static_cast<std::uint32_t>(_mm_cvtsi128_si32(sum));
}

// Fused AVX2 BGRA->RGBA shuffle (VPSHUFB) + 32-byte/iter Adler-32 (VPSADBW + VPMADDUBSW).
// Keeps RGBA pixels hot in YMM registers with zero reload for Adler-32.
void swap_bgra_to_rgba_and_adler32(const std::uint8_t* src, std::uint8_t* dst, std::size_t bytes,
                                   std::uint32_t& a, std::uint32_t& b) noexcept {
    const __m256i shuffle_mask = _mm256_setr_epi8(
        2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
        2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i weights = _mm256_setr_epi8(
        32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
        16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1);
    const __m256i ones16 = _mm256_set1_epi16(1);

    std::size_t pos = 0;
    // Cap each block at 3840 bytes (120 * 32) so 32-bit lane accumulators never overflow.
    while (pos + 32U <= bytes) {
        const std::size_t chunk_bytes = std::min<std::size_t>(3840U, (bytes - pos) & ~std::size_t{31U});
        __m256i vs1 = _mm256_setr_epi32(static_cast<int>(a), 0, 0, 0, 0, 0, 0, 0);
        __m256i vs2 = _mm256_setr_epi32(static_cast<int>(b), 0, 0, 0, 0, 0, 0, 0);
        __m256i vs1_0 = zero;

        const std::size_t end = pos + chunk_bytes;
        for (; pos < end; pos += 32U) {
            const __m256i bgra = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + pos));
            const __m256i rgba = _mm256_shuffle_epi8(bgra, shuffle_mask);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + pos), rgba);

            vs1_0 = _mm256_add_epi32(vs1_0, vs1);
            vs1 = _mm256_add_epi32(vs1, _mm256_sad_epu8(rgba, zero));
            const __m256i prod16 = _mm256_maddubs_epi16(rgba, weights);
            vs2 = _mm256_add_epi32(vs2, _mm256_madd_epi16(prod16, ones16));
        }

        vs2 = _mm256_add_epi32(vs2, _mm256_slli_epi32(vs1_0, 5));
        a = hsum_epi32(vs1) % 65521U;
        b = hsum_epi32(vs2) % 65521U;
    }

    if (pos < bytes) {
        for (std::size_t i = pos; i < bytes; i += 4U) {
            dst[i] = src[i + 2U];
            dst[i + 1U] = src[i + 1U];
            dst[i + 2U] = src[i];
            dst[i + 3U] = src[i + 3U];
        }
        adler32_update_scalar(a, b, {dst + pos, bytes - pos});
    }
}
#endif

void adler32_update(std::uint32_t& a, std::uint32_t& b, std::span<const std::uint8_t> bytes) noexcept {
    adler32_update_scalar(a, b, bytes);
}

void write_be32(std::uint8_t*& cursor, std::uint32_t value) noexcept {
    cursor[0] = static_cast<std::uint8_t>(value >> 24);
    cursor[1] = static_cast<std::uint8_t>(value >> 16);
    cursor[2] = static_cast<std::uint8_t>(value >> 8);
    cursor[3] = static_cast<std::uint8_t>(value);
    cursor += 4;
}
} // namespace

void encode_png_stored(const std::filesystem::path& path, core::Size size,
                       const std::vector<std::uint8_t>& pixels) {
    if (size.width <= 0 || size.height <= 0) throw std::invalid_argument("invalid PNG dimensions");
    const auto row_bytes = static_cast<std::uint64_t>(size.width) * 4;
    const auto raw_size = (row_bytes + 1) * static_cast<std::uint64_t>(size.height);
    if (pixels.size() != row_bytes * static_cast<std::uint64_t>(size.height) ||
        raw_size > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) ||
        raw_size > std::numeric_limits<std::size_t>::max())
        throw std::invalid_argument("PNG buffer size mismatch or image exceeds encoder limits");
    const auto block_count = (raw_size + 65534) / 65535;
    const auto idat_size = raw_size + block_count * 5 + 6;
    if (idat_size > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()))
        throw std::invalid_argument("PNG IDAT exceeds the standard's chunk length limit");

    // Single reusable output buffer eliminates per-frame allocations and the intermediate raw copy.
    // Layout: 8 (sig) + 25 (IHDR) + 8 (IDAT hdr) + idat_size + 4 (IDAT crc) + 12 (IEND) = 57 + idat_size.
    const auto total_size = static_cast<std::size_t>(57 + idat_size);
    thread_local std::vector<std::uint8_t> output;
    if (output.size() < total_size) output.resize(total_size);
    auto* cursor = output.data();

    constexpr std::array<std::uint8_t, 8> signature{137,80,78,71,13,10,26,10};
    std::memcpy(cursor, signature.data(), signature.size());
    cursor += signature.size();

    // IHDR chunk.
    write_be32(cursor, 13U);
    auto* const ihdr_type_start = cursor;
    cursor[0] = 'I'; cursor[1] = 'H'; cursor[2] = 'D'; cursor[3] = 'R'; cursor += 4;
    write_be32(cursor, static_cast<std::uint32_t>(size.width));
    write_be32(cursor, static_cast<std::uint32_t>(size.height));
    cursor[0] = 8; cursor[1] = 6; cursor[2] = 0; cursor[3] = 0; cursor[4] = 0; // 8-bit RGBA, non-interlaced.
    cursor += 5;
    write_be32(cursor, crc_update(0xffffffffU, {ihdr_type_start, 17U}) ^ 0xffffffffU);

    // IDAT chunk header + zlib header.
    write_be32(cursor, static_cast<std::uint32_t>(idat_size));
    auto* const idat_type_start = cursor;
    cursor[0] = 'I'; cursor[1] = 'D'; cursor[2] = 'A'; cursor[3] = 'T'; cursor += 4;
    cursor[0] = 0x78; cursor[1] = 0x01; cursor += 2;

    // Stream filter byte 0 + BGRA->RGBA pixels directly into stored DEFLATE blocks
    // while computing Adler32 incrementally in L1 cache.
    std::uint64_t raw_remaining = raw_size;
    std::uint16_t block_left = 0;
    std::uint32_t adler_a = 1, adler_b = 0;
    const auto ensure_block = [&] {
        if (block_left != 0) return;
        const auto length = static_cast<std::uint16_t>(std::min<std::uint64_t>(raw_remaining, 65535U));
        const auto inverse = static_cast<std::uint16_t>(~length);
        cursor[0] = static_cast<std::uint8_t>(raw_remaining == length ? 1U : 0U); // BFINAL, BTYPE=00.
        cursor[1] = static_cast<std::uint8_t>(length);
        cursor[2] = static_cast<std::uint8_t>(length >> 8);
        cursor[3] = static_cast<std::uint8_t>(inverse);
        cursor[4] = static_cast<std::uint8_t>(inverse >> 8);
        cursor += 5;
        block_left = length;
    };

    const auto stride = static_cast<std::size_t>(row_bytes);
    for (std::int32_t y = 0; y < size.height; ++y) {
        ensure_block();
        *cursor++ = 0;
        adler_b = (adler_b + adler_a) % 65521U; // Filter byte 0 contributes 0 to a and a to b.
        --block_left;
        --raw_remaining;

        const auto* input = pixels.data() + static_cast<std::size_t>(y) * stride;
        std::size_t col = 0;
        while (col < stride) {
            ensure_block();
            if ((col & 3U) == 0 && block_left >= 4U) {
                const auto whole_pixels = std::min<std::size_t>((stride - col) >> 2U, static_cast<std::size_t>(block_left) >> 2U);
                const auto bytes = whole_pixels << 2U;
                auto* const dst_start = cursor;
                const auto* src = input + col;
#if defined(__AVX2__)
                swap_bgra_to_rgba_and_adler32(src, dst_start, bytes, adler_a, adler_b);
#else
                for (std::size_t i = 0; i < bytes; i += 4U) {
                    dst_start[i] = src[i + 2U];
                    dst_start[i + 1U] = src[i + 1U];
                    dst_start[i + 2U] = src[i];
                    dst_start[i + 3U] = src[i + 3U];
                }
                adler32_update(adler_a, adler_b, {dst_start, bytes});
#endif
                cursor += bytes;
                col += bytes;
                block_left = static_cast<std::uint16_t>(block_left - bytes);
                raw_remaining -= bytes;
            } else {
                const auto px = col & ~std::size_t{3U};
                const std::array<std::uint8_t, 4> rgba{input[px + 2U], input[px + 1U], input[px], input[px + 3U]};
                const auto sub = col & 3U;
                const auto take = std::min<std::size_t>(4U - sub, block_left);
                std::memcpy(cursor, rgba.data() + sub, take);
                adler32_update(adler_a, adler_b, {cursor, take});
                cursor += take;
                col += take;
                block_left = static_cast<std::uint16_t>(block_left - take);
                raw_remaining -= take;
            }
        }
    }

    write_be32(cursor, (adler_b << 16) | adler_a);
    write_be32(cursor, crc_update(0xffffffffU, {idat_type_start, static_cast<std::size_t>(4U + idat_size)}) ^ 0xffffffffU);

    // IEND chunk (constant bytes + precomputed IEEE CRC32).
    constexpr std::array<std::uint8_t, 12> iend{0,0,0,0,'I','E','N','D',0xae,0x42,0x60,0x82};
    std::memcpy(cursor, iend.data(), iend.size());

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("could not open stored PNG output");
    out.write(reinterpret_cast<const char*>(output.data()), static_cast<std::streamsize>(total_size));
    out.close();
    if (!out) throw std::runtime_error("could not write stored PNG (disk full or unavailable)");
}
} // namespace pubg_vision::dataset
