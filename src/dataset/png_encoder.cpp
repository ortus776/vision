#include "dataset/png_encoder.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>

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

std::uint32_t crc_update(std::uint32_t crc, std::span<const std::uint8_t> bytes) {
    // PNG uses IEEE CRC32, not the CRC32C polynomial in SSE4.2's CRC instruction.
    // Eight independent table lookups avoid a dependency chain for every byte.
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

void adler32_update(std::uint32_t& a, std::uint32_t& b, std::span<const std::uint8_t> bytes) noexcept {
    // Bound the block length so b cannot overflow before reduction modulo 65521.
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
                for (std::size_t i = 0; i < bytes; i += 4U) {
                    dst_start[i] = src[i + 2U];
                    dst_start[i + 1U] = src[i + 1U];
                    dst_start[i + 2U] = src[i];
                    dst_start[i + 3U] = src[i + 3U];
                }
                adler32_update(adler_a, adler_b, {dst_start, bytes});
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
