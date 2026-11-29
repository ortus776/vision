#pragma once
#include <charconv>
#include <cstdint>
#include <string>
#include <string_view>

namespace pubg_vision::core {
// Values emitted by this project are strings, integers, booleans and null only.
inline void append_json_string(std::string& out, std::string_view value) {
    constexpr char hex[] = "0123456789abcdef";
    out.push_back('"');
    for (const unsigned char c : value) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(static_cast<char>(c)); }
        else if (c < 0x20) { out += "\\u00"; out.push_back(hex[c >> 4]); out.push_back(hex[c & 15]); }
        else out.push_back(static_cast<char>(c));
    }
    out.push_back('"');
}
inline std::string json_string(std::string_view value) {
    std::string out;
    out.reserve(value.size() + 2U);
    append_json_string(out, value);
    return out;
}
template <typename Int>
inline void append_json_int(std::string& out, Int value) {
    char buffer[32];
    const auto [ptr, ec] = std::to_chars(buffer, buffer + sizeof(buffer), value);
    if (ec == std::errc{}) out.append(buffer, static_cast<std::size_t>(ptr - buffer));
}
} // namespace pubg_vision::core
