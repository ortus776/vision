#include "app/live.hpp"
#include "app/inference_model.hpp"
#include "capture/desktop_capture.hpp"
#include "core/filesystem.hpp"
#include "core/json.hpp"
#include "inference/pipeline.hpp"
#include "platform/windows/window_selection.hpp"
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace pubg_vision::app {
namespace {
namespace fs = std::filesystem;
namespace windows = platform::windows;
using Timer = std::chrono::steady_clock;

struct ManifestRecord {
    std::uint64_t frame_id{};
    std::string path;
};

// Strict, zero-COM RFC 8259 JSON object reader for frames.jsonl entries.
class JsonLineReader {
public:
    explicit JsonLineReader(std::string_view input) : text_(input) {}

    ManifestRecord parse_frame_record() {
        skip_ws();
        expect('{');
        std::optional<std::uint64_t> frame_id;
        std::optional<std::string> path;
        skip_ws();
        if (peek() != '}') {
            for (;;) {
                skip_ws();
                const auto key = parse_string();
                skip_ws();
                expect(':');
                skip_ws();
                if (key == "frame_id") {
                    frame_id = parse_frame_id();
                } else if (key == "path") {
                    path = parse_string();
                } else {
                    skip_value(0);
                }
                skip_ws();
                if (peek() == ',') { ++pos_; continue; }
                break;
            }
        }
        expect('}');
        skip_ws();
        if (pos_ != text_.size()) throw std::runtime_error("unexpected trailing characters in JSON record");
        if (!frame_id) throw std::runtime_error("missing frame_id");
        if (!path) throw std::runtime_error("missing path");
        return {*frame_id, std::move(*path)};
    }

private:
    char peek() const { return pos_ < text_.size() ? text_[pos_] : '\0'; }
    void skip_ws() {
        while (pos_ < text_.size() && (text_[pos_] == ' ' || text_[pos_] == '\t' || text_[pos_] == '\r' || text_[pos_] == '\n'))
            ++pos_;
    }
    void expect(char ch) {
        if (pos_ >= text_.size() || text_[pos_] != ch)
            throw std::runtime_error(std::string("expected '") + ch + "' in JSON");
        ++pos_;
    }
    static void append_utf8(std::string& out, std::uint32_t cp) {
        if (cp <= 0x7FU) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFU) {
            out.push_back(static_cast<char>(0xC0U | (cp >> 6)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else if (cp <= 0xFFFFU) {
            out.push_back(static_cast<char>(0xE0U | (cp >> 12)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else if (cp <= 0x10FFFFU) {
            out.push_back(static_cast<char>(0xF0U | (cp >> 18)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 12) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else {
            throw std::runtime_error("invalid Unicode code point in JSON string");
        }
    }
    std::uint16_t parse_hex4() {
        if (pos_ + 4U > text_.size()) throw std::runtime_error("truncated \\u escape in JSON string");
        std::uint16_t value = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = text_[pos_++];
            value <<= 4;
            if (c >= '0' && c <= '9') value |= static_cast<std::uint16_t>(c - '0');
            else if (c >= 'a' && c <= 'f') value |= static_cast<std::uint16_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') value |= static_cast<std::uint16_t>(c - 'A' + 10);
            else throw std::runtime_error("invalid hex digit in \\u escape");
        }
        return value;
    }
    std::string parse_string() {
        expect('"');
        std::string out;
        while (pos_ < text_.size()) {
            const unsigned char c = static_cast<unsigned char>(text_[pos_++]);
            if (c == '"') return out;
            if (c < 0x20U) throw std::runtime_error("unescaped control character in JSON string");
            if (c != '\\') { out.push_back(static_cast<char>(c)); continue; }
            if (pos_ >= text_.size()) throw std::runtime_error("unterminated escape in JSON string");
            const char esc = text_[pos_++];
            switch (esc) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                std::uint32_t cp = parse_hex4();
                if (cp >= 0xD800U && cp <= 0xDBFFU) {
                    if (pos_ + 2U > text_.size() || text_[pos_] != '\\' || text_[pos_ + 1U] != 'u')
                        throw std::runtime_error("unpaired UTF-16 high surrogate in JSON string");
                    pos_ += 2U;
                    const std::uint32_t low = parse_hex4();
                    if (low < 0xDC00U || low > 0xDFFFU)
                        throw std::runtime_error("invalid UTF-16 low surrogate in JSON string");
                    cp = 0x10000U + (((cp - 0xD800U) << 10) | (low - 0xDC00U));
                } else if (cp >= 0xDC00U && cp <= 0xDFFFU) {
                    throw std::runtime_error("unexpected UTF-16 low surrogate in JSON string");
                }
                append_utf8(out, cp);
                break;
            }
            default: throw std::runtime_error("invalid escape sequence in JSON string");
            }
        }
        throw std::runtime_error("unterminated JSON string");
    }
    std::string_view scan_number() {
        const std::size_t start = pos_;
        if (peek() == '-') ++pos_;
        if (peek() == '0') {
            ++pos_;
        } else if (peek() >= '1' && peek() <= '9') {
            while (peek() >= '0' && peek() <= '9') ++pos_;
        } else {
            throw std::runtime_error("invalid JSON number");
        }
        if (peek() == '.') {
            ++pos_;
            if (!(peek() >= '0' && peek() <= '9')) throw std::runtime_error("invalid fractional JSON number");
            while (peek() >= '0' && peek() <= '9') ++pos_;
        }
        if (peek() == 'e' || peek() == 'E') {
            ++pos_;
            if (peek() == '+' || peek() == '-') ++pos_;
            if (!(peek() >= '0' && peek() <= '9')) throw std::runtime_error("invalid JSON exponent");
            while (peek() >= '0' && peek() <= '9') ++pos_;
        }
        return text_.substr(start, pos_ - start);
    }
    std::uint64_t parse_frame_id() {
        const auto token = scan_number();
        double value{};
        const auto parsed = std::from_chars(token.data(), token.data() + token.size(), value);
        if (parsed.ec != std::errc{} || parsed.ptr != token.data() + token.size() ||
            !(value >= 1.0 && value <= 9007199254740991.0 && value == std::floor(value)))
            throw std::runtime_error("invalid frame_id");
        return static_cast<std::uint64_t>(value);
    }
    void skip_literal(std::string_view lit) {
        if (text_.substr(pos_, lit.size()) != lit)
            throw std::runtime_error("invalid JSON literal");
        pos_ += lit.size();
    }
    void skip_value(int depth) {
        if (depth > 32) throw std::runtime_error("JSON nesting depth exceeded");
        skip_ws();
        const char c = peek();
        if (c == '"') { (void)parse_string(); return; }
        if (c == 't') { skip_literal("true"); return; }
        if (c == 'f') { skip_literal("false"); return; }
        if (c == 'n') { skip_literal("null"); return; }
        if (c == '-' || (c >= '0' && c <= '9')) { (void)scan_number(); return; }
        if (c == '[') {
            ++pos_;
            skip_ws();
            if (peek() != ']') {
                for (;;) {
                    skip_value(depth + 1);
                    skip_ws();
                    if (peek() == ',') { ++pos_; continue; }
                    break;
                }
            }
            expect(']');
            return;
        }
        if (c == '{') {
            ++pos_;
            skip_ws();
            if (peek() != '}') {
                for (;;) {
                    skip_ws();
                    (void)parse_string();
                    skip_ws();
                    expect(':');
                    skip_value(depth + 1);
                    skip_ws();
                    if (peek() == ',') { ++pos_; continue; }
                    break;
                }
            }
            expect('}');
            return;
        }
        throw std::runtime_error("unexpected JSON token");
    }

    std::string_view text_;
    std::size_t pos_{};
};
} // namespace

void offline(const config::AppConfig& config, const core::Logger& logger) {
    auto model = make_model(config);
    inference::PreparedInput scratch;
    const auto directory = core::unique_directory(core::native_output_path(config.output),
        "offline_" + std::to_string(core::utc_milliseconds()));
    const auto partial = directory / "detections.jsonl.tmp";
    std::ofstream output(partial, std::ios::binary);
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output << std::setprecision(9);
    auto process = [&](std::uint64_t id, const fs::path& path, const std::string& label) {
        const auto start = Timer::now();
        inference::FramePacket packet{id, capture::load_png(path)};
        const auto decoded = Timer::now();
        const auto result = inference::process(packet, *model, config.inference.postprocess, scratch,
            [&] { return std::chrono::duration_cast<std::chrono::milliseconds>(Timer::now() - start).count(); });
        const auto finish = Timer::now();
        output << "{\"frame_id\":" << id << ",\"path\":" << core::json_string(label)
            << ",\"backend\":" << core::json_string(model->backend_name())
            << ",\"processing_ms\":" << std::chrono::duration<double, std::milli>(finish - start).count()
            << ",\"pipeline_ms\":" << std::chrono::duration<double, std::milli>(finish - decoded).count()
            << ",\"detections\":" << inference::detections_json(result.detections) << "}\n";
    };
    if (!config.image.empty()) {
        process(1, config.image, windows::utf8_from_wide(config.image.filename().wstring()));
    } else {
        const auto root = fs::canonical(core::native_output_path(config.replay));
        std::ifstream manifest(root / "frames.jsonl");
        if (!manifest) throw std::runtime_error("cannot open frames.jsonl");
        std::size_t line_number = 0;
        for (std::string line; std::getline(manifest, line);) {
            ++line_number;
            try {
                const auto record = JsonLineReader(line).parse_frame_record();
                const fs::path name(windows::wide_from_utf8(record.path));
                if (name.empty() || name.has_root_path()) throw std::runtime_error("expected relative image path");
                const auto path = fs::canonical(root / name);
                const auto relative = path.lexically_relative(root);
                if (relative.empty() || *relative.begin() == "..") throw std::runtime_error("image outside session");
                process(record.frame_id, path, windows::utf8_from_wide(name.generic_wstring()));
            } catch (const std::exception& error) {
                throw std::runtime_error("frames.jsonl:" + std::to_string(line_number) + ": " + error.what());
            }
        }
        if (!manifest.eof() || manifest.bad()) throw std::runtime_error("cannot read frames.jsonl");
    }
    output.close();
    const auto final_path = directory / "detections.jsonl";
    core::atomic_rename(partial, final_path);
    logger.write(core::LogLevel::info, windows::utf8_from_wide(final_path.wstring()));
}
} // namespace pubg_vision::app
