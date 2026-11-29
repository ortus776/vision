#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

#include "core/geometry.hpp"
#include "collection/capture_scheduler.hpp"
#include "inference/pipeline.hpp"
#include "render/raster.hpp"

namespace pubg_vision::config {

struct AppConfig {
    core::Size roi{640, 640};
    std::filesystem::path output{"data/raw"};
    std::string window_title;
    std::string backend{"mock"};
    bool verbose{false};
    bool show_help{false};
    bool show_version{false};
    bool capture_once{false};
    bool list_windows{false};
    bool collect{false};
    bool start_active{false};
    std::string collect_variant{"balanced"};
    std::int32_t collect_seconds{}; // 0: stop with F9.
    bool trace_frames{false};
    bool live{false};
    bool inference_demo{false};
    std::filesystem::path image, replay;
    bool synthetic_source{false};
    inference::ModelSpec model;
    inference::PipelineSettings inference;
    render::Style overlay_style{render::Style::box};
    std::uint32_t mock_seed{42};
    std::int32_t demo_frames{10};
    collection::Settings collection;
    std::size_t writer_capacity{16};
};

struct ParseResult {
    AppConfig config;
    std::string error;

    [[nodiscard]] explicit operator bool() const noexcept {
        return error.empty();
    }
};

[[nodiscard]] ParseResult parse_arguments(std::span<const std::string_view> args);
[[nodiscard]] std::string_view help_text() noexcept;

} // namespace pubg_vision::config
