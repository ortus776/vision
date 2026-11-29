#include "app/live.hpp"
#include "app/inference_model.hpp"
#include "core/filesystem.hpp"
#include "core/json.hpp"
#include <wincodec.h>
#include <winrt/Windows.Data.Json.h>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>

namespace pubg_vision::app {
namespace {
namespace fs = std::filesystem;
using Timer = std::chrono::steady_clock;
core::Frame load_png(IWICImagingFactory& factory, const fs::path& path) {
    winrt::com_ptr<IWICBitmapDecoder> decoder;
    winrt::check_hresult(factory.CreateDecoderFromFilename(core::native_output_path(path).c_str(), nullptr,
        GENERIC_READ, WICDecodeMetadataCacheOnDemand, decoder.put()));
    GUID format{};
    winrt::check_hresult(decoder->GetContainerFormat(&format));
    if (format != GUID_ContainerFormatPng) throw std::runtime_error("expected a PNG image");
    winrt::com_ptr<IWICBitmapFrameDecode> source;
    winrt::check_hresult(decoder->GetFrame(0, source.put()));
    UINT width{}, height{};
    winrt::check_hresult(source->GetSize(&width, &height));
    if (!width || !height || uint64_t(width) * height > 16U * 1024U * 1024U)
        throw std::runtime_error("unsupported PNG dimensions");
    winrt::com_ptr<IWICFormatConverter> converter;
    winrt::check_hresult(factory.CreateFormatConverter(converter.put()));
    winrt::check_hresult(converter->Initialize(source.get(), GUID_WICPixelFormat32bppBGRA,
        WICBitmapDitherTypeNone, nullptr, 0, WICBitmapPaletteTypeCustom));
    core::Frame frame;
    frame.size = frame.source_size = {static_cast<int>(width), static_cast<int>(height)};
    frame.roi = {0, 0, frame.size.width, frame.size.height};
    frame.pixels.resize(size_t(width) * height * 4);
    winrt::check_hresult(converter->CopyPixels(nullptr, width * 4, static_cast<UINT>(frame.pixels.size()), frame.pixels.data()));
    return frame;
}
}

void offline(const config::AppConfig& config, const core::Logger& logger) {
    winrt::init_apartment();
    struct Apartment { ~Apartment() { winrt::uninit_apartment(); } } apartment;
    auto factory = winrt::create_instance<IWICImagingFactory>(CLSID_WICImagingFactory);
    auto model = make_model(config);
    inference::PreparedInput scratch;
    const auto directory = core::unique_directory(core::native_output_path(config.output),
        "offline_" + std::to_string(core::utc_milliseconds()));
    const auto partial = directory / "detections.jsonl.tmp";
    std::ofstream output(partial, std::ios::binary);
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output << std::setprecision(9);
    auto process = [&](uint64_t id, const fs::path& path, const std::string& label) {
        const auto start = Timer::now();
        inference::FramePacket packet{id, load_png(*factory.get(), path)};
        const auto decoded = Timer::now();
        const auto result = inference::process(packet, *model, config.inference.postprocess, scratch,
            [&] { return std::chrono::duration_cast<std::chrono::milliseconds>(Timer::now()-start).count(); });
        const auto finish = Timer::now();
        output << "{\"frame_id\":" << id << ",\"path\":" << core::json_string(label)
            << ",\"backend\":" << core::json_string(model->backend_name())
            << ",\"processing_ms\":" << std::chrono::duration<double, std::milli>(finish-start).count()
            << ",\"pipeline_ms\":" << std::chrono::duration<double, std::milli>(finish-decoded).count()
            << ",\"detections\":[";
        bool first = true;
        for (const auto& detection : result.detections) {
            if (!first) output << ',';
            first = false;
            const auto& box = detection.box;
            output << "{\"class_id\":" << detection.class_id << ",\"confidence\":" << detection.confidence
                << ",\"box\":{\"left\":" << box.left << ",\"top\":" << box.top
                << ",\"right\":" << box.right << ",\"bottom\":" << box.bottom << "}}";
        }
        output << "]}\n";
    };
    if (!config.image.empty()) {
        process(1, config.image, winrt::to_string(config.image.filename().wstring()));
    } else {
        const auto root = fs::canonical(core::native_output_path(config.replay));
        std::ifstream manifest(root / "frames.jsonl");
        if (!manifest) throw std::runtime_error("cannot open frames.jsonl");
        size_t line_number = 0;
        for (std::string line; std::getline(manifest, line);) {
            ++line_number;
            try {
                const auto record = winrt::Windows::Data::Json::JsonObject::Parse(winrt::to_hstring(line));
                const double id = record.GetNamedNumber(L"frame_id");
                if (!(id >= 1 && id <= 9007199254740991.0 && id == std::floor(id)))
                    throw std::runtime_error("invalid frame_id");
                const fs::path name(record.GetNamedString(L"path").c_str());
                if (name.empty() || name.has_root_path()) throw std::runtime_error("expected relative image path");
                const auto path = fs::canonical(root / name);
                const auto relative = path.lexically_relative(root);
                if (relative.empty() || *relative.begin() == "..") throw std::runtime_error("image outside session");
                process(static_cast<uint64_t>(id), path, winrt::to_string(name.generic_wstring()));
            } catch (const std::exception& error) {
                throw std::runtime_error("frames.jsonl:" + std::to_string(line_number) + ": " + error.what());
            }
        }
        if (!manifest.eof() || manifest.bad()) throw std::runtime_error("cannot read frames.jsonl");
    }
    output.close();
    fs::rename(partial, directory / "detections.jsonl");
    logger.write(core::LogLevel::info, winrt::to_string((directory / "detections.jsonl").wstring()));
}
}
