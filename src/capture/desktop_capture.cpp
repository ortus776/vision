#include <windows.h>

#include <d3d11.h>
#include <dxgi1_2.h>
#include <wincodec.h>
#include <wrl/client.h>
#if defined(__AVX2__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "capture/desktop_capture.hpp"
#include "core/geometry.hpp"
#include "core/filesystem.hpp"
#include "core/performance_clock.hpp"
#include "platform/windows/window_selection.hpp"

namespace pubg_vision::capture {
namespace {

using Microsoft::WRL::ComPtr;

[[nodiscard]] std::string hresult_text(HRESULT result);
void check_hr(HRESULT result, const char* operation);

class ComApartment {
public:
    ComApartment() {
        const HRESULT result = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        if (result == RPC_E_CHANGED_MODE) {
            // Thread already initialized with another apartment model; reuse without uninitializing.
            return;
        }
        if (FAILED(result)) {
            throw std::runtime_error("CoInitializeEx failed (" + hresult_text(result) + ")");
        }
        initialized_ = true;
    }

    ~ComApartment() {
        if (initialized_) {
            CoUninitialize();
        }
    }

    ComApartment(const ComApartment&) = delete;
    ComApartment& operator=(const ComApartment&) = delete;

private:
    bool initialized_{false};
};

// Reuses one COM apartment and WIC factory per encoder thread.
// Member declaration order ensures factory is released before CoUninitialize().
struct ThreadWicFactory {
    ComApartment com;
    ComPtr<IWICImagingFactory> factory;

    IWICImagingFactory* get() {
        if (!factory) {
            check_hr(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                     IID_PPV_ARGS(factory.GetAddressOf())),
                     "CoCreateInstance(WIC factory)");
        }
        return factory.Get();
    }
};

IWICImagingFactory* thread_wic_factory() {
    thread_local ThreadWicFactory cache;
    return cache.get();
}

class AcquiredFrame {
public:
    explicit AcquiredFrame(IDXGIOutputDuplication* duplication) : duplication_(duplication) {}
    AcquiredFrame(const AcquiredFrame&) = delete;
    AcquiredFrame& operator=(const AcquiredFrame&) = delete;
    ~AcquiredFrame() {
        if (acquired_) {
            (void)duplication_->ReleaseFrame();
        }
    }

    void mark_acquired() noexcept { acquired_ = true; }
    void retain() noexcept { acquired_ = false; }
    HRESULT release() noexcept {
        if (!acquired_) {
            return S_OK;
        }
        acquired_ = false;
        return duplication_->ReleaseFrame();
    }

private:
    IDXGIOutputDuplication* duplication_;
    bool acquired_{false};
};

[[nodiscard]] std::string hresult_text(HRESULT result) {
    std::ostringstream text;
    text << "HRESULT 0x" << std::hex << std::uppercase <<
        static_cast<std::uint32_t>(result);
    return text.str();
}

void check_hr(HRESULT result, const char* operation) {
    if (result == DXGI_ERROR_ACCESS_LOST) {
        throw std::runtime_error(std::string(operation) +
                                 " lost desktop access after a display or session change; retry capture");
    }
    if (FAILED(result)) {
        throw std::runtime_error(std::string(operation) + " failed (" + hresult_text(result) + ")");
    }
}

[[nodiscard]] RECT to_native_rect(core::Rect rect) {
    const auto right = rect.right();
    const auto bottom = rect.bottom();
    if (right < std::numeric_limits<LONG>::min() || right > std::numeric_limits<LONG>::max() ||
        bottom < std::numeric_limits<LONG>::min() || bottom > std::numeric_limits<LONG>::max()) {
        throw std::out_of_range("capture rectangle is outside Windows coordinate limits");
    }
    return RECT{rect.left, rect.top, static_cast<LONG>(right), static_cast<LONG>(bottom)};
}

void save_png(const std::filesystem::path& path,
              core::Size size,
              const std::vector<std::uint8_t>& pixels, bool no_filter = false) {
    const auto stride64 = static_cast<std::uint64_t>(size.width) * 4U;
    const auto buffer_size64 = stride64 * static_cast<std::uint64_t>(size.height);
    if (stride64 > std::numeric_limits<UINT>::max() ||
        buffer_size64 > std::numeric_limits<UINT>::max() ||
        buffer_size64 != pixels.size()) {
        throw std::runtime_error("image buffer size cannot be represented by the WIC encoder");
    }

    auto* factory = thread_wic_factory();

    ComPtr<IWICStream> stream;
    check_hr(factory->CreateStream(stream.GetAddressOf()), "IWICImagingFactory::CreateStream");
    check_hr(stream->InitializeFromFilename(path.c_str(), GENERIC_WRITE),
             "IWICStream::InitializeFromFilename");

    ComPtr<IWICBitmapEncoder> encoder;
    check_hr(factory->CreateEncoder(GUID_ContainerFormatPng, nullptr, encoder.GetAddressOf()),
             "IWICImagingFactory::CreateEncoder(PNG)");
    check_hr(encoder->Initialize(stream.Get(), WICBitmapEncoderNoCache),
             "IWICBitmapEncoder::Initialize");

    ComPtr<IWICBitmapFrameEncode> frame;
    ComPtr<IPropertyBag2> options;
    check_hr(encoder->CreateNewFrame(frame.GetAddressOf(), options.GetAddressOf()),
             "IWICBitmapEncoder::CreateNewFrame");
    if (no_filter) {
        PROPBAG2 property{};
        property.pstrName = const_cast<wchar_t*>(L"FilterOption");
        VARIANT value{};
        value.vt = VT_UI1;
        value.bVal = WICPngFilterNone;
        check_hr(options->Write(1, &property, &value), "WIC PNG FilterOption");
    }
    check_hr(frame->Initialize(options.Get()), "IWICBitmapFrameEncode::Initialize");
    check_hr(frame->SetSize(static_cast<UINT>(size.width), static_cast<UINT>(size.height)),
             "IWICBitmapFrameEncode::SetSize");

    WICPixelFormatGUID pixel_format = GUID_WICPixelFormat32bppBGRA;
    check_hr(frame->SetPixelFormat(&pixel_format), "IWICBitmapFrameEncode::SetPixelFormat");
    if (!IsEqualGUID(pixel_format, GUID_WICPixelFormat32bppBGRA)) {
        throw std::runtime_error("PNG encoder does not support the requested BGRA pixel format");
    }

    check_hr(frame->WritePixels(static_cast<UINT>(size.height), static_cast<UINT>(stride64),
                                static_cast<UINT>(buffer_size64),
                                const_cast<BYTE*>(pixels.data())),
             "IWICBitmapFrameEncode::WritePixels");
    check_hr(frame->Commit(), "IWICBitmapFrameEncode::Commit");
    check_hr(encoder->Commit(), "IWICBitmapEncoder::Commit");
}

struct SelectedOutput {
    ComPtr<IDXGIAdapter1> adapter;
    ComPtr<IDXGIOutput1> output;
    DXGI_OUTPUT_DESC description{};
};

[[nodiscard]] SelectedOutput find_output(IDXGIFactory1* factory, HMONITOR target_monitor) {
    SelectedOutput selected;
    for (UINT adapter_index = 0;; ++adapter_index) {
        ComPtr<IDXGIAdapter1> adapter;
        const HRESULT adapter_result = factory->EnumAdapters1(adapter_index, adapter.GetAddressOf());
        if (adapter_result == DXGI_ERROR_NOT_FOUND) {
            break;
        }
        check_hr(adapter_result, "IDXGIFactory1::EnumAdapters1");

        for (UINT output_index = 0;; ++output_index) {
            ComPtr<IDXGIOutput> output;
            const HRESULT output_result = adapter->EnumOutputs(output_index, output.GetAddressOf());
            if (output_result == DXGI_ERROR_NOT_FOUND) {
                break;
            }
            check_hr(output_result, "IDXGIAdapter::EnumOutputs");

            DXGI_OUTPUT_DESC description{};
            check_hr(output->GetDesc(&description), "IDXGIOutput::GetDesc");
            if (description.Monitor != target_monitor) {
                continue;
            }

            check_hr(output.As(&selected.output), "QueryInterface(IDXGIOutput1)");
            selected.adapter = std::move(adapter);
            selected.description = description;
            return selected;
        }
    }

    throw std::runtime_error("could not find the DXGI output associated with the selected window");
}

void copy_staging_row(const std::uint8_t* src, std::uint8_t* dst,
                      std::size_t width_pixels, bool set_opaque_alpha) noexcept {
    const std::size_t bytes = width_pixels * 4U;
#if defined(__AVX2__)
    // Use non-temporal streaming loads (_mm256_stream_load_si256 / VMOVNTDQA) on 32-byte
    // aligned spans to avoid USWC readback stalls while fusing alpha=255 via VPOR.
    std::size_t offset = 0;
    const auto addr = reinterpret_cast<std::uintptr_t>(src);
    const std::size_t align_pad = (32U - (addr & 31U)) & 31U;
    if (!set_opaque_alpha) {
        if (align_pad > 0 && align_pad <= bytes) {
            std::memcpy(dst, src, align_pad);
            offset = align_pad;
        }
        for (; offset + 32U <= bytes; offset += 32U) {
            const __m256i v = _mm256_stream_load_si256(reinterpret_cast<const __m256i*>(src + offset));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + offset), v);
        }
        if (offset < bytes) std::memcpy(dst + offset, src + offset, bytes - offset);
        return;
    }
    if ((addr & 3U) == 0) {
        const __m256i alpha_mask = _mm256_set1_epi32(static_cast<int>(0xFF000000U));
        if (align_pad > 0 && align_pad <= bytes) {
            for (; offset < align_pad; offset += 4U) {
                std::uint32_t px{};
                std::memcpy(&px, src + offset, sizeof(px));
                px |= 0xFF000000U;
                std::memcpy(dst + offset, &px, sizeof(px));
            }
        }
        for (; offset + 32U <= bytes; offset += 32U) {
            const __m256i v = _mm256_stream_load_si256(reinterpret_cast<const __m256i*>(src + offset));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + offset), _mm256_or_si256(v, alpha_mask));
        }
        for (; offset < bytes; offset += 4U) {
            std::uint32_t px{};
            std::memcpy(&px, src + offset, sizeof(px));
            px |= 0xFF000000U;
            std::memcpy(dst + offset, &px, sizeof(px));
        }
        return;
    }
#endif
    if (!set_opaque_alpha) {
        std::memcpy(dst, src, bytes);
        return;
    }
    for (std::size_t x = 0; x < bytes; x += 4U) {
        std::uint32_t px{};
        std::memcpy(&px, src + x, sizeof(px));
        px |= 0xFF000000U;
        std::memcpy(dst + x, &px, sizeof(px));
    }
}

[[nodiscard]] std::optional<std::vector<std::uint8_t>> copy_desktop_crop(
    IDXGIOutputDuplication* duplication,
    ID3D11Device* device,
    ID3D11DeviceContext* context,
    core::Rect crop_on_output,
    core::Size roi,
    ComPtr<ID3D11Texture2D>& staging_texture,
    std::uint32_t timeout_ms,
    std::int64_t& source_qpc,
    std::int64_t minimum_present_qpc,
    bool hold_frame, bool& held, bool set_opaque_alpha, bool collect_timings,
    double ms_per_qpc_tick,
    std::vector<std::uint8_t>* recycle,
    CaptureStats& stats, CaptureTimings& timings) {
    if (!staging_texture) {
        D3D11_TEXTURE2D_DESC staging_desc{};
        staging_desc.Width = static_cast<UINT>(roi.width);
        staging_desc.Height = static_cast<UINT>(roi.height);
        staging_desc.MipLevels = 1;
        staging_desc.ArraySize = 1;
        staging_desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        staging_desc.SampleDesc.Count = 1;
        staging_desc.Usage = D3D11_USAGE_STAGING;
        staging_desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        check_hr(device->CreateTexture2D(&staging_desc, nullptr, staging_texture.GetAddressOf()),
                 "ID3D11Device::CreateTexture2D(staging)");
    }

    DXGI_OUTDUPL_FRAME_INFO frame_info{};
    ComPtr<IDXGIResource> desktop_resource;
    AcquiredFrame frame(duplication);
    if (held) {
        held = false;
        check_hr(duplication->ReleaseFrame(), "IDXGIOutputDuplication::ReleaseFrame(before acquire)");
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now());
        if (remaining.count() <= 0) {
            return std::nullopt;
        }
        const std::int64_t acquire_start = collect_timings ? core::qpc_ticks() : 0;
        if (collect_timings && !timings.acquire_start) timings.acquire_start = acquire_start;
        const HRESULT result = duplication->AcquireNextFrame(
            static_cast<UINT>(remaining.count()), &frame_info,
            desktop_resource.GetAddressOf());
        if (collect_timings) {
            timings.acquire_end = core::qpc_ticks();
            stats.acquire_ms += static_cast<double>(timings.acquire_end - acquire_start) * ms_per_qpc_tick;
        }
        if (result == DXGI_ERROR_WAIT_TIMEOUT) {
            return std::nullopt;
        }
        check_hr(result, "IDXGIOutputDuplication::AcquireNextFrame");
        frame.mark_acquired();
        ++stats.acquired;
        if (frame_info.LastPresentTime.QuadPart != 0 &&
            frame_info.LastPresentTime.QuadPart >= minimum_present_qpc) {
            break;
        }
        // Reject pointer-only updates and images predating the current geometry.
        ++stats.rejected_updates;
        check_hr(frame.release(), "IDXGIOutputDuplication::ReleaseFrame");
        desktop_resource.Reset();
    }

    ComPtr<ID3D11Texture2D> desktop_texture;
    check_hr(desktop_resource.As(&desktop_texture), "QueryInterface(ID3D11Texture2D)");

    D3D11_TEXTURE2D_DESC desktop_desc{};
    desktop_texture->GetDesc(&desktop_desc);
    if (desktop_desc.Format != DXGI_FORMAT_B8G8R8A8_UNORM) {
        throw std::runtime_error("the acquired desktop surface has an unsupported pixel format");
    }
    if (crop_on_output.left < 0 || crop_on_output.top < 0 ||
        crop_on_output.right() > desktop_desc.Width ||
        crop_on_output.bottom() > desktop_desc.Height) {
        throw std::runtime_error("the selected ROI is outside the acquired desktop surface");
    }

    const D3D11_BOX source_box{
        static_cast<UINT>(crop_on_output.left),
        static_cast<UINT>(crop_on_output.top),
        0,
        static_cast<UINT>(crop_on_output.right()),
        static_cast<UINT>(crop_on_output.bottom()),
        1,
    };
    context->CopySubresourceRegion(staging_texture.Get(), 0, 0, 0, 0,
                                   desktop_texture.Get(), 0, &source_box);

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (collect_timings) timings.map_start = core::qpc_ticks();
    check_hr(context->Map(staging_texture.Get(), 0, D3D11_MAP_READ, 0, &mapped),
             "ID3D11DeviceContext::Map(staging)");
    if (collect_timings) {
        timings.map_end = core::qpc_ticks();
        const double map_ms = static_cast<double>(timings.map_end - timings.map_start) * ms_per_qpc_tick;
        stats.map_ms += map_ms;
        stats.max_map_ms = (std::max)(stats.max_map_ms, map_ms);
    }
    struct UnmapGuard {
        ID3D11DeviceContext* context;
        ID3D11Resource* resource;
        ~UnmapGuard() { context->Unmap(resource, 0); }
    } unmap{context, staging_texture.Get()};

    if (collect_timings) timings.copy_start = core::qpc_ticks();
    const auto stride = static_cast<std::size_t>(roi.width) * 4U;
    if (mapped.RowPitch < stride) throw std::runtime_error("DXGI RowPitch is smaller than the ROI row");
    source_qpc = frame_info.LastPresentTime.QuadPart;
    const auto buffer_size = stride * static_cast<std::size_t>(roi.height);
    std::vector<std::uint8_t> pixels;
    if (recycle) pixels = std::move(*recycle);
    if (pixels.size() != buffer_size) pixels.resize(buffer_size);
    const auto* source_bytes = static_cast<const std::uint8_t*>(mapped.pData);
    const auto width = static_cast<std::size_t>(roi.width);
    if (mapped.RowPitch == stride) {
        copy_staging_row(source_bytes, pixels.data(), width * static_cast<std::size_t>(roi.height), set_opaque_alpha);
    } else {
        for (std::int32_t row = 0; row < roi.height; ++row) {
            copy_staging_row(source_bytes + static_cast<std::size_t>(row) * mapped.RowPitch,
                             pixels.data() + static_cast<std::size_t>(row) * stride,
                             width, set_opaque_alpha);
        }
    }

    if (collect_timings) {
        timings.copy_end = core::qpc_ticks();
        stats.copy_ms += static_cast<double>(timings.copy_end - timings.copy_start) * ms_per_qpc_tick;
    }
    if (hold_frame) {
        // Keep ownership between sparse samples; release immediately before the next acquire.
        // The local guard still releases on every exception before this ownership transfer.
        frame.retain();
        held = true;
    } else check_hr(frame.release(), "IDXGIOutputDuplication::ReleaseFrame");
    return pixels;
}

} // namespace

void list_windows() {
    platform::windows::set_per_monitor_dpi_awareness();
    const auto windows = platform::windows::visible_windows();
    if (windows.empty()) {
        std::cout << "No visible top-level windows found.\n";
        return;
    }

    std::cout << "Visible windows (title and client-area size):\n";
    for (const auto& window : windows) {
        std::cout << "  " << platform::windows::utf8_from_wide(window.title) << " - "
                  << window.client_screen.width << "x" << window.client_screen.height
                  << " at (" << window.client_screen.left << ","
                  << window.client_screen.top << ")";
        MONITORINFO monitor_info{sizeof(MONITORINFO)};
        if (GetMonitorInfoW(window.monitor, &monitor_info)) {
            std::cout << "; nearest monitor (" << monitor_info.rcMonitor.left << ","
                      << monitor_info.rcMonitor.top << ") "
                      << monitor_info.rcMonitor.right - monitor_info.rcMonitor.left
                      << "x" << monitor_info.rcMonitor.bottom - monitor_info.rcMonitor.top;
        }
        std::cout << '\n';
    }
}

struct DesktopCapture::Impl {
    ComApartment com;
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    ComPtr<IDXGIOutputDuplication> duplication;
    ComPtr<ID3D11Texture2D> staging;
    core::Rect absolute{}, local{}, client{};
    core::Size size{};
    HMONITOR monitor{};
    HWND handle{};
    std::uint64_t generation{};
    std::int64_t minimum_present_qpc{};
    bool hold_frame{}, held{}, set_opaque_alpha{true}, collect_timings{true};
    double ms_per_qpc_tick{1000.0 / static_cast<double>(core::qpc_frequency())};
    CaptureStats stats;
    CaptureTimings timings;
    explicit Impl(bool hold, bool opaque_alpha, bool timings_enabled)
        : hold_frame(hold), set_opaque_alpha(opaque_alpha), collect_timings(timings_enabled) {}
    ~Impl() { release_held(); }
    void release_held() noexcept {
        if (held && duplication) (void)duplication->ReleaseFrame();
        held = false;
    }
    bool prepare(HWND target, core::Size roi, DWORD expected_pid) {
        const auto window = platform::windows::inspect_window_geometry(target, expected_pid);
        const auto absolute_roi = core::centered_rect(window.client_screen, roi);
        const auto native_roi = to_native_rect(absolute_roi);
        const POINT roi_center{
            native_roi.left + (native_roi.right - native_roi.left) / 2,
            native_roi.top + (native_roi.bottom - native_roi.top) / 2,
        };
        const HMONITOR roi_monitor = MonitorFromPoint(roi_center, MONITOR_DEFAULTTONULL);
        if (roi_monitor == nullptr) {
            throw std::runtime_error("the center of the requested ROI is not on an active monitor");
        }

        MONITORINFO monitor_info{sizeof(MONITORINFO)};
        if (!GetMonitorInfoW(roi_monitor, &monitor_info)) {
            throw std::runtime_error("GetMonitorInfoW failed (Win32 error " +
                                     std::to_string(GetLastError()) + ")");
        }
        const core::Rect monitor_rect{
            monitor_info.rcMonitor.left,
            monitor_info.rcMonitor.top,
            monitor_info.rcMonitor.right - monitor_info.rcMonitor.left,
            monitor_info.rcMonitor.bottom - monitor_info.rcMonitor.top,
        };
        const auto local_crop = core::relative_rect(absolute_roi, monitor_rect);
        const bool changed = !duplication || handle != target || monitor != roi_monitor ||
            absolute.left != absolute_roi.left || absolute.top != absolute_roi.top ||
            size.width != roi.width || size.height != roi.height ||
            client.width != window.client_screen.width || client.height != window.client_screen.height;
        if (!changed) return false;
        release_held();
        minimum_present_qpc = core::qpc_ticks();
        if (!duplication || handle != target || monitor != roi_monitor) {
            duplication.Reset(); context.Reset(); device.Reset(); staging.Reset();
            ComPtr<IDXGIFactory1> factory;
            check_hr(CreateDXGIFactory1(IID_PPV_ARGS(factory.GetAddressOf())),
                     "CreateDXGIFactory1");
            auto selected_output = find_output(factory.Get(), roi_monitor);
            if (selected_output.description.Rotation != DXGI_MODE_ROTATION_IDENTITY &&
                selected_output.description.Rotation != DXGI_MODE_ROTATION_UNSPECIFIED) {
                throw std::runtime_error("rotated display modes are not supported in this milestone");
            }

            // DesktopCapture is strictly thread-affine and does not use Direct2D interop.
            check_hr(D3D11CreateDevice(selected_output.adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN,
                                       nullptr, D3D11_CREATE_DEVICE_SINGLETHREADED, nullptr, 0,
                                       D3D11_SDK_VERSION, device.GetAddressOf(), nullptr,
                                       context.GetAddressOf()),
                     "D3D11CreateDevice");

            check_hr(selected_output.output->DuplicateOutput(device.Get(), duplication.GetAddressOf()),
                     "IDXGIOutput1::DuplicateOutput");

        }
        if (size.width != roi.width || size.height != roi.height) staging.Reset();
        handle = target; monitor = roi_monitor; absolute = absolute_roi; local = local_crop;
        client = window.client_screen; size = roi; ++generation;
        return true;
    }
};
DesktopCapture::DesktopCapture(bool hold_frame, bool set_opaque_alpha, bool collect_timings)
    : impl_(std::make_unique<Impl>(hold_frame, set_opaque_alpha, collect_timings)) {}
DesktopCapture::~DesktopCapture() = default;
bool DesktopCapture::prepare(std::uintptr_t window, core::Size roi, std::uint32_t expected_pid) {
    return impl_->prepare(reinterpret_cast<HWND>(window), roi, static_cast<DWORD>(expected_pid));
}
void DesktopCapture::set_minimum_present_qpc(std::int64_t qpc) noexcept {
    if (qpc > impl_->minimum_present_qpc) impl_->minimum_present_qpc = qpc;
}
void DesktopCapture::reset() {
    impl_->release_held();
    impl_->duplication.Reset(); impl_->staging.Reset();
    impl_->context.Reset(); impl_->device.Reset();
}
CaptureStats DesktopCapture::stats() const { return impl_->stats; }
CaptureTimings DesktopCapture::last_timings() const { return impl_->timings; }
std::optional<core::Frame> DesktopCapture::next(std::uint32_t timeout_ms, std::vector<std::uint8_t>* recycle) {
    if (!impl_->duplication) throw std::logic_error("capture source is not prepared");
    std::int64_t source_qpc{};
    ++impl_->stats.calls;
    if (impl_->collect_timings) impl_->timings = {};
    auto pixels = copy_desktop_crop(impl_->duplication.Get(), impl_->device.Get(),
        impl_->context.Get(), impl_->local, impl_->size, impl_->staging, timeout_ms, source_qpc,
        impl_->minimum_present_qpc, impl_->hold_frame, impl_->held, impl_->set_opaque_alpha,
        impl_->collect_timings, impl_->ms_per_qpc_tick, recycle, impl_->stats, impl_->timings);
    if (!pixels) { ++impl_->stats.timeouts; return std::nullopt; }
    ++impl_->stats.frames;
    core::Frame frame;
    frame.size = impl_->size; frame.source_size = {impl_->client.width, impl_->client.height};
    frame.roi = impl_->absolute; frame.generation = impl_->generation;
    frame.pixels = std::move(*pixels); frame.source_qpc = source_qpc;
    if (impl_->collect_timings) frame.captured_utc_ms = core::utc_milliseconds();
    return frame;
}
void encode_png(const std::filesystem::path& path, core::Size size,
                const std::vector<std::uint8_t>& pixels) {
    save_png(path, size, pixels);
}
void encode_png_no_filter(const std::filesystem::path& path, core::Size size,
                          const std::vector<std::uint8_t>& pixels) {
    save_png(path, size, pixels, true);
}
core::Frame load_png(const std::filesystem::path& path) {
    auto* factory = thread_wic_factory();
    ComPtr<IWICBitmapDecoder> decoder;
    check_hr(factory->CreateDecoderFromFilename(core::native_output_path(path).c_str(), nullptr,
        GENERIC_READ, WICDecodeMetadataCacheOnDemand, decoder.GetAddressOf()),
        "IWICImagingFactory::CreateDecoderFromFilename");
    GUID format{};
    check_hr(decoder->GetContainerFormat(&format), "IWICBitmapDecoder::GetContainerFormat");
    if (!IsEqualGUID(format, GUID_ContainerFormatPng))
        throw std::runtime_error("expected a PNG image");
    ComPtr<IWICBitmapFrameDecode> source;
    check_hr(decoder->GetFrame(0, source.GetAddressOf()), "IWICBitmapDecoder::GetFrame");
    UINT width{}, height{};
    check_hr(source->GetSize(&width, &height), "IWICBitmapFrameDecode::GetSize");
    if (!width || !height || static_cast<std::uint64_t>(width) * height > 16U * 1024U * 1024U)
        throw std::runtime_error("unsupported PNG dimensions");
    ComPtr<IWICFormatConverter> converter;
    check_hr(factory->CreateFormatConverter(converter.GetAddressOf()), "IWICImagingFactory::CreateFormatConverter");
    check_hr(converter->Initialize(source.Get(), GUID_WICPixelFormat32bppBGRA,
        WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom),
        "IWICFormatConverter::Initialize");
    core::Frame frame;
    frame.size = frame.source_size = {static_cast<std::int32_t>(width), static_cast<std::int32_t>(height)};
    frame.roi = {0, 0, frame.size.width, frame.size.height};
    frame.pixels.resize(static_cast<std::size_t>(width) * height * 4U);
    check_hr(converter->CopyPixels(nullptr, width * 4U, static_cast<UINT>(frame.pixels.size()), frame.pixels.data()),
        "IWICFormatConverter::CopyPixels");
    return frame;
}
void capture_once(const config::AppConfig& config, const core::Logger& logger) {
    platform::windows::set_per_monitor_dpi_awareness();
    const auto window = platform::windows::find_unique_window(
        platform::windows::wide_from_utf8(config.window_title));
    DesktopCapture source;
    source.prepare(reinterpret_cast<std::uintptr_t>(window.handle), config.roi, window.process_id);
    auto frame = source.next(5000);
    if (!frame) throw std::runtime_error("timed out waiting for a desktop image update");
    const auto directory = core::unique_directory(config.output,
        "capture_" + std::to_string(core::utc_milliseconds()));
    const auto path = directory / "frame.png";
    auto temp = path; temp += ".tmp";
    encode_png(temp, config.roi, frame->pixels);
    core::atomic_rename(temp, path);
    logger.write(core::LogLevel::info, "Captured ROI to " + path.string());
}
} // namespace pubg_vision::capture
