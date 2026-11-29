#include "app/live.hpp"
#include "app/inference_model.hpp"
#include "capture/desktop_capture.hpp"
#include "core/buffer_pool.hpp"
#include "core/performance_clock.hpp"
#include "input/windows_input.hpp"
#include "platform/windows/window_selection.hpp"
#include "render/windows_overlay.hpp"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace pubg_vision::app {
namespace {
bool same(core::Rect a, core::Rect b) {
    return a.left == b.left && a.top == b.top && a.width == b.width && a.height == b.height;
}
struct Win32Event {
    HANDLE handle{};
    Win32Event() : handle(CreateEventW(nullptr, FALSE, FALSE, nullptr)) {
        if (!handle) throw std::runtime_error("CreateEventW failed");
    }
    ~Win32Event() { if (handle) CloseHandle(handle); }
    Win32Event(const Win32Event&) = delete;
    Win32Event& operator=(const Win32Event&) = delete;
    void signal() const noexcept { if (handle) SetEvent(handle); }
};
struct Target {
    HWND handle{};
    DWORD process_id{};
    core::Rect client, roi;
    HMONITOR monitor{};
    std::uint64_t generation{};
    bool active{};
};
struct CaptureStatus { std::uint64_t generation{}, failures{}; bool ready{}; std::string error; };
class CaptureWorker {
public:
    CaptureWorker(inference::Pipeline& pipeline, inference::Clock clock, core::Size size,
                  std::int32_t target_fps, bool synthetic, std::shared_ptr<core::BufferPool> pool,
                  std::function<void()> on_status_change)
        : pipeline_(pipeline), clock_(std::move(clock)), size_(size),
          period_(std::chrono::microseconds(1000000 / (std::max)(1, target_fps))),
          synthetic_(synthetic), pool_(std::move(pool)), on_status_change_(std::move(on_status_change)) {
        if (!size.valid() || static_cast<std::uint64_t>(size.width) * size.height > 16U * 1024U * 1024U)
            throw std::invalid_argument("live ROI exceeds the supported BGRA buffer size");
        worker_ = std::thread([this] { run(); });
    }
    ~CaptureWorker() { stop(); }
    void set(Target target) {
        std::lock_guard lock(mutex_);
        if (target_.generation == target.generation && target_.active == target.active) return;
        target_ = target; wake_.notify_one();
    }
    CaptureStatus status() const { std::lock_guard lock(mutex_); return status_; }
    void stop() {
        { std::lock_guard lock(mutex_); stopping_ = true; }
        wake_.notify_one(); if (worker_.joinable()) worker_.join();
    }
private:
    void run() noexcept {
        // DesktopCapture and all D3D11/DXGI resources stay on this thread.
        try {
            std::unique_ptr<capture::DesktopCapture> source;
            // Hold desktop frame between sparse captures, skip unused alpha fill and per-stage timings.
            if (!synthetic_) source = std::make_unique<capture::DesktopCapture>(true, false, false);
            const auto frame_bytes = static_cast<std::size_t>(size_.width) * size_.height * 4U;
            std::uint64_t frame_id = 0;
            bool source_open = false;
            auto next_capture = std::chrono::steady_clock::now();
            for (;;) {
                Target target;
                {
                    std::unique_lock lock(mutex_);
                    if (!target_.active && source_open && source) {
                        // Release DXGI duplication while paused/unfocused to avoid background GPU copies.
                        lock.unlock();
                        source->reset();
                        source_open = false;
                        lock.lock();
                    }
                    wake_.wait(lock, [&] { return stopping_ || target_.active; });
                    if (stopping_) return;
                    target = target_;
                }
                const auto began = std::chrono::steady_clock::now();
                bool submitted = false;
                try {
                    std::optional<core::Frame> frame;
                    auto buffer = pool_ ? pool_->acquire(frame_bytes) : std::vector<std::uint8_t>{};
                    if (synthetic_) {
                        frame.emplace(); frame->size = frame->source_size = size_; frame->roi = target.roi;
                        if (buffer.size() != frame_bytes) buffer.resize(frame_bytes);
                        std::fill(buffer.begin(), buffer.end(), static_cast<std::uint8_t>(48));
                        frame->pixels = std::move(buffer);
                    } else {
                        const bool reopened = !source_open;
                        source->prepare(reinterpret_cast<std::uintptr_t>(target.handle), size_, target.process_id);
                        if (reopened) source->set_minimum_present_qpc(core::qpc_ticks());
                        source_open = true;
                        bool notify_ready = false;
                        {
                            std::lock_guard lock(mutex_);
                            notify_ready = !status_.ready || status_.generation != target.generation;
                            status_.generation = target.generation; status_.ready = true; status_.error.clear();
                        }
                        if (notify_ready && on_status_change_) on_status_change_();
                        frame = source->next(10, pool_ ? &buffer : nullptr);
                        if (pool_ && !buffer.empty()) pool_->release(std::move(buffer));
                    }
                    if (synthetic_) {
                        bool notify_ready = false;
                        {
                            std::lock_guard lock(mutex_);
                            notify_ready = !status_.ready || status_.generation != target.generation;
                            status_.generation = target.generation; status_.ready = true; status_.error.clear();
                        }
                        if (notify_ready && on_status_change_) on_status_change_();
                    }
                    if (frame && same(frame->roi, target.roi) && GetForegroundWindow() == target.handle) {
                        // Reject a geometry change or HWND reuse that occurred during the copy.
                        const auto current = platform::windows::inspect_window_geometry(target.handle, target.process_id);
                        if (same(current.client_screen, target.client) && current.monitor == target.monitor) {
                            frame->captured_ms = clock_(); frame->generation = target.generation;
                            submitted = pipeline_.submit({++frame_id, std::move(*frame)});
                        } else if (pool_) {
                            pool_->release(std::move(frame->pixels));
                        }
                    } else if (frame && pool_) {
                        pool_->release(std::move(frame->pixels));
                    }
                } catch (const std::exception& error) {
                    if (source) source->reset();
                    source_open = false;
                    std::unique_lock lock(mutex_);
                    status_.generation = target.generation; status_.ready = false;
                    status_.error = error.what(); ++status_.failures;
                    const auto failed_generation = target.generation;
                    if (on_status_change_) on_status_change_();
                    // Recovery wait is interruptible by stop or a new source state.
                    wake_.wait_for(lock, std::chrono::seconds(1), [&] {
                        return stopping_ || !target_.active || target_.generation != failed_generation;
                    });
                    if (stopping_) return;
                    continue;
                }
                const auto now_tp = std::chrono::steady_clock::now();
                if (submitted) {
                    next_capture = began + period_;
                } else {
                    next_capture = now_tp + std::chrono::milliseconds(synthetic_ ? 16 : 8);
                }
                if (next_capture > now_tp) {
                    std::unique_lock lock(mutex_);
                    wake_.wait_until(lock, next_capture, [&] {
                        return stopping_ || !target_.active || target_.generation != target.generation;
                    });
                    if (stopping_) return;
                }
            }
        } catch (...) {
            std::lock_guard lock(mutex_); status_.ready = false; ++status_.failures; error_ = std::current_exception();
            if (on_status_change_) on_status_change_();
        }
    }
public:
    void check_error() const {
        std::exception_ptr error;
        { std::lock_guard lock(mutex_); error = error_; }
        if (error) std::rethrow_exception(error);
    }
private:
    inference::Pipeline& pipeline_;
    inference::Clock clock_;
    core::Size size_;
    std::chrono::microseconds period_;
    bool synthetic_{};
    std::shared_ptr<core::BufferPool> pool_;
    std::function<void()> on_status_change_;
    mutable std::mutex mutex_;
    std::condition_variable wake_;
    Target target_;
    CaptureStatus status_;
    bool stopping_{};
    std::exception_ptr error_;
    std::thread worker_;
};
}
void live(const config::AppConfig& config, const core::Logger& logger) {
    using namespace std::chrono;
    namespace windows = platform::windows;
    windows::set_per_monitor_dpi_awareness();
    const auto title = windows::wide_from_utf8(config.window_title);
    auto selected = windows::find_unique_window(title);
    const auto start = steady_clock::now();
    const inference::Clock now = [&] { return duration_cast<milliseconds>(steady_clock::now() - start).count(); };
    auto model = make_model(config);
    const std::string backend(model->backend_name());
    const std::string live_state_text = "LIVE (" + backend + "): processing selected window";
    Win32Event ui_wake;
    auto signal_ui = [&] { ui_wake.signal(); };
    auto pool = std::make_shared<core::BufferPool>(4);
    inference::Pipeline pipeline(std::move(model), config.inference, now, pool, signal_ui);
    pipeline.invalidate(1, false);
    render::WindowsOverlay overlay;
    // Live mode only uses F8/F9 hotkeys; do not register mouse Raw Input to avoid 1000Hz wakeups.
    input::WindowsInput input(now, false);
    input.set_target(selected.handle);
    CaptureWorker capture(pipeline, now, config.roi, config.inference.fps, config.synthetic_source, pool, signal_ui);
    Target previous;
    std::uint64_t generation = 1, seen_failures = 0, drawn_frame = 0, result_version = 0;
    std::optional<inference::DetectionResult> cached_result;
    bool enabled = true, stopping = false, drawn = false;
    std::string reported_state;
    auto retry_at = steady_clock::now();
    logger.write(core::LogLevel::info, "LIVE backend=" + backend + "; F8 pauses/resumes; F9 stops. Focus selected window.");
    if (backend == "mock") logger.write(core::LogLevel::info, "Mock model produces random detections.");
    logger.write(core::LogLevel::info, config.synthetic_source ? "Source: synthetic frames for overlay testing" : "Source: DXGI desktop capture");
    while (!stopping) {
        input.pump();
        MSG message{};
        while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE)) {
            if (message.message == WM_QUIT) stopping = true;
            else { TranslateMessage(&message); DispatchMessageW(&message); }
        }
        for (const auto& event : input.take()) {
            if (event.action == input::Action::stop) stopping = true;
            else if (event.action == input::Action::toggle) enabled = !enabled;
        }
        pipeline.check_error(); capture.check_error();
        Target target;
        std::string_view state_view;
        std::string error_state;
        try {
            DWORD current_pid{};
            if (!IsWindow(selected.handle) ||
                (GetWindowThreadProcessId(selected.handle, &current_pid), current_pid != selected.process_id)) {
                if (steady_clock::now() < retry_at) throw std::runtime_error("waiting for selected window");
                retry_at = steady_clock::now() + seconds(1);
                selected = windows::find_unique_window(title); input.set_target(selected.handle);
            }
            const auto current = windows::inspect_window_geometry(selected.handle, selected.process_id);
            target.handle = current.handle; target.process_id = current.process_id;
            target.client = current.client_screen; target.monitor = current.monitor;
            target.roi = core::centered_rect(current.client_screen, config.roi);
            target.active = enabled && !stopping && GetForegroundWindow() == current.handle;
            state_view = !enabled ? std::string_view("PAUSED by F8")
                : (!target.active ? std::string_view("PAUSED: selected window is not foreground")
                                  : std::string_view(live_state_text));
        } catch (const std::exception& error) {
            error_state = "PAUSED: " + std::string(error.what());
            state_view = error_state;
        }
        const auto status = capture.status();
        const bool failed = status.failures != seen_failures;
        if (failed) {
            seen_failures = status.failures;
            logger.write(core::LogLevel::warning, "Live capture recovering: " + status.error);
        }
        if (target.handle != previous.handle || target.process_id != previous.process_id ||
            target.monitor != previous.monitor || !same(target.client, previous.client) ||
            !same(target.roi, previous.roi) || target.active != previous.active) {
            ++generation; overlay.hide(); drawn = false; cached_result.reset();
        }
        // Capture recovery uses the same generation: its one-second retry must not be reset each UI tick.
        target.generation = generation;
        pipeline.invalidate(generation, target.active && (!failed && (status.ready || status.failures == 0)));
        capture.set(target); previous = target;
        if (state_view != reported_state) {
            reported_state.assign(state_view);
            logger.write(core::LogLevel::info, reported_state);
        }
        pipeline.copy_latest_if_changed(result_version, cached_result);
        if (!stopping && target.active && status.ready && status.generation == generation && cached_result &&
            inference::visible(*cached_result, generation, target.roi, now(), config.inference.ttl_ms)) {
            if (!drawn || drawn_frame != cached_result->frame_id) {
                overlay.show(*cached_result, config.overlay_style); drawn_frame = cached_result->frame_id; drawn = true;
            }
        } else { overlay.hide(); drawn = false; }
        // Wakes immediately on new inference result, capture status change, or hotkey/message;
        // fallback poll checks window geometry/focus/TTL without spinning at 60Hz.
        const DWORD wait_ms = target.active ? 50U : 100U;
        MsgWaitForMultipleObjectsEx(1, &ui_wake.handle, wait_ms, QS_ALLINPUT, MWMO_INPUTAVAILABLE);
    }
    overlay.hide(); capture.stop(); pipeline.stop();
    const auto stats = pipeline.stats();
    logger.write(core::LogLevel::info, "Live finished: submitted=" + std::to_string(stats.submitted) +
        ", processed=" + std::to_string(stats.processed) + ", replaced=" + std::to_string(stats.replaced) +
        ", stale discarded=" + std::to_string(stats.stale_discarded));
}
} // namespace pubg_vision::app
