#include "inference/pipeline.hpp"
#include "preprocess/preprocessor.hpp"
#include "postprocess/postprocessor.hpp"
#include <chrono>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace pubg_vision::inference {
void PipelineSettings::validate() const {
    postprocess.validate();
    if (fps < 1 || fps > 120 || ttl_ms < 1 || ttl_ms > 60000)
        throw std::invalid_argument("inference FPS must be 1..120 and TTL 1..60000 ms");
}
DetectionResult process(const FramePacket& packet, Model& model,
    const PostprocessSettings& settings, PreparedInput& scratch, const Clock& clock, std::stop_token stop) {
    throw_if_cancelled(stop);
    if (!packet.frame.roi.valid() || packet.frame.roi.width != packet.frame.size.width ||
        packet.frame.roi.height != packet.frame.size.height)
        throw std::invalid_argument("frame dimensions must agree with its ROI");
    preprocess::prepare(packet.frame, model.spec(), scratch);
    throw_if_cancelled(stop);
    const auto candidates = model.run(scratch, stop);
    throw_if_cancelled(stop);
    auto detections = postprocess::decode(candidates, scratch.transform, model.spec(), settings);
    return {packet.frame_id, packet.frame.generation, packet.frame.roi,
        packet.frame.captured_ms, clock(), std::move(detections)};
}
bool visible(const DetectionResult& r, std::uint64_t generation, core::Rect roi,
    std::int64_t now_ms, std::int32_t ttl_ms) noexcept {
    return ttl_ms > 0 && r.generation == generation && r.roi.left == roi.left && r.roi.top == roi.top &&
        r.roi.width == roi.width && r.roi.height == roi.height && now_ms >= r.captured_ms &&
        static_cast<std::uint64_t>(now_ms) - static_cast<std::uint64_t>(r.captured_ms) <= static_cast<std::uint64_t>(ttl_ms);
}
std::string detections_json(std::span<const Detection> detections) {
    std::ostringstream out;
    out << std::setprecision(9) << '[';
    bool first = true;
    for (const auto& d : detections) {
        if (!first) out << ',';
        first = false;
        const auto& b = d.box;
        out << "{\"class_id\":" << d.class_id << ",\"confidence\":" << d.confidence
            << ",\"box\":{\"left\":" << b.left << ",\"top\":" << b.top
            << ",\"right\":" << b.right << ",\"bottom\":" << b.bottom << "}}";
    }
    out << ']';
    return out.str();
}
Pipeline::Pipeline(std::unique_ptr<Model> model, PipelineSettings settings, Clock clock,
                   std::shared_ptr<core::BufferPool> pool, std::function<void()> on_result)
    : model_(std::move(model)), settings_(settings), clock_(std::move(clock)),
      pool_(std::move(pool)), on_result_(std::move(on_result)) {
    if (!model_ || !clock_) throw std::invalid_argument("pipeline requires model and clock");
    model_->spec().validate(); settings_.validate();
    worker_ = std::thread([this] { run(); });
}
Pipeline::~Pipeline() { stop(); }
bool Pipeline::submit(FramePacket packet) {
    std::vector<std::uint8_t> recycled;
    bool accepted = false;
    {
        std::lock_guard lock(mutex_);
        if (stopping_ || error_) {
            recycled = std::move(packet.frame.pixels);
        } else if (!active_ || packet.frame.generation != generation_) {
            ++stats_.stale_discarded;
            recycled = std::move(packet.frame.pixels);
        } else {
            ++stats_.submitted;
            if (pending_) {
                ++stats_.replaced;
                recycled = std::move(pending_->frame.pixels);
            }
            pending_ = std::move(packet);
            accepted = true;
            wake_.notify_one();
        }
    }
    if (pool_ && !recycled.empty()) pool_->release(std::move(recycled));
    return accepted;
}
void Pipeline::invalidate(std::uint64_t generation, bool active) {
    std::stop_source running(std::nostopstate);
    std::vector<std::uint8_t> recycled;
    {
        std::lock_guard lock(mutex_);
        if (generation_ == generation && active_ == active) return;
        generation_ = generation; active_ = active; ++revision_;
        if (pending_) {
            ++stats_.stale_discarded;
            recycled = std::move(pending_->frame.pixels);
        }
        pending_.reset();
        if (result_) { result_.reset(); ++result_version_; }
        running = run_stop_;
    }
    if (pool_ && !recycled.empty()) pool_->release(std::move(recycled));
    // Callbacks may enter the runtime; never execute them while holding our mutex.
    running.request_stop();
    wake_.notify_one();
}
std::optional<DetectionResult> Pipeline::latest() const { std::lock_guard lock(mutex_); return result_; }
bool Pipeline::copy_latest_if_changed(std::uint64_t& seen_version, std::optional<DetectionResult>& out) const {
    std::lock_guard lock(mutex_);
    if (seen_version == result_version_) return false;
    seen_version = result_version_;
    out = result_;
    return true;
}
PipelineStats Pipeline::stats() const { std::lock_guard lock(mutex_); return stats_; }
void Pipeline::check_error() const {
    std::exception_ptr error;
    { std::lock_guard lock(mutex_); error = error_; }
    if (error) std::rethrow_exception(error);
}
void Pipeline::stop() {
    std::stop_source running(std::nostopstate);
    std::vector<std::uint8_t> recycled;
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
        if (pending_) recycled = std::move(pending_->frame.pixels);
        pending_.reset();
        if (result_) { result_.reset(); ++result_version_; }
        running = run_stop_;
    }
    if (pool_ && !recycled.empty()) pool_->release(std::move(recycled));
    running.request_stop();
    wake_.notify_one();
    if (worker_.joinable()) worker_.join();
}
void Pipeline::run() noexcept {
    try {
        PreparedInput scratch;
        auto next = std::chrono::steady_clock::now();
        const auto period = std::chrono::microseconds(1000000 / settings_.fps);
        for (;;) {
            FramePacket packet;
            std::uint64_t revision{};
            std::stop_token stop;
            {
                std::unique_lock lock(mutex_);
                wake_.wait(lock, [&] { return stopping_ || pending_.has_value(); });
                if (stopping_) return;
                if (std::chrono::steady_clock::now() < next) {
                    wake_.wait_until(lock, next, [&] { return stopping_ || !pending_; });
                    if (stopping_) return;
                    if (!pending_) continue;
                }
                packet = std::move(*pending_); pending_.reset();
                revision = revision_;
                run_stop_ = std::stop_source{};
                stop = run_stop_.get_token();
            }
            struct RecycleGuard {
                core::BufferPool* pool;
                std::vector<std::uint8_t>& pixels;
                ~RecycleGuard() { if (pool && !pixels.empty()) pool->release(std::move(pixels)); }
            } recycle_guard{pool_.get(), packet.frame.pixels};
            const auto began = std::chrono::steady_clock::now();
            next = began + period;
            if (!visible({packet.frame_id, packet.frame.generation, packet.frame.roi,
                          packet.frame.captured_ms, 0, {}}, packet.frame.generation,
                          packet.frame.roi, clock_(), settings_.ttl_ms)) {
                std::lock_guard lock(mutex_); ++stats_.stale_discarded; continue;
            }
            DetectionResult result;
            try { result = process(packet, *model_, settings_.postprocess, scratch, clock_, stop); }
            catch (const Cancelled&) {
                std::lock_guard lock(mutex_); ++stats_.stale_discarded; continue;
            }
            bool published = false;
            {
                std::lock_guard lock(mutex_);
                ++stats_.processed;
                if (!stopping_ && active_ && result.generation == generation_ && revision == revision_ &&
                    visible(result, generation_, result.roi, clock_(), settings_.ttl_ms)) {
                    result_ = std::move(result);
                    ++result_version_;
                    published = true;
                } else ++stats_.stale_discarded;
            }
            if (published && on_result_) on_result_();
        }
    } catch (...) {
        std::lock_guard lock(mutex_);
        error_ = std::current_exception(); stopping_ = true; pending_.reset();
        if (result_) { result_.reset(); ++result_version_; }
    }
}
} // namespace pubg_vision::inference
