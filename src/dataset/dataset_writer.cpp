#include "dataset/dataset_writer.hpp"
#include "core/json.hpp"
#include "core/filesystem.hpp"
#include "core/performance_clock.hpp"
#include <chrono>
#include <iomanip>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>

namespace pubg_vision::dataset {
DatasetWriter::DatasetWriter(const std::filesystem::path& root, std::size_t capacity,
                             const std::string& metadata, PngEncoder encoder,
                             bool trace_frames, std::shared_ptr<core::BufferPool> pool)
    : capacity_(capacity), encoder_(std::move(encoder)), pool_(std::move(pool)) {
    if (capacity == 0 || capacity > 4096 || !encoder_)
        throw std::invalid_argument("invalid writer settings");
    const auto stamp = core::utc_milliseconds();
    // A random 128-bit component also separates sessions in different output roots
    // or after old session directories have been moved away for annotation.
    std::random_device random;
    std::uniform_int_distribution<std::uint32_t> word;
    std::ostringstream prefix;
    prefix << "session_" << stamp << '_' << std::hex << std::setfill('0');
    for (int i = 0; i < 4; ++i) prefix << std::setw(8) << word(random);
    directory_ = core::unique_directory(core::native_output_path(root), prefix.str());
    session_id_ = directory_.filename().string();
    std::filesystem::create_directory(directory_ / "images");
    std::ofstream session(directory_ / "session.json", std::ios::binary);
    session << "{\"schema_version\":2,\"session_id\":" << core::json_string(session_id_)
            << ",\"started_utc_ms\":" << stamp << ",\"metadata\":" << metadata << "}\n";
    session.close();
    if (!session) throw std::runtime_error("could not write session.json");
    frames_.open(directory_ / "frames.jsonl", std::ios::binary);
    events_.open(directory_ / "events.jsonl", std::ios::binary);
    if (!frames_ || !events_) throw std::runtime_error("could not open dataset manifests");
    if (trace_frames) trace_ = std::make_unique<TraceWriter>(directory_ / "collector_trace.jsonl");
    worker_ = std::thread([this] { run(); });
}
DatasetWriter::~DatasetWriter() {
    try { finish(); } catch (...) { /* Explicit finish is responsible for reporting errors. */ }
}
void DatasetWriter::flush_events_direct(const std::deque<std::string>& batch) {
    if (batch.empty()) return;
    const auto begin = std::chrono::steady_clock::now();
    for (const auto& json : batch) events_ << json << '\n';
    events_.flush();
    if (!events_) throw std::runtime_error("could not append events.jsonl (disk full or unavailable)");
    const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    std::scoped_lock lock(mutex_);
    stats_.journal_ms += elapsed;
}
void DatasetWriter::enqueue_event_unlocked(std::string json) {
    if (worker_stopped_) {
        const auto begin = std::chrono::steady_clock::now();
        events_ << json << '\n';
        events_.flush();
        if (!events_) throw std::runtime_error("could not append events.jsonl (disk full or unavailable)");
        stats_.journal_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
        return;
    }
    pending_events_.push_back(std::move(json));
    wake_.notify_one();
}
void DatasetWriter::event(const std::string& json) {
    std::scoped_lock lock(mutex_);
    if (error_) std::rethrow_exception(error_);
    try { enqueue_event_unlocked(json); }
    catch (...) { error_ = std::current_exception(); closing_ = true; wake_.notify_all(); throw; }
}
void DatasetWriter::check_error() const {
    if (trace_) trace_->check_error();
    std::scoped_lock lock(mutex_);
    if (error_) std::rethrow_exception(error_);
}
void DatasetWriter::trace_event(std::string json) { if (trace_) trace_->try_event(std::move(json)); }
TraceStats DatasetWriter::trace_stats() const { return trace_ ? trace_->stats() : TraceStats{}; }
WriterStats DatasetWriter::stats() const {
    std::scoped_lock lock(mutex_);
    auto result = stats_;
    result.pending = queue_.size();
    return result;
}
bool DatasetWriter::reject_if_full(const std::vector<collection::Request>& requests) {
    std::scoped_lock lock(mutex_);
    if (error_) std::rethrow_exception(error_);
    if (closing_) throw std::logic_error("dataset writer is closed");
    if (requests.empty()) throw std::invalid_argument("frame must reference at least one request");
    if (queue_.size() < capacity_) return false;
    ++stats_.rejected;
    enqueue_event_unlocked("{\"type\":\"skipped\",\"reason\":\"writer_queue_full\",\"requests\":" +
                           collection::requests_json(requests) + '}');
    return true;
}
bool DatasetWriter::try_enqueue(core::Frame frame, std::vector<collection::Request> requests) {
    std::vector<std::uint8_t> rejected_pixels;
    bool accepted = false;
    {
        std::scoped_lock lock(mutex_);
        if (error_) std::rethrow_exception(error_);
        if (closing_) throw std::logic_error("dataset writer is closed");
        if (requests.empty()) throw std::invalid_argument("frame must reference at least one request");
        if (queue_.size() >= capacity_) {
            ++stats_.rejected;
            enqueue_event_unlocked("{\"type\":\"skipped\",\"reason\":\"writer_queue_full\",\"requests\":" +
                                   collection::requests_json(requests) + '}');
            rejected_pixels = std::move(frame.pixels);
        } else {
            const auto id = next_id_++;
            enqueue_event_unlocked("{\"type\":\"writer_accepted\",\"frame_id\":" + std::to_string(id) +
                                   ",\"requests\":" + collection::requests_json(requests) + '}');
            queue_.push_back({std::move(frame), std::move(requests), id});
            if (queue_.size() > stats_.high_water) stats_.high_water = queue_.size();
            accepted = true;
            wake_.notify_one();
        }
    }
    if (pool_ && !rejected_pixels.empty()) pool_->release(std::move(rejected_pixels));
    return accepted;
}
void DatasetWriter::finish() {
    { std::scoped_lock lock(mutex_); closing_ = true; }
    wake_.notify_all();
    if (worker_.joinable()) worker_.join();
    std::deque<std::string> leftover;
    {
        std::scoped_lock lock(mutex_);
        worker_stopped_ = true;
        leftover.swap(pending_events_);
    }
    if (!leftover.empty()) flush_events_direct(leftover);
    if (trace_) trace_->finish();
    check_error();
}
double DatasetWriter::write(const Job& job) {
    std::ostringstream name;
    name << session_id_ << "_frame_" << std::setw(8) << std::setfill('0') << job.id << ".png";
    const std::string relative = "images/" + name.str();
    auto final_path = directory_ / relative;
    final_path.make_preferred(); // Extended Win32 paths do not normalize '/' separators.
    auto temp = final_path;
    temp += ".tmp";
    const auto encode_start = std::chrono::steady_clock::now();
    const auto encode_qpc = core::qpc_ticks();
    encoder_(temp, job.frame.size, job.frame.pixels);
    const auto encode_end_qpc = core::qpc_ticks();
    const auto encode_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - encode_start).count();
    core::atomic_rename(temp, final_path);
    const auto& f = job.frame;
    std::ostringstream line;
    line << "{\"session_id\":" << core::json_string(session_id_) << ",\"frame_id\":" << job.id
         << ",\"path\":" << core::json_string(relative) << ",\"captured_ms\":" << f.captured_ms
         << ",\"captured_utc_ms\":" << f.captured_utc_ms << ",\"source_qpc\":";
    if (f.source_qpc) line << *f.source_qpc; else line << "null";
    line << ",\"generation\":" << f.generation << ",\"roi\":{\"left\":" << f.roi.left
         << ",\"top\":" << f.roi.top << ",\"width\":" << f.size.width
         << ",\"height\":" << f.size.height << "},\"source_size\":{\"width\":"
         << f.source_size.width << ",\"height\":" << f.source_size.height
         << "},\"requests\":" << collection::requests_json(job.requests) << '}';
    frames_ << line.str() << '\n';
    frames_.flush();
    if (!frames_) throw std::runtime_error("could not append frames.jsonl (PNG may be orphaned)");
    if (trace_) {
        const auto publish_end_qpc = core::qpc_ticks();
        const auto span = [&](const char* stage, std::int64_t begin, std::int64_t end) {
            trace_event("{\"type\":\"span\",\"stage\":" + core::json_string(stage) +
                ",\"start_qpc\":" + std::to_string(begin) + ",\"end_qpc\":" + std::to_string(end) +
                ",\"frame_id\":" + std::to_string(job.id) + ",\"requests\":" +
                collection::requests_json(job.requests) + '}');
        };
        if (job.frame.capture_end_qpc) span("writer_queue", *job.frame.capture_end_qpc, encode_qpc);
        span("png", encode_qpc, encode_end_qpc);
        span("publish", encode_end_qpc, publish_end_qpc);
    }
    return encode_ms;
}
void DatasetWriter::run() noexcept {
    core::lower_current_thread_priority();
    for (;;) {
        std::deque<std::string> events_batch;
        std::optional<Job> job;
        {
            std::unique_lock lock(mutex_);
            wake_.wait(lock, [&] { return closing_ || !queue_.empty() || !pending_events_.empty(); });
            if (error_) {
                stats_.failed += queue_.size();
                queue_.clear();
                pending_events_.clear();
                worker_stopped_ = true;
                return;
            }
            if (!pending_events_.empty()) events_batch.swap(pending_events_);
            if (!queue_.empty()) {
                job.emplace(std::move(queue_.front()));
                queue_.pop_front();
            } else if (closing_ && events_batch.empty()) {
                worker_stopped_ = true;
                return;
            }
        }
        try {
            if (!events_batch.empty()) flush_events_direct(events_batch);
            if (!job) continue;
            struct RecycleGuard {
                core::BufferPool* pool;
                std::vector<std::uint8_t>& pixels;
                ~RecycleGuard() { if (pool && !pixels.empty()) pool->release(std::move(pixels)); }
            } recycle_guard{pool_.get(), job->frame.pixels};
            const auto begin = std::chrono::steady_clock::now();
            const auto encode_ms = write(*job);
            const auto write_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - begin).count();
            std::scoped_lock lock(mutex_);
            ++stats_.saved;
            stats_.encode_ms += encode_ms;
            if (encode_ms > stats_.max_encode_ms) stats_.max_encode_ms = encode_ms;
            stats_.write_ms += write_ms;
            if (write_ms > stats_.max_write_ms) stats_.max_write_ms = write_ms;
        } catch (...) {
            std::deque<std::string> failure_events;
            std::vector<std::vector<std::uint8_t>> dropped_buffers;
            {
                std::scoped_lock lock(mutex_);
                error_ = std::current_exception();
                closing_ = true;
                if (job) ++stats_.failed;
                failure_events.swap(pending_events_);
                if (job) {
                    failure_events.push_back("{\"type\":\"write_failed\",\"frame_id\":" + std::to_string(job->id) +
                                             ",\"requests\":" + collection::requests_json(job->requests) + '}');
                }
                for (auto& pending : queue_) {
                    failure_events.push_back("{\"type\":\"cancelled\",\"reason\":\"writer_error\",\"requests\":" +
                                             collection::requests_json(pending.requests) + '}');
                    if (pool_ && !pending.frame.pixels.empty())
                        dropped_buffers.push_back(std::move(pending.frame.pixels));
                }
                stats_.failed += queue_.size();
                queue_.clear();
                worker_stopped_ = true;
            }
            for (auto& buf : dropped_buffers) pool_->release(std::move(buf));
            // Best effort diagnostics: the failed disk itself may prevent journaling.
            try { flush_events_direct(failure_events); } catch (...) {}
            return;
        }
    }
}
} // namespace pubg_vision::dataset
