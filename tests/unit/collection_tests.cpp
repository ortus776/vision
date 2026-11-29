#include "collection/capture_scheduler.hpp"
#include "collection/collection_state.hpp"
#include "core/buffer_pool.hpp"
#include "dataset/dataset_writer.hpp"
#include "core/json.hpp"
#include "core/filesystem.hpp"
#include "input/button_edge.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <thread>

namespace {
using namespace pubg_vision;
int failures{};
void expect(bool ok, const char* name) { if (!ok) { ++failures; std::cerr << "FAIL: " << name << '\n'; } }
void scheduler_tests() {
    using collection::collection_state;
    using collection::CollectionState;
    expect(collection_state(false, false, true, true, false) == CollectionState::waiting,
           "foreground window alone does not enable collection");
    expect(collection_state(true, false, true, true, false) == CollectionState::user_paused,
           "F8 pause is distinct from never-started collection");
    expect(collection_state(true, true, true, false, false) == CollectionState::focus_paused,
           "enabled collector explains loss of focus");
    expect(collection_state(true, true, false, true, false) == CollectionState::recovering,
           "missing source is distinct from user pause");
    expect(collection_state(true, false, false, true, false) == CollectionState::user_paused,
           "source recovery cannot override user's pause");
    expect(collection_state(true, true, true, true, false) == CollectionState::collecting,
           "enabled ready foreground collector is active");
    expect(collection_state(false, false, false, false, true) == CollectionState::stopping,
           "stop takes precedence over every pause reason");
    input::LeftButtonEdge button;
    expect(button.update(true, false), "button down creates an edge");
    expect(!button.update(true, false) && !button.update(false, false), "holding button creates one burst");
    expect(!button.update(false, true) && button.update(true, false), "release rearms the next click");
    collection::CaptureScheduler s;
    expect(!s.next_deadline().has_value(), "inactive scheduler has no next deadline");
    s.click(0); expect(s.pending() == 0, "ready ignores clicks");
    s.set_active(true, 1000, "start");
    expect(s.next_deadline() == 6000, "idle active scheduler reports next periodic timer deadline");
    s.click(5990);
    expect(s.next_deadline() == 5990, "queued click earlier than timer moves next deadline");
    auto due = s.take_due(6000);
    expect(due.size() == 2 && due[0].reason == "click" && due[1].reason == "timer",
           "timer and click merge without losing origins");
    expect(s.take_due(6089).empty(), "future deadlines are not captured early");
    due = s.take_due(6090); expect(due.size() == 1 && due[0].burst_index == 1, "second burst frame at 100ms");
    due = s.take_due(6190); expect(due.size() == 1 && due[0].burst_index == 2, "third burst frame at 200ms");
    expect(s.take_due(10999).empty(), "click never moves timer phase");
    due = s.take_due(11000); expect(due.size() == 1 && due[0].reason == "timer", "timer remains anchored");
    s.click(11100); s.set_active(false, 11101, "focus");
    expect(s.pending() == 0 && s.stats().cancelled == 3, "focus pause cancels queued burst");
    s.set_active(true, 20000, "focus");
    expect(s.take_due(24999).empty(), "resume starts a new timer interval");
    expect(s.take_due(25000).size() == 1, "no catch-up after pause");
    s.click(25100); expect(s.take_due(25201).size() == 1 && s.stats().expired == 1,
                            "lateness drops expired request but preserves next frame");
    s.cancel(25201, "resize"); expect(s.pending() == 0, "resize cancels old geometry requests");
    collection::Settings small; small.max_pending = 2;
    collection::CaptureScheduler bounded(small); bounded.set_active(true, 0, "start"); bounded.click(0);
    expect(bounded.pending() == 2 && bounded.stats().overflow == 1, "pending queue is bounded");
    collection::Settings exact; exact.merge_window = 0;
    collection::CaptureScheduler boundary(exact); boundary.set_active(true, 0, "start"); boundary.click(0);
    expect(boundary.take_due(100).size() == 1 && boundary.stats().expired == 0, "100ms late still permitted");
    expect(boundary.take_due(101).size() == 1, "due requests outside merge window stay separate");
    bool invalid = false;
    try { small.burst_offsets = {0, 0}; collection::CaptureScheduler bad(small); }
    catch (const std::invalid_argument&) { invalid = true; }
    expect(invalid, "duplicate burst offsets rejected");
    expect(core::json_string("a\n\"\\") == "\"a\\u000a\\\"\\\\\"", "JSON escapes strings");
}

// Synthetic elapsed time, not a claim of a wall-clock hour on a graphics device.
void simulated_scenarios(collection::Millis duration, bool pauses) {
    std::set<std::uint64_t> accounted;
    std::uint64_t terminal_count{};
    collection::CaptureScheduler s({}, [&](const std::string& line) {
        if (line.find("\"type\":\"cancelled\"") != std::string::npos ||
            line.find("\"type\":\"skipped\"") != std::string::npos) {
            const auto start = line.find("\"event_id\":") + 11;
            const auto id = std::stoull(line.substr(start));
            expect(accounted.insert(id).second, "request has one terminal outcome");
            ++terminal_count;
        }
    });
    std::size_t high_water{};
    std::uint64_t delivered{}, timer_count{};
    s.set_active(true, 0, "start");
    for (collection::Millis now = 0; now <= duration; now += 10) {
        if (pauses && now % 30000 == 10000) s.set_active(false, now, "focus");
        if (pauses && now % 30000 == 11000) s.set_active(true, now, "focus");
        if (now % 70 == 0) s.click(now);
        if (pauses && now % 60000 == 20000) s.cancel(now, "resize");
        if (pauses && now % 10000 < 300) continue; // Deliberate scheduler stall.
        const auto due = s.take_due(now);
        for (const auto& r : due) {
            expect(accounted.insert(r.event_id).second, "delivered request is unique");
            ++delivered; if (r.reason == "timer") ++timer_count;
        }
        high_water = (std::max)(high_water, s.pending());
    }
    s.set_active(false, duration, "stop");
    expect(s.stats().requested == terminal_count + delivered, "all scenario requests are explained");
    expect(high_water <= 32, "synthetic queue stays bounded");
    if (!pauses) expect(timer_count == static_cast<std::uint64_t>(duration / 5000), "hour timer has exact count independent of clicks");
    std::cout << "Synthetic " << duration / 60000 << "min: requested=" << s.stats().requested
              << ", delivered=" << delivered << ", terminal_skips=" << terminal_count
              << ", pending_high_water=" << high_water << '\n';
}
void large_timer_jump() {
    collection::Settings settings; settings.periodic_interval = 1; settings.max_lateness = 0;
    std::vector<std::string> events;
    collection::CaptureScheduler scheduler(settings, [&](const std::string& event) { events.push_back(event); });
    scheduler.set_active(true, 0, "start"); events.clear();
    const auto due = scheduler.take_due(3600000);
    expect(due.size() == 1 && due[0].event_id == 3600000 && due[0].planned_ms == 3600000,
        "one-hour jump at 1ms accounts old deadlines and returns only a fresh timer");
    expect(scheduler.stats().requested == 3600000 && scheduler.stats().expired == 3599999,
        "aggregated timer counters preserve every requested deadline");
    expect(events.size() == 2 && events[0].find("\"type\":\"timer_skipped_range\"") != std::string::npos,
        "millions of skipped timers produce a bounded event list");
    settings.max_lateness = 60000; settings.max_pending = 2;
    events.clear();
    collection::CaptureScheduler overflow(settings, [&](const std::string& event) { events.push_back(event); });
    overflow.set_active(true, 0, "start"); events.clear();
    expect(overflow.take_due(60000).size() == 2 && overflow.stats().overflow == 59998,
        "timer overflow is aggregated while pending queue remains bounded");
    expect(events.size() == 4, "two accepted timers plus range and merge need only four events");
}
core::Frame frame() {
    core::Frame f; f.size = {2, 2}; f.source_size = {800, 600}; f.roi = {10, 20, 2, 2};
    f.pixels.assign(16, 255); return f;
}
void writer_tests() {
    const auto root = std::filesystem::path("build/collection-unit") /
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    std::mutex gate; std::condition_variable signal; bool entered = false, release = false;
    dataset::DatasetWriter w(root, 1, "{}", [&](const auto& path, auto, const auto&) {
        { std::unique_lock lock(gate); entered = true; signal.notify_all();
          signal.wait(lock, [&] { return release; }); }
        std::ofstream out(path, std::ios::binary); out << "encoded"; out.close();
        if (!out) throw std::runtime_error("test file write failed");
    });
    struct ReleaseGuard {
        std::mutex& gate; std::condition_variable& signal; bool& release;
        ~ReleaseGuard() { { std::scoped_lock lock(gate); release = true; } signal.notify_all(); }
    } cleanup{gate, signal, release};
    std::vector<collection::Request> request{{1, 1, 0, 0, "click"}};
    expect(w.try_enqueue(frame(), request), "first frame accepted");
    { std::unique_lock lock(gate); if (!signal.wait_for(lock, std::chrono::seconds(2), [&] { return entered; }))
        throw std::runtime_error("writer did not start the gated encoder"); }
    request[0].event_id = 2; expect(w.try_enqueue(frame(), request), "one waiting frame accepted");
    request[0].event_id = 3; expect(!w.try_enqueue(frame(), request), "slow encoder causes recorded queue rejection");
    { std::scoped_lock lock(gate); release = true; } signal.notify_all(); w.finish();
    expect(w.stats().saved == 2 && w.stats().rejected == 1 && w.stats().high_water == 1,
           "stop drains exactly the accepted bounded queue");
    const auto first_image = "images/" + w.session_id() + "_frame_00000001.png";
    expect(std::filesystem::exists(core::native_output_path(w.directory() / first_image)) &&
           !std::filesystem::exists(core::native_output_path(w.directory() / (first_image + ".tmp"))),
           "atomic rename removes temporary name");
    std::ifstream manifest(w.directory() / "frames.jsonl"); std::string line; int lines{};
    while (std::getline(manifest, line)) { ++lines; expect(line.find("\"source_qpc\":null") != std::string::npos,
                                                        "missing source time is explicit null");
        if (lines == 1) expect(line.find(core::json_string(first_image)) != std::string::npos,
                               "manifest references the session-qualified image name"); }
    expect(lines == 2, "manifest only references successfully written frames");
    dataset::DatasetWriter another(root / "another-output", 1, "{}", [](const auto& path, auto, const auto&) {
        std::ofstream out(path, std::ios::binary); out << "encoded";
    });
    expect(another.try_enqueue(frame(), request), "another session accepts its first frame");
    another.finish();
    const auto another_image = another.session_id() + "_frame_00000001.png";
    expect(std::filesystem::exists(another.directory() / "images" / another_image) &&
           std::filesystem::path(first_image).filename() != another_image,
           "first frames in different sessions and output roots have distinct filenames");
    dataset::DatasetWriter failed(root, 2, "{}", [](const auto&, auto, const auto&) {
        throw std::runtime_error("simulated disk full");
    });
    failed.try_enqueue(frame(), request);
    bool propagated = false;
    try { failed.finish(); } catch (const std::runtime_error&) { propagated = true; }
    expect(propagated && failed.stats().failed == 1 && failed.stats().saved == 0,
           "disk failure stops worker and propagates to caller");
    expect(std::filesystem::file_size(failed.directory() / "frames.jsonl") == 0,
           "failed PNG creates no manifest entry");
    auto pool = std::make_shared<core::BufferPool>(2);
    auto b1 = pool->acquire(64);
    const auto* ptr1 = b1.data();
    pool->release(std::move(b1));
    auto b2 = pool->acquire(64);
    expect(b2.size() == 64 && b2.data() == ptr1, "buffer pool reuses same allocation without resize");
    pool->release(std::move(b2));
    dataset::DatasetWriter pooled(root / "pooled-output", 1, "{}", [](const auto& path, auto, const auto&) {
        std::ofstream out(path, std::ios::binary); out << "encoded";
    }, false, pool);
    core::Frame pf = frame();
    pf.pixels = pool->acquire(16);
    std::fill(pf.pixels.begin(), pf.pixels.end(), static_cast<std::uint8_t>(255));
    expect(!pooled.reject_if_full(request), "non-full writer does not reject before capture");
    expect(pooled.try_enqueue(std::move(pf), request), "pooled writer accepts frame");
    pooled.finish();
    pooled.event("{\"type\":\"post_finish_marker\"}");
    std::ifstream pooled_events(pooled.directory() / "events.jsonl");
    std::string events_text((std::istreambuf_iterator<char>(pooled_events)), std::istreambuf_iterator<char>());
    expect(events_text.find("\"writer_accepted\"") != std::string::npos &&
           events_text.find("\"post_finish_marker\"") != std::string::npos,
           "async writer flushes queued events before finish and supports post-finish events");
    const auto blocker = root / "file-instead-of-directory";
    { std::ofstream out(blocker); out << 'x'; }
    propagated = false;
    try { dataset::DatasetWriter invalid(blocker, 1, "{}", [](const auto&, auto, const auto&) {}); }
    catch (const std::filesystem::filesystem_error&) { propagated = true; }
    expect(propagated, "invalid disk destination is rejected at startup");
}
void directory_collisions() {
    const auto root = std::filesystem::path("build/collection-unit") / ("directories_" + std::to_string(core::utc_milliseconds()));
    std::array<std::filesystem::path, 8> paths;
    std::array<std::thread, 8> workers;
    std::array<std::exception_ptr, 8> errors;
    for (std::size_t i = 0; i < workers.size(); ++i)
        workers[i] = std::thread([&, i] { try { paths[i] = core::unique_directory(root, "same_stamp"); } catch (...) { errors[i] = std::current_exception(); } });
    for (auto& worker : workers) worker.join();
    for (auto error : errors) if (error) std::rethrow_exception(error);
    expect(std::set<std::filesystem::path>(paths.begin(), paths.end()).size() == workers.size(),
        "concurrent output reservations with identical timestamps cannot collide");
}
void trace_tests() {
    const auto root = std::filesystem::path("build/collection-unit") / ("trace_" + std::to_string(core::utc_milliseconds()));
    std::filesystem::create_directories(root);
    dataset::TraceWriter writer(root / "trace.jsonl", 4);
    std::set<std::string> accepted;
    for (int i = 0; i < 1000; ++i) {
        auto line = "{\"qpc\":" + std::to_string(i) + '}';
        if (writer.try_event(line)) accepted.insert(line);
    }
    writer.finish(); writer.finish();
    const auto stats = writer.stats();
    expect(stats.written == accepted.size() && stats.written + stats.dropped == 1000 && stats.high_water <= 4,
           "trace queue is bounded and accounts for every accepted or dropped record");
    std::ifstream file(root / "trace.jsonl"); std::string line; std::set<std::string> written;
    while (std::getline(file, line)) written.insert(line);
    expect(written == accepted, "finish drains exactly the accepted trace records");
    expect(!writer.try_event("{}") && writer.stats().dropped == stats.dropped + 1,
           "late diagnostics are counted after trace close");
    bool rejected{};
    try { dataset::TraceWriter invalid(root / "missing/trace.jsonl"); }
    catch (const std::runtime_error&) { rejected = true; }
    expect(rejected, "trace startup fails explicitly for an unavailable destination");
}
} // namespace
int main() {
    try { scheduler_tests(); large_timer_jump(); simulated_scenarios(600000, true); simulated_scenarios(3600000, false); writer_tests(); directory_collisions(); trace_tests(); }
    catch (const std::exception& ex) { ++failures; std::cerr << ex.what() << '\n'; }
    return failures ? 1 : 0;
}
