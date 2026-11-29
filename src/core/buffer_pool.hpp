#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace pubg_vision::core {

// Thread-safe bounded free-list for large pixel buffers (e.g., 640x640x4 = 1.64 MiB).
// Keeps buffers at their existing size so callers can overwrite bytes directly without
// heap reallocation, zero-initialization, or OS page faults.
class BufferPool {
public:
    explicit BufferPool(std::size_t max_cached = 24) : max_cached_(max_cached) {}

    [[nodiscard]] std::vector<std::uint8_t> acquire(std::size_t size) {
        std::vector<std::uint8_t> buffer;
        {
            std::scoped_lock lock(mutex_);
            for (std::size_t i = free_.size(); i-- > 0;) {
                if (free_[i].size() == size) {
                    buffer = std::move(free_[i]);
                    free_.erase(free_.begin() + static_cast<std::ptrdiff_t>(i));
                    return buffer;
                }
            }
            if (!free_.empty()) {
                buffer = std::move(free_.back());
                free_.pop_back();
            }
        }
        buffer.resize(size);
        return buffer;
    }

    void release(std::vector<std::uint8_t> buffer) noexcept {
        if (buffer.empty()) return;
        try {
            std::scoped_lock lock(mutex_);
            if (free_.size() < max_cached_) free_.push_back(std::move(buffer));
        } catch (...) {}
    }

private:
    std::size_t max_cached_;
    std::mutex mutex_;
    std::vector<std::vector<std::uint8_t>> free_;
};

} // namespace pubg_vision::core
