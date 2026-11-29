#include "postprocess/postprocessor.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace pubg_vision::postprocess {
namespace {
struct IndexedCandidate {
    inference::Candidate candidate;
    double area{};
    std::size_t order{};
};
bool valid(inference::Box b) noexcept {
    return std::isfinite(b.left) && std::isfinite(b.top) && std::isfinite(b.right) &&
        std::isfinite(b.bottom) && b.right > b.left && b.bottom > b.top;
}
double iou(const IndexedCandidate& a, const IndexedCandidate& b) noexcept {
    const double iw = static_cast<double>((std::min)(a.candidate.box.right, b.candidate.box.right)) -
                      static_cast<double>((std::max)(a.candidate.box.left, b.candidate.box.left));
    if (iw <= 0.0) return 0.0;
    const double ih = static_cast<double>((std::min)(a.candidate.box.bottom, b.candidate.box.bottom)) -
                      static_cast<double>((std::max)(a.candidate.box.top, b.candidate.box.top));
    if (ih <= 0.0) return 0.0;
    const double overlap = iw * ih;
    return overlap / (a.area + b.area - overlap);
}
}
std::vector<inference::Detection> decode(std::span<const inference::Candidate> candidates,
    const inference::Transform& t, const inference::ModelSpec& spec,
    const inference::PostprocessSettings& settings) {
    spec.validate(); settings.validate();
    if (!t.source_size.valid() || !std::isfinite(t.scale_x) || !std::isfinite(t.scale_y) ||
        t.scale_x <= 0 || t.scale_y <= 0)
        throw std::invalid_argument("invalid inverse letterbox transform");
    std::vector<IndexedCandidate> filtered;
    filtered.reserve((std::min)(candidates.size(), settings.max_candidates));
    for (std::size_t idx = 0; idx < candidates.size(); ++idx) {
        const auto& c = candidates[idx];
        if (!valid(c.box) || !std::isfinite(c.confidence) || c.confidence < settings.confidence_threshold ||
            c.confidence > 1 || c.class_id < 0 || static_cast<std::size_t>(c.class_id) >= spec.classes.size()) continue;
        const double area = (static_cast<double>(c.box.right) - c.box.left) *
                            (static_cast<double>(c.box.bottom) - c.box.top);
        filtered.push_back({c, area, idx});
    }
    const auto by_confidence = [](const IndexedCandidate& a, const IndexedCandidate& b) noexcept {
        if (a.candidate.confidence != b.candidate.confidence)
            return a.candidate.confidence > b.candidate.confidence;
        return a.order < b.order;
    };
    if (filtered.size() > settings.max_candidates) {
        std::nth_element(filtered.begin(),
                         filtered.begin() + static_cast<std::ptrdiff_t>(settings.max_candidates),
                         filtered.end(), by_confidence);
        filtered.resize(settings.max_candidates);
    }
    std::sort(filtered.begin(), filtered.end(), by_confidence);
    // NMS operates on original input-tensor boxes. Clipping must not change IoU.
    std::vector<IndexedCandidate> kept;
    const auto capacity = (std::min)(filtered.size(), settings.max_detections);
    if (!spec.output_has_nms) kept.reserve(capacity);
    std::vector<inference::Detection> result;
    result.reserve(capacity);
    const float inv_scale_x = 1.0F / t.scale_x;
    const float inv_scale_y = 1.0F / t.scale_y;
    const float pad_left = static_cast<float>(t.padding_left);
    const float pad_top = static_cast<float>(t.padding_top);
    const float src_w = static_cast<float>(t.source_size.width);
    const float src_h = static_cast<float>(t.source_size.height);
    for (const auto& item : filtered) {
        const auto& c = item.candidate;
        const bool suppressed = !spec.output_has_nms && std::any_of(kept.begin(), kept.end(), [&](const auto& other) {
            return other.candidate.class_id == c.class_id && iou(other, item) > settings.nms_iou;
        });
        if (suppressed) continue;
        inference::Box box{
            (c.box.left - pad_left) * inv_scale_x,
            (c.box.top - pad_top) * inv_scale_y,
            (c.box.right - pad_left) * inv_scale_x,
            (c.box.bottom - pad_top) * inv_scale_y};
        if (!valid(box)) continue;
        box.left = std::clamp(box.left, 0.F, src_w);
        box.right = std::clamp(box.right, 0.F, src_w);
        box.top = std::clamp(box.top, 0.F, src_h);
        box.bottom = std::clamp(box.bottom, 0.F, src_h);
        if (!valid(box)) continue;
        if (!spec.output_has_nms) kept.push_back(item);
        result.push_back({box, c.confidence, c.class_id});
        if (result.size() == settings.max_detections) break;
    }
    return result;
}
} // namespace pubg_vision::postprocess
