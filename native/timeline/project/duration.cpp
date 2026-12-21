// ============================================================================
// native/timeline/project/duration.cpp
// PURE BINARY DOCARENA PROJECT DURATION SOLVER (ZERO JSON!)
// ============================================================================
#include "duration.h"
#include "ds.h"
#include "parse.h"
#include <bit>

namespace stockcut::timeline::project {
namespace {
constexpr usize ENDPOINT_COUNT   = 2;
constexpr usize KEYFRAME_MODE_NB = 2;

using DurationAcc = MultiArray<u64, 3>;
[[nodiscard]] [[gnu::always_inline]] inline double da_max_item(const DurationAcc& d) noexcept { return std::bit_cast<double>(d[0]); }
[[nodiscard]] [[gnu::always_inline]] inline double da_max_audio(const DurationAcc& d) noexcept { return std::bit_cast<double>(d[1]); }
[[gnu::always_inline]] inline void da_set_max_item(DurationAcc& d, double v) noexcept { d[0] = std::bit_cast<u64>(v); }
[[gnu::always_inline]] inline void da_set_max_audio(DurationAcc& d, double v) noexcept { d[1] = std::bit_cast<u64>(v); }

template <MediaType Type>
void accumulateEndpoint(double value, DurationAcc& duration) {
    if (value > 0 && value < PROJECT_TIME_SENTINEL_MS && value > da_max_item(duration))
        da_set_max_item(duration, value);
}

template <>
void accumulateEndpoint<MediaType::Audio>(double value, DurationAcc& duration) {
    if (value > 0 && value < PROJECT_TIME_SENTINEL_MS && value > da_max_audio(duration))
        da_set_max_audio(duration, value);
}

using TypedEndpointAccumulator = void (*)(double, DurationAcc&);
constexpr MultiArray<TypedEndpointAccumulator, MEDIA_TYPE_NB> kEndpointByType = {{
    &accumulateEndpoint<MediaType::None>,
    &accumulateEndpoint<MediaType::Background>,
    &accumulateEndpoint<MediaType::Video>,
    &accumulateEndpoint<MediaType::Image>,
    &accumulateEndpoint<MediaType::Path>,
    &accumulateEndpoint<MediaType::Text>,
    &accumulateEndpoint<MediaType::Audio>
}};

MediaType readItemMediaType(const lang::DocArena& doc, u32 itemNode) {
    u32 typeNode = INVALID_U32;
    if (doc.field(itemNode, "type", typeNode)) {
        MultiArray<char, 32> typeBuf;
        if (doc.readStringValue(typeNode, typeBuf.data(), static_cast<u32>(typeBuf.size()))) {
            return make_media_type(typeBuf.data());
        }
    }
    return MediaType::None;
}

bool readConfigDuration(const lang::DocArena& doc, double& duration) {
    u32 cfgNode = INVALID_U32;
    return doc.field(doc.root(), "config", cfgNode) &&
           doc.isObject(cfgNode) &&
           doc.numberField(cfgNode, "durationMs", duration) &&
           duration > 0.0;
}

bool readTimelineNode(const lang::DocArena& doc, u32& tlNode) {
    return doc.field(doc.root(), "timeline", tlNode) && doc.isArray(tlNode);
}

bool inheritedGroupField(const lang::DocArena& doc, u32 itemNode, StringSpan fieldName, u32& outVal) {
    u32 ctxArr = INVALID_U32;
    if (!doc.field(itemNode, "_nativeGroup", ctxArr) || !doc.isArray(ctxArr)) return false;
    bool found = false;
    u32 cur = doc.first_elem(ctxArr);
    u32 grp = INVALID_U32;
    while (doc.nextArrayValue(cur, grp)) {
        if (doc.isObject(grp) && doc.field_span(grp, fieldName, outVal)) found = true;
    }
    return found;
}

template <MediaType Type, bool HasKeyframes>
void accumulateProjectItem(const lang::DocArena& doc, u32 itemNode, u32 tracksNode, DurationAcc& duration) {
    u32 startNode = INVALID_U32;
    bool hasStart = doc.field(itemNode, "start", startNode);
    if (!hasStart) hasStart = inheritedGroupField(doc, itemNode, StringSpan{"start", 5u}, startNode);

    for (usize endpoint = 0; endpoint < ENDPOINT_COUNT; ++endpoint) {
        u32 valNode = INVALID_U32;
        bool hasValue = false;
        if (endpoint == 0) {
            valNode = startNode;
            hasValue = hasStart;
        } else {
            hasValue = doc.field(itemNode, "end", valNode);
            if (!hasValue) hasValue = inheritedGroupField(doc, itemNode, StringSpan{"end", 3u}, valNode);
        }
        if (!hasValue) continue;
        if (doc.valueIsPercent(valNode)) {
            duration[2] |= static_cast<u64>(PROJECT_DURATION_HAS_PERCENT_TIMES);
            continue;
        }
        double value = 0.0;
        if (!doc.timeValue(valNode, value)) continue;
        kEndpointByType[static_cast<usize>(Type)](value, duration);
    }

    if constexpr (HasKeyframes) {
        double itemStartMs = 0.0;
        if (hasStart && !doc.timeValue(startNode, itemStartMs)) itemStartMs = 0.0;
        u32 propCur = doc.first_field(tracksNode);
        StringSpan propKey{};
        u32 arrNode = INVALID_U32;
        while (doc.nextObjectField(propCur, propKey, arrNode)) {
            if (!doc.isArray(arrNode)) continue;
            u32 ptCur = doc.first_elem(arrNode);
            u32 ptNode = INVALID_U32;
            while (doc.nextArrayValue(ptCur, ptNode)) {
                if (!doc.isObject(ptNode)) continue;
                u32 atNode = INVALID_U32;
                double atMs = 0.0;
                if (doc.field(ptNode, "at", atNode) && !doc.valueIsPercent(atNode) && doc.timeValue(atNode, atMs)) {
                    const double candidate = itemStartMs + atMs;
                    if (atMs > 0.0 && candidate > da_max_item(duration) && candidate < PROJECT_TIME_SENTINEL_MS) {
                        da_set_max_item(duration, candidate);
                    }
                }
            }
        }
    }
}

using ProjectItemAccumulator = void (*)(const lang::DocArena&, u32, u32, DurationAcc&);
template <MediaType Type>
constexpr MultiArray<ProjectItemAccumulator, KEYFRAME_MODE_NB> kKeyframeModes = {{
    &accumulateProjectItem<Type, false>,
    &accumulateProjectItem<Type, true>
}};
constexpr MultiArray<MultiArray<ProjectItemAccumulator, KEYFRAME_MODE_NB>, MEDIA_TYPE_NB> kItemAccumulators = {{
    kKeyframeModes<MediaType::None>,
    kKeyframeModes<MediaType::Background>,
    kKeyframeModes<MediaType::Video>,
    kKeyframeModes<MediaType::Image>,
    kKeyframeModes<MediaType::Path>,
    kKeyframeModes<MediaType::Text>,
    kKeyframeModes<MediaType::Audio>
}};

} // namespace

DurationResult computeProjectDurationDoc(const lang::DocArena& doc) noexcept {
    DurationResult result{-1.0, 0, 0};
    if (!doc.isObjectDocument()) return result;
    u32 tlNode = INVALID_U32;
    if (!readTimelineNode(doc, tlNode)) return result;

    double configDuration = 0.0;
    const bool hasConfigDuration = readConfigDuration(doc, configDuration);
    DurationAcc duration{{0ULL, 0ULL, 0ULL}};
    u32 cur = doc.first_elem(tlNode);
    u32 itemNode = INVALID_U32;
    while (doc.nextArrayValue(cur, itemNode)) {
        ++result.itemCount;
        if (!doc.isObject(itemNode)) continue;
        u32 tracksNode = INVALID_U32;
        const bool hasTracks = doc.field(itemNode, "tracks", tracksNode) && doc.isObject(tracksNode);
        const MediaType type = readItemMediaType(doc, itemNode);
        kItemAccumulators[static_cast<usize>(type)][hasTracks ? 1 : 0](doc, itemNode, tracksNode, duration);
    }

    result.flags = static_cast<u32>(duration[2]);
    if (hasConfigDuration) {
        result.durationMs = configDuration;
    } else {
        const double mx = (da_max_item(duration) > da_max_audio(duration)) ? da_max_item(duration) : da_max_audio(duration);
        result.durationMs = mx > 0.0 ? mx : 0.0;
    }
    return result;
}

DurationResult computeProjectDuration(const char* source, u32 length) {
    DurationResult result{-1.0, 0, 0};
    if (!source || length == 0u) return result;
    lang::DocArena doc{};
    lang::LangDiag diag{};
    MultiArray<char, 128> msg{};
    if (!lang::compile_project_source(source, length, doc, diag, msg.data(), static_cast<u32>(msg.size()))) {
        return result;
    }
    return computeProjectDurationDoc(doc);
}

} // namespace stockcut::timeline::project
