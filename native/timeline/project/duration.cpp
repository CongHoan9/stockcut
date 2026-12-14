// ============================================================================
// [ĐÁNH GIÁ ĐIỂM NGHẼN HỆ THỐNG]:
// 1. Duyệt cây phân cấp đệ quy trong Hot Path 60 FPS:
//    - Duyệt qua lại các node timeline làm phát sinh cache miss và chi phí con trỏ.
// 2. Kế thừa template lặp lại ở mỗi khung hình:
//    - Hỏi quan hệ cha-con liên tục làm giảm hiệu suất xử lý khung hình.
//
// [HƯỚNG KHẮC PHỤC TRIỆT ĐỂ — KHÔNG VÁ]:
// 1. Kế thừa 1 lần duy nhất ở Cold Path & Bộ nhớ chia sẻ:
//    - Con trỏ trực tiếp vào bộ nhớ phẳng của cha, đọc O(1) không duyệt cây.
// 2. Bitboard Layer Masking & Ngăn xếp lịch sử StateInfo:
//    - Lọc trạng thái layer bằng bitmask 64-bit và lưu vết vi sai kiểu Stockfish.
// ============================================================================
// Bottleneck: the preparation pass scans raw project JSON repeatedly, so its cost
// is proportional to items multiplied by field lookups and keyframes.
// Optimization path: tokenize once, use byType function tables and explicit
// template specializations for media-specific accumulation. Remaining ifs validate
// untrusted JSON bounds/syntax; they are not repeated per-media business rules.
#include "duration.h"
#include "ds.h"
#include "json.h"
#include "parse.h"
#include <bit>
namespace stockcut::timeline::project
{
    namespace
    {
        constexpr usize ENDPOINT_COUNT   = 2;
        constexpr usize KEYFRAME_MODE_NB = 2;

        // Anonymous duration accumulator stream: [0]=bit_cast<u64>(maxItem), [1]=bit_cast<u64>(maxAudio), [2]=flags.
        using DurationAcc = MultiArray<u64, 3>;
        [[nodiscard]] [[gnu::always_inline]] inline double da_max_item(const DurationAcc &d) noexcept { return std::bit_cast<double>(d[0]); }
        [[nodiscard]] [[gnu::always_inline]] inline double da_max_audio(const DurationAcc &d) noexcept { return std::bit_cast<double>(d[1]); }
        [[gnu::always_inline]] inline void da_set_max_item(DurationAcc &d, double v) noexcept { d[0] = std::bit_cast<u64>(v); }
        [[gnu::always_inline]] inline void da_set_max_audio(DurationAcc &d, double v) noexcept { d[1] = std::bit_cast<u64>(v); }
                // Accumulates valid non-audio endpoints into the project visual-duration maximum.
        template <MediaType Type>
        void accumulateEndpoint(double value, DurationAcc &duration)
        {
            if (value > 0 && value < PROJECT_TIME_SENTINEL_MS && value > da_max_item(duration))
                da_set_max_item(duration, value);
        }
        // Specializes audio endpoints into their independent duration maximum.
        template <>
        void accumulateEndpoint<MediaType::Audio>(double value, DurationAcc &duration)
        {
            if (value > 0 && value < PROJECT_TIME_SENTINEL_MS && value > da_max_audio(duration))
                da_set_max_audio(duration, value);
        }
        using TypedEndpointAccumulator = void (*)(double, DurationAcc &);
        constexpr MultiArray<TypedEndpointAccumulator, MEDIA_TYPE_NB> kEndpointByType = {{
            &accumulateEndpoint<MediaType::None>,
            &accumulateEndpoint<MediaType::Background>,
            &accumulateEndpoint<MediaType::Video>,
            &accumulateEndpoint<MediaType::Image>,
            &accumulateEndpoint<MediaType::Path>,
            &accumulateEndpoint<MediaType::Text>,
            &accumulateEndpoint<MediaType::Audio>}};
        // Resolves an input type name to its compile-time-specialized accumulator row.
        MediaType readItemMediaType(const JsonReader &json, u32 itemStart)
        {
            u32 typeStart = 0, typeEnd = 0;
            if (json.field(itemStart, "type", typeStart, typeEnd))
            {
                MultiArray<char, 32> typeBuf;
                if (json.readStringValue(typeStart, typeEnd, typeBuf.data(), static_cast<u32>(typeBuf.size())))
                {
                    return make_media_type(typeBuf.data());
                }
            }
            return MediaType::None;
        }
        // Reads a positive configured duration, which takes precedence over inferred endpoints.
        bool readConfigDuration(const JsonReader &json, double &duration)
        {
            u32 configStart = 0, configEnd = 0;
            return json.field(0, "config", configStart, configEnd) &&
                   json.isObject(configStart, configEnd) &&
                   json.numberField(configStart, "durationMs", duration) &&
                   duration > 0;
        }
        // Locates and validates the required top-level timeline array.
        bool readTimelineBounds(const JsonReader &json, u32 &timelineStart, u32 &timelineEnd)
        {
            return json.field(0, "timeline", timelineStart, timelineEnd) &&
                   json.isArray(timelineStart, timelineEnd);
        }
        bool inheritedGroupField(
            const JsonReader &json,
            u32 itemStart,
            const char *fieldName,
            u32 &valueStart,
            u32 &valueEnd)
        {
            u32 contextStart = 0, contextEnd = 0;
            if (!json.field(itemStart, "_nativeGroup", contextStart, contextEnd) ||
                !json.isArray(contextStart, contextEnd))
                return false;
            bool found = false;
            u32 cursor = contextStart + 1;
            while (cursor < contextEnd)
            {
                u32 groupStart = 0, groupEnd = 0;
                if (!json.nextArrayValue(cursor, contextEnd, groupStart, groupEnd))
                    break;
                if (json.isObject(groupStart, groupEnd) &&
                    json.field(groupStart, fieldName, valueStart, valueEnd))
                    found = true;
            }
            return found;
        }
        // Accumulates endpoints and optional keyframe extents for one compile-time item mode.
        template <MediaType Type, bool HasKeyframes>
        void accumulateProjectItem(const JsonReader &json, u32 itemStart,
                                   u32 keyframesStart, u32 keyframesEnd,
                                   DurationAcc &duration)
        {
            constexpr MultiArray<const char *, ENDPOINT_COUNT> endpointNames = {{"start", "end"}};
            u32 startValueStart = 0, startValueEnd = 0;
            bool hasStart = json.field(
                itemStart, "start", startValueStart, startValueEnd);
            if (!hasStart)
                hasStart = inheritedGroupField(
                    json, itemStart, "start", startValueStart, startValueEnd);
            for (usize endpoint = 0; endpoint < ENDPOINT_COUNT; ++endpoint)
            {
                u32 valueStart = 0, valueEnd = 0;
                double value = 0;
                bool hasValue = false;
                if (endpoint == 0)
                {
                    valueStart = startValueStart;
                    valueEnd = startValueEnd;
                    hasValue = hasStart;
                }
                else
                {
                    hasValue = json.field(
                        itemStart, endpointNames[endpoint], valueStart, valueEnd);
                    if (!hasValue)
                        hasValue = inheritedGroupField(
                            json, itemStart, endpointNames[endpoint], valueStart, valueEnd);
                }
                if (!hasValue)
                    continue;
                if (json.valueIsPercent(valueStart, valueEnd))
                {
                    duration[2] |= static_cast<u64>(PROJECT_DURATION_HAS_PERCENT_TIMES);
                    continue;
                }
                if (!json.timeValue(valueStart, valueEnd, value))
                    continue;
                kEndpointByType[static_cast<usize>(Type)](value, duration);
            }
            if constexpr (HasKeyframes)
            {
                double itemStartMs = 0;
                if (hasStart && !json.timeValue(
                                    startValueStart, startValueEnd, itemStartMs))
                    itemStartMs = 0;
                u32 propCur = keyframesStart + 1;
                while (propCur < keyframesEnd)
                {
                    u32 kStart = 0, kEnd = 0, arrStart = 0, arrEnd = 0;
                    if (!json.nextObjectField(propCur, keyframesEnd, kStart, kEnd, arrStart, arrEnd))
                        break;
                    if (!json.isArray(arrStart, arrEnd))
                        continue;
                    u32 ptCur = arrStart + 1;
                    while (ptCur < arrEnd)
                    {
                        u32 ptStart = 0, ptEnd = 0;
                        if (!json.nextArrayValue(ptCur, arrEnd, ptStart, ptEnd))
                            break;
                        if (!json.isObject(ptStart, ptEnd))
                            continue;
                        u32 atStart = 0, atEnd = 0;
                        double atMs = 0;
                        if (json.field(ptStart, "at", atStart, atEnd) &&
                            !json.valueIsPercent(atStart, atEnd) &&
                            json.timeValue(atStart, atEnd, atMs))
                        {
                            const double candidate = itemStartMs + atMs;
                            if (atMs > 0 && candidate > da_max_item(duration) &&
                                candidate < PROJECT_TIME_SENTINEL_MS)
                            {
                                da_set_max_item(duration, candidate);
                            }
                        }
                    }
                }
            }
        }
        // Dispatches by normalized media type and keyframe presence with no per-item policy branch.
        using ProjectItemAccumulator = void (*)(const JsonReader &, u32, u32, u32,
                                                DurationAcc &);
        template <MediaType Type>
        constexpr MultiArray<ProjectItemAccumulator, KEYFRAME_MODE_NB> kKeyframeModes = {{
            &accumulateProjectItem<Type, false>,
            &accumulateProjectItem<Type, true>}};
        constexpr MultiArray<ProjectItemAccumulator, MEDIA_TYPE_NB, KEYFRAME_MODE_NB> kByType = {{
            kKeyframeModes<MediaType::None>,
            kKeyframeModes<MediaType::Background>,
            kKeyframeModes<MediaType::Video>,
            kKeyframeModes<MediaType::Image>,
            kKeyframeModes<MediaType::Path>,
            kKeyframeModes<MediaType::Text>,
            kKeyframeModes<MediaType::Audio>}};
    } // namespace
    // Computes configured or inferred project duration directly from a non-owning JSON span.
    DurationResult computeProjectDuration(const char *jsonData, u32 length)
    {
        DurationResult result{-1.0, 0, 0};
        if (!jsonData || !length)
            return result;
        const JsonReader json(jsonData, length);
        if (!json.isObjectDocument())
            return result;
        double configuredDuration = 0;
        if (readConfigDuration(json, configuredDuration))
        {
            result.durationMs = configuredDuration;
            return result;
        }
        u32 timelineStart = 0, timelineEnd = 0;
        if (!readTimelineBounds(json, timelineStart, timelineEnd))
            return result;
        DurationAcc duration{};
        u32 cursor = timelineStart + 1;
        while (cursor < timelineEnd)
        {
            u32 itemStart = 0, itemEnd = 0;
            if (!json.nextArrayValue(cursor, timelineEnd, itemStart, itemEnd))
                break;
            if (!json.isObject(itemStart, itemEnd))
                continue;
            const MediaType mType = readItemMediaType(json, itemStart);
            if (mType == MediaType::None)
                continue;
            ++result.itemCount;
            const usize mediaType = static_cast<usize>(mType);
            u32 tracksStart = 0, tracksEnd = 0;
            const usize hasTracks = static_cast<usize>(
                json.field(itemStart, "tracks", tracksStart, tracksEnd) &&
                json.isObject(tracksStart, tracksEnd));
            kByType[mediaType][hasTracks](
                json, itemStart, tracksStart, tracksEnd, duration);
        }
        const double maxItem  = da_max_item(duration);
        const double maxAudio = da_max_audio(duration);
        result.durationMs = maxItem > maxAudio ? maxItem : maxAudio;
        result.flags = static_cast<u32>(duration[2]);
        return result;
    }
} // namespace stockcut::timeline::project