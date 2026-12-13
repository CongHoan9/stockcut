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
#include "compiler.h"
#include "dsp.h"
#include "manager.h"
#include "position.h"
#include "../group.h"
#include "json.h"
#include "text/fmap.h"
#include "text/flow.h"
#include "text/preset.h"
#include "renderer.h"
#include "effect/fuse.h"
#include "core/ds.h"
#include "core/diff.h"
#include "core/hash.h"
#include "core/parse.h"
#include "io/stream.h"
#include "io/registry.h"
#include "templates.h"
#include "property/props.h"
#include "property/box.h"
#include "geom/curve.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
namespace stockcut::timeline::project
{
    namespace
    {
        constexpr u32 MAX_OBJECT_FIELDS = 256;
        constexpr u32 MAX_TEMPLATE_NAME = 128;
        constexpr u32 MAX_TEMPLATE_TYPE = 32;
        constexpr u32 MAX_TEMPLATE_EFFECT = 64;
        constexpr u32 MAX_CLASS_TOKENS = 64;
        constexpr u32 MAX_STYLE_VALUE_TEXT = 512;
        constexpr u32 MAX_CSS_DECLARATION_TEXT = 4096;
        constexpr u32 MAX_INLINE_VOLUME_TEXT = 2048;
        constexpr u32 MAX_FULL_TEXT_BYTES = 2048;
        constexpr u32 MAX_FULL_TEXT_CHARS = 1024;
        constexpr u32 MAX_CLASS_LIST_TEXT = 1024;
        constexpr u32 MAX_SOURCE_PATH_TEXT = 1024;
        constexpr u32 MAX_KEY_TEXT = 256;
        constexpr u32 MAX_TOKEN_TEXT = 64;
        constexpr u32 MAX_SHORT_TEXT = 32;
        constexpr u32 MAX_TEMPLATE_HIERARCHY_DEPTH = 16;
        constexpr u32 MAX_COMPILED_AUDIO_CLIPS = MAX_AUDIO_TRACKS - 1;
        constexpr double MAX_AUDIO_VOLUME = 2.0;
        constexpr double DEFAULT_BG_Z_INDEX = -1.0;

        // Resolve canonical MediaType & CtrlDef ID through Load-Once CtrlReg (supports custom Control inheritance)
        [[nodiscard]] inline MediaType resolveCtrlMediaType(
            const char* name, u16* outTypeId = nullptr, bool* outIsFx = nullptr
        ) noexcept {
            if (name && name[0]) {
                if (const u16 cid = CtrlReg::get().find(name); cid != 0u) {
                    if (const CtrlDef* cd = CtrlReg::get().def(cid)) {
                        if (outTypeId) *outTypeId = cid;
                        if (outIsFx) *outIsFx = (cd->kind() == Kind::Fx);
                        return ctrl_media(cd->kind());
                    }
                }
            }
            if (outTypeId) *outTypeId = 0u;
            if (outIsFx) *outIsFx = cstr_equal(name, "effect");
            return make_media_type(name);
        }

        // Quick scan: does an item JSON object declare per-unit rules (so flat Text enters FlowArena)?
        [[nodiscard]] inline bool has_unit_rules(const JsonReader& json, u32 itemStart) noexcept {
            u32 s = 0u, e = 0u;
            if (json.field(itemStart, "onEvalUnit", s, e) || json.field(itemStart, "onEmit", s, e) ||
                json.field(itemStart, "unitEffects", s, e) || json.field(itemStart, "split", s, e)) {
                return true;
            }
            u32 fxS = 0u, fxE = 0u;
            if (!json.field(itemStart, "effects", fxS, fxE) || !json.isArray(fxS, fxE)) return false;
            u32 cur = fxS + 1u, elS = 0u, elE = 0u;
            while (json.nextArrayValue(cur, fxE, elS, elE)) {
                if (!json.isObject(elS, elE)) continue;
                if (json.field(elS, "split", s, e) || json.field(elS, "when", s, e) ||
                    json.field(elS, "stagger", s, e) || json.field(elS, "unitEffects", s, e) ||
                    json.field(elS, "onEvalUnit", s, e) || json.field(elS, "onEmit", s, e)) {
                    return true;
                }
            }
            return false;
        }

        [[nodiscard]] inline u32 jsonContainerBodyStart(const JsonReader& json, u32 s, u32 e) noexcept {
            const char* d = json.data();
            while (s < e && curve::is_space_ch(d[s])) ++s;
            return (s < e) ? (s + 1u) : e;
        }

        // Scoped Declarative Curve Registry ("curves": { "name": "spec" }) with Lexical Inheritance
        struct CurveTable {
            static constexpr u32 MAX_ENTRIES = 32u;
            MultiArray<u64, MAX_ENTRIES> hashes{};
            MultiArray<u32, MAX_ENTRIES> tokens{};
            u32 count = 0u;
            const CurveTable* parent = nullptr;

            explicit CurveTable(const CurveTable* parentTable = nullptr) noexcept
                : parent(parentTable) {}

            [[nodiscard]] static inline u64 hashName64(const char* s, u32 n) noexcept {
                u64 h = FNV1A_64_OFFSET;
                for (u32 i = 0u; i < n; ++i) h = fnv1a_64_step(h, static_cast<u8>(s[i]));
                return h;
            }

            [[nodiscard]] inline u32 findLocal(const char* name, u32 len) const noexcept {
                if (!name || len == 0u) return curve::CURVE_INVALID;
                const u64 h = hashName64(name, len);
                for (u32 i = count; i > 0u; --i) {
                    if (hashes[i - 1u] == h) return tokens[i - 1u];
                }
                return curve::CURVE_INVALID;
            }

            [[nodiscard]] inline u32 resolve(
                KfArena& arena, const char* spec, u32 len
            ) const noexcept {
                if (!spec) return curve::CURVE_INVALID;
                while (len > 0u && curve::is_space_ch(*spec)) { ++spec; --len; }
                while (len > 0u && curve::is_space_ch(spec[len - 1u])) --len;
                if (len == 0u) return curve::CURVE_INVALID;

                for (const CurveTable* cur = this; cur != nullptr; cur = cur->parent) {
                    const u32 found = cur->findLocal(spec, len);
                    if (found != curve::CURVE_INVALID) return found;
                }
                return curve::parse(arena, spec, len);
            }

            [[nodiscard]] inline u32 resolveField(
                KfArena& arena, const JsonReader& json, u32 valStart, u32 valEnd
            ) const noexcept {
                MultiArray<char, 512> specBuf{};
                if (!json.readStringValue(valStart, valEnd, specBuf.data(), static_cast<u32>(specBuf.size()))) {
                    return curve::CURVE_INVALID;
                }
                const u32 specLen = static_cast<u32>(std::strlen(specBuf.data()));
                return resolve(arena, specBuf.data(), specLen);
            }

            [[nodiscard]] inline bool load(
                const JsonReader& json, u32 objStart, KfArena& arena
            ) noexcept {
                u32 cs = 0u, ce = 0u;
                if (!json.field(objStart, "curves", cs, ce)) return true;
                if (!json.isObject(cs, ce)) return false;

                MultiArray<char, 64>  keyBuf{};
                MultiArray<char, 512> valBuf{};
                u32 cursor = jsonContainerBodyStart(json, cs, ce);
                u32 ks = 0u, ke = 0u, vs = 0u, ve = 0u;
                while (json.nextObjectField(cursor, ce, ks, ke, vs, ve)) {
                    if (!json.readStringValue(ks, ke, keyBuf.data(), static_cast<u32>(keyBuf.size()))) return false;
                    if (!json.readStringValue(vs, ve, valBuf.data(), static_cast<u32>(valBuf.size()))) return false;
                    const u32 keyLen = static_cast<u32>(std::strlen(keyBuf.data()));
                    const u32 valLen = static_cast<u32>(std::strlen(valBuf.data()));
                    if (keyLen == 0u || valLen == 0u) return false;

                    // Allow aliasing a parent curve OR baking any 6-family curve spec
                    const u32 tok = parent
                        ? parent->resolve(arena, valBuf.data(), valLen)
                        : curve::parse(arena, valBuf.data(), valLen);
                    if (tok == curve::CURVE_INVALID) return false;

                    const u64 kh = hashName64(keyBuf.data(), keyLen);
                    bool updated = false;
                    for (u32 i = 0u; i < count; ++i) {
                        if (hashes[i] == kh) {
                            tokens[i] = tok;
                            updated = true;
                            break;
                        }
                    }
                    if (!updated) {
                        if (count >= MAX_ENTRIES) return false;
                        hashes[count] = kh;
                        tokens[count] = tok;
                        ++count;
                    }
                }
                return true;
            }
        };

        struct ParsedTrackPointMeta {
            u32    origIdx     = 0u;
            i32    offsetMs    = 0;
            u32    valueStart  = 0u;
            u32    valueEnd    = 0u;
            u32    curveToken  = curve::CURVE_LINEAR;
            double outSlope    = 0.0;
            double inSlope     = 0.0;
            bool   hasCurve    = false;
            bool   hasOutSlope = false;
            bool   hasInSlope  = false;
        };

        [[nodiscard]] inline bool resolveTrackAtMs(
            const JsonReader& json,
            u32 atStart,
            u32 atEnd,
            double durationMs,
            bool allowUnresolvedPercent,
            i32& outOffsetMs
        ) noexcept {
            double rawTime = 0.0;
            if (!json.timeValue(atStart, atEnd, rawTime) || !std::isfinite(rawTime)) {
                return false;
            }
            if (json.valueIsPercent(atStart, atEnd)) {
                const double frac = rawTime / DEFAULT_DURATION_1H_MS;
                if (std::isfinite(durationMs) && durationMs >= 0.0) {
                    const double ms = frac * durationMs;
                    if (!std::isfinite(ms)) return false;
                    outOffsetMs = static_cast<i32>(std::llround(ms));
                    return true;
                }
                if (allowUnresolvedPercent) {
                    outOffsetMs = static_cast<i32>(std::llround(frac * 1000.0));
                    return true;
                }
                if (std::fabs(rawTime) < 1e-9) {
                    outOffsetMs = 0;
                    return true;
                }
                return false;
            }
            outOffsetMs = static_cast<i32>(std::llround(rawTime));
            return true;
        }

        // Strict single-contract parser for { "at": ..., "value": ..., "curve"?: ..., "outSlope"?: ..., "inSlope"?: ... }
        [[nodiscard]] inline bool parseStrictTrackPoint(
            const JsonReader& json,
            u32 ptStart,
            u32 ptEnd,
            u32 origIdx,
            double durationMs,
            bool allowUnresolvedPercent,
            const CurveTable& curves,
            KfArena& arena,
            ParsedTrackPointMeta& outMeta
        ) noexcept {
            if (!json.isObject(ptStart, ptEnd)) return false;
            outMeta = ParsedTrackPointMeta{};
            outMeta.origIdx = origIdx;

            bool hasAt = false;
            bool hasVal = false;
            u32 atS = 0u, atE = 0u;
            u32 cursor = jsonContainerBodyStart(json, ptStart, ptEnd);
            u32 ks = 0u, ke = 0u, vs = 0u, ve = 0u;
            MultiArray<char, 32> keyBuf{};

            while (json.nextObjectField(cursor, ptEnd, ks, ke, vs, ve)) {
                if (!json.readStringValue(ks, ke, keyBuf.data(), static_cast<u32>(keyBuf.size()))) {
                    return false;
                }
                if (cstr_equal(keyBuf.data(), "at")) {
                    if (hasAt) return false;
                    hasAt = true;
                    atS = vs;
                    atE = ve;
                } else if (cstr_equal(keyBuf.data(), "value")) {
                    if (hasVal || vs >= ve) return false;
                    hasVal = true;
                    outMeta.valueStart = vs;
                    outMeta.valueEnd   = ve;
                } else if (cstr_equal(keyBuf.data(), "curve")) {
                    if (outMeta.hasCurve) return false;
                    const u32 tok = curves.resolveField(arena, json, vs, ve);
                    if (tok == curve::CURVE_INVALID) return false;
                    outMeta.curveToken = tok;
                    outMeta.hasCurve   = true;
                } else if (cstr_equal(keyBuf.data(), "outSlope")) {
                    if (outMeta.hasOutSlope) return false;
                    double s = 0.0;
                    if (!json.valueNumber(vs, ve, s) || !std::isfinite(s)) return false;
                    outMeta.outSlope    = s;
                    outMeta.hasOutSlope = true;
                } else if (cstr_equal(keyBuf.data(), "inSlope")) {
                    if (outMeta.hasInSlope) return false;
                    double s = 0.0;
                    if (!json.valueNumber(vs, ve, s) || !std::isfinite(s)) return false;
                    outMeta.inSlope    = s;
                    outMeta.hasInSlope = true;
                } else {
                    // Reject any alias/legacy key ("v", "val", "offset", "offsetMs", "time", "t", "ms", "easing", ...)
                    return false;
                }
            }
            if (!hasAt || !hasVal) return false;
            return resolveTrackAtMs(json, atS, atE, durationMs, allowUnresolvedPercent, outMeta.offsetMs);
        }

        inline void sortAndResolveTrackSegments(
            ParsedTrackPointMeta* pts,
            u32 count,
            KfArena& arena,
            u32* outSegCurves
        ) noexcept {
            for (u32 i = 1u; i < count; ++i) {
                const ParsedTrackPointMeta key = pts[i];
                u32 j = i;
                while (j > 0u &&
                       (pts[j - 1u].offsetMs > key.offsetMs ||
                        (pts[j - 1u].offsetMs == key.offsetMs && pts[j - 1u].origIdx > key.origIdx))) {
                    pts[j] = pts[j - 1u];
                    --j;
                }
                pts[j] = key;
            }
            for (u32 i = 0u; i + 1u < count; ++i) {
                const ParsedTrackPointMeta& a = pts[i];
                const ParsedTrackPointMeta& b = pts[i + 1u];
                if (a.hasCurve) {
                    outSegCurves[i] = a.curveToken;
                } else if (a.hasOutSlope || b.hasInSlope || a.hasInSlope) {
                    const double m0 = a.hasOutSlope ? a.outSlope : 0.0;
                    const double m1 = b.hasInSlope ? b.inSlope : (a.hasInSlope ? a.inSlope : 0.0);
                    outSegCurves[i] = curve::bake_hermite(arena, m0, m1);
                } else {
                    outSegCurves[i] = curve::CURVE_LINEAR;
                }
            }
            if (count > 0u) {
                outSegCurves[count - 1u] = curve::CURVE_LINEAR;
            }
        }

        template <u32 MaxPts>
        inline void sortAndResolveTrackSegments(
            ParsedTrackPointMeta (&pts)[MaxPts],
            u32 count,
            KfArena& arena,
            u32 (&outSegCurves)[MaxPts]
        ) noexcept {
            sortAndResolveTrackSegments(static_cast<ParsedTrackPointMeta*>(pts), count, arena, static_cast<u32*>(outSegCurves));
        }

        [[nodiscard]] inline bool parseTrackScalarOrPercent(
            const JsonReader& json,
            u32 valStart,
            u32 valEnd,
            bool clampUnit,
            double& outVal
        ) noexcept {
            double v = 0.0;
            if (json.valueIsPercent(valStart, valEnd)) {
                double scaled = 0.0;
                if (!json.timeValue(valStart, valEnd, scaled) || !std::isfinite(scaled)) return false;
                v = scaled / DEFAULT_DURATION_1H_MS;
            } else {
                if (!json.valueNumber(valStart, valEnd, v) || !std::isfinite(v)) return false;
            }
            if (clampUnit) {
                v = (v < 0.0) ? 0.0 : ((v > 1.0) ? 1.0 : v);
            }
            outVal = v;
            return true;
        }

        [[nodiscard]] inline bool parseTrackAngleDeg(
            const JsonReader& json,
            u32 valStart,
            u32 valEnd,
            double& outDeg
        ) noexcept {
            double directNum = 0.0;
            if (json.valueNumber(valStart, valEnd, directNum) && std::isfinite(directNum)) {
                outDeg = directNum;
                return true;
            }
            MultiArray<char, 64> txt{};
            if (!json.readStringValue(valStart, valEnd, txt.data(), static_cast<u32>(txt.size()))) {
                return false;
            }
            const char* s = txt.data();
            while (*s && curve::is_space_ch(*s)) ++s;
            char* endPtr = nullptr;
            const double val = std::strtod(s, &endPtr);
            if (!endPtr || endPtr == s || !std::isfinite(val)) return false;
            const char* uPtr = endPtr;
            while (*uPtr && curve::is_space_ch(*uPtr)) ++uPtr;
            u32 uLen = static_cast<u32>(std::strlen(uPtr));
            while (uLen > 0u && curve::is_space_ch(uPtr[uLen - 1u])) --uLen;
            if (uLen == 0u || curve::eq_icase(uPtr, uLen, "deg")) {
                outDeg = val;
                return true;
            }
            if (curve::eq_icase(uPtr, uLen, "turn")) {
                outDeg = val * 360.0;
                return true;
            }
            if (curve::eq_icase(uPtr, uLen, "rad")) {
                outDeg = val * (180.0 / 3.14159265358979323846);
                return true;
            }
            if (curve::eq_icase(uPtr, uLen, "grad")) {
                outDeg = val * 0.9;
                return true;
            }
            return false;
        }

        [[nodiscard]] inline bool isForbiddenLegacySyntaxKey(const char* key) noexcept {
            return cstr_equal(key, "keyframes") ||
                   cstr_equal(key, "keyframe") ||
                   cstr_equal(key, "keyFrames") ||
                   cstr_equal(key, "spanKeyframes") ||
                   cstr_equal(key, "easing");
        }

        [[nodiscard]] inline bool validateTracksObject(
            const JsonReader& json,
            u32 tracksStart,
            u32 tracksEnd,
            const CurveTable& curves,
            KfArena& arena
        ) noexcept {
            if (!json.isObject(tracksStart, tracksEnd)) return false;
            u32 tCur = jsonContainerBodyStart(json, tracksStart, tracksEnd);
            u32 propKs = 0u, propKe = 0u, arrS = 0u, arrE = 0u;
            MultiArray<char, 64> propKey{};
            while (json.nextObjectField(tCur, tracksEnd, propKs, propKe, arrS, arrE)) {
                if (!json.readStringValue(propKs, propKe, propKey.data(), static_cast<u32>(propKey.size())) ||
                    propKey[0] == '\0') {
                    return false;
                }
                if (!json.isArray(arrS, arrE)) return false;
                u32 pCur = jsonContainerBodyStart(json, arrS, arrE);
                u32 ptS = 0u, ptE = 0u;
                u32 ptCount = 0u;
                ParsedTrackPointMeta meta{};
                while (json.nextArrayValue(pCur, arrE, ptS, ptE)) {
                    if (!parseStrictTrackPoint(json, ptS, ptE, ptCount, 1000.0, true, curves, arena, meta)) {
                        return false;
                    }
                    ++ptCount;
                }
                if (ptCount == 0u) return false;
            }
            return true;
        }

        [[nodiscard]] inline bool validateValueRecursive(
            const JsonReader& json,
            u32 valStart,
            u32 valEnd,
            const CurveTable& parentCurves,
            KfArena& arena,
            u32 depth
        ) noexcept {
            if (depth > 32u) return true;
            if (json.isArray(valStart, valEnd)) {
                u32 cur = jsonContainerBodyStart(json, valStart, valEnd);
                u32 elS = 0u, elE = 0u;
                while (json.nextArrayValue(cur, valEnd, elS, elE)) {
                    if (!validateValueRecursive(json, elS, elE, parentCurves, arena, depth + 1u)) {
                        return false;
                    }
                }
                return true;
            }
            if (!json.isObject(valStart, valEnd)) return true;

            CurveTable localCurves(&parentCurves);
            if (!localCurves.load(json, valStart, arena)) return false;

            u32 cur = jsonContainerBodyStart(json, valStart, valEnd);
            u32 ks = 0u, ke = 0u, vs = 0u, ve = 0u;
            MultiArray<char, 64> keyBuf{};
            while (json.nextObjectField(cur, valEnd, ks, ke, vs, ve)) {
                if (!json.readStringValue(ks, ke, keyBuf.data(), static_cast<u32>(keyBuf.size()))) {
                    return false;
                }
                if (isForbiddenLegacySyntaxKey(keyBuf.data())) {
                    return false;
                }
                if (cstr_equal(keyBuf.data(), "tracks") || cstr_equal(keyBuf.data(), "spanTracks")) {
                    if (!validateTracksObject(json, vs, ve, localCurves, arena)) {
                        return false;
                    }
                    continue;
                }
                if (cstr_equal(keyBuf.data(), "curves")) {
                    continue; // Already validated cleanly by localCurves.load(...)
                }
                if (cstr_equal(keyBuf.data(), "effects")) {
                    // Effect objects have their own parameter/track grammar. Let
                    // compileEffectsArrayInto validate them instead of interpreting
                    // effect metadata as timeline curve declarations.
                    continue;
                }
                if (json.isObject(vs, ve) || json.isArray(vs, ve)) {
                    if (!validateValueRecursive(json, vs, ve, localCurves, arena, depth + 1u)) {
                        return false;
                    }
                }
            }
            return true;
        }

        [[nodiscard]] inline bool validateProjectCurveAndTrackSyntax(
            const JsonReader& json,
            u32 timelineStart,
            u32 timelineEnd
        ) noexcept {
            KfArena scratchArena;
            CurveTable rootCurves(nullptr);
            if (!rootCurves.load(json, 0u, scratchArena)) return false;

            u32 cur = jsonContainerBodyStart(json, 0u, json.size());
            u32 ks = 0u, ke = 0u, vs = 0u, ve = 0u;
            MultiArray<char, 64> keyBuf{};
            while (json.nextObjectField(cur, json.size(), ks, ke, vs, ve)) {
                if (!json.readStringValue(ks, ke, keyBuf.data(), static_cast<u32>(keyBuf.size()))) {
                    return false;
                }
                if (isForbiddenLegacySyntaxKey(keyBuf.data()) ||
                    cstr_equal(keyBuf.data(), "tracks") ||
                    cstr_equal(keyBuf.data(), "spanTracks")) {
                    return false;
                }
                if (cstr_equal(keyBuf.data(), "curves")) {
                    continue;
                }
                if (cstr_equal(keyBuf.data(), "effects")) {
                    continue;
                }
                if (json.isObject(vs, ve) || json.isArray(vs, ve)) {
                    if (!validateValueRecursive(json, vs, ve, rootCurves, scratchArena, 1u)) {
                        return false;
                    }
                }
            }
            (void)timelineStart;
            (void)timelineEnd;
            return true;
        }

        // Shared parser for "effects": [ "name" | { named OR anonymous 0-prop/N-prop effect + nested sub-effects } ]
        template <typename AttachFn>
        inline void compileEffectsArrayInto(
            const JsonReader& json,
            u32 objStartNode,
            AttachFn&& attachHashFn,
            Position<>& ownerPos,
            u32 targetSlot = INVALID_U32,
            Position<>* position = nullptr,
            u16 parentFxSlot = effect_catalog::FxArena::kInvalidSlot,
            u32 metaDepth = 0u,
            txt::SpanDesc* outSpanDesc = nullptr,
            const CurveTable* parentCurves = nullptr
        ) noexcept {
            if (metaDepth >= 4u) return;
            u32 fxArrStart = 0u, fxArrEnd = 0u;
            if (!json.field(objStartNode, "effects", fxArrStart, fxArrEnd) || !json.isArray(fxArrStart, fxArrEnd)) {
                return;
            }
            auto& reg    = effect_registry::EffectRegistry::instance();
            auto& arena  = ownerPos.fx_arena();
            auto& engine = vm::VM::get();
            CurveTable itemCurves(parentCurves);
            if (position) {
                (void)itemCurves.load(json, objStartNode, position->keyframe_arena_mut());
            }

            u32 cursor = fxArrStart + 1u;
            u32 elStart = 0u, elEnd = 0u;
            MultiArray<char, MAX_TEMPLATE_EFFECT> fxName;
            MultiArray<char, 64> pKey;
            AlignedPtr<char[]> logicBufPtr = make_unique_aligned_uninit<char[]>(4096u);
            char* const logicBuf = logicBufPtr.get();
            constexpr u32 kLogicBufCap = 4096u;
            MultiArray<char, 256>  whenBuf;
            MultiArray<char, 32>   tokBuf;

            auto ensureSlotClone = [&](u16& ioCloneId) noexcept -> u16 {
                if (ioCloneId != 0u) return ioCloneId;
                if (!position || targetSlot == INVALID_U32) return 0u;
                const u16 curTid = position->ctrl_type(targetSlot);
                const CtrlDef* cd = CtrlReg::get().def(curTid);
                if (cd && cd->inst()) {
                    ioCloneId = curTid;
                    return ioCloneId;
                }
                ioCloneId = CtrlReg::get().clone(curTid);
                return ioCloneId;
            };

            auto parseFxParamIdx = [](const char* k) noexcept -> i32 {
                if (!k || k[0] != 'p' || k[1] < '0' || k[1] > '9') return -1;
                i32 v = k[1] - '0';
                if (k[2] == '\0') return v;
                if (k[2] >= '0' && k[2] <= '9' && k[3] == '\0') {
                    v = v * 10 + (k[2] - '0');
                    return (v < static_cast<i32>(vm::MAX_PARAMS)) ? v : -1;
                }
                return -1;
            };

            auto compileFxTracks = [&](u32 oStart, u16 fxSlot, bool namedSchema) noexcept -> bool {
                if (!position || targetSlot == INVALID_U32 ||
                    fxSlot == effect_catalog::FxArena::kInvalidSlot) return false;
                u32 trS = 0u, trE = 0u;
                if (!json.field(oStart, "tracks", trS, trE) || !json.isObject(trS, trE)) return false;

                const Fx& fx = arena.item(fxSlot);
                const u32 fCnt = fx.floats();
                if (fCnt == 0u) return false;
                const u32 copyCnt = min<u32>(fCnt, 16u);
                const float* baseRegs = arena.reg_ptr(fx.roff());
                if (!baseRegs) return false;

                effect_catalog::FxParamBlock baseState{};
                std::memcpy(baseState.reg.data(), baseRegs, static_cast<usize>(copyCnt) * sizeof(float));

                KfArena& kfArena = position->keyframe_arena_mut();
                CurveTable fxCurves(&itemCurves);
                (void)fxCurves.load(json, oStart, kfArena);

                const TimelineItem& ownerIt = position->item(targetSlot);
                const double itemDurMs = max<double>(0.0, static_cast<double>(ownerIt.endMs - ownerIt.startMs));

                AlignedPtr<ParsedTrackPointMeta[]> metasPtr =
                    make_unique_aligned_uninit<ParsedTrackPointMeta[]>(MAX_KEYFRAMES_PER_SLOT);
                AlignedPtr<u32[]> segCurvesPtr =
                    make_unique_aligned_uninit<u32[]>(MAX_KEYFRAMES_PER_SLOT);
                AlignedPtr<Keyframe<effect_catalog::FxParamBlock>[]> kfsPtr =
                    make_unique_aligned_uninit<Keyframe<effect_catalog::FxParamBlock>[]>(MAX_KEYFRAMES_PER_SLOT);
                auto* metas     = metasPtr.get();
                auto* segCurves = segCurvesPtr.get();
                auto* kfs       = kfsPtr.get();

                u32 addedTracks = 0u;
                u32 tCur = jsonContainerBodyStart(json, trS, trE);
                u32 pKs = 0u, pKe = 0u, arrS = 0u, arrE = 0u;
                while (json.nextObjectField(tCur, trE, pKs, pKe, arrS, arrE)) {
                    if (!json.readStringValue(pKs, pKe, pKey.data(), static_cast<u32>(pKey.size()))) continue;
                    if (!json.isArray(arrS, arrE)) continue;

                    u32 ptCount = 0u;
                    u32 pCur = jsonContainerBodyStart(json, arrS, arrE);
                    u32 ptS = 0u, ptE = 0u;
                    while (ptCount < MAX_KEYFRAMES_PER_SLOT && json.nextArrayValue(pCur, arrE, ptS, ptE)) {
                        ParsedTrackPointMeta meta{};
                        if (!parseStrictTrackPoint(json, ptS, ptE, ptCount, itemDurMs, false, fxCurves, kfArena, meta)) {
                            ptCount = 0u;
                            break;
                        }
                        metas[ptCount++] = meta;
                    }
                    if (ptCount == 0u) continue;
                    sortAndResolveTrackSegments(metas, ptCount, kfArena, segCurves);

                    Mask<u64[1]> propMask{};
                    const bool isPArrayProp = cstr_equal(pKey.data(), "p");
                    const i32 pIdx = isPArrayProp ? -1 : parseFxParamIdx(pKey.data());
                    const auto* sp =
                        (!isPArrayProp && pIdx < 0 && namedSchema)
                            ? reg.find_param(fx.schema(), effect_catalog::fnv1a_canon(pKey.data()))
                            : nullptr;
                    if (!isPArrayProp && (pIdx < 0 || static_cast<u32>(pIdx) >= copyCnt) &&
                        (!sp || sp->regOff >= copyCnt)) {
                        continue;
                    }

                    for (u32 i = 0u; i < ptCount; ++i) {
                        Keyframe<effect_catalog::FxParamBlock>& kf = kfs[i];
                        kf.offsetMs = metas[i].offsetMs;
                        kf.curve    = segCurves[i];
                        kf.state    = baseState;

                        const u32 vs = metas[i].valueStart;
                        const u32 ve = metas[i].valueEnd;
                        if (isPArrayProp) {
                            if (json.isArray(vs, ve)) {
                                u32 pc = jsonContainerBodyStart(json, vs, ve), ps = 0u, pe = 0u, k = 0u;
                                while (k < copyCnt && json.nextArrayValue(pc, ve, ps, pe)) {
                                    double d = 0.0;
                                    if (json.valueNumber(ps, pe, d)) kf.state.reg[k] = static_cast<float>(d);
                                    propMask.words[0] |= (1ULL << k);
                                    ++k;
                                }
                            } else {
                                double d = 0.0;
                                if (json.valueNumber(vs, ve, d)) kf.state.reg[0] = static_cast<float>(d);
                                propMask.words[0] |= 1ULL;
                            }
                        } else if (pIdx >= 0) {
                            propMask.words[0] |= (1ULL << static_cast<u32>(pIdx));
                            double d = 0.0;
                            if (parseTrackScalarOrPercent(json, vs, ve, false, d)) {
                                kf.state.reg[static_cast<u32>(pIdx)] = static_cast<float>(d);
                            }
                        } else if (sp) {
                            const u8 ccMax = static_cast<u8>(min<u32>(sp->compCount, copyCnt - sp->regOff));
                            for (u8 c = 0u; c < ccMax; ++c) {
                                propMask.words[0] |= (1ULL << (sp->regOff + c));
                            }
                            double num = 0.0;
                            if (json.valueNumber(vs, ve, num)) {
                                const u8 cc = (sp->compCount <= 3u) ? ccMax : 1u;
                                for (u8 c = 0u; c < cc; ++c) {
                                    kf.state.reg[sp->regOff + c] = static_cast<float>(num);
                                }
                            } else if (json.isArray(vs, ve)) {
                                u32 ac = jsonContainerBodyStart(json, vs, ve), as = 0u, ae = 0u;
                                u8 c = 0u;
                                while (c < ccMax && json.nextArrayValue(ac, ve, as, ae)) {
                                    double d = 0.0;
                                    if (json.valueNumber(as, ae, d)) kf.state.reg[sp->regOff + c] = static_cast<float>(d);
                                    ++c;
                                }
                            } else {
                                MultiArray<char, 64> bBuf{};
                                u32 bLen = 0u;
                                if (json.readStringValue(vs, ve, bBuf.data(), static_cast<u32>(bBuf.size()))) {
                                    if (sp->compCount >= 3u) {
                                        float rgba[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
                                        if (parse_cold_json_color_f32<false>(StringSpan::from_cstr(bBuf.data()), pKey.data(), rgba)) {
                                            for (u8 c = 0u; c < ccMax && c < 4u; ++c) {
                                                kf.state.reg[sp->regOff + c] = rgba[c];
                                            }
                                        }
                                    } else if (parseTrackScalarOrPercent(json, vs, ve, false, num)) {
                                        kf.state.reg[sp->regOff] = static_cast<float>(num);
                                    }
                                } else if (json.copySpan(vs, ve, bBuf.data(), static_cast<u32>(bBuf.size()), bLen) && bLen < bBuf.size()) {
                                    bBuf[bLen] = '\0';
                                    if (cstr_iequal(bBuf.data(), "true"))       kf.state.reg[sp->regOff] = 1.0f;
                                    else if (cstr_iequal(bBuf.data(), "false")) kf.state.reg[sp->regOff] = 0.0f;
                                }
                            }
                        }
                    }
                    if (propMask.words[0] != 0ULL &&
                        arena.add_keyframe_track(fxSlot, kfArena, kfs, ptCount, curve::CURVE_LINEAR, propMask, addedTracks == 0u)) {
                        ++addedTracks;
                    }
                }
                return addedTracks > 0u;
            };

            u16 slotCloneId = 0u;
            bool needBake   = false;
            u32 extraDeps   = 0u;
            u32 fxArrayIndex = 0u;

            while (json.nextArrayValue(cursor, fxArrEnd, elStart, elEnd)) {
                const u32 curFxIdx = fxArrayIndex++;
                fxName[0] = '\0';
                u32 objStart = 0u, objEnd = 0u;
                bool hasNamedType = false;
                if (json.isObject(elStart, elEnd)) {
                    objStart = elStart;
                    objEnd   = elEnd;
                    u32 ns = 0u, ne = 0u;
                    const bool got = json.field(objStart, "type", ns, ne) ||
                                     json.field(objStart, "effect", ns, ne) ||
                                     json.field(objStart, "name", ns, ne);
                    if (got && json.readStringValue(ns, ne, fxName.data(), static_cast<u32>(fxName.size()))) {
                        trim_cstr_inplace(fxName.data());
                        hasNamedType = (fxName[0] != '\0');
                    }
                } else {
                    if (!json.readStringValue(elStart, elEnd, fxName.data(), static_cast<u32>(fxName.size()))) continue;
                    trim_cstr_inplace(fxName.data());
                    hasNamedType = (fxName[0] != '\0');
                }

                // PATH A: ANONYMOUS 0-PROP / N-PROP SELF-EXECUTING EFFECT
                if (objStart != 0u && !hasNamedType) {
                    float initP[vm::MAX_PARAMS]{};
                    u32   initPCnt = 0u;
                    u32 pArrS = 0u, pArrE = 0u;
                    if (json.field(objStart, "p", pArrS, pArrE) && json.isArray(pArrS, pArrE)) {
                        u32 pc = pArrS + 1u, ps = 0u, pe = 0u;
                        while (initPCnt < vm::MAX_PARAMS && json.nextArrayValue(pc, pArrE, ps, pe)) {
                            double d = 0.0;
                            if (json.valueNumber(ps, pe, d)) initP[initPCnt++] = static_cast<float>(d);
                        }
                    }
                    // Allow timeline item-level "p": [...] to override default parameters of inherited first effect
                    if (parentFxSlot == effect_catalog::FxArena::kInvalidSlot &&
                        curFxIdx == 0u && objStartNode != objStart &&
                        json.field(objStartNode, "p", pArrS, pArrE) && json.isArray(pArrS, pArrE)) {
                        u32 pc = pArrS + 1u, ps = 0u, pe = 0u, k = 0u;
                        while (k < vm::MAX_PARAMS && json.nextArrayValue(pc, pArrE, ps, pe)) {
                            double d = 0.0;
                            if (json.valueNumber(ps, pe, d)) initP[k] = static_cast<float>(d);
                            ++k;
                        }
                        if (k > initPCnt) initPCnt = k;
                    }
                    // Pre-scan optional "tracks" so regSlab reserves enough p[k] slots even if "p" was omitted
                    u32 trScanS = 0u, trScanE = 0u;
                    if (json.field(objStart, "tracks", trScanS, trScanE) && json.isObject(trScanS, trScanE)) {
                        u32 tc = jsonContainerBodyStart(json, trScanS, trScanE);
                        u32 k1 = 0u, k2 = 0u, v1 = 0u, v2 = 0u;
                        while (json.nextObjectField(tc, trScanE, k1, k2, v1, v2)) {
                            if (!json.readStringValue(k1, k2, pKey.data(), static_cast<u32>(pKey.size()))) continue;
                            if (cstr_equal(pKey.data(), "p") && json.isArray(v1, v2)) {
                                u32 kc = jsonContainerBodyStart(json, v1, v2), ks = 0u, ke = 0u;
                                while (json.nextArrayValue(kc, v2, ks, ke)) {
                                    u32 valS = 0u, valE = 0u;
                                    if (json.field(ks, "value", valS, valE) && json.isArray(valS, valE)) {
                                        u32 pc = jsonContainerBodyStart(json, valS, valE), ps = 0u, pe = 0u, cnt = 0u;
                                        while (cnt < vm::MAX_PARAMS && json.nextArrayValue(pc, valE, ps, pe)) ++cnt;
                                        if (cnt > initPCnt) initPCnt = cnt;
                                    }
                                }
                            } else {
                                const i32 idx = parseFxParamIdx(pKey.data());
                                if (idx >= 0 && static_cast<u32>(idx + 1) > initPCnt) initPCnt = static_cast<u32>(idx + 1);
                            }
                        }
                    }

                    u8 splitCode = 0u, gridX = 1u, gridY = 1u, explicitBlend = 0u;
                    float staggerMs = 0.0f, unitDurMs = 0.0f;
                    bool hasUnitTiming = false;
                    u16 whenTapeId = 0u;
                    CtrlReg::Op ovOp = CtrlReg::Op::Replace;
                    u32 fs = 0u, fe = 0u;

                    if (json.field(objStart, "split", fs, fe) && json.readStringValue(fs, fe, tokBuf.data(), static_cast<u32>(tokBuf.size()))) {
                        trim_cstr_inplace(tokBuf.data());
                        splitCode = unit::parse_split(tokBuf.data());
                    }
                    if (json.field(objStart, "grid", fs, fe) && json.isArray(fs, fe)) {
                        u32 gc = fs + 1u, gs = 0u, ge = 0u;
                        double v0 = 1.0, v1 = 1.0;
                        if (json.nextArrayValue(gc, fe, gs, ge)) json.valueNumber(gs, ge, v0);
                        if (json.nextArrayValue(gc, fe, gs, ge)) json.valueNumber(gs, ge, v1);
                        splitCode = 4u;
                        gridX = static_cast<u8>(clamp<i32>(static_cast<i32>(v0), 1, 32));
                        gridY = static_cast<u8>(clamp<i32>(static_cast<i32>(v1), 1, 32));
                    }
                    double numTmp = 0.0;
                    if (json.field(objStart, "stagger", fs, fe) && json.valueNumber(fs, fe, numTmp)) {
                        staggerMs = static_cast<float>(max(0.0, numTmp));
                        hasUnitTiming = true;
                    }
                    if (json.field(objStart, "unitDuration", fs, fe) && json.valueNumber(fs, fe, numTmp)) {
                        unitDurMs = static_cast<float>(max(0.0, numTmp));
                        hasUnitTiming = true;
                    }
                    if (json.field(objStart, "when", fs, fe) && json.readStringValue(fs, fe, whenBuf.data(), static_cast<u32>(whenBuf.size()))) {
                        whenTapeId = engine.compile(whenBuf.data(), static_cast<u8>(HK_UNIT));
                    }
                    if (json.field(objStart, "blend", fs, fe) && json.readStringValue(fs, fe, tokBuf.data(), static_cast<u32>(tokBuf.size()))) {
                        trim_cstr_inplace(tokBuf.data());
                        explicitBlend = parse_blend(tokBuf.data());
                    }
                    if (json.field(objStart, "override", fs, fe) && json.readStringValue(fs, fe, tokBuf.data(), static_cast<u32>(tokBuf.size()))) {
                        trim_cstr_inplace(tokBuf.data());
                        ovOp = CtrlReg::parse_op(tokBuf.data());
                    }

                    u8 hintHook = (parentFxSlot != effect_catalog::FxArena::kInvalidSlot)
                                  ? static_cast<u8>(HK_FX_UPD)
                                  : static_cast<u8>(HK_NB);
                    logicBuf[0] = '\0';
                    if (json.field(objStart, "logic", fs, fe) && json.readStringValue(fs, fe, logicBuf, kLogicBufCap)) {
                        // auto-infer hook
                    } else {
                        u32 hc = objStart + 1u, ks = 0u, ke = 0u, vs = 0u, ve = 0u;
                        while (json.nextObjectField(hc, objEnd, ks, ke, vs, ve)) {
                            if (!json.readStringValue(ks, ke, pKey.data(), static_cast<u32>(pKey.size()))) continue;
                            if (pKey[0] != 'o' && pKey[0] != 'O') continue;
                            const Hook hk = parse_hook(pKey.data());
                            if (hk < HK_NB && json.readStringValue(vs, ve, logicBuf, kLogicBufCap)) {
                                hintHook = static_cast<u8>(hk);
                                break;
                            }
                        }
                    }

                    u16 tapeId = 0u;
                    if (logicBuf[0] != '\0') {
                        tapeId = engine.compile(logicBuf, hintHook);
                    }
                    const vm::Tape* tp = engine.at(tapeId);

                    u16 anonFxSlot = effect_catalog::FxArena::kInvalidSlot;
                    if (tapeId != 0u) {
                        const u16 ownerS = (targetSlot != INVALID_U32) ? static_cast<u16>(targetSlot) : INVALID_U16;
                        anonFxSlot = arena.spawn(tapeId, ownerS, initPCnt > 0u ? initP : nullptr, initPCnt);
                        if (anonFxSlot != effect_catalog::FxArena::kInvalidSlot) {
                            if (parentFxSlot != effect_catalog::FxArena::kInvalidSlot) {
                                arena.attach_sub(parentFxSlot, anonFxSlot);
                            } else if (outSpanDesc && tp && tp->schema != 0u) {
                                arena.attach_head(outSpanDesc->fxHead, outSpanDesc->fxCount, anonFxSlot, ownerS);
                            } else if (position && targetSlot != INVALID_U32) {
                                position->effects(targetSlot).attach(anonFxSlot);
                            }
                            if (compileFxTracks(objStart, anonFxSlot, false)) {
                                extraDeps |= DEP_TIME;
                            }
                            compileEffectsArrayInto(json, objStart, attachHashFn, ownerPos, targetSlot, position, anonFxSlot, metaDepth + 1u, nullptr, &itemCurves);
                        }
                    }

                    if (parentFxSlot != effect_catalog::FxArena::kInvalidSlot) {
                        if (tp) extraDeps |= tp->deps;
                        continue;
                    }

                    const bool isUnitTargeted = (splitCode != 0u || whenTapeId != 0u || hasUnitTiming ||
                                                 (tp && tp->hook == static_cast<u8>(HK_UNIT)));

                    if (outSpanDesc) {
                        const u8 effBlend = (explicitBlend != 0u) ? explicitBlend : (tp ? tp->blend : 0u);
                        if (effBlend != 0u) outSpanDesc->blendMode = effBlend;
                        if (isUnitTargeted) {
                            outSpanDesc->splitMode = (splitCode != 0u) ? splitCode : 2u;
                            outSpanDesc->hasSplit  = true;
                            if (staggerMs > 0.0f) {
                                outSpanDesc->staggerMs = static_cast<u16>(std::clamp(static_cast<double>(staggerMs), 0.0, 65535.0));
                            }
                            if (tp && (tp->flags & vm::tf::CPU)) {
                                outSpanDesc->unitTape = tapeId;
                            }
                        } else if (tp && (tp->flags & vm::tf::CPU) && tp->schema == 0u) {
                            outSpanDesc->spanTape = tapeId;
                            if (!outSpanDesc->hasFlowBefore && (tp->flags & vm::tf::FLOW)) {
                                outSpanDesc->flowBefore    = 0.0f;
                                outSpanDesc->hasFlowBefore = true;
                            }
                        }
                        continue;
                    }

                    if (targetSlot != INVALID_U32 && isUnitTargeted) {
                        unit::Rule rule{};
                        rule.whenTape  = whenTapeId;
                        rule.cpuTape   = (tp && (tp->flags & vm::tf::CPU)) ? tapeId : 0u;
                        rule.gpuSchema = tp ? tp->schema : 0u;
                        rule.fxSlot    = anonFxSlot;
                        rule.staggerMs = staggerMs;
                        rule.durMs     = unitDurMs;
                        rule.settleMs  = tp ? tp->settleMs : 0.0f;
                        rule.blend     = (explicitBlend != 0u) ? explicitBlend : (tp ? tp->blend : 0u);
                        rule.split     = splitCode;
                        rule.gridX     = gridX;
                        rule.gridY     = gridY;
                        rule.padPx     = tp ? tp->padPx : 0u;
                        rule.flags     = hasUnitTiming ? 1u : 0u;
                        ownerPos.units().add_rule(targetSlot, rule);
                        if (tp) extraDeps |= tp->deps;
                        extraDeps |= DEP_GLYPH;
                    } else if (targetSlot != INVALID_U32) {
                        const u8 effBlend = (explicitBlend != 0u) ? explicitBlend : (tp ? tp->blend : 0u);
                        if (effBlend != 0u || (tp && (tp->flags & (vm::tf::HW_BLEND | vm::tf::GPU)) != 0u)) {
                            Spec& spec = ownerPos.specs().mut(targetSlot);
                            if (effBlend != 0u) spec.blendVal = effBlend;
                            if (tp && tp->schema != 0u) {
                                u8 extraF = 0u;
                                if (tp->flags & vm::tf::BACKDROP) {
                                    extraF |= spec_f::BACKDROP;
                                    spec.blendVal = static_cast<u8>(Blend::Shader);
                                }
                                if (tp->flags & vm::tf::SDF) extraF |= spec_f::SDF;
                                effect::admit_item_gpu_fx(
                                    ownerPos.specs(), arena,
                                    spec, tp->schema, anonFxSlot,
                                    tp->padPx, tp->haloPx, tp->gridN, extraF);
                            }
                            spec.rehash();
                            if (position) {
                                cn::set_spec(position->ctrl(targetSlot), true);
                                if (spec.has_time_fx()) position->mark_slot_intrinsic_visual(targetSlot);
                            }
                            if (tp) extraDeps |= tp->deps;
                        } else if (tp && (tp->flags & vm::tf::CPU) != 0u) {
                            const u16 cid = ensureSlotClone(slotCloneId);
                            if (cid != 0u) {
                                CtrlReg::get().set_bc(cid, static_cast<Hook>(tp->hook), ovOp, tapeId, tp->deps);
                                needBake = true;
                                extraDeps |= tp->deps;
                            }
                        }
                    }

                    u32 ueS = 0u, ueE = 0u;
                    if (targetSlot != INVALID_U32 && json.field(objStart, "unitEffects", ueS, ueE) && json.isArray(ueS, ueE)) {
                        u32 uc = ueS + 1u, uelS = 0u, uelE = 0u;
                        while (json.nextArrayValue(uc, ueE, uelS, uelE)) {
                            if (!json.isObject(uelS, uelE)) continue;
                            unit::Rule ur{};
                            ur.split     = splitCode;
                            ur.gridX     = gridX;
                            ur.gridY     = gridY;
                            ur.staggerMs = staggerMs;
                            ur.durMs     = unitDurMs;
                            ur.fxSlot    = effect_catalog::FxArena::kInvalidSlot;
                            if (json.field(uelS, "when", fs, fe) && json.readStringValue(fs, fe, whenBuf.data(), static_cast<u32>(whenBuf.size()))) {
                                ur.whenTape = engine.compile(whenBuf.data(), static_cast<u8>(HK_UNIT));
                            }
                            if (json.field(uelS, "blend", fs, fe) && json.readStringValue(fs, fe, tokBuf.data(), static_cast<u32>(tokBuf.size()))) {
                                trim_cstr_inplace(tokBuf.data());
                                ur.blend = parse_blend(tokBuf.data());
                            }
                            logicBuf[0] = '\0';
                            if (json.field(uelS, "logic", fs, fe) && json.readStringValue(fs, fe, logicBuf, kLogicBufCap)) {
                                const u16 utid = engine.compile(logicBuf, static_cast<u8>(HK_NB));
                                if (const vm::Tape* utp = engine.at(utid)) {
                                    if (utp->flags & vm::tf::CPU) ur.cpuTape = utid;
                                    if (utp->schema != 0u) ur.gpuSchema = utp->schema;
                                    if (ur.blend == 0u) ur.blend = utp->blend;
                                    ur.settleMs = utp->settleMs;
                                    ur.padPx    = utp->padPx;
                                    extraDeps  |= utp->deps;
                                }
                            }
                            ownerPos.units().add_rule(targetSlot, ur);
                            extraDeps |= DEP_GLYPH;
                        }
                    }
                    continue;
                }

                // PATH B: NAMED EFFECT (Disk .zip/.glsl OR Lazy Built-in Intrinsic in EffectRegistry)
                if (!hasNamedType) continue;
                const u32 h = effect_catalog::fnv1a_canon(fxName.data());
                const u16 sid = reg.find_or_builtin(h);
                if (sid == 0u) {
                    reg.record_missing(fxName.data(), h);
                    continue;
                }
                const u16 fxSlot = attachHashFn(h);
                if (fxSlot == effect_catalog::FxArena::kInvalidSlot || objStart == 0u) continue;

                auto applyObjParams = [&](u32 oStart, u32 oEnd) noexcept {
                    u32 oc = oStart + 1u;
                    u32 ks = 0u, ke = 0u, vs = 0u, ve = 0u;
                    while (json.nextObjectField(oc, oEnd, ks, ke, vs, ve)) {
                        if (!json.readStringValue(ks, ke, pKey.data(), static_cast<u32>(pKey.size()))) continue;
                        if (cstr_equal(pKey.data(), "type") || cstr_equal(pKey.data(), "effect") ||
                            cstr_equal(pKey.data(), "name") || cstr_equal(pKey.data(), "params") ||
                            cstr_equal(pKey.data(), "id") || cstr_equal(pKey.data(), "effects") ||
                            cstr_equal(pKey.data(), "tracks") || cstr_equal(pKey.data(), "curves")) continue;
                        double num = 0.0;
                        if (json.valueNumber(vs, ve, num)) {
                            arena.set_param_by_name(fxSlot, pKey.data(), static_cast<float>(num));
                        } else if (json.isArray(vs, ve)) {
                            float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                            u8 cnt = 0u;
                            u32 ac = vs + 1u, as = 0u, ae = 0u;
                            while (cnt < 4u && json.nextArrayValue(ac, ve, as, ae)) {
                                double d = 0.0;
                                if (json.valueNumber(as, ae, d)) v[cnt++] = static_cast<float>(d);
                            }
                            if (cnt > 0u) arena.set_param_by_name(fxSlot, pKey.data(), v[0], v[1], v[2], v[3], cnt);
                        } else {
                            MultiArray<char, 64> bBuf{};
                            u32 bLen = 0u;
                            if (json.readStringValue(vs, ve, bBuf.data(), static_cast<u32>(bBuf.size()))) {
                                const effect_registry::EffectOption* eOpt =
                                    reg.find_option(sid, effect_catalog::fnv1a_canon(pKey.data()));
                                if (eOpt && eOpt->kind == static_cast<u8>(effect_registry::ParamKind::Enum)) {
                                    float eVal = 0.0f;
                                    if (reg.resolve_enum(*eOpt, effect_catalog::fnv1a_canon(bBuf.data()), eVal)) {
                                        arena.set_param_by_name(fxSlot, pKey.data(), eVal);
                                    }
                                } else if (!eOpt ||
                                           eOpt->kind == static_cast<u8>(effect_registry::ParamKind::Color) ||
                                           eOpt->compCount >= 3u) {
                                    float rgba[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
                                    if (parse_cold_json_color_f32<false>(StringSpan::from_cstr(bBuf.data()), pKey.data(), rgba)) {
                                        arena.set_param_by_name(fxSlot, pKey.data(), rgba[0], rgba[1], rgba[2], rgba[3], 4u);
                                    }
                                }
                            } else if (json.copySpan(vs, ve, bBuf.data(), static_cast<u32>(bBuf.size()), bLen) && bLen < bBuf.size()) {
                                bBuf[bLen] = '\0';
                                if (cstr_iequal(bBuf.data(), "true"))       arena.set_param_by_name(fxSlot, pKey.data(), 1.0f);
                                else if (cstr_iequal(bBuf.data(), "false")) arena.set_param_by_name(fxSlot, pKey.data(), 0.0f);
                            }
                        }
                    }
                };
                applyObjParams(objStart, objEnd);
                u32 ps = 0u, pe = 0u;
                if (json.field(objStart, "params", ps, pe) && json.isObject(ps, pe)) {
                    applyObjParams(ps, pe);
                }
                if (compileFxTracks(objStart, fxSlot, true)) {
                    // Bounded keyframed effect parameters -> DEP_FX (Temporal Moments + Settle -> STATIC_PURE!)
                    extraDeps |= DEP_FX;
                }
                // Unify Path B named disk .shader.glsl / builtin effects attached to an item via Single Cold Admission Gate!
                if (targetSlot != INVALID_U32 && parentFxSlot == effect_catalog::FxArena::kInvalidSlot) {
                    if (const auto* sc = reg.get_schema(sid)) {
                        Spec& spec = ownerPos.specs().mut(targetSlot);
                        const u16 halo = ((sc->algebraWord & (effect_algebra::ABI_SAMPLE | effect_algebra::DOM_D2_HALO)) != 0ULL) ? 24u : 0u;
                        effect::admit_item_gpu_fx(ownerPos.specs(), arena, spec, sid, fxSlot, 0u, halo, 0u, 0u);
                        spec.rehash();
                        if (position) {
                            cn::set_spec(position->ctrl(targetSlot), true);
                            if (spec.has_time_fx()) position->mark_slot_intrinsic_visual(targetSlot);
                        }
                        if (sc->algebraWord & effect_algebra::DOM_D5_TEMPORAL) extraDeps |= DEP_TIME;
                        if (sc->algebraWord & effect_algebra::DOM_D6_AUDIO_SYNC) extraDeps |= DEP_AUDIO;
                    }
                }
                compileEffectsArrayInto(json, objStart, attachHashFn, ownerPos, targetSlot, position, fxSlot, metaDepth + 1u, nullptr, &itemCurves);
                if (arena.has_sub(fxSlot)) {
                    extraDeps |= (DEP_TIME | DEP_AUDIO | DEP_FX);
                }
            }

            if (position && targetSlot != INVALID_U32) {
                if (needBake && slotCloneId != 0u) {
                    CtrlReg::get().bake();
                    position->set_ctrl_type(targetSlot, slotCloneId);
                }
                if (extraDeps != 0u) {
                    position->activate_hooks(targetSlot, extraDeps);
                }
            }
        }

        // Compile direct inline item lifecycle hook overrides (single-pass O(1) parse_hook dispatch, zero hardcoded list)
        inline void compile_hooks(
            const JsonReader& json,
            u32 itemStart,
            u32 itemEnd,
            u32 slot,
            Position<>& position
        ) noexcept {
            auto& engine = vm::VM::get();

            u16 cloneId = 0u;
            bool needBake = false;
            u32 extraDeps = 0u;
            AlignedPtr<char[]> codeBufPtr = make_unique_aligned_uninit<char[]>(4096u);
            char* const codeBuf = codeBufPtr.get();
            constexpr u32 kCodeBufCap = 4096u;
            MultiArray<char, 64>   tokBuf;
            MultiArray<char, 64>   keyBuf;

            auto getClone = [&]() noexcept -> u16 {
                if (cloneId != 0u) return cloneId;
                const u16 curTid = position.ctrl_type(slot);
                const CtrlDef* cd = CtrlReg::get().def(curTid);
                cloneId = (cd && cd->inst()) ? curTid : CtrlReg::get().clone(curTid);
                return cloneId;
            };

            u32 detS = 0u, detE = 0u;
            if (json.field(itemStart, "detach", detS, detE) && json.isArray(detS, detE)) {
                u32 dc = detS + 1u, ds = 0u, de = 0u;
                while (json.nextArrayValue(dc, detE, ds, de)) {
                    if (!json.readStringValue(ds, de, tokBuf.data(), static_cast<u32>(tokBuf.size()))) continue;
                    const Hook hk = parse_hook(tokBuf.data());
                    if (hk < HK_NB) {
                        const u16 cid = getClone();
                        if (cid != 0u) {
                            CtrlReg::get().detach(cid, hk);
                            needBake = true;
                        }
                    }
                }
            }

            CtrlReg::Op itemOvOp = CtrlReg::Op::Replace;
            {
                u32 ovS = 0u, ovE = 0u;
                if (json.field(itemStart, "override", ovS, ovE) &&
                    json.readStringValue(ovS, ovE, tokBuf.data(), static_cast<u32>(tokBuf.size()))) {
                    trim_cstr_inplace(tokBuf.data());
                    itemOvOp = CtrlReg::parse_op(tokBuf.data());
                }
            }

            u32 ic = itemStart + 1u, ks = 0u, ke = 0u, hs = 0u, he = 0u;
            while (json.nextObjectField(ic, itemEnd, ks, ke, hs, he)) {
                if (!json.readStringValue(ks, ke, keyBuf.data(), static_cast<u32>(keyBuf.size()))) continue;
                if (keyBuf[0] != 'o' && keyBuf[0] != 'O') continue;
                const Hook hk = parse_hook(keyBuf.data());
                if (hk >= HK_NB) continue;
                // On Text items, onInit & onAdd are compiled through SpanBuilder + CtrlAddDefaults (not raw VM item hooks)
                if (position.item(slot).type == MediaType::Text && (hk == HK_INIT || hk == HK_ADD)) continue;
                CtrlReg::Op hkOp = itemOvOp;
                if (json.isObject(hs, he)) {
                    u32 ls = 0u, le = 0u, os = 0u, oe = 0u;
                    if (json.field(hs, "override", os, oe) &&
                        json.readStringValue(os, oe, tokBuf.data(), static_cast<u32>(tokBuf.size()))) {
                        trim_cstr_inplace(tokBuf.data());
                        hkOp = CtrlReg::parse_op(tokBuf.data());
                    }
                    if (!json.field(hs, "logic", ls, le) || !json.readStringValue(ls, le, codeBuf, kCodeBufCap)) continue;
                } else if (!json.readStringValue(hs, he, codeBuf, kCodeBufCap)) {
                    continue;
                }
                const u16 tid = engine.compile(codeBuf, static_cast<u8>(hk));
                const vm::Tape* tp = engine.at(tid);
                if (!tp) continue;
                if (hk == HK_UNIT) {
                    unit::Rule ur{};
                    ur.cpuTape   = (tp->flags & vm::tf::CPU) ? tid : 0u;
                    ur.gpuSchema = tp->schema;
                    ur.fxSlot    = effect_catalog::FxArena::kInvalidSlot;
                    ur.settleMs  = tp->settleMs;
                    ur.blend     = tp->blend;
                    ur.split     = 1u;
                    ur.gridX     = 1u;
                    ur.gridY     = 1u;
                    u32 spS = 0u, spE = 0u;
                    if (json.field(itemStart, "split", spS, spE) && json.readStringValue(spS, spE, tokBuf.data(), static_cast<u32>(tokBuf.size()))) {
                        ur.split = unit::parse_split(tokBuf.data());
                    }
                    if (json.field(itemStart, "grid", spS, spE) && json.isArray(spS, spE)) {
                        u32 gc = spS + 1u, gs = 0u, ge = 0u;
                        double v0 = 1.0, v1 = 1.0;
                        if (json.nextArrayValue(gc, spE, gs, ge)) json.valueNumber(gs, ge, v0);
                        if (json.nextArrayValue(gc, spE, gs, ge)) json.valueNumber(gs, ge, v1);
                        ur.split = 4u;
                        ur.gridX = static_cast<u8>(clamp<i32>(static_cast<i32>(v0), 1, 32));
                        ur.gridY = static_cast<u8>(clamp<i32>(static_cast<i32>(v1), 1, 32));
                    }
                    double stg = 0.0;
                    if (json.field(itemStart, "stagger", spS, spE) && json.valueNumber(spS, spE, stg)) {
                        ur.staggerMs = static_cast<float>(max(0.0, stg));
                    }
                    if (json.field(itemStart, "unitDuration", spS, spE) && json.valueNumber(spS, spE, stg)) {
                        ur.durMs = static_cast<float>(max(0.0, stg));
                    }
                    position.units().add_rule(slot, ur);
                    extraDeps |= (tp->deps | DEP_GLYPH);
                } else if (hk == HK_RENDER || hk == HK_SAMPLE) {
                    Spec& spec = position.specs().mut(slot);
                    if (tp->blend != 0u) spec.blendVal = tp->blend;
                    if (tp->schema != 0u) {
                        u8 extraF = 0u;
                        if (tp->flags & vm::tf::BACKDROP) {
                            extraF |= spec_f::BACKDROP;
                            spec.blendVal = static_cast<u8>(Blend::Shader);
                        }
                        if (tp->flags & vm::tf::SDF) extraF |= spec_f::SDF;
                        const u16 fxSlot = position.effects(slot).spawn(tid);
                        effect::admit_item_gpu_fx(
                            position.specs(), position.fx_arena(),
                            spec, tp->schema, fxSlot,
                            tp->padPx, tp->haloPx, tp->gridN, extraF);
                    }
                    spec.rehash();
                    cn::set_spec(position.ctrl(slot), true);
                    if (spec.has_time_fx()) position.mark_slot_intrinsic_visual(slot);
                    extraDeps |= tp->deps;
                } else {
                    const u16 cid = getClone();
                    if (cid != 0u) {
                        CtrlReg::get().set_bc(cid, hk, hkOp, tid, tp->deps);
                        needBake = true;
                        extraDeps |= tp->deps;
                    }
                }
            }

            if (needBake && cloneId != 0u) {
                CtrlReg::get().bake();
                position.set_ctrl_type(slot, cloneId);
            }
            // Bind any inherited HK_UNIT rules baked on the slot's Control type
            if (const CtrlDef* cd = CtrlReg::get().def(position.ctrl_type(slot))) {
                const u32 uh = static_cast<u32>(HK_UNIT);
                if ((cd->hooks() & hk_bit(HK_UNIT)) != 0u && cd->chainLen[uh] > 0u) {
                    u8 splitCode = 1u, gridX = 1u, gridY = 1u;
                    float staggerMs = 0.0f, unitDurMs = 0.0f;
                    u32 spS = 0u, spE = 0u;
                    if (json.field(itemStart, "split", spS, spE) && json.readStringValue(spS, spE, tokBuf.data(), static_cast<u32>(tokBuf.size()))) {
                        splitCode = unit::parse_split(tokBuf.data());
                    }
                    if (json.field(itemStart, "grid", spS, spE) && json.isArray(spS, spE)) {
                        u32 gc = spS + 1u, gs = 0u, ge = 0u;
                        double v0 = 1.0, v1 = 1.0;
                        if (json.nextArrayValue(gc, spE, gs, ge)) json.valueNumber(gs, ge, v0);
                        if (json.nextArrayValue(gc, spE, gs, ge)) json.valueNumber(gs, ge, v1);
                        splitCode = 4u;
                        gridX = static_cast<u8>(clamp<i32>(static_cast<i32>(v0), 1, 32));
                        gridY = static_cast<u8>(clamp<i32>(static_cast<i32>(v1), 1, 32));
                    }
                    double stg = 0.0;
                    if (json.field(itemStart, "stagger", spS, spE) && json.valueNumber(spS, spE, stg)) staggerMs = static_cast<float>(max(0.0, stg));
                    if (json.field(itemStart, "unitDuration", spS, spE) && json.valueNumber(spS, spE, stg)) unitDurMs = static_cast<float>(max(0.0, stg));
                    for (u32 ci = 0u; ci < cd->chainLen[uh]; ++ci) {
                        const u16 bcId = cd->bcChain[uh][ci];
                        const vm::Tape* tp = engine.at(bcId);
                        if (!tp) continue;
                        unit::Rule ur{};
                        ur.cpuTape   = (tp->flags & vm::tf::CPU) ? bcId : 0u;
                        ur.gpuSchema = tp->schema;
                        ur.fxSlot    = effect_catalog::FxArena::kInvalidSlot;
                        ur.staggerMs = staggerMs;
                        ur.durMs     = unitDurMs;
                        ur.settleMs  = tp->settleMs;
                        ur.blend     = tp->blend;
                        ur.split     = splitCode;
                        ur.gridX     = gridX;
                        ur.gridY     = gridY;
                        position.units().add_rule(slot, ur);
                        extraDeps |= (tp->deps | DEP_GLYPH);
                    }
                }
            }
            if (extraDeps != 0u) {
                position.activate_hooks(slot, extraDeps);
            }
        }

        // Parse optional "effects" + inline hooks directly into pos.effects(slot) or pos.stage_effects()
        inline void compileCtrlEffectsArray(
            const JsonReader& json,
            u32 itemStart,
            u32 itemEnd,
            u32 slot,
            bool isStageFx,
            Position<>& position,
            const CurveTable* parentCurves = nullptr
        ) noexcept {
            auto fxList = isStageFx ? position.stage_effects() : position.effects(slot);
            const u32 tgtSlot = isStageFx ? INVALID_U32 : slot;
            compileEffectsArrayInto(json, itemStart, [&](u32 h) noexcept -> u16 {
                return fxList.push_hash(h);
            }, position, tgtSlot, &position, effect_catalog::FxArena::kInvalidSlot, 0u, nullptr, parentCurves);
            if (!isStageFx) {
                compile_hooks(json, itemStart, itemEnd, slot, position);
                const auto *fs = position.flows().get_slot(slot);
                if (position.units().has_rules(slot) || (fs && fs->hasSpanUnits != 0u) ||
                    cn::has_hook(position.ctrl(slot), HK_EMIT)) {
                    position.emit_units(slot);
                }
            }
        }
        constexpr double DEFAULT_EFFECT_Z_INDEX = 9999.0;
        constexpr u32 SCENE_PROPERTY_COUNT =
            static_cast<u32>(stockcut::prop::STANDARD_PROP_COUNT);

        struct SceneEntry
        {
            u32 start;
            u32 end;
            u32 topLevelIndex;
            u32 depth;
            u32 groupContext;
            double x;
            double y;
            double width;
            double height;
            LocalOrderKey orderKey;
            bool resolved;
            bool centerAnchored;
            u8 posMode;
        };
        struct SceneGroupContext
        {
            u32 sourceStart      = 0u;
            u32 sourceEnd        = 0u;
            u32 parent           = INVALID_U32;
            u32 topLevelIndex    = 0u;
            u32 depth            = 0u;
            i32 localZIndex      = 0;
            i32 stageRootZ       = 0;
            float localX         = 0.0f;
            float localY         = 0.0f;
            float localW         = 0.0f;
            float localH         = 0.0f;
            float padX           = 0.0f;
            float padY           = 0.0f;
            float padW           = 0.0f;
            float padH           = 0.0f;
            float baseOpacity    = 1.0f;
            float borderRadiusPx = 0.0f;
            u32 isoFlags         = 0u;
            u8  blendMode        = 0u;
            GroupClipShape clipShape = GroupClipShape::None;
            u8  extraFlags       = 0u;
            bool positioned      = false;
        };
        struct SceneLayout
        {
            double x = 0.0;
            double y = 0.0;
            double width = 0.0;
            double height = 0.0;
            u32 groupContext = INVALID_U32;       // Inheritance parent context
            u32 memberGroupContext = INVALID_U32; // Actual ScopeArena owning group (differs only for div's own surface)
            bool hasGeometry = false;
            bool forceBackground = false;
            bool surface = false;
            bool topLeft = false;
        };
                inline constexpr const MultiArray<stockcut::prop::Schema, stockcut::prop::STANDARD_PROP_COUNT> &scenePropertyByEnum =
            stockcut::prop::kSchemas;
        static_assert(stockcut::prop::STANDARD_PROP_COUNT == SCENE_PROPERTY_COUNT,
                      "prop::kSchemas must stay aligned with SCENE_PROPERTY_COUNT");
        struct SceneStyleValue
        {
            MultiArray<char, MAX_STYLE_VALUE_TEXT> text; // KHONG CO {}
            bool found = false;
            bool numericSource = false;
            bool important = false;
            SceneStyleValue() noexcept { text[0] = '\0'; }
        };
        bool findCssTextProperty(
            const JsonReader &json,
            u32 valueStart,
            u32 valueEnd,
            const stockcut::prop::Schema &spec,
            SceneStyleValue &output);
        // Generic axis track array reusing ds::List<double, 8> (0 heap <= 8 tracks)
        struct Tracks
        {
            List<double, 8> minSize;
            List<double, 8> maxSize;
            List<double, 8> frWeight;
            List<double, 8> resolved;
            u32 count = 0u;

            inline void resize_clear(u32 n)
            {
                count = n;
                if (n == 0u) return;
                minSize.len = 0u; minSize.resize(n, 0.0);
                maxSize.len = 0u; maxSize.resize(n, 1e18);
                frWeight.len = 0u; frWeight.resize(n, 0.0);
                resolved.len = 0u; resolved.resize(n, 0.0);
            }
        };
        using TrackList = Tracks;

        // Normalized child cell geometry & Flex/Grid item properties
        struct Cell
        {
            double margin[4] = {0.0, 0.0, 0.0, 0.0};
            bool marginAuto[4] = {false, false, false, false};
            double padding[4] = {0.0, 0.0, 0.0, 0.0};
            double inset[4] = {0.0, 0.0, 0.0, 0.0};
            bool insetSet[4] = {false, false, false, false};
            bool insetAuto[4] = {false, false, false, false};
            double bw = 0.0;
            double minW = 0.0, maxW = 1e18;
            double minH = 0.0, maxH = 1e18;
            double aspectRatio = 0.0;
            double intrW = 0.0, intrH = 0.0;
            double explicitW = 0.0, explicitH = 0.0;
            double grow = 0.0, shrink = 1.0, basis = 0.0;
            i32 order = 0;
            i32 colStart = -1, rowStart = -1;
            u32 colSpan = 1u, rowSpan = 1u;
            u32 childIndex = 0u;
            u8 posMode = 0u;
            u8 alignSelf = 0u;
            u8 justifySelf = 0u;
            bool hasW = false, hasH = false;
            bool hasBasis = false, basisAuto = true;
            bool borderBox = true;
            bool colDefinite = false, rowDefinite = false;
            bool isText = false, isEffect = false, outOfFlow = false;
            bool cssHidden = false;
        };
        using ChildBoxSpec = Cell;

        // Unlimited-column Grid occupancy bitmask
        struct Occupancy
        {
            MultiArray<u64[], 0> words;
            u32 wordsPerRow = 1u;
            u32 rowCap = 0u;

            inline void init(u32 numCols, u32 initRows)
            {
                wordsPerRow = std::max(1u, (numCols + 63u) >> 6u);
                rowCap = std::max(1u, initRows);
                const usize need = static_cast<usize>(rowCap) * wordsPerRow;
                words.ensure_capacity(need, 0ULL);
                std::memset(words.data(), 0, need * sizeof(u64));
            }
            inline void ensure_rows(u32 neededRows)
            {
                if (neededRows <= rowCap) return;
                const u32 oldRows = rowCap;
                const u32 nextRows = std::max(neededRows, oldRows * 2u);
                const usize oldWords = static_cast<usize>(oldRows) * wordsPerRow;
                const usize nextWords = static_cast<usize>(nextRows) * wordsPerRow;
                words.ensure_capacity(nextWords, 0ULL);
                std::memset(words.data() + oldWords, 0, (nextWords - oldWords) * sizeof(u64));
                rowCap = nextRows;
            }
            [[nodiscard]] inline bool fits(u32 r0, u32 c0, u32 rSpan, u32 cSpan) const noexcept
            {
                const u32 rEnd = std::min(r0 + rSpan, rowCap);
                for (u32 r = r0; r < rEnd; ++r)
                {
                    const u64 *rowPtr = words.data() + static_cast<usize>(r) * wordsPerRow;
                    u32 c = c0;
                    u32 rem = cSpan;
                    while (rem > 0u)
                    {
                        const u32 wIdx = c >> 6u;
                        const u32 bitOff = c & 63u;
                        const u32 chunk = std::min(rem, 64u - bitOff);
                        const u64 mask = (chunk == 64u) ? ~0ULL : (((1ULL << chunk) - 1ULL) << bitOff);
                        if ((rowPtr[wIdx] & mask) != 0ULL) return false;
                        c += chunk;
                        rem -= chunk;
                    }
                }
                return true;
            }
            inline void mark(u32 r0, u32 c0, u32 rSpan, u32 cSpan)
            {
                ensure_rows(r0 + rSpan);
                for (u32 r = r0; r < r0 + rSpan; ++r)
                {
                    u64 *rowPtr = words.data() + static_cast<usize>(r) * wordsPerRow;
                    u32 c = c0;
                    u32 rem = cSpan;
                    while (rem > 0u)
                    {
                        const u32 wIdx = c >> 6u;
                        const u32 bitOff = c & 63u;
                        const u32 chunk = std::min(rem, 64u - bitOff);
                        const u64 mask = (chunk == 64u) ? ~0ULL : (((1ULL << chunk) - 1ULL) << bitOff);
                        rowPtr[wIdx] |= mask;
                        c += chunk;
                        rem -= chunk;
                    }
                }
            }
        };
        struct OutputItemSpan
        {
            u32 start;
            u32 end;
            double timelineStart;
            double gx;
            double gy;
            double gw;
            double gh;
            u32 zRank;
            i32 groupId;
            i32 stageRootZ;
            u32 topLevelIndex;
            float ownOpacity;
            u8 flags; // bit0=audioOrVideo, bit1=hasGeom, bit2=topLeft
            bool isGroupChild;
        };
        // Per-invocation heap-aligned scratch arena (Stockfish Worker pattern: unlimited div nesting depth!)
        struct alignas(64) CompileScratch
        {
            MultiArray<OutputItemSpan, PROJECT_COMPILE_MAX_SCENE_LEAVES> outputItems;
            MultiArray<SceneEntry[], 0> stack;
            MultiArray<SceneEntry[], 0> roots;
            MultiArray<SceneEntry[], 0> children;
            MultiArray<Cell[], 0> childSpecs;
            MultiArray<u32[], 0> orderBuf;
            MultiArray<u8[], 0> frozenBuf;
            MultiArray<double[], 0> flexBuf;
            MultiArray<u32[], 0> gridPlaceBuf; // [row0, col0, rSpan, cSpan] * count
            Occupancy gridOcc;
            Tracks columns;
            Tracks rows;
            prop::Bag workBag{};
            prop::Bag divBag{};
            prop::Bag effBag{};
            CompileScratch() noexcept = default;
        };
        struct TemplateSpec
        {
            u32 start;
            u32 end;
            MultiArray<char, MAX_TEMPLATE_TYPE> type;     // KHONG CO {}
            MultiArray<char, MAX_TEMPLATE_NAME> name;     // KHONG CO {}
            MultiArray<char, MAX_TEMPLATE_NAME> mapClass; // KHONG CO {}
            MultiArray<char, MAX_TEMPLATE_EFFECT> effect; // KHONG CO {}
            MultiArray<char, MAX_TEMPLATE_NAME> parentName; // KHONG CO {}
            i32 parentIndex;
            u16 ctrlId;
            u16 propNodeIdx;
            bool hasName;
            bool hasSyntheticName;
        };
        struct FieldSpan
        {
            u32 keyStart;
            u32 keyEnd;
            u32 valueStart;
            u32 valueEnd;
            u8 kind;
        };
        struct CompiledAudioTrackSetup
        {
            u32 slot;
            MediaType type;
            i64 startMs;
            i64 endMs;
            float trimOffsetSec;
            float baseVolume;
            u32 keyframeCount;
            MultiArray<VolPt, MAX_AUDIO_VOL_KF> keyframes; // KHONG CO {}
            MultiArray<u32, MAX_AUDIO_VOL_KF>   curves;    // KHONG CO {}
        };
    } // namespace

    struct ProjectCompiler::Impl
    {
        AlignedPtr<TemplateArena> templateArena_{};
        AlignedPtr<EngineManager> geomScratch_{};
        inline TemplateArena& template_arena() noexcept {
            if (!templateArena_) [[unlikely]] templateArena_ = make_unique_aligned<TemplateArena>();
            return *templateArena_;
        }
        inline EngineManager& geom_scratch() noexcept {
            if (!geomScratch_) [[unlikely]] geomScratch_ = make_unique_aligned<EngineManager>();
            return *geomScratch_;
        }
        MultiArray<CompNode[], 0> sceneNodes;
        MultiArray<SceneLayout[], 0> sceneLayouts;
        MultiArray<SceneGroupContext[], 0> sceneGroupContexts;
        MultiArray<char[], 65536> outputJson; // Dynamic 64KB -> 4MB (saves ~4 MB static BSS!)
        MultiArray<TemplateSpec[], 0> templates;
        u32 outputLength = 0;
        inline void ensureCompilerScratch() noexcept {
            if (!sceneNodes.data())         [[unlikely]] sceneNodes.ensure_zeroed(PROJECT_COMPILE_MAX_SCENE_LEAVES);
            if (!sceneLayouts.data())       [[unlikely]] sceneLayouts.ensure_zeroed(PROJECT_COMPILE_MAX_SCENE_LEAVES);
            if (!sceneGroupContexts.data()) [[unlikely]] sceneGroupContexts.ensure_capacity(64u, SceneGroupContext{});
            if (!templates.data())          [[unlikely]] templates.ensure_zeroed(PROJECT_COMPILE_MAX_TEMPLATES);
        }
        inline bool ensureOutputCapacity(u32 needed) noexcept {
            if (needed > PROJECT_COMPILE_OUTPUT_CAPACITY) return false;
            if (needed > outputJson.capacity()) [[unlikely]] {
                outputJson.ensure_capacity(needed);
            }
            return outputJson.data() != nullptr;
        }
        u32 templateLength = 0;
        u32 sceneNodeCount = 0;
        u32 sceneRootCount = 0;
        u32 sceneLeafCount = 0;
        u32 sceneGroupContextCount = 0;
        bool readStringField(
            const JsonReader &json,
            u32 objectStart,
            const char *fieldName,
            char *output,
            u32 capacity)
        {
            u32 valueStart = 0;
            u32 valueEnd = 0;
            if (!json.field(objectStart, fieldName, valueStart, valueEnd))
                return false;
            return json.readStringValue(valueStart, valueEnd, output, capacity);
        }
        bool readFirstStringField(
            const JsonReader &json,
            u32 objectStart,
            const char *first,
            const char *second,
            char *output,
            u32 capacity)
        {
            if (readStringField(json, objectStart, first, output, capacity) &&
                output[0])
                return true;
            return readStringField(json, objectStart, second, output, capacity);
        }
        struct StyleRuleTargetOffset
        {
            u32 ruleStart;
            u32 ruleEnd;
            MediaType targetType;
        };
        struct TemporalStyleScope
        {
            double startMs;
            double endMs;
            u16 targetTypesBB;
            MultiArray<StyleRuleTargetOffset, MEDIA_TYPE_NB> byType;
        };
        static constexpr usize MAX_TEMPORAL_STYLE_SCOPES = 16;
        MultiArray<TemporalStyleScope, MAX_TEMPORAL_STYLE_SCOPES> styleScopes_;
        u32 styleScopeCount_ = 0;
        const char* sourceJsonPtr_ = nullptr;
        u32 sourceJsonLen_ = 0;

        void parseSingleRoleScope(const JsonReader &json, u32 itStart, u32 itEnd)
        {
            if (styleScopeCount_ >= MAX_TEMPORAL_STYLE_SCOPES) return;
            double sMs = 0.0, eMs = 0.0;
            json.numberField(itStart, "start", sMs);
            json.numberField(itStart, "end", eMs);
            u32 endStart = 0, endEnd = 0;
            if (json.field(itStart, "end", endStart, endEnd))
            {
                MultiArray<char, MAX_TOKEN_TEXT> endText;
                if (json.readStringValue(endStart, endEnd, endText.data(), static_cast<u32>(endText.size())))
                {
                    if (cstr_equal(endText.data(), "100%"))
                    {
                        eMs = 1e9;
                    }
                    else
                    {
                        double parsed = eMs;
                        if (parse_css_number_prefix(StringSpan::from_cstr(endText.data()), parsed))
                        {
                            eMs = parsed;
                        }
                    }
                }
            }
            if (eMs <= sMs)
            {
                eMs = 1e9; // Mặc định role/style bao phủ toàn bộ timeline nếu không giới hạn end
            }
            TemporalStyleScope &scope = styleScopes_[styleScopeCount_];
            scope.startMs = sMs;
            scope.endMs = eMs;
            scope.targetTypesBB = 0;
            for (usize t = 0; t < MEDIA_TYPE_NB; ++t)
            {
                scope.byType[t] = {0, 0, MediaType::None};
            }
            u32 setStart = 0, setEnd = 0;
            if (json.field(itStart, "set", setStart, setEnd) &&
                json.isArray(setStart, setEnd))
            {
                u32 ruleCursor = setStart + 1;
                while (ruleCursor < setEnd)
                {
                    u32 rStart = 0, rEnd = 0;
                    if (!json.nextArrayValue(ruleCursor, setEnd, rStart, rEnd) || !json.isObject(rStart, rEnd))
                        break;
                    MultiArray<char, MAX_TEMPLATE_TYPE> rType;
                    if (readStringField(json, rStart, "type", rType.data(), static_cast<u32>(rType.size())))
                    {
                        const MediaType rMediaType = make_media_type(rType.data());
                        if (rMediaType != MediaType::None)
                        {
                            const u32 typeIdx = static_cast<u32>(rMediaType);
                            scope.byType[typeIdx] = {rStart, rEnd, rMediaType};
                            scope.targetTypesBB |= static_cast<u16>(1u << typeIdx);
                        }
                    }
                }
            }
            if (scope.targetTypesBB != 0)
            {
                ++styleScopeCount_;
            }
        }

        void extractTemporalStyleScopes(const JsonReader &json, u32 /*timelineStart*/, u32 /*timelineEnd*/)
        {
            styleScopeCount_ = 0;
            // Single canonical root contract: "style": [ ... ] (zero legacy aliases/fallbacks)
            u32 styleStart = 0, styleEnd = 0;
            if (json.field(0, "style", styleStart, styleEnd) &&
                json.isArray(styleStart, styleEnd))
            {
                u32 cursor = styleStart + 1;
                while (cursor < styleEnd && styleScopeCount_ < MAX_TEMPORAL_STYLE_SCOPES)
                {
                    u32 itStart = 0, itEnd = 0;
                    if (!json.nextArrayValue(cursor, styleEnd, itStart, itEnd) || !json.isObject(itStart, itEnd))
                        break;
                    parseSingleRoleScope(json, itStart, itEnd);
                }
            }
        }

        const StyleRuleTargetOffset* findMatchingStyleRule(MediaType targetType, double targetStartMs)
        {
            const u32 typeIdx = static_cast<u32>(targetType);
            const u16 targetBit = static_cast<u16>(1u << typeIdx);
            double bestSpan = DBL_MAX_VAL;
            const StyleRuleTargetOffset* bestRule = nullptr;
            for (u32 s = 0; s < styleScopeCount_; ++s)
            {
                if (targetStartMs >= styleScopes_[s].startMs && targetStartMs < styleScopes_[s].endMs)
                {
                    if ((styleScopes_[s].targetTypesBB & targetBit) != 0)
                    {
                        const double span = styleScopes_[s].endMs - styleScopes_[s].startMs;
                        if (span <= bestSpan)
                        {
                            bestSpan = span;
                            bestRule = &styleScopes_[s].byType[typeIdx];
                        }
                    }
                }
            }
            return bestRule;
        }
        bool hasClassToken(const char *classList, const char *token)
        {
            u32 cursor = 0;
            while (classList[cursor])
            {
                while (classList[cursor] && is_ascii_space(classList[cursor]))
                    ++cursor;
                const u32 start = cursor;
                while (classList[cursor] && !is_ascii_space(classList[cursor]))
                    ++cursor;
                u32 tokenLength = 0;
                while (token[tokenLength])
                    ++tokenLength;
                if (cursor - start != tokenLength)
                    continue;
                u32 index = 0;
                while (index < tokenLength && classList[start + index] == token[index])
                    ++index;
                if (index == tokenLength)
                    return true;
            }
            return false;
        }
        bool objectHasBassSource(const JsonReader &json, u32 objStart)
        {
            MultiArray<char, MAX_TEMPLATE_NAME> source;
            if (readFirstStringField(json, objStart, "source", "sourse", source.data(), static_cast<u32>(source.size())) &&
                source[0])
            {
                return cstr_iequal(source.data(), "bass");
            }
            return false;
        }
        bool isBassItem(const JsonReader &json, u32 itemStart)
        {
            if (objectHasBassSource(json, itemStart))
                return true;
            u32 paramsStart = 0;
            u32 paramsEnd = 0;
            if (!json.field(itemStart, "params", paramsStart, paramsEnd))
                return false;
            return objectHasBassSource(json, paramsStart);
        }
        bool readTemplateName(
            const JsonReader &json,
            u32 objectStart,
            const char *mapName,
            char *output,
            u32 capacity)
        {
            constexpr MultiArray<const char *, 3> names = {{"class", "name", "id"}};
            for (const char *fieldName : names)
            {
                if (readStringField(json, objectStart, fieldName, output, capacity) &&
                    output[0])
                {
                    trim_cstr_inplace(output);
                    if (output[0])
                        return true;
                }
            }
            if (!mapName[0])
                return false;
            u32 length = 0;
            while (mapName[length])
                ++length;
            if (length >= capacity)
                return false;
            for (u32 i = 0; i <= length; ++i)
                output[i] = mapName[i];
            trim_cstr_inplace(output);
            return output[0] != '\0';
        }
        bool addTemplate(
            const JsonReader &json,
            u32 start,
            u32 end,
            const char *mapName)
        {
            if (!json.isObject(start, end))
                return true;
            if (templateLength == PROJECT_COMPILE_MAX_TEMPLATES)
                return false;
            TemplateSpec &entry = templates[templateLength];
            entry.type[0] = '\0';
            entry.name[0] = '\0';
            entry.mapClass[0] = '\0';
            entry.effect[0] = '\0';
            entry.parentName[0] = '\0';
            entry.hasSyntheticName = false;
            entry.parentIndex = -1;
            entry.ctrlId = 0u;
            entry.propNodeIdx = 0u;
            entry.start = start;
            entry.end = end;
            readStringField(json, start, "type", entry.type.data(), static_cast<u32>(entry.type.size()));
            readStringField(json, start, "effect", entry.effect.data(), static_cast<u32>(entry.effect.size()));
            entry.hasName = readTemplateName(
                json, start, "", entry.name.data(), static_cast<u32>(entry.name.size()));
            if (!entry.hasName && mapName[0])
            {
                u32 nameLength = 0;
                while (mapName[nameLength])
                    ++nameLength;
                if (nameLength >= entry.name.size())
                    return false;
                for (u32 i = 0; i <= nameLength; ++i)
                {
                    entry.name[i] = mapName[i];
                    entry.mapClass[i] = mapName[i];
                }
                trim_cstr_inplace(entry.name.data());
                entry.hasName = entry.name[0] != '\0';
                entry.hasSyntheticName = entry.hasName;
            }
            // Single canonical inheritance key: "base"
            readStringField(json, start, "base", entry.parentName.data(), static_cast<u32>(entry.parentName.size()));
            trim_cstr_inplace(entry.parentName.data());
            trim_cstr_inplace(entry.effect.data());
            lower_ascii_inplace(entry.type.data());
            lower_ascii_inplace(entry.effect.data());
            if (!entry.type[0] && entry.parentName[0])
            {
                copy_cstr_bounded(entry.type.data(), entry.type.size(), entry.parentName.data());
                lower_ascii_inplace(entry.type.data());
            }

            // Bake into Cold Property Plane (TemplateArena) at Cold Path
            if (entry.hasName)
            {
                TemplateNode* node = template_arena().allocate_template(entry.name.data(), entry.type.data());
                if (node)
                {
                    entry.propNodeIdx = static_cast<u16>(node->uid);
                    u32 cursor = start + 1;
                    while (cursor < end)
                    {
                        u32 kStart = 0, kEnd = 0, vStart = 0, vEnd = 0;
                        if (!json.nextObjectField(cursor, end, kStart, kEnd, vStart, vEnd))
                            break;
                        MultiArray<char, 48> key;
                        key[0] = '\0';
                        json.readStringValue(kStart, kEnd, key.data(), static_cast<u32>(key.size()));
                        if (cstr_equal(key.data(), "name") || cstr_equal(key.data(), "id") || cstr_equal(key.data(), "class") ||
                            cstr_equal(key.data(), "type") || cstr_equal(key.data(), "base") || cstr_equal(key.data(), "override") ||
                            cstr_equal(key.data(), "detach") || cstr_equal(key.data(), "effect") || cstr_equal(key.data(), "effects") ||
                            ((key[0] == 'o' || key[0] == 'O') && parse_hook(key.data()) < HK_NB))
                            continue;
                        MultiArray<char, MAX_TEMPLATE_NAME> val;
                        val[0] = '\0';
                        json.readStringValue(vStart, vEnd, val.data(), static_cast<u32>(val.size()));
                        bool isImp = false;
                        const StringSpan cleanVal = strip_important_suffix(StringSpan::from_cstr(val.data()), isImp);
                        if (isImp && cleanVal.length < val.size()) {
                            if (cleanVal.data != val.data() && cleanVal.length > 0u) {
                                std::memmove(val.data(), cleanVal.data, cleanVal.length);
                            }
                            val[cleanVal.length] = '\0';
                        }
                        double numVal = 0.0;
                        bool isNum = json.numberField(start, key.data(), numVal);
                        if (!isNum && isImp && !cleanVal.empty()) {
                            char *endP = nullptr;
                            const double parsed = std::strtod(val.data(), &endP);
                            if (endP && endP != val.data() && (*endP == '\0' || cstr_equal(endP, "px"))) {
                                numVal = parsed;
                                isNum = true;
                            }
                        }
                        const prop::Id pId = prop::find_prop_id(key.data());
                        if (pId < TemplateNode::MAX_PROPS)
                        {
                            if (isNum)
                                node->set_defined_property<true>(pId, key.data(), val.data(), numVal, isImp);
                            else
                                node->set_defined_property<false>(pId, key.data(), val.data(), 0.0, isImp);
                        }
                    }
                }
            }

            ++templateLength;
            return true;
        }
        // Shared Cold-Path parser for JSON "onAdd" spec (used by both controls.json & inline timeline text)
        inline bool parseJsonOnAddSpec(
            const JsonReader &json,
            u32 valStart,
            u32 valEnd,
            CtrlAddDefaults &outDef,
            char *outSpanLogic = nullptr,
            u32 spanLogicCap = 0u,
            char *outUnitLogic = nullptr,
            u32 unitLogicCap = 0u) noexcept
        {
            auto &engine = vm::VM::get();
            AlignedPtr<char[]> logicBufPtr = make_unique_aligned_uninit<char[]>(4096u);
            char *const logicBuf = logicBufPtr.get();
            constexpr u32 kLogicCap = 4096u;
            MultiArray<char, 64> tokBuf{};
            bool anySet = false;
            if (outSpanLogic && spanLogicCap > 0u) outSpanLogic[0] = '\0';
            if (outUnitLogic && unitLogicCap > 0u) outUnitLogic[0] = '\0';

            if (json.isObject(valStart, valEnd))
            {
                double num = 0.0;
                if (json.numberField(valStart, "flowBefore", num) && std::isfinite(num))
                {
                    outDef.flowBefore = static_cast<float>(std::clamp(num, 0.0, 1.0));
                    outDef.flags |= 1u;
                    anySet = true;
                }
                if ((json.numberField(valStart, "flowDefault", num) || json.numberField(valStart, "flow", num)) &&
                    std::isfinite(num))
                {
                    outDef.flowDefault = static_cast<float>(std::clamp(num, 0.0, 1.0));
                    outDef.flags |= 2u;
                    anySet = true;
                }
                u32 spS = 0u, spE = 0u;
                if (json.field(valStart, "split", spS, spE) &&
                    json.readStringValue(spS, spE, tokBuf.data(), static_cast<u32>(tokBuf.size())))
                {
                    outDef.splitMode = unit::parse_split(tokBuf.data());
                    outDef.flags |= 8u;
                    anySet = true;
                }
                if (json.numberField(valStart, "stagger", num) && std::isfinite(num))
                {
                    outDef.staggerMs = static_cast<u16>(std::clamp(num, 0.0, 65535.0));
                    outDef.flags |= 8u;
                    anySet = true;
                }
                u32 ulS = 0u, ulE = 0u;
                if (json.field(valStart, "unitLogic", ulS, ulE) &&
                    json.readStringValue(ulS, ulE, logicBuf, kLogicCap))
                {
                    if (outUnitLogic && unitLogicCap > 0u)
                    {
                        copy_cstr_bounded(outUnitLogic, unitLogicCap, logicBuf);
                    }
                    const u16 utid = engine.compile(logicBuf, static_cast<u8>(HK_UNIT));
                    if (engine.at(utid))
                    {
                        outDef.unitTape = utid;
                        outDef.flags |= 8u;
                        anySet = true;
                    }
                    else
                    {
                        std::fprintf(stderr, "[StockCut VM Error] onAdd.unitLogic compile failed (%s)\n",
                                     vm::VM::diag_name(engine.last_diag().errCode));
                    }
                }
                u32 lS = 0u, lE = 0u;
                if (json.field(valStart, "logic", lS, lE) &&
                    json.readStringValue(lS, lE, logicBuf, kLogicCap))
                {
                    if (outSpanLogic && spanLogicCap > 0u)
                    {
                        copy_cstr_bounded(outSpanLogic, spanLogicCap, logicBuf);
                    }
                    const u16 tid = engine.compile(logicBuf, static_cast<u8>(HK_ADD));
                    if (const vm::Tape *tp = engine.at(tid))
                    {
                        outDef.spanTape = tid;
                        outDef.flags |= 4u;
                        if (!(outDef.flags & 1u) && (tp->flags & vm::tf::FLOW))
                        {
                            outDef.flowBefore = 0.0f;
                            outDef.flags |= 1u;
                        }
                        anySet = true;
                    }
                    else
                    {
                        std::fprintf(stderr, "[StockCut VM Error] onAdd.logic compile failed (%s)\n",
                                     vm::VM::diag_name(engine.last_diag().errCode));
                    }
                }
                return anySet;
            }
            if (json.readStringValue(valStart, valEnd, logicBuf, kLogicCap) && logicBuf[0])
            {
                if (outSpanLogic && spanLogicCap > 0u)
                {
                    copy_cstr_bounded(outSpanLogic, spanLogicCap, logicBuf);
                }
                const u16 tid = engine.compile(logicBuf, static_cast<u8>(HK_ADD));
                if (const vm::Tape *tp = engine.at(tid))
                {
                    outDef.spanTape = tid;
                    outDef.flags |= 4u;
                    if (tp->flags & vm::tf::FLOW)
                    {
                        outDef.flowBefore = 0.0f;
                        outDef.flags |= 1u;
                    }
                    return true;
                }
                std::fprintf(stderr, "[StockCut VM Error] onAdd expression compile failed (%s)\n",
                             vm::VM::diag_name(engine.last_diag().errCode));
            }
            return false;
        }

        // Tracks which 2-Axis TextPreset fields were explicitly authored on a JSON object
        // (allows per-span "preset":"none" / "in":"none" to cleanly clear inherited values).
        struct PresetParseMask {
            u8 explicitMask = 0u; // b0=preset, b1=in, b2=loop, b3=out, b4=inDur, b5=outDur, b6=spanKf, b7=classPreset
            bool any() const noexcept { return explicitMask != 0u; }
            bool any_motion() const noexcept { return (explicitMask & (2u | 4u | 8u | 16u | 32u | 128u)) != 0u; }
        };

        // Shared Cold-Path parser for 2-Axis TextPreset fields ("preset", "in", "loop", "out",
        // "inDuration"/"inDur", "outDuration"/"outDur", "spanKeyframes", and built-in "class" tokens).
        // Unknown explicit preset slugs surface immediately via JsonColorDiag (0 silent swallow!).
        inline PresetParseMask parsePresetMotionFields(
            const JsonReader &json,
            u32 objStart,
            u32 objEnd,
            CtrlAddDefaults &ioDef,
            bool allowClassTokens,
            bool parseSpanKfField,
            bool reportErrors) noexcept
        {
            (void)objEnd;
            PresetParseMask pm{};
            MultiArray<char, 128> tokBuf{};

            // 1. Optional built-in Visual / Motion preset tokens inside "class" / "className"
            //    (lowest priority — NEVER shadows a user-defined control in controls.json!)
            if (allowClassTokens &&
                readFirstStringField(json, objStart, "class", "className", tokBuf.data(), static_cast<u32>(tokBuf.size())))
            {
                const char *cp = tokBuf.data();
                while (*cp)
                {
                    while (*cp && is_ascii_space(*cp)) ++cp;
                    if (!*cp) break;
                    const char *tStart = cp;
                    while (*cp && !is_ascii_space(*cp)) ++cp;
                    const u32 tLen = static_cast<u32>(cp - tStart);
                    if (tLen == 0u || tLen >= 64u) continue;
                    // User controls in CtrlReg / TemplateArena ALWAYS win over built-in preset names
                    if (CtrlReg::get().find_hash(ctrl_hash_n(tStart, tLen)) != 0u) continue;
                    MultiArray<char, 64> tmpTok{};
                    std::memcpy(tmpTok.data(), tStart, tLen);
                    tmpTok[tLen] = '\0';
                    if (template_arena().find_template(tmpTok.data()) != nullptr) continue;

                    const StringSpan sp{tStart, tLen};
                    if (const txt::VisualPreset *vp = txt::find_visual_preset(sp))
                    {
                        ioDef.visualPresetId = vp->id;
                        pm.explicitMask |= 128u;
                    }
                    else if (const txt::MotionPreset *mp = txt::find_motion_preset(sp))
                    {
                        if (mp->phase == txt::MotionPhase::In)        { ioDef.inPresetId   = mp->id; ioDef.flags |= 16u; }
                        else if (mp->phase == txt::MotionPhase::Loop) { ioDef.loopPresetId = mp->id; ioDef.flags |= 32u; }
                        else if (mp->phase == txt::MotionPhase::Out)  { ioDef.outPresetId  = mp->id; ioDef.flags |= 64u; }
                        pm.explicitMask |= 128u;
                    }
                }
            }

            // 2. Explicit "preset" (Axis 1 Visual Template)
            u32 fs = 0u, fe = 0u;
            if (json.field(objStart, "preset", fs, fe) &&
                json.readStringValue(fs, fe, tokBuf.data(), static_cast<u32>(tokBuf.size())))
            {
                const StringSpan sp = trim_span(StringSpan::from_cstr(tokBuf.data()));
                pm.explicitMask |= 1u;
                if (txt::is_preset_none_token(sp))
                {
                    ioDef.visualPresetId = 0u;
                }
                else if (const txt::VisualPreset *vp = txt::find_visual_preset(sp))
                {
                    ioDef.visualPresetId = vp->id;
                }
                else if (reportErrors)
                {
                    JsonColorDiag::instance().report_error("JSON Preset Error", "preset", sp);
                }
            }

            // 3. Explicit "in" / "loop" / "out" (Axis 2 3-Phase CapCut Motion Presets)
            auto parsePhase = [&](const char *fieldName, txt::MotionPhase phase, u8 &targetId, u8 defFlagBit, u8 maskBit) noexcept {
                u32 ps = 0u, pe = 0u;
                if (!json.field(objStart, fieldName, ps, pe)) return;
                if (!json.readStringValue(ps, pe, tokBuf.data(), static_cast<u32>(tokBuf.size()))) return;
                const StringSpan sp = trim_span(StringSpan::from_cstr(tokBuf.data()));
                pm.explicitMask |= maskBit;
                if (txt::is_preset_none_token(sp))
                {
                    targetId = 0u;
                    ioDef.flags &= static_cast<u8>(~defFlagBit);
                }
                else if (const txt::MotionPreset *mp = txt::find_motion_preset_for_phase(sp, phase))
                {
                    targetId = mp->id;
                    ioDef.flags |= defFlagBit;
                }
                else if (reportErrors)
                {
                    JsonColorDiag::instance().report_error("JSON Preset Error", fieldName, sp);
                }
            };
            parsePhase("in",   txt::MotionPhase::In,   ioDef.inPresetId,   16u, 2u);
            parsePhase("loop", txt::MotionPhase::Loop, ioDef.loopPresetId, 32u, 4u);
            parsePhase("out",  txt::MotionPhase::Out,  ioDef.outPresetId,  64u, 8u);

            // 4. Optional phase duration overrides (ms)
            double durNum = 0.0;
            if ((json.numberField(objStart, "inDuration", durNum) || json.numberField(objStart, "inDur", durNum)) &&
                std::isfinite(durNum) && durNum > 0.0)
            {
                ioDef.inDurMs = static_cast<u16>(std::clamp(durNum, 1.0, 65535.0));
                pm.explicitMask |= 16u;
            }
            if ((json.numberField(objStart, "outDuration", durNum) || json.numberField(objStart, "outDur", durNum)) &&
                std::isfinite(durNum) && durNum > 0.0)
            {
                ioDef.outDurMs = static_cast<u16>(std::clamp(durNum, 1.0, 65535.0));
                pm.explicitMask |= 32u;
            }

            // 5. Declarative "spanTracks":{...} (write once in controls.json/item -> applies to all spans!)
            if (parseSpanKfField && json.field(objStart, "spanTracks", fs, fe) && json.isObject(fs, fe))
            {
                ioDef.spanTracksJsonStart = fs;
                ioDef.spanTracksJsonEnd   = fe;
                ioDef.flags |= 128u;
                pm.explicitMask |= 64u;
            }
            return pm;
        }

        // Compiles VisualPreset::effectsJson directly onto a SpanDesc via the single compileEffectsArrayInto gate.
        inline void compileVisualPresetEffectsToSpan(
            const txt::VisualPreset *vp,
            u32 slot,
            txt::SpanDesc &desc,
            Position<> &ownerPos) noexcept
        {
            if (!vp || !vp->effectsJson || !vp->effectsJson[0]) return;
            MultiArray<char, 1024> fxWrap{};
            const int n = std::snprintf(fxWrap.data(), fxWrap.size(), "{\"effects\":%s}", vp->effectsJson);
            if (n <= 0 || static_cast<u32>(n) >= fxWrap.size()) return;
            const JsonReader fxJr(fxWrap.data(), static_cast<u32>(n));
            auto &fxArena = ownerPos.fx_arena();
            compileEffectsArrayInto(fxJr, 0u, [&](u32 h) noexcept -> u16 {
                const u16 fxSlot = fxArena.instantiate_by_hash(h);
                if (fxSlot != effect_catalog::FxArena::kInvalidSlot)
                {
                    fxArena.attach_head(desc.fxHead, desc.fxCount, fxSlot, static_cast<u16>(slot));
                }
                return fxSlot;
            }, ownerPos, INVALID_U32, nullptr, effect_catalog::FxArena::kInvalidSlot, 0u, &desc);
        }

        bool buildTemplateIndex(
            const JsonReader &json,
            u32 projectStart,
            u32 &count)
        {
            CtrlReg::get().reset_json();
            template_arena().reset();
            // Single canonical root contract: "controls" (zero legacy template/templates aliases!)
            u32 controlsStart = 0;
            u32 controlsEnd = 0;
            if (!json.field(projectStart, "controls", controlsStart, controlsEnd) ||
                (!json.isArray(controlsStart, controlsEnd) && !json.isObject(controlsStart, controlsEnd)))
            {
                return true;
            }
            if (json.isArray(controlsStart, controlsEnd))
            {
                u32 cursor = controlsStart + 1;
                while (cursor < controlsEnd)
                {
                    u32 valueStart = 0;
                    u32 valueEnd = 0;
                    if (!json.nextArrayValue(cursor, controlsEnd, valueStart, valueEnd))
                        break;
                    if (!addTemplate(json, valueStart, valueEnd, ""))
                        return false;
                }
            }
            else if (json.isObject(controlsStart, controlsEnd))
            {
                u32 cursor = controlsStart + 1;
                while (cursor < controlsEnd)
                {
                    u32 keyStart = 0;
                    u32 keyEnd = 0;
                    u32 valueStart = 0;
                    u32 valueEnd = 0;
                    if (!json.nextObjectField(
                            cursor, controlsEnd, keyStart, keyEnd,
                            valueStart, valueEnd))
                        break;
                    MultiArray<char, MAX_TEMPLATE_NAME> mapName;
                    if (!json.readStringValue(
                            keyStart, keyEnd, mapName.data(), static_cast<u32>(mapName.size())))
                        return false;
                    if (!addTemplate(json, valueStart, valueEnd, mapName.data()))
                        return false;
                }
            }

            // Pass 2a: Link TemplateNode hierarchy & register all named controls in unified CtrlReg
            auto& creg   = CtrlReg::get();
            auto& engine = vm::VM::get();
            for (u32 i = 0; i < templateLength; ++i)
            {
                TemplateSpec& entry = templates[i];
                if (entry.parentName[0])
                {
                    entry.parentIndex = findGeneralTemplate(entry.parentName.data());
                    TemplateNode* childNode = template_arena().find_template(entry.name.data());
                    TemplateNode* parentNode = template_arena().find_template(entry.parentName.data());
                    if (childNode && parentNode)
                    {
                        template_arena().link_parent(childNode, parentNode);
                    }
                }
                if (entry.hasName)
                {
                    const u16 initBase = entry.type[0] ? creg.find(entry.type.data()) : creg.builtin(Kind::Panel);
                    entry.ctrlId = creg.reg_json(entry.name.data(), initBase != 0u ? initBase : creg.builtin(Kind::Panel));
                    if (entry.ctrlId != 0u)
                    {
                        creg.set_prop_node(entry.ctrlId, entry.propNodeIdx);
                        u32 fxS = 0u, fxE = 0u;
                        if (json.field(entry.start, "effects", fxS, fxE) && json.isArray(fxS, fxE))
                        {
                            creg.set_default_fx(entry.ctrlId, fxS, fxE);
                        }
                    }
                }
            }

            // Pass 2b: Order-independent base linkage, root built-in type resolution, & lifecycle hook compilation
            AlignedPtr<char[]> codeBufPtr = make_unique_aligned_uninit<char[]>(4096u);
            char* const codeBuf = codeBufPtr.get();
            constexpr u32 kCodeBufCap = 4096u;
            MultiArray<char, 64> keyBuf;
            MultiArray<char, 64> tokBuf;

            for (u32 i = 0; i < templateLength; ++i)
            {
                TemplateSpec& entry = templates[i];
                if (entry.ctrlId == 0u) continue;

                // Resolve exact base CtrlDef ID (supports deriving from another JSON control OR built-in!)
                u16 baseId = 0u;
                if (entry.parentIndex >= 0 && static_cast<u32>(entry.parentIndex) < templateLength &&
                    templates[entry.parentIndex].ctrlId != 0u)
                {
                    baseId = templates[entry.parentIndex].ctrlId;
                }
                else if (entry.parentName[0])
                {
                    baseId = creg.find(entry.parentName.data());
                }
                else if (entry.type[0])
                {
                    baseId = creg.find(entry.type.data());
                }
                if (baseId != 0u && baseId != entry.ctrlId)
                {
                    creg.set_base(entry.ctrlId, baseId);
                }

                // Compile "detach": [...] on control definition
                u32 detS = 0u, detE = 0u;
                if (json.field(entry.start, "detach", detS, detE) && json.isArray(detS, detE))
                {
                    u32 dc = detS + 1u, ds = 0u, de = 0u;
                    while (json.nextArrayValue(dc, detE, ds, de))
                    {
                        if (!json.readStringValue(ds, de, tokBuf.data(), static_cast<u32>(tokBuf.size()))) continue;
                        const Hook hk = parse_hook(tokBuf.data());
                        if (hk < HK_NB) creg.detach(entry.ctrlId, hk);
                    }
                }

                // Read default override mode for this control ("replace" | "before" | "after" | "detach")
                CtrlReg::Op ctrlOvOp = CtrlReg::Op::Replace;
                u32 ovS = 0u, ovE = 0u;
                if (json.field(entry.start, "override", ovS, ovE) &&
                    json.readStringValue(ovS, ovE, tokBuf.data(), static_cast<u32>(tokBuf.size())))
                {
                    trim_cstr_inplace(tokBuf.data());
                    ctrlOvOp = CtrlReg::parse_op(tokBuf.data());
                }

                // Compile all declared lifecycle hooks (onEval, onSample, onRender, onGeom, onUnit, onEmit, ...)
                AlignedPtr<char[]> ctrlSpanLogicPtr = make_unique_aligned_uninit<char[]>(2048u);
                AlignedPtr<char[]> ctrlUnitLogicPtr = make_unique_aligned_uninit<char[]>(2048u);
                ctrlSpanLogicPtr[0] = '\0';
                ctrlUnitLogicPtr[0] = '\0';
                u32 ic = entry.start + 1u, ks = 0u, ke = 0u, hs = 0u, he = 0u;
                while (json.nextObjectField(ic, entry.end, ks, ke, hs, he))
                {
                    if (!json.readStringValue(ks, ke, keyBuf.data(), static_cast<u32>(keyBuf.size()))) continue;
                    if (keyBuf[0] != 'o' && keyBuf[0] != 'O') continue;
                    const Hook hk = parse_hook(keyBuf.data());
                    if (hk >= HK_NB) continue;
                    // 1. Declarative Text Span onInit (JSON array of spans OR mini-DSL string containing add(...))
                    if (hk == HK_INIT)
                    {
                        if (json.isArray(hs, he))
                        {
                            creg.set_init_json(entry.ctrlId, hs, he);
                            continue;
                        }
                        if (json.readStringValue(hs, he, codeBuf, kCodeBufCap))
                        {
                            if (span_contains_icase(StringSpan::from_cstr(codeBuf), "add(", 4u))
                            {
                                creg.set_init_json(entry.ctrlId, hs, he);
                                continue;
                            }
                        }
                    }
                    // 2. Declarative Text Span onAdd (flowBefore / flowDefault / split / stagger / logic VM tape)
                    if (hk == HK_ADD)
                    {
                        CtrlAddDefaults addDef = creg.add_defaults(entry.ctrlId);
                        if (parseJsonOnAddSpec(json, hs, he, addDef,
                                               ctrlSpanLogicPtr.get(), 2048u,
                                               ctrlUnitLogicPtr.get(), 2048u))
                        {
                            creg.set_add_defaults(entry.ctrlId, addDef);
                            continue;
                        }
                    }
                    CtrlReg::Op hkOp = ctrlOvOp;
                    if (json.isObject(hs, he))
                    {
                        u32 ls = 0u, le = 0u, os = 0u, oe = 0u;
                        if (json.field(hs, "override", os, oe) &&
                            json.readStringValue(os, oe, tokBuf.data(), static_cast<u32>(tokBuf.size())))
                        {
                            trim_cstr_inplace(tokBuf.data());
                            hkOp = CtrlReg::parse_op(tokBuf.data());
                        }
                        if (!json.field(hs, "logic", ls, le) || !json.readStringValue(ls, le, codeBuf, kCodeBufCap)) continue;
                    }
                    else if (!json.readStringValue(hs, he, codeBuf, kCodeBufCap))
                    {
                        continue;
                    }
                    const u16 tid = engine.compile(codeBuf, static_cast<u8>(hk));
                    if (const vm::Tape* tp = engine.at(tid))
                    {
                        creg.set_bc(entry.ctrlId, hk, hkOp, tid, tp->deps);
                    }
                }

                // 3. Control-level 2-Axis TextPreset defaults ("preset", "in", "loop", "out", durations, "spanKeyframes")
                {
                    CtrlAddDefaults addDef = creg.add_defaults(entry.ctrlId);
                    const PresetParseMask pm = parsePresetMotionFields(
                        json, entry.start, entry.end, addDef, false, true, true);
                    if (pm.any())
                    {
                        if (addDef.inPresetId != 0u || addDef.loopPresetId != 0u || addDef.outPresetId != 0u)
                        {
                            txt::compose_motion_into_defaults(
                                addDef,
                                ctrlSpanLogicPtr[0] ? ctrlSpanLogicPtr.get() : nullptr,
                                ctrlUnitLogicPtr[0] ? ctrlUnitLogicPtr.get() : nullptr);
                        }
                        creg.set_add_defaults(entry.ctrlId, addDef);
                    }
                }
            }

            // Bake flattened Cold Property Plane + flattened Hot CtrlDef hook chains ONCE at Cold Path
            template_arena().bake_all_templates();
            creg.bake();

            // Sync resolved built-in kind name back onto entry.type for derived controls
            for (u32 i = 0; i < templateLength; ++i)
            {
                if (templates[i].ctrlId != 0u)
                {
                    if (const CtrlDef* cd = creg.def(templates[i].ctrlId))
                    {
                        copy_cstr_bounded(templates[i].type.data(), templates[i].type.size(),
                                          ctrl_kind_name(cd->kind()));
                    }
                }
            }

            count = templateLength;
            return true;
        }
        bool readItemType(
            const JsonReader &json,
            u32 itemStart,
            char *output,
            u32 capacity)
        {
            if (!readStringField(json, itemStart, "type", output, capacity))
                return false;
            lower_ascii_inplace(output);
            return true;
        }
        bool readItemEffect(
            const JsonReader &json,
            u32 itemStart,
            char *output,
            u32 capacity)
        {
            if (readFirstStringField(
                    json, itemStart, "effect", "name", output, capacity))
            {
                trim_cstr_inplace(output);
                lower_ascii_inplace(output);
                return true;
            }
            output[0] = '\0';
            return false;
        }
        bool templateIsDefault(const TemplateSpec &entry, const char *type)
        {
            return cstr_equal(entry.type.data(), type) && !entry.hasName && !entry.effect[0];
        }
        i32 findDefaultTemplate(const char *type)
        {
            i32 found = -1;
            for (u32 i = 0; i < templateLength; ++i)
                if (templateIsDefault(templates[i], type))
                    found = static_cast<i32>(i);
            return found;
        }
        i32 findEffectTemplate(const char *effect)
        {
            i32 found = -1;
            for (u32 i = 0; i < templateLength; ++i)
            {
                const TemplateSpec &entry = templates[i];
                if (cstr_equal(entry.type.data(), "effect") && cstr_equal(entry.effect.data(), effect) &&
                    !entry.hasName)
                    found = static_cast<i32>(i);
            }
            return found;
        }
        i32 findTypedTemplate(const char *type, const char *name)
        {
            const u32 nh = ctrl_hash(name);
            i32 found = -1;
            for (u32 i = 0; i < templateLength; ++i)
            {
                const TemplateSpec &entry = templates[i];
                if (entry.hasName && cstr_equal(entry.type.data(), type) &&
                    ctrl_hash(entry.name.data()) == nh)
                    found = static_cast<i32>(i);
            }
            return found;
        }
        i32 findGeneralTemplate(const char *name)
        {
            const u32 nh = ctrl_hash(name);
            for (u32 i = 0; i < templateLength; ++i)
                if (templates[i].hasName && ctrl_hash(templates[i].name.data()) == nh)
                    return static_cast<i32>(i);
            return -1;
        }
        bool keyEquals(
            const JsonReader &json,
            const FieldSpan &field,
            const char *name)
        {
            return json.stringValueEquals(field.keyStart, field.keyEnd, name);
        }
        bool sameKey(
            const JsonReader &json,
            const FieldSpan &left,
            u32 rightStart,
            u32 rightEnd)
        {
            MultiArray<char, MAX_KEY_TEXT> leftKey;
            MultiArray<char, MAX_KEY_TEXT> rightKey;
            return json.readStringValue(
                       left.keyStart, left.keyEnd, leftKey.data(), static_cast<u32>(leftKey.size())) &&
                   json.readStringValue(
                       rightStart, rightEnd, rightKey.data(), static_cast<u32>(rightKey.size())) &&
                   cstr_equal(leftKey.data(), rightKey.data());
        }
        i32 findFieldIndex(
            const JsonReader &json,
            FieldSpan *fields,
            u32 count,
            u32 keyStart,
            u32 keyEnd)
        {
            for (u32 i = 0; i < count; ++i)
                if (sameKey(json, fields[i], keyStart, keyEnd))
                    return static_cast<i32>(i);
            return -1;
        }
        [[nodiscard]] inline bool isJsonSpanImportant(
            const JsonReader &json,
            u32 valueStart,
            u32 valueEnd) noexcept
        {
            if (valueEnd <= valueStart + 10u) return false;
            const char *src = json.data();
            if (!src || src[valueStart] != '"') return false;
            MultiArray<char, 512> buf;
            if ((valueEnd - valueStart) < buf.size() &&
                json.readStringValue(valueStart, valueEnd, buf.data(), static_cast<u32>(buf.size())))
            {
                bool imp = false;
                (void)strip_important_suffix(StringSpan::from_cstr(buf.data()), imp);
                return imp;
            }
            const u32 rawInnerEnd = (src[valueEnd - 1u] == '"') ? (valueEnd - 1u) : valueEnd;
            const u32 tailLen = (rawInnerEnd - valueStart > 64u) ? 64u : (rawInnerEnd - valueStart);
            bool imp = false;
            (void)strip_important_suffix(StringSpan{src + rawInnerEnd - tailLen, tailLen}, imp);
            return imp;
        }
        inline void assignFieldCascade(
            const JsonReader &json,
            FieldSpan &dst,
            u32 valueStart,
            u32 valueEnd) noexcept
        {
            if (dst.kind == 0u &&
                isJsonSpanImportant(json, dst.valueStart, dst.valueEnd) &&
                !isJsonSpanImportant(json, valueStart, valueEnd))
            {
                return;
            }
            dst.valueStart = valueStart;
            dst.valueEnd = valueEnd;
            dst.kind = 0u;
        }
        template <bool StripIdentity>
        bool mergeObjectFields(
            const JsonReader &json,
            u32 objectStart,
            u32 objectEnd,
            FieldSpan *fields,
            u32 &count)
        {
            if (!json.isObject(objectStart, objectEnd))
                return true;
            u32 cursor = objectStart + 1;
            while (cursor < objectEnd)
            {
                u32 keyStart = 0;
                u32 keyEnd = 0;
                u32 valueStart = 0;
                u32 valueEnd = 0;
                if (!json.nextObjectField(
                        cursor, objectEnd, keyStart, keyEnd, valueStart, valueEnd))
                    break;
                FieldSpan incoming{keyStart, keyEnd, valueStart, valueEnd, 0};
                if constexpr (StripIdentity)
                {
                    if (keyEquals(json, incoming, "uid") ||
                        keyEquals(json, incoming, "seq"))
                        continue;
                }
                const i32 existing = findFieldIndex(
                    json, fields, count, keyStart, keyEnd);
                if (existing < 0)
                {
                    if (count == MAX_OBJECT_FIELDS)
                        return false;
                    fields[count++] = incoming;
                }
                else
                {
                    assignFieldCascade(json, fields[existing], valueStart, valueEnd);
                }
            }
            return true;
        }
        bool mergeNestedField(
            const JsonReader &json,
            FieldSpan &rootField,
            FieldSpan *nestedFields,
            u32 &nestedCount,
            u32 incomingStart,
            u32 incomingEnd)
        {
            if (!json.isObject(incomingStart, incomingEnd))
            {
                assignFieldCascade(json, rootField, incomingStart, incomingEnd);
                nestedCount = 0;
                return true;
            }
            if (rootField.kind != 1)
                nestedCount = 0;
            rootField.valueStart = incomingStart;
            rootField.valueEnd = incomingEnd;
            rootField.kind = 1;
            return mergeObjectFields<false>(
                json, incomingStart, incomingEnd, nestedFields, nestedCount);
        }
        template <bool StripCtrlDefMeta = false>
        bool mergeLayer(
            const JsonReader &json,
            u32 objectStart,
            u32 objectEnd,
            FieldSpan *rootFields,
            u32 &rootCount,
            FieldSpan *cssFields,
            u32 &cssCount,
            FieldSpan *styleFields,
            u32 &styleCount,
            FieldSpan *paramsFields,
            u32 &paramsCount)
        {
            if (!json.isObject(objectStart, objectEnd))
                return true;
            u32 cursor = objectStart + 1;
            while (cursor < objectEnd)
            {
                u32 keyStart = 0;
                u32 keyEnd = 0;
                u32 valueStart = 0;
                u32 valueEnd = 0;
                if (!json.nextObjectField(
                        cursor, objectEnd, keyStart, keyEnd, valueStart, valueEnd))
                    break;
                FieldSpan incoming{keyStart, keyEnd, valueStart, valueEnd, 0};
                if (keyEquals(json, incoming, "uid") ||
                    keyEquals(json, incoming, "seq") ||
                    keyEquals(json, incoming, "_nativeGroup"))
                    continue;
                if constexpr (StripCtrlDefMeta)
                {
                    if (keyEquals(json, incoming, "name") ||
                        keyEquals(json, incoming, "base") ||
                        keyEquals(json, incoming, "override") ||
                        keyEquals(json, incoming, "detach"))
                        continue;
                    if (keyEnd > keyStart + 2u)
                    {
                        const char c0 = json.data()[keyStart + 1u];
                        if (c0 == 'o' || c0 == 'O')
                        {
                            MultiArray<char, 32> hkBuf;
                            if (json.readStringValue(keyStart, keyEnd, hkBuf.data(), static_cast<u32>(hkBuf.size())) &&
                                parse_hook(hkBuf.data()) < HK_NB)
                                continue;
                        }
                    }
                }
                i32 rootIndex = findFieldIndex(
                    json, rootFields, rootCount, keyStart, keyEnd);
                if (rootIndex < 0)
                {
                    if (rootCount == MAX_OBJECT_FIELDS)
                        return false;
                    rootIndex = static_cast<i32>(rootCount++);
                    rootFields[rootIndex] = incoming;
                    rootIndex = static_cast<i32>(rootCount - 1u);
                }
                FieldSpan &rootField = rootFields[rootIndex];
                if (keyEquals(json, incoming, "css"))
                {
                    if (!mergeNestedField(
                            json, rootField, cssFields, cssCount, valueStart, valueEnd))
                        return false;
                }
                else if (keyEquals(json, incoming, "style"))
                {
                    if (!mergeNestedField(
                            json, rootField, styleFields, styleCount, valueStart, valueEnd))
                        return false;
                }
                else if (keyEquals(json, incoming, "params"))
                {
                    if (!mergeNestedField(
                            json, rootField, paramsFields, paramsCount, valueStart, valueEnd))
                        return false;
                }
                else
                {
                    assignFieldCascade(json, rootField, valueStart, valueEnd);
                }
            }
            return true;
        }
        bool mergeStyleRule(
            const JsonReader &json,
            u32 ruleStart,
            u32 ruleEnd,
            FieldSpan *rootFields,
            u32 &rootCount,
            FieldSpan *cssFields,
            u32 &cssCount,
            FieldSpan *styleFields,
            u32 &styleCount,
            FieldSpan *paramsFields,
            u32 &paramsCount)
        {
            if (!json.isObject(ruleStart, ruleEnd))
                return true;
            u32 cursor = ruleStart + 1;
            while (cursor < ruleEnd)
            {
                u32 keyStart = 0;
                u32 keyEnd = 0;
                u32 valueStart = 0;
                u32 valueEnd = 0;
                if (!json.nextObjectField(
                        cursor, ruleEnd, keyStart, keyEnd, valueStart, valueEnd))
                    break;
                FieldSpan incoming{keyStart, keyEnd, valueStart, valueEnd, 0};
                if (keyEquals(json, incoming, "type") ||
                    keyEquals(json, incoming, "start") ||
                    keyEquals(json, incoming, "end") ||
                    keyEquals(json, incoming, "rules") ||
                    keyEquals(json, incoming, "set"))
                    continue;
                i32 rootIndex = findFieldIndex(
                    json, rootFields, rootCount, keyStart, keyEnd);
                if (rootIndex < 0)
                {
                    if (rootCount == MAX_OBJECT_FIELDS)
                        return false;
                    rootIndex = static_cast<i32>(rootCount++);
                    rootFields[rootIndex] = incoming;
                }
                FieldSpan &rootField = rootFields[rootIndex];
                if (keyEquals(json, incoming, "css"))
                {
                    if (!mergeNestedField(
                            json, rootField, cssFields, cssCount, valueStart, valueEnd))
                        return false;
                }
                else if (keyEquals(json, incoming, "style"))
                {
                    if (!mergeNestedField(
                            json, rootField, styleFields, styleCount, valueStart, valueEnd))
                        return false;
                }
                else if (keyEquals(json, incoming, "params"))
                {
                    if (!mergeNestedField(
                            json, rootField, paramsFields, paramsCount, valueStart, valueEnd))
                        return false;
                }
                else
                {
                    assignFieldCascade(json, rootField, valueStart, valueEnd);
                }
            }
            return true;
        }
        bool mergeTemplateHierarchy(
            const JsonReader &json,
            i32 templateIndex,
            FieldSpan *rootFields,
            u32 &rootCount,
            FieldSpan *cssFields,
            u32 &cssCount,
            FieldSpan *styleFields,
            u32 &styleCount,
            FieldSpan *paramsFields,
            u32 &paramsCount)
        {
            if (templateIndex < 0 || static_cast<u32>(templateIndex) >= templateLength)
                return true;

            // Collect ancestor chain [child, parent, ..., root] and merge TOP-DOWN so child overwrites parent!
            i32 chain[MAX_TEMPLATE_HIERARCHY_DEPTH];
            u32 depth = 0u;
            i32 cur = templateIndex;
            while (cur >= 0 && static_cast<u32>(cur) < templateLength && depth < MAX_TEMPLATE_HIERARCHY_DEPTH)
            {
                chain[depth++] = cur;
                cur = templates[cur].parentIndex;
            }
            for (i32 k = static_cast<i32>(depth) - 1; k >= 0; --k)
            {
                const TemplateSpec &entry = templates[chain[k]];
                if (!mergeLayer<true>(json, entry.start, entry.end, rootFields, rootCount,
                                      cssFields, cssCount, styleFields, styleCount,
                                      paramsFields, paramsCount))
                    return false;
            }
            return true;
        }
        const FieldSpan *findMergedField(
            const JsonReader &json,
            const FieldSpan *fields,
            u32 count,
            const char *name)
        {
            for (u32 index = 0; index < count; ++index)
                if (keyEquals(json, fields[index], name))
                    return &fields[index];
            return nullptr;
        }
        static constexpr u32 INHERITED_STYLE_COUNT =
            static_cast<u32>(stockcut::prop::INHERITABLE_PROP_COUNT);
        static constexpr u32 INHERITED_MASK_WORDS =
            (INHERITED_STYLE_COUNT + 63u) / 64u;
        using InheritMask = Mask<u64[INHERITED_MASK_WORDS]>;
        struct InheritedStyleState
        {
            FieldSpan source;
            MultiArray<char, MAX_STYLE_VALUE_TEXT> sourceText; // KHONG CO {} (guarded by GroupInheritance bitmasks)
        };
        struct GroupInheritance
        {
            bool hasStart = false;
            bool hasEnd = false;
            u32 startStart = 0;
            u32 startEnd = 0;
            u32 endStart = 0;
            u32 endEnd = 0;
            i32 rootZIndex = 0;
            double opacity = 1.0;
            bool hasGroups = false;
            InheritMask foundMask{};
            InheritMask appliedMask{};
            InheritMask sourceOwnedMask{};
            MultiArray<InheritedStyleState, INHERITED_STYLE_COUNT> styles; // KHONG CO {} (guarded by bitmasks)
        };
        bool spanIsNull(
            const JsonReader &json,
            u32 start,
            u32 end)
        {
            MultiArray<char, 16> value;
            u32 used = 0;
            if (!json.copySpan(start, end, value.data(), static_cast<u32>(value.size()), used) ||
                used >= value.size())
                return false;
            value[used] = '\0';
            trim_cstr_inplace(value.data());
            return cstr_equal(value.data(), "null");
        }
        bool findStyleField(
            const JsonReader &json,
            u32 objectStart,
            u32 objectEnd,
            stockcut::prop::Key propId,
            InheritedStyleState &result,
            bool &outSourceOwned)
        {
            const stockcut::prop::Schema &spec = scenePropertyByEnum[static_cast<u32>(propId)];
            bool found = false;
            outSourceOwned = false;
            constexpr MultiArray<const char *, 3> containers = {{"", "style", "css"}};
            for (const char *containerName : containers)
            {
                u32 containerStart = objectStart;
                u32 containerEnd = objectEnd;
                if (containerName[0])
                {
                    if (!json.field(objectStart, containerName,
                                    containerStart, containerEnd))
                        continue;
                    if (!json.isObject(containerStart, containerEnd))
                    {
                        SceneStyleValue inlineValue;
                        if (findCssTextProperty(
                                json, containerStart, containerEnd,
                                spec,
                                inlineValue))
                        {
                            copy_cstr_bounded(result.sourceText.data(), result.sourceText.size(), inlineValue.text.data());
                            found = true;
                            outSourceOwned = true;
                        }
                        continue;
                    }
                }
                u32 cursor = containerStart + 1;
                while (cursor < containerEnd)
                {
                    u32 keyStart = 0;
                    u32 keyEnd = 0;
                    u32 valueStart = 0;
                    u32 valueEnd = 0;
                    if (!json.nextObjectField(
                            cursor, containerEnd, keyStart, keyEnd,
                            valueStart, valueEnd))
                        break;
                    if (json.stringValueEquals(keyStart, keyEnd, spec.kebab) &&
                        !spanIsNull(json, valueStart, valueEnd))
                    {
                        result.source = {keyStart, keyEnd, valueStart, valueEnd, 0};
                        found = true;
                        outSourceOwned = false;
                    }
                }
            }
            return found;
        }
        bool setMergedField(
            const JsonReader &json,
            FieldSpan *fields,
            u32 &count,
            const FieldSpan &incoming)
        {
            const i32 existing = findFieldIndex(
                json, fields, count, incoming.keyStart, incoming.keyEnd);
            if (existing >= 0)
            {
                assignFieldCascade(json, fields[existing], incoming.valueStart, incoming.valueEnd);
                return true;
            }
            if (count == MAX_OBJECT_FIELDS)
                return false;
            fields[count++] = incoming;
            return true;
        }
        bool scenePropertyMatches(
            const JsonReader &json,
            u32 keyStart,
            u32 keyEnd,
            const stockcut::prop::Schema &spec)
        {
            return json.stringValueEquals(keyStart, keyEnd, spec.kebab) ||
                   (spec.camel && json.stringValueEquals(keyStart, keyEnd, spec.camel)) ||
                   (spec.alias && json.stringValueEquals(keyStart, keyEnd, spec.alias));
        }
        bool copyStyleValue(
            const JsonReader &json,
            u32 valueStart,
            u32 valueEnd,
            SceneStyleValue &output)
        {
            output.found = false;
            output.important = false;
            if (valueStart < valueEnd && json.readStringValue(
                                             valueStart, valueEnd, output.text.data(), static_cast<u32>(output.text.size())))
            {
                bool isImp = false;
                const StringSpan clean = strip_important_suffix(StringSpan::from_cstr(output.text.data()), isImp);
                if (isImp) {
                    if (clean.data != output.text.data() && clean.length > 0u) {
                        std::memmove(output.text.data(), clean.data, clean.length);
                    }
                    output.text[clean.length] = '\0';
                }
                output.found = true;
                output.numericSource = false;
                output.important = isImp;
                return true;
            }
            u32 used = 0;
            if (!json.copySpan(
                    valueStart, valueEnd, output.text.data(), static_cast<u32>(output.text.size()), used) ||
                used >= output.text.size())
                return false;
            output.text[used] = '\0';
            output.found = true;
            output.important = false;
            output.numericSource = used &&
                                   (output.text[0] == '-' ||
                                    (output.text[0] >= '0' && output.text[0] <= '9'));
            return true;
        }
        bool findObjectStyleProperty(
            const JsonReader &json,
            u32 objectStart,
            u32 objectEnd,
            const stockcut::prop::Schema &spec,
            SceneStyleValue &output)
        {
            if (!json.isObject(objectStart, objectEnd))
                return false;
            bool found = false;
            u32 cursor = objectStart + 1;
            while (cursor < objectEnd)
            {
                u32 keyStart = 0;
                u32 keyEnd = 0;
                u32 valueStart = 0;
                u32 valueEnd = 0;
                if (!json.nextObjectField(
                        cursor, objectEnd, keyStart, keyEnd, valueStart, valueEnd))
                    break;
                if (!scenePropertyMatches(json, keyStart, keyEnd, spec) ||
                    spanIsNull(json, valueStart, valueEnd))
                    continue;
                SceneStyleValue cand;
                if (!copyStyleValue(json, valueStart, valueEnd, cand))
                    return false;
                if (!found || !output.important || cand.important)
                {
                    output = cand;
                    found = true;
                }
            }
            return found;
        }
        bool findCssTextProperty(
            const JsonReader &json,
            u32 valueStart,
            u32 valueEnd,
            const stockcut::prop::Schema &spec,
            SceneStyleValue &output)
        {
            MultiArray<char, MAX_CSS_DECLARATION_TEXT> declarations;
            if (!json.readStringValue(
                    valueStart, valueEnd, declarations.data(), static_cast<u32>(declarations.size())))
                return false;
            u32 length = 0;
            while (declarations[length])
                ++length;
            u32 declarationStart = 0;
            u32 depth = 0;
            char quote = '\0';
            bool found = false;
            for (u32 position = 0; position <= length; ++position)
            {
                const char current = position < length ? declarations[position] : ';';
                if (quote)
                {
                    if (current == quote)
                        quote = '\0';
                    continue;
                }
                if (current == '\'' || current == '"')
                {
                    quote = current;
                    continue;
                }
                if (current == '(')
                    ++depth;
                else if (current == ')' && depth)
                    --depth;
                if (current != ';' || depth)
                    continue;
                u32 colon = declarationStart;
                while (colon < position && declarations[colon] != ':')
                    ++colon;
                if (colon < position)
                {
                    u32 keyStart = declarationStart;
                    while (keyStart < colon && is_ascii_space(declarations[keyStart]))
                        ++keyStart;
                    u32 keyEnd = colon;
                    while (keyEnd > keyStart && is_ascii_space(declarations[keyEnd - 1]))
                        --keyEnd;
                    MultiArray<char, MAX_TEMPLATE_NAME> key;
                    const u32 keyLength = keyEnd - keyStart;
                    if (keyLength < key.size())
                    {
                        for (u32 i = 0; i < keyLength; ++i)
                            key[i] = declarations[keyStart + i];
                        key[keyLength] = '\0';
                        MultiArray<char, MAX_TEMPLATE_NAME> normalizedKey;
                        u32 normalizedLength = 0;
                        for (u32 i = 0; key[i] && normalizedLength + 2 < normalizedKey.size(); ++i)
                        {
                            if (key[i] >= 'A' && key[i] <= 'Z')
                            {
                                normalizedKey[normalizedLength++] = '-';
                                normalizedKey[normalizedLength++] = ascii_lower(key[i]);
                            }
                            else
                            {
                                normalizedKey[normalizedLength++] = ascii_lower(key[i]);
                            }
                        }
                        normalizedKey[normalizedLength] = '\0';
                        const bool matches = cstr_equal(normalizedKey.data(), spec.kebab) ||
                                             (spec.alias && cstr_equal(normalizedKey.data(), spec.alias));
                        if (matches)
                        {
                            u32 valueTextStart = colon + 1;
                            while (valueTextStart < position &&
                                   is_ascii_space(declarations[valueTextStart]))
                                ++valueTextStart;
                            u32 valueTextEnd = position;
                            while (valueTextEnd > valueTextStart &&
                                   is_ascii_space(declarations[valueTextEnd - 1]))
                                --valueTextEnd;
                            bool isImp = false;
                            const StringSpan clean = strip_important_suffix(
                                StringSpan{declarations.data() + valueTextStart, valueTextEnd - valueTextStart}, isImp);
                            if (clean.length > 0u && clean.length < output.text.size() &&
                                (!found || !output.important || isImp))
                            {
                                std::memcpy(output.text.data(), clean.data, clean.length);
                                output.text[clean.length] = '\0';
                                output.found = true;
                                output.numericSource = false;
                                output.important = isImp;
                                found = true;
                            }
                        }
                    }
                }
                declarationStart = position + 1;
            }
            return found;
        }
        bool findSceneStylePropertyBySpec(
            const JsonReader &json,
            u32 objectStart,
            u32 objectEnd,
            const stockcut::prop::Schema &spec,
            SceneStyleValue &output)
        {
            output.found = false;
            output.numericSource = false;
            output.important = false;
            output.text[0] = '\0';
            bool found = findObjectStyleProperty(
                json, objectStart, objectEnd, spec, output);
            constexpr MultiArray<const char *, 2> containers = {{"style", "css"}};
            for (const char *container : containers)
            {
                u32 valueStart = 0;
                u32 valueEnd = 0;
                if (!json.field(objectStart, container, valueStart, valueEnd))
                    continue;
                if (json.isObject(valueStart, valueEnd))
                {
                    SceneStyleValue nested;
                    if (findObjectStyleProperty(
                            json, valueStart, valueEnd, spec, nested) &&
                        (!found || !output.important || nested.important))
                    {
                        output = nested;
                        found = true;
                    }
                }
                else
                {
                    SceneStyleValue nested;
                    if (findCssTextProperty(
                            json, valueStart, valueEnd, spec, nested) &&
                        (!found || !output.important || nested.important))
                    {
                        output = nested;
                        found = true;
                    }
                }
            }
            return found;
        }
        template <stockcut::prop::Key Prop>
        bool findSceneStyleProperty(
            const JsonReader &json,
            u32 objectStart,
            u32 objectEnd,
            SceneStyleValue &output)
        {
            return findSceneStylePropertyBySpec(
                json, objectStart, objectEnd,
                scenePropertyByEnum[static_cast<u32>(Prop)], output);
        }
        bool parseSceneLength(
            const char *text,
            double reference,
            double fallback,
            double &result)
        {
            return stockcut::parse_scene_length(
                StringSpan::from_cstr(text), reference, fallback, result);
        }
        void estimateTextDimensions(
            const JsonReader &json,
            u32 start,
            u32 end,
            double stageW,
            double &outW,
            double &outH)
        {
            SceneStyleValue fontSizeValue, lineHeightValue;
            findSceneStyleProperty<prop::PROP_FONT_SIZE>(json, start, end, fontSizeValue);
            findSceneStyleProperty<prop::PROP_LINE_HEIGHT>(json, start, end, lineHeightValue);
            double fontSize = 50.0;
            if (fontSizeValue.found && fontSizeValue.text[0])
            {
                double parsed = 0.0;
                if (parseSceneLength(fontSizeValue.text.data(), stageW, 50.0, parsed) && parsed > 0.0)
                    fontSize = parsed;
            }
            double lineHeight = DEFAULT_LINE_HEIGHT;
            if (lineHeightValue.found && lineHeightValue.text[0])
            {
                double parsed = 0.0;
                if (parseSceneLength(lineHeightValue.text.data(), 1.0, DEFAULT_LINE_HEIGHT, parsed) && parsed > 0.0)
                    lineHeight = parsed;
            }
            u32 contentStart = 0, contentEnd = 0;
            u32 lineCount = 1;
            u32 maxLineChars = 0;
            u32 curLineChars = 0;
            if (json.field(start, "content", contentStart, contentEnd))
            {
                MultiArray<char, MAX_CSS_DECLARATION_TEXT> scratch;
                if (json.readStringValue(contentStart, contentEnd, scratch.data(), static_cast<u32>(scratch.size())))
                {
                    for (u32 idx = 0; scratch[idx]; ++idx)
                    {
                        if (scratch[idx] == '\n')
                        {
                            maxLineChars = std::max(maxLineChars, curLineChars);
                            curLineChars = 0;
                            ++lineCount;
                        }
                        else
                        {
                            ++curLineChars;
                        }
                    }
                    maxLineChars = std::max(maxLineChars, curLineChars);
                }
            }
            if (maxLineChars == 0)
                maxLineChars = 10;
            const double estimated = std::ceil(static_cast<double>(maxLineChars) * (fontSize * 0.47));
            outW = std::min(stageW, std::max(fontSize * 1.5, estimated));
            outH = static_cast<double>(lineCount) * fontSize * lineHeight;
        }
        enum class DisplayMode : u8 { Default = 0, Block = 1, Flex = 2, Grid = 3, None = 4, Contents = 5 };
        enum class PosMode     : u8 { Static = 0, Relative = 1, Absolute = 2, Fixed = 3 };
        enum class AlignMode   : u8 { Auto = 0, Start = 1, End = 2, Center = 3, Stretch = 4, Between = 5, Around = 6, Evenly = 7 };

        [[nodiscard]] inline bool spanContainsWordIcase(StringSpan sp, const char *word, u32 wordLen) noexcept
        {
            u32 pos = 0u;
            while (pos < sp.length)
            {
                while (pos < sp.length && is_ascii_space(sp.data[pos])) ++pos;
                if (pos >= sp.length) break;
                const u32 st = pos;
                while (pos < sp.length && !is_ascii_space(sp.data[pos])) ++pos;
                if ((pos - st) == wordLen && cstr_equal_icase_n(sp.data + st, word, wordLen))
                    return true;
            }
            return false;
        }

        [[nodiscard]] inline bool spanIsAutoOrNone(StringSpan sp) noexcept
        {
            sp = trim_span(sp);
            return sp.empty() || span_equals_icase_n(sp, "auto", 4u) || span_equals_icase_n(sp, "none", 4u);
        }

        [[nodiscard]] inline bool resolveStageLen(
            StringSpan raw,
            double ref,
            double stageW,
            double stageH,
            double fallback,
            double &out,
            double contW = -1.0,
            double contH = -1.0) noexcept
        {
            bool isImp = false;
            const StringSpan s = strip_important_suffix(raw, isImp);
            if (s.empty() || spanIsAutoOrNone(s))
            {
                out = fallback;
                return false;
            }
            return stockcut::parse_length(s, ref, stageW, stageH, 16.0, fallback, out, contW, contH);
        }

        [[nodiscard]] inline DisplayMode parseDisplayMode(const prop::Bag &bag) noexcept
        {
            if (!bag.has(prop::PROP_DISPLAY)) return DisplayMode::Default;
            const StringSpan sp = trim_span(bag.span(prop::PROP_DISPLAY));
            if (span_equals_icase_n(sp, "none", 4u))        return DisplayMode::None;
            if (span_equals_icase_n(sp, "contents", 8u))    return DisplayMode::Contents;
            if (span_equals_icase_n(sp, "flex", 4u) ||
                span_equals_icase_n(sp, "inline-flex", 11u)) return DisplayMode::Flex;
            if (span_equals_icase_n(sp, "grid", 4u) ||
                span_equals_icase_n(sp, "inline-grid", 11u)) return DisplayMode::Grid;
            if (sp.empty()) return DisplayMode::Default;
            return DisplayMode::Block;
        }

        [[nodiscard]] inline PosMode parsePosMode(const prop::Bag &bag) noexcept
        {
            if (!bag.has(prop::PROP_POSITION)) return PosMode::Static;
            const StringSpan sp = trim_span(bag.span(prop::PROP_POSITION));
            if (span_equals_icase_n(sp, "fixed", 5u))    return PosMode::Fixed;
            if (span_equals_icase_n(sp, "absolute", 8u)) return PosMode::Absolute;
            if (span_equals_icase_n(sp, "relative", 8u) ||
                span_equals_icase_n(sp, "sticky", 6u))   return PosMode::Relative;
            return PosMode::Static;
        }

        [[nodiscard]] inline AlignMode parseAlignToken(StringSpan sp, AlignMode fallback) noexcept
        {
            sp = trim_span(sp);
            if (sp.empty()) return fallback;
            // Strip CSS Box Alignment overflow keywords (`safe ` / `unsafe `) & `first ` / `last `
            if (sp.length > 5u && cstr_equal_icase_n(sp.data, "safe ", 5u))
                sp = trim_span(StringSpan{sp.data + 5u, sp.length - 5u});
            else if (sp.length > 7u && cstr_equal_icase_n(sp.data, "unsafe ", 7u))
                sp = trim_span(StringSpan{sp.data + 7u, sp.length - 7u});
            else if (sp.length > 6u && cstr_equal_icase_n(sp.data, "first ", 6u))
                sp = trim_span(StringSpan{sp.data + 6u, sp.length - 6u});
            else if (sp.length > 5u && cstr_equal_icase_n(sp.data, "last ", 5u))
                sp = trim_span(StringSpan{sp.data + 5u, sp.length - 5u});
            if (span_equals_icase_n(sp, "auto", 4u))          return AlignMode::Auto;
            if (span_equals_icase_n(sp, "normal", 6u))        return fallback;
            if (span_equals_icase_n(sp, "flex-start", 10u) ||
                span_equals_icase_n(sp, "self-start", 10u) ||
                span_equals_icase_n(sp, "start", 5u) ||
                span_equals_icase_n(sp, "left", 4u) ||
                span_equals_icase_n(sp, "baseline", 8u))      return AlignMode::Start;
            if (span_equals_icase_n(sp, "flex-end", 8u) ||
                span_equals_icase_n(sp, "self-end", 8u) ||
                span_equals_icase_n(sp, "end", 3u) ||
                span_equals_icase_n(sp, "right", 5u))         return AlignMode::End;
            if (span_equals_icase_n(sp, "center", 6u))        return AlignMode::Center;
            if (span_equals_icase_n(sp, "stretch", 7u))       return AlignMode::Stretch;
            if (span_equals_icase_n(sp, "space-between", 13u)) return AlignMode::Between;
            if (span_equals_icase_n(sp, "space-around", 12u))  return AlignMode::Around;
            if (span_equals_icase_n(sp, "space-evenly", 12u))  return AlignMode::Evenly;
            return fallback;
        }

        inline void parseFlexFlowAxes(
            const prop::Bag &divBag,
            bool &outIsCol,
            bool &outIsRev,
            u8 &outWrapMode) noexcept
        {
            outIsCol = false;
            outIsRev = false;
            outWrapMode = 0u;
            u16 flowPrec = 0u;
            if (divBag.has(prop::PROP_FLEX_FLOW))
            {
                flowPrec = divBag.precedence(prop::PROP_FLEX_FLOW);
                const StringSpan ff = trim_span(divBag.span(prop::PROP_FLEX_FLOW));
                if (spanContainsWordIcase(ff, "column-reverse", 14u))      { outIsCol = true;  outIsRev = true; }
                else if (spanContainsWordIcase(ff, "column", 6u))          { outIsCol = true;  outIsRev = false; }
                else if (spanContainsWordIcase(ff, "row-reverse", 11u))    { outIsCol = false; outIsRev = true; }
                else if (spanContainsWordIcase(ff, "row", 3u))             { outIsCol = false; outIsRev = false; }
                if (spanContainsWordIcase(ff, "wrap-reverse", 12u))        outWrapMode = 2u;
                else if (spanContainsWordIcase(ff, "wrap", 4u))            outWrapMode = 1u;
                else if (spanContainsWordIcase(ff, "nowrap", 6u))          outWrapMode = 0u;
            }
            if (divBag.has(prop::PROP_FLEX_DIRECTION) && divBag.precedence(prop::PROP_FLEX_DIRECTION) >= flowPrec)
            {
                const StringSpan fd = trim_span(divBag.span(prop::PROP_FLEX_DIRECTION));
                outIsCol = fd.length >= 6u && cstr_equal_icase_n(fd.data, "column", 6u);
                outIsRev = (outIsCol && fd.length >= 14u && cstr_equal_icase_n(fd.data + 6u, "-reverse", 8u)) ||
                           (!outIsCol && fd.length >= 11u && cstr_equal_icase_n(fd.data, "row-reverse", 11u));
            }
            if (divBag.has(prop::PROP_FLEX_WRAP) && divBag.precedence(prop::PROP_FLEX_WRAP) >= flowPrec)
            {
                const StringSpan fw = trim_span(divBag.span(prop::PROP_FLEX_WRAP));
                if (span_equals_icase_n(fw, "wrap-reverse", 12u)) outWrapMode = 2u;
                else if (span_equals_icase_n(fw, "wrap", 4u))     outWrapMode = 1u;
                else                                              outWrapMode = 0u;
            }
        }

        inline void parsePlacePair(
            const prop::Bag &bag,
            prop::Key placeP,
            prop::Key alignP,
            prop::Key justP,
            AlignMode defA,
            AlignMode defJ,
            AlignMode &outA,
            AlignMode &outJ) noexcept
        {
            outA = defA;
            outJ = defJ;
            u16 pPrec = 0u;
            if (bag.has(placeP))
            {
                pPrec = bag.precedence(placeP);
                const StringSpan s = trim_span(bag.span(placeP));
                u32 split = 0u;
                while (split < s.length && !is_ascii_space(s.data[split])) ++split;
                const StringSpan t0{s.data, split};
                const AlignMode m0 = parseAlignToken(t0, defA);
                outA = m0;
                if (split < s.length)
                {
                    outJ = parseAlignToken(trim_span(StringSpan{s.data + split, s.length - split}), m0);
                }
                else
                {
                    outJ = m0;
                }
            }
            if (bag.has(alignP) && bag.precedence(alignP) >= pPrec)
                outA = parseAlignToken(bag.span(alignP), outA);
            if (bag.has(justP) && bag.precedence(justP) >= pPrec)
                outJ = parseAlignToken(bag.span(justP), outJ);
        }

        [[nodiscard]] inline double parseAspectRatio(StringSpan sp) noexcept
        {
            sp = trim_span(sp);
            if (sp.empty() || spanIsAutoOrNone(sp)) return 0.0;
            u32 slash = 0u;
            while (slash < sp.length && sp.data[slash] != '/') ++slash;
            if (slash < sp.length)
            {
                const double num = parse_leading_number(StringSpan{sp.data, slash}, 0.0);
                const double den = parse_leading_number(StringSpan{sp.data + slash + 1u, sp.length - slash - 1u}, 0.0);
                return (num > 0.0 && den > 0.0) ? (num / den) : 0.0;
            }
            const double val = parse_leading_number(sp, 0.0);
            return (val > 0.0) ? val : 0.0;
        }

        // Single Unified CSS Edge Shorthand + Longhand Cascade Solver (padding, margin, inset)
        // Axiom A4: Parenthesis-depth-preserving tokenizer + static 4x4 side map (0 tc if-chain!)
        template <prop::Key ShortP, prop::Key TopP, prop::Key RightP,
                  prop::Key BottomP, prop::Key LeftP, bool PctAgainstWidth = true, bool ClampNonNeg = false>
        inline void resolveCssEdges(
            const prop::Bag &bag,
            double cbW,
            double cbH,
            double stageW,
            double stageH,
            double outVal[4],
            bool outAuto[4],
            bool outSet[4]) noexcept
        {
            for (u32 i = 0u; i < 4u; ++i)
            {
                outVal[i] = 0.0;
                outAuto[i] = false;
                outSet[i] = false;
            }
            const auto assignIdx = [&](u32 side, StringSpan tok) noexcept {
                const double ref = PctAgainstWidth ? cbW : ((side == 0u || side == 2u) ? cbH : cbW);
                outSet[side] = true;
                if (span_equals_icase_n(tok, "auto", 4u))
                {
                    outAuto[side] = true;
                    outVal[side] = 0.0;
                }
                else
                {
                    outAuto[side] = false;
                    double v = 0.0;
                    (void)resolveStageLen(tok, ref, stageW, stageH, 0.0, v, cbW, cbH);
                    if constexpr (ClampNonNeg) v = std::max(0.0, v);
                    outVal[side] = v;
                }
            };
            u16 shortPrec = 0u;
            if (bag.has(ShortP))
            {
                shortPrec = bag.precedence(ShortP);
                StringSpan toks[4]{};
                const u32 tc = box::split_css_shorthand_tokens(bag.span(ShortP), toks);
                if (tc > 0u)
                {
                    const u8 *sideMap = box::kShorthandSideMap[tc - 1u];
                    for (u32 side = 0u; side < 4u; ++side)
                    {
                        assignIdx(side, toks[sideMap[side]]);
                    }
                }
            }
            const prop::Key sideProps[4] = {TopP, RightP, BottomP, LeftP};
            for (u32 i = 0u; i < 4u; ++i)
            {
                if (!bag.has(sideProps[i])) continue;
                if (bag.precedence(sideProps[i]) < shortPrec) continue;
                assignIdx(i, trim_span(bag.span(sideProps[i])));
            }
        }

        inline void applyBoxConstraints(
            double minW, double maxW,
            double minH, double maxH,
            double aspectRatio,
            bool hasW, bool hasH,
            double &w, double &h) noexcept
        {
            if (aspectRatio > 0.0)
            {
                if (hasW && !hasH)      h = w / aspectRatio;
                else if (!hasW && hasH) w = h * aspectRatio;
                else if (!hasW && !hasH && w > 0.0) h = w / aspectRatio;
            }
            if (w > maxW) w = maxW;
            if (w < minW) w = minW;
            if (h > maxH) h = maxH;
            if (h < minH) h = minH;
            w = std::max(0.0, w);
            h = std::max(0.0, h);
        }

        inline void resolveRelativeOffset(
            const ChildBoxSpec &spec,
            double &x,
            double &y) noexcept
        {
            if (spec.posMode != static_cast<u8>(PosMode::Relative)) return;
            if (spec.insetSet[3] && !spec.insetAuto[3])      x += spec.inset[3];
            else if (spec.insetSet[1] && !spec.insetAuto[1]) x -= spec.inset[1];
            if (spec.insetSet[0] && !spec.insetAuto[0])      y += spec.inset[0];
            else if (spec.insetSet[2] && !spec.insetAuto[2]) y -= spec.inset[2];
        }

        inline void resolveOutOfFlowBox(
            const ChildBoxSpec &spec,
            double cbX, double cbY, double cbW, double cbH,
            double staticX, double staticY,
            double &outX, double &outY,
            double &outW, double &outH) noexcept
        {
            const bool hasL = spec.insetSet[3] && !spec.insetAuto[3];
            const bool hasR = spec.insetSet[1] && !spec.insetAuto[1];
            const bool hasT = spec.insetSet[0] && !spec.insetAuto[0];
            const bool hasB = spec.insetSet[2] && !spec.insetAuto[2];

            double w = spec.hasW ? spec.explicitW : spec.intrW;
            if (!spec.hasW && hasL && hasR)
            {
                w = std::max(0.0, cbW - spec.inset[3] - spec.inset[1] - spec.margin[3] - spec.margin[1]);
            }
            double h = spec.hasH ? spec.explicitH : spec.intrH;
            if (!spec.hasH && hasT && hasB)
            {
                h = std::max(0.0, cbH - spec.inset[0] - spec.inset[2] - spec.margin[0] - spec.margin[2]);
            }
            applyBoxConstraints(spec.minW, spec.maxW, spec.minH, spec.maxH, spec.aspectRatio, spec.hasW || (hasL && hasR), spec.hasH || (hasT && hasB), w, h);

            double x = staticX;
            if (hasL && hasR && spec.hasW)
            {
                const double slotW = std::max(0.0, cbW - spec.inset[3] - spec.inset[1]);
                x = box::solve_axis_margin_auto(
                        cbX + spec.inset[3], slotW, w,
                        spec.margin[3], spec.margin[1],
                        spec.marginAuto[3], spec.marginAuto[1]).pos;
            }
            else if (hasL)
            {
                x = cbX + spec.inset[3] + spec.margin[3];
            }
            else if (hasR)
            {
                x = cbX + cbW - spec.inset[1] - spec.margin[1] - w;
            }

            double y = staticY;
            if (hasT && hasB && spec.hasH)
            {
                const double slotH = std::max(0.0, cbH - spec.inset[0] - spec.inset[2]);
                y = box::solve_axis_margin_auto(
                        cbY + spec.inset[0], slotH, h,
                        spec.margin[0], spec.margin[2],
                        spec.marginAuto[0], spec.marginAuto[2]).pos;
            }
            else if (hasT)
            {
                y = cbY + spec.inset[0] + spec.margin[0];
            }
            else if (hasB)
            {
                y = cbY + cbH - spec.inset[2] - spec.margin[2] - h;
            }

            outX = x;
            outY = y;
            outW = w;
            outH = h;
        }

        // Single Shared Space Distribution Math for justify-content & align-content (Flex + Grid)
        inline void distributeAxisTracks(
            u32 count,
            double availSpace,
            double contentSum,
            double baseGap,
            AlignMode mode,
            bool reverse,
            double &outLeadOffset,
            double &outGapStep) noexcept
        {
            const double freeSpace = availSpace - contentSum;
            outLeadOffset = 0.0;
            outGapStep = baseGap;
            switch (mode)
            {
                case AlignMode::End:
                    if (!reverse) outLeadOffset = freeSpace;
                    break;
                case AlignMode::Start:
                    if (reverse) outLeadOffset = freeSpace;
                    break;
                case AlignMode::Center:
                    outLeadOffset = freeSpace * 0.5;
                    break;
                case AlignMode::Between:
                    if (count > 1u && freeSpace > 0.0)
                        outGapStep = baseGap + freeSpace / static_cast<double>(count - 1u);
                    else if (count == 1u && reverse)
                        outLeadOffset = freeSpace;
                    break;
                case AlignMode::Around:
                    if (count > 0u && freeSpace > 0.0)
                    {
                        const double pad = freeSpace / static_cast<double>(count);
                        outLeadOffset = pad * 0.5;
                        outGapStep = baseGap + pad;
                    }
                    break;
                case AlignMode::Evenly:
                    if (count > 0u && freeSpace > 0.0)
                    {
                        const double step = freeSpace / static_cast<double>(count + 1u);
                        outLeadOffset = step;
                        outGapStep = baseGap + step;
                    }
                    break;
                default:
                    if (reverse) outLeadOffset = freeSpace;
                    break;
            }
        }

        inline void alignItemInSlot(
            double slotStart, double slotSize,
            double mStart, double mEnd,
            bool autoMStart, bool autoMEnd,
            bool explicitItemSize,
            AlignMode mode,
            double minLimit, double maxLimit,
            double &itemPos, double &itemSize) noexcept
        {
            if (autoMStart || autoMEnd)
            {
                itemPos = box::solve_axis_margin_auto(
                              slotStart, slotSize, itemSize,
                              mStart, mEnd, autoMStart, autoMEnd).pos;
                return;
            }
            if (mode == AlignMode::Stretch && !explicitItemSize)
            {
                itemSize = std::clamp(std::max(0.0, slotSize - mStart - mEnd), minLimit, maxLimit);
                itemPos = slotStart + mStart;
                return;
            }
            const double free = slotSize - itemSize - mStart - mEnd;
            if (mode == AlignMode::End)         itemPos = slotStart + mStart + free;
            else if (mode == AlignMode::Center) itemPos = slotStart + mStart + free * 0.5;
            else                                itemPos = slotStart + mStart;
        }

        // Paren-aware single grid track token resolver (handles minmax(a, b), fit-content(len), fr, px, %, calc(), auto, min/max-content)
        inline void parseSingleGridTrackToken(
            StringSpan tok,
            double avail,
            double stageW,
            double stageH,
            double &outMin,
            double &outMax,
            double &outFr) noexcept
        {
            tok = trim_span(tok);
            outMin = 0.0;
            outMax = 1e18;
            outFr = 0.0;
            if (tok.empty() || span_equals_icase_n(tok, "auto", 4u) ||
                span_equals_icase_n(tok, "max-content", 11u) ||
                span_equals_icase_n(tok, "min-content", 11u))
            {
                return;
            }
            if (tok.length > 13u && cstr_equal_icase_n(tok.data, "fit-content(", 12u) && tok.data[tok.length - 1u] == ')')
            {
                const StringSpan inner = trim_span(StringSpan{tok.data + 12u, tok.length - 13u});
                double lim = avail;
                if (resolveStageLen(inner, avail, stageW, stageH, avail, lim, avail, avail))
                    outMax = std::max(0.0, lim);
                return;
            }
            if (tok.length > 8u && cstr_equal_icase_n(tok.data, "minmax(", 7u) && tok.data[tok.length - 1u] == ')')
            {
                const StringSpan inner{tok.data + 7u, tok.length - 8u};
                u32 comma = 0u, depth = 0u;
                while (comma < inner.length)
                {
                    if (inner.data[comma] == '(') ++depth;
                    else if (inner.data[comma] == ')') { if (depth) --depth; }
                    else if (inner.data[comma] == ',' && depth == 0u) break;
                    ++comma;
                }
                if (comma < inner.length)
                {
                    double aMin = 0.0, aMax = 1e18, aFr = 0.0;
                    double bMin = 0.0, bMax = 1e18, bFr = 0.0;
                    const StringSpan sA = trim_span(StringSpan{inner.data, comma});
                    const StringSpan sB = trim_span(StringSpan{inner.data + comma + 1u, inner.length - comma - 1u});
                    parseSingleGridTrackToken(sA, avail, stageW, stageH, aMin, aMax, aFr);
                    parseSingleGridTrackToken(sB, avail, stageW, stageH, bMin, bMax, bFr);
                    // W3C Grid §7.2.1: invalid fr in min position degrades to 0px automatic minimum
                    outMin = (aFr > 0.0) ? 0.0 : aMin;
                    outFr = bFr;
                    outMax = (bFr > 0.0 || span_equals_icase_n(sB, "auto", 4u) ||
                              span_equals_icase_n(sB, "max-content", 11u) ||
                              span_equals_icase_n(sB, "min-content", 11u))
                             ? 1e18 : std::max(outMin, bMax);
                    return;
                }
            }
            if (tok.length >= 2u && span_equals_icase_n(StringSpan{tok.data + tok.length - 2u, 2u}, "fr", 2u))
            {
                double w = parse_leading_number(StringSpan{tok.data, tok.length - 2u}, 1.0);
                outFr = (w > 0.0) ? w : 0.0;
                outMin = 0.0;
                outMax = (outFr > 0.0) ? 1e18 : 0.0;
                return;
            }
            double px = 0.0;
            if (resolveStageLen(tok, avail, stageW, stageH, 0.0, px, avail, avail))
            {
                outMin = std::max(0.0, px);
                outMax = outMin;
            }
        }

        // Tokenizes CSS grid-template-columns/rows supporting [line-names], repeat(N|auto-fill|auto-fit, ...), minmax(), fit-content(), mixed tokens
        inline void parseGridTrackTemplate(
            StringSpan raw,
            double avail,
            double gap,
            double stageW,
            double stageH,
            u32 fallbackCount,
            bool isCol,
            TrackList &out,
            bool &outAutoFit) noexcept
        {
            outAutoFit = false;
            raw = trim_span(raw);
            if (raw.empty() || span_equals_icase_n(raw, "none", 4u))
            {
                out.resize_clear(std::max(1u, fallbackCount));
                for (u32 i = 0u; i < out.count; ++i)
                {
                    if (isCol) out.frWeight[i] = 1.0;
                }
                return;
            }
            struct TDef { double minV; double maxV; double frV; };
            MultiArray<TDef[], 0> defs;
            u32 defCount = 0u;
            auto pushDef = [&](const TDef &d) {
                defs.ensure_capacity(defCount + 1u, TDef{});
                defs[defCount++] = d;
            };
            const auto parseNextBalancedTok = [](StringSpan src, u32 &pos, StringSpan &tokOut) -> bool {
                while (pos < src.length && is_ascii_space(src.data[pos])) ++pos;
                if (pos >= src.length) return false;
                const u32 st = pos;
                if (src.data[pos] == '[')
                {
                    while (pos < src.length && src.data[pos] != ']') ++pos;
                    if (pos < src.length) ++pos;
                    tokOut = StringSpan{src.data + st, pos - st};
                    return true;
                }
                u32 depth = 0u;
                while (pos < src.length)
                {
                    const char ch = src.data[pos];
                    if (ch == '(') ++depth;
                    else if (ch == ')') { if (depth) --depth; }
                    else if ((is_ascii_space(ch) || ch == '[') && depth == 0u) break;
                    ++pos;
                }
                tokOut = StringSpan{src.data + st, pos - st};
                return !tokOut.empty();
            };

            u32 cur = 0u;
            StringSpan tok{};
            while (parseNextBalancedTok(raw, cur, tok))
            {
                if (tok.length >= 2u && tok.data[0] == '[' && tok.data[tok.length - 1u] == ']')
                    continue; // Skip CSS Grid [line-name] bracketed identifiers
                if (tok.length > 8u && cstr_equal_icase_n(tok.data, "repeat(", 7u) && tok.data[tok.length - 1u] == ')')
                {
                    const StringSpan inner{tok.data + 7u, tok.length - 8u};
                    u32 comma = 0u;
                    while (comma < inner.length && inner.data[comma] != ',') ++comma;
                    if (comma < inner.length)
                    {
                        const StringSpan cntSpan = trim_span(StringSpan{inner.data, comma});
                        const StringSpan patSpan = trim_span(StringSpan{inner.data + comma + 1u, inner.length - comma - 1u});
                        TDef pat[64]{};
                        u32 patCnt = 0u;
                        u32 pCur = 0u;
                        StringSpan pTok{};
                        double patMinSum = 0.0;
                        while (patCnt < 64u && parseNextBalancedTok(patSpan, pCur, pTok))
                        {
                            if (pTok.length >= 2u && pTok.data[0] == '[' && pTok.data[pTok.length - 1u] == ']')
                                continue;
                            parseSingleGridTrackToken(pTok, avail, stageW, stageH, pat[patCnt].minV, pat[patCnt].maxV, pat[patCnt].frV);
                            const double estMin = (pat[patCnt].minV > 0.0) ? pat[patCnt].minV
                                                 : (pat[patCnt].maxV < 1e17 ? pat[patCnt].maxV : 0.0);
                            patMinSum += estMin;
                            ++patCnt;
                        }
                        if (patCnt > 0u)
                        {
                            u32 repN = 0u;
                            const bool isFill = span_equals_icase_n(cntSpan, "auto-fill", 9u);
                            const bool isFit  = span_equals_icase_n(cntSpan, "auto-fit", 8u);
                            if (isFill || isFit)
                            {
                                outAutoFit = outAutoFit || isFit;
                                const double unitW = patMinSum + static_cast<double>(patCnt) * gap;
                                if (unitW > 0.5)
                                    repN = static_cast<u32>(std::max(1.0, std::floor((avail + gap + 1e-6) / unitW)));
                                else
                                    repN = 1u;
                            }
                            else
                            {
                                repN = static_cast<u32>(std::max(1.0, parse_leading_number(cntSpan, 1.0)));
                            }
                            for (u32 r = 0u; r < repN; ++r)
                                for (u32 k = 0u; k < patCnt; ++k)
                                    pushDef(pat[k]);
                        }
                        continue;
                    }
                }
                TDef d{};
                parseSingleGridTrackToken(tok, avail, stageW, stageH, d.minV, d.maxV, d.frV);
                pushDef(d);
            }
            if (defCount == 0u)
            {
                out.resize_clear(std::max(1u, fallbackCount));
                return;
            }
            out.resize_clear(defCount);
            for (u32 i = 0u; i < defCount; ++i)
            {
                out.minSize[i] = defs[i].minV;
                out.maxSize[i] = defs[i].maxV;
                out.frWeight[i] = defs[i].frV;
                out.resolved[i] = defs[i].minV;
            }
        }

        // Parses grid-column / grid-row ("2", "1 / 3", "2 / span 2", "1 / -1", "span 3")
        inline void parseGridLineSpec(
            StringSpan sp,
            i32 explicitTracks,
            i32 &outStart,
            u32 &outSpan,
            bool &outDefinite) noexcept
        {
            sp = trim_span(sp);
            if (sp.empty() || span_equals_icase_n(sp, "auto", 4u)) return;
            u32 slash = 0u;
            while (slash < sp.length && sp.data[slash] != '/') ++slash;
            const auto parseSide = [&](StringSpan s, bool &isSpan, i32 &val) noexcept -> bool {
                s = trim_span(s);
                isSpan = false;
                val = 0;
                if (s.empty() || span_equals_icase_n(s, "auto", 4u)) return false;
                if (s.length >= 4u && cstr_equal_icase_n(s.data, "span", 4u))
                {
                    isSpan = true;
                    val = static_cast<i32>(std::max(1.0, parse_leading_number(StringSpan{s.data + 4u, s.length - 4u}, 1.0)));
                    return true;
                }
                val = static_cast<i32>(std::llround(parse_leading_number(s, 0.0)));
                return (val != 0);
            };
            const auto toLineZero = [&](i32 line1Based) noexcept -> i32 {
                if (line1Based > 0) return line1Based - 1;
                return std::max(0, explicitTracks + 1 + line1Based);
            };
            bool s1Span = false, s2Span = false;
            i32 v1 = 0, v2 = 0;
            const bool ok1 = parseSide(StringSpan{sp.data, slash}, s1Span, v1);
            const bool ok2 = (slash < sp.length) && parseSide(StringSpan{sp.data + slash + 1u, sp.length - slash - 1u}, s2Span, v2);
            if (!ok1 && !ok2) return;
            if (ok1 && s1Span)
            {
                outSpan = static_cast<u32>(std::max(1, v1));
                if (ok2 && !s2Span)
                {
                    const i32 end0 = toLineZero(v2);
                    outStart = std::max(0, end0 - static_cast<i32>(outSpan));
                    outDefinite = true;
                }
                return;
            }
            if (ok1)
            {
                const i32 s0 = toLineZero(v1);
                outStart = s0;
                outDefinite = true;
                if (ok2)
                {
                    if (s2Span)
                    {
                        outSpan = static_cast<u32>(std::max(1, v2));
                    }
                    else
                    {
                        const i32 e0 = toLineZero(v2);
                        if (e0 < s0) { outStart = e0; outSpan = static_cast<u32>(std::max(1, s0 - e0)); }
                        else         { outSpan = static_cast<u32>(std::max(1, e0 - s0)); }
                    }
                }
            }
        }

        inline bool hasAnimatedDisplayOrLayout(
            const JsonReader &json,
            u32 objectStart,
            prop::Bag & /*tmpBag*/,
            bool displayOnly) noexcept
        {
            u32 trS = 0u, trE = 0u;
            if (!json.field(objectStart, "tracks", trS, trE) || !json.isObject(trS, trE))
                return false;
            u32 cur = jsonContainerBodyStart(json, trS, trE);
            u32 ks = 0u, ke = 0u, vs = 0u, ve = 0u;
            MultiArray<char, 64> pk{};
            while (json.nextObjectField(cur, trE, ks, ke, vs, ve))
            {
                if (!json.readStringValue(ks, ke, pk.data(), static_cast<u32>(pk.size()))) continue;
                if (cstr_equal(pk.data(), "display")) return true;
                if (!displayOnly)
                {
                    if (cstr_equal(pk.data(), "width") || cstr_equal(pk.data(), "height") ||
                        cstr_equal(pk.data(), "left") || cstr_equal(pk.data(), "top") ||
                        cstr_equal(pk.data(), "gap") || cstr_equal(pk.data(), "margin") ||
                        cstr_equal(pk.data(), "padding") || cstr_equal(pk.data(), "order") ||
                        cstr_equal(pk.data(), "flex-grow") || cstr_equal(pk.data(), "flexGrow") ||
                        cstr_equal(pk.data(), "flex-basis") || cstr_equal(pk.data(), "flexBasis") ||
                        cstr_equal(pk.data(), "font-size") || cstr_equal(pk.data(), "fontSize"))
                        return true;
                }
            }
            return false;
        }

        inline void resolveBagBoxGeometry(
            const prop::Bag &bag,
            double cbW, double cbH,
            double stageW, double stageH,
            double defaultW, double defaultH,
            ChildBoxSpec &sp,
            bool inDiv = true) noexcept
        {
            sp.posMode = static_cast<u8>(parsePosMode(bag));
            sp.outOfFlow = (sp.posMode == static_cast<u8>(PosMode::Absolute) ||
                            sp.posMode == static_cast<u8>(PosMode::Fixed));
            bool dummyA[4]{}, dummyS[4]{};
            resolveCssEdges<prop::PROP_PADDING, prop::PROP_PADDING_TOP, prop::PROP_PADDING_RIGHT,
                            prop::PROP_PADDING_BOTTOM, prop::PROP_PADDING_LEFT, true, true>(
                bag, cbW, cbH, stageW, stageH, sp.padding, dummyA, dummyS);
            resolveCssEdges<prop::PROP_MARGIN, prop::PROP_MARGIN_TOP, prop::PROP_MARGIN_RIGHT,
                            prop::PROP_MARGIN_BOTTOM, prop::PROP_MARGIN_LEFT, true, false>(
                bag, cbW, cbH, stageW, stageH, sp.margin, sp.marginAuto, dummyS);
            // Axiom A1: Margin ONLY exists when inside a `div` (0-if scalar functor!)
            box::apply_scoped_margin(inDiv, sp.margin, sp.marginAuto);
            resolveCssEdges<prop::PROP_INSET, prop::PROP_TOP, prop::PROP_RIGHT,
                            prop::PROP_BOTTOM, prop::PROP_LEFT, false, false>(
                bag, cbW, cbH, stageW, stageH, sp.inset, sp.insetAuto, sp.insetSet);

            sp.bw = bag.has(prop::PROP_BORDER_WIDTH) ? std::max(0.0, bag.lead_num(prop::PROP_BORDER_WIDTH, 0.0)) : 0.0;
            if (sp.isText)
            {
                // Axiom A3: Text intrinsic border-box = text glyph content + padding + border!
                sp.intrW += sp.padding[1] + sp.padding[3] + sp.bw * 2.0;
                sp.intrH += sp.padding[0] + sp.padding[2] + sp.bw * 2.0;
            }
            if (bag.has(prop::PROP_BOX_SIZING) &&
                span_equals_icase_n(trim_span(bag.span(prop::PROP_BOX_SIZING)), "content-box", 11u))
            {
                sp.borderBox = false;
            }
            sp.aspectRatio = bag.has(prop::PROP_ASPECT_RATIO) ? parseAspectRatio(bag.span(prop::PROP_ASPECT_RATIO)) : 0.0;

            if (bag.has(prop::PROP_MIN_WIDTH))
                (void)resolveStageLen(bag.span(prop::PROP_MIN_WIDTH), cbW, stageW, stageH, 0.0, sp.minW, cbW, cbH);
            if (bag.has(prop::PROP_MAX_WIDTH))
                (void)resolveStageLen(bag.span(prop::PROP_MAX_WIDTH), cbW, stageW, stageH, 1e18, sp.maxW, cbW, cbH);
            if (bag.has(prop::PROP_MIN_HEIGHT))
                (void)resolveStageLen(bag.span(prop::PROP_MIN_HEIGHT), cbH, stageW, stageH, 0.0, sp.minH, cbW, cbH);
            if (bag.has(prop::PROP_MAX_HEIGHT))
                (void)resolveStageLen(bag.span(prop::PROP_MAX_HEIGHT), cbH, stageW, stageH, 1e18, sp.maxH, cbW, cbH);
            sp.minW = std::max(0.0, sp.minW);
            sp.minH = std::max(0.0, sp.minH);
            if (sp.maxW < sp.minW) sp.maxW = sp.minW;
            if (sp.maxH < sp.minH) sp.maxH = sp.minH;

            sp.hasW = bag.has(prop::PROP_WIDTH) && !spanIsAutoOrNone(bag.span(prop::PROP_WIDTH));
            sp.hasH = bag.has(prop::PROP_HEIGHT) && !spanIsAutoOrNone(bag.span(prop::PROP_HEIGHT));
            sp.explicitW = defaultW;
            sp.explicitH = defaultH;
            if (sp.hasW)
            {
                if (!resolveStageLen(bag.span(prop::PROP_WIDTH), cbW, stageW, stageH, defaultW, sp.explicitW, cbW, cbH))
                    sp.hasW = false;
                else if (!sp.borderBox)
                    sp.explicitW += sp.padding[1] + sp.padding[3] + sp.bw * 2.0;
            }
            if (sp.hasH)
            {
                if (!resolveStageLen(bag.span(prop::PROP_HEIGHT), cbH, stageW, stageH, defaultH, sp.explicitH, cbW, cbH))
                    sp.hasH = false;
                else if (!sp.borderBox)
                    sp.explicitH += sp.padding[0] + sp.padding[2] + sp.bw * 2.0;
            }
            sp.order = bag.has(prop::PROP_ORDER) ? static_cast<i32>(std::llround(bag.lead_num(prop::PROP_ORDER, 0.0))) : 0;

            // Flex item shorthand & longhands (cascade via PrecKey)
            u16 flexPrec = 0u;
            if (bag.has(prop::PROP_FLEX))
            {
                flexPrec = bag.precedence(prop::PROP_FLEX);
                const StringSpan fs = trim_span(bag.span(prop::PROP_FLEX));
                if (span_equals_icase_n(fs, "none", 4u))
                {
                    sp.grow = 0.0; sp.shrink = 0.0; sp.basisAuto = true;
                }
                else if (span_equals_icase_n(fs, "auto", 4u))
                {
                    sp.grow = 1.0; sp.shrink = 1.0; sp.basisAuto = true;
                }
                else if (span_equals_icase_n(fs, "initial", 7u))
                {
                    sp.grow = 0.0; sp.shrink = 1.0; sp.basisAuto = true;
                }
                else
                {
                    StringSpan ft[3]{};
                    u32 fc = 0u, pos = 0u;
                    while (pos < fs.length && fc < 3u)
                    {
                        while (pos < fs.length && is_ascii_space(fs.data[pos])) ++pos;
                        if (pos >= fs.length) break;
                        const u32 st = pos;
                        while (pos < fs.length && !is_ascii_space(fs.data[pos])) ++pos;
                        ft[fc++] = StringSpan{fs.data + st, pos - st};
                    }
                    if (fc >= 1u)
                    {
                        sp.grow = std::max(0.0, parse_leading_number(ft[0], 0.0));
                        sp.shrink = 1.0;
                        sp.hasBasis = true;
                        sp.basisAuto = false;
                        sp.basis = 0.0; // CSS flex: <number> implies basis = 0%
                    }
                    if (fc >= 2u)
                    {
                        double v = 0.0;
                        const char lastCh = (ft[1].length > 0u) ? ft[1].data[ft[1].length - 1u] : '\0';
                        if (ft[1].length > 0u && (lastCh == '%' || (ft[1].length >= 2u && (lastCh < '0' || lastCh > '9'))))
                        {
                            // Second token is flex-basis (unit)
                            if (span_equals_icase_n(ft[1], "auto", 4u)) { sp.hasBasis = false; sp.basisAuto = true; }
                            else if (resolveStageLen(ft[1], cbW, stageW, stageH, 0.0, v)) { sp.basis = std::max(0.0, v); sp.hasBasis = true; sp.basisAuto = false; }
                        }
                        else
                        {
                            sp.shrink = std::max(0.0, parse_leading_number(ft[1], 1.0));
                        }
                    }
                    if (fc >= 3u)
                    {
                        if (span_equals_icase_n(ft[2], "auto", 4u)) { sp.hasBasis = false; sp.basisAuto = true; }
                        else { sp.basis = 0.0; (void)resolveStageLen(ft[2], cbW, stageW, stageH, 0.0, sp.basis); sp.basis = std::max(0.0, sp.basis); sp.hasBasis = true; sp.basisAuto = false; }
                    }
                }
            }
            if (bag.has(prop::PROP_FLEX_GROW) && bag.precedence(prop::PROP_FLEX_GROW) >= flexPrec)
                sp.grow = std::max(0.0, bag.lead_num(prop::PROP_FLEX_GROW, 0.0));
            if (bag.has(prop::PROP_FLEX_SHRINK) && bag.precedence(prop::PROP_FLEX_SHRINK) >= flexPrec)
                sp.shrink = std::max(0.0, bag.lead_num(prop::PROP_FLEX_SHRINK, 1.0));
            if (bag.has(prop::PROP_FLEX_BASIS) && bag.precedence(prop::PROP_FLEX_BASIS) >= flexPrec)
            {
                const StringSpan bs = trim_span(bag.span(prop::PROP_FLEX_BASIS));
                if (span_equals_icase_n(bs, "auto", 4u)) { sp.hasBasis = false; sp.basisAuto = true; }
                else { sp.basis = 0.0; (void)resolveStageLen(bs, cbW, stageW, stageH, 0.0, sp.basis); sp.basis = std::max(0.0, sp.basis); sp.hasBasis = true; sp.basisAuto = false; }
            }

            AlignMode aS = AlignMode::Auto, jS = AlignMode::Auto;
            parsePlacePair(bag, prop::PROP_PLACE_SELF, prop::PROP_ALIGN_SELF, prop::PROP_JUSTIFY_SELF,
                           AlignMode::Auto, AlignMode::Auto, aS, jS);
            sp.alignSelf = static_cast<u8>(aS);
            sp.justifySelf = static_cast<u8>(jS);
        }

        // Axis-Generic 2-Pass Flex Solver (handles row/column/-reverse, wrap/nowrap/wrap-reverse, freeze-loop, margin:auto, place)
        inline void solveFlexLayout(
            const prop::Bag &divBag,
            double contentX, double contentY, double contentW, double contentH,
            double stageW, double stageH,
            double gapX, double gapY,
            u32 inFlowCount,
            SceneEntry *children,
            CompileScratch &scratch) noexcept
        {
            if (inFlowCount == 0u) return;
            bool isCol = false, isRev = false;
            u8 wrapMode = 0u; // 0=nowrap, 1=wrap, 2=wrap-reverse
            parseFlexFlowAxes(divBag, isCol, isRev, wrapMode);
            const AlignMode justifyMode = divBag.has(prop::PROP_JUSTIFY_CONTENT)
                ? parseAlignToken(divBag.span(prop::PROP_JUSTIFY_CONTENT), AlignMode::Start) : AlignMode::Start;
            const AlignMode alignItems = divBag.has(prop::PROP_ALIGN_ITEMS)
                ? parseAlignToken(divBag.span(prop::PROP_ALIGN_ITEMS), AlignMode::Stretch) : AlignMode::Stretch;
            AlignMode alignContent = divBag.has(prop::PROP_ALIGN_CONTENT)
                ? parseAlignToken(divBag.span(prop::PROP_ALIGN_CONTENT), AlignMode::Stretch) : AlignMode::Stretch;
            if (divBag.has(prop::PROP_PLACE_CONTENT))
            {
                AlignMode dummyJ = justifyMode;
                parsePlacePair(divBag, prop::PROP_PLACE_CONTENT, prop::PROP_ALIGN_CONTENT, prop::PROP_JUSTIFY_CONTENT,
                               alignContent, justifyMode, alignContent, dummyJ);
            }

            const double mainOrigin = isCol ? contentY : contentX;
            const double crossOrigin = isCol ? contentX : contentY;
            const double mainSize = isCol ? contentH : contentW;
            const double crossSize = isCol ? contentW : contentH;
            const double mainGap = isCol ? gapY : gapX;
            const double crossGap = isCol ? gapX : gapY;
            const u32 mStartIdx = isCol ? (isRev ? 2u : 0u) : (isRev ? 1u : 3u);
            const u32 mEndIdx   = isCol ? (isRev ? 0u : 2u) : (isRev ? 3u : 1u);
            const u32 cStartIdx = isCol ? 3u : 0u;
            const u32 cEndIdx   = isCol ? 1u : 2u;

            scratch.orderBuf.ensure_capacity(inFlowCount, 0u);
            scratch.frozenBuf.ensure_capacity(inFlowCount, u8{0});
            scratch.flexBuf.ensure_capacity(static_cast<usize>(inFlowCount) * 6u, 0.0);
            double *baseMain  = scratch.flexBuf.data();
            double *targetMain = baseMain + inFlowCount;
            double *hypMain   = targetMain + inFlowCount;
            double *itemCross = hypMain + inFlowCount;
            double *lineCross = itemCross + inFlowCount; // max lines <= inFlowCount
            double *lineOff   = lineCross + inFlowCount;
            u32 *ord = scratch.orderBuf.data();
            u8 *frozen = scratch.frozenBuf.data();

            // Build list of in-flow childSpec indices and stable-sort by CSS `order`
            for (u32 i = 0u; i < inFlowCount; ++i) ord[i] = i;
            for (u32 i = 1u; i < inFlowCount; ++i)
            {
                const u32 idx = ord[i];
                const i32 oVal = scratch.childSpecs[idx].order;
                u32 j = i;
                while (j > 0u && scratch.childSpecs[ord[j - 1u]].order > oVal)
                {
                    ord[j] = ord[j - 1u];
                    --j;
                }
                ord[j] = idx;
            }

            for (u32 i = 0u; i < inFlowCount; ++i)
            {
                const ChildBoxSpec &sp = scratch.childSpecs[ord[i]];
                const bool hasExpMain = isCol ? sp.hasH : sp.hasW;
                const bool hasExpCross = isCol ? sp.hasW : sp.hasH;
                double bMain = hasExpMain ? (isCol ? sp.explicitH : sp.explicitW)
                                          : (isCol ? sp.intrH : sp.intrW);
                if (sp.hasBasis && !sp.basisAuto) bMain = sp.basis;
                if (!sp.borderBox && sp.hasBasis && !sp.basisAuto)
                    bMain += isCol ? (sp.padding[0] + sp.padding[2] + sp.bw * 2.0) : (sp.padding[1] + sp.padding[3] + sp.bw * 2.0);
                // Re-resolve % basis against mainSize if column flex-basis used %
                const double minM = isCol ? sp.minH : sp.minW;
                const double maxM = isCol ? sp.maxH : sp.maxW;
                baseMain[i] = std::max(0.0, bMain);
                hypMain[i] = std::clamp(baseMain[i], minM, maxM);
                targetMain[i] = hypMain[i];
                double cr = hasExpCross ? (isCol ? sp.explicitW : sp.explicitH)
                                        : (isCol ? sp.intrW : sp.intrH);
                const AlignMode effSelf = (sp.alignSelf != 0u) ? static_cast<AlignMode>(sp.alignSelf) : alignItems;
                if (wrapMode == 0u && effSelf == AlignMode::Stretch && !hasExpCross && !sp.marginAuto[cStartIdx] && !sp.marginAuto[cEndIdx])
                    cr = std::max(0.0, crossSize - sp.margin[cStartIdx] - sp.margin[cEndIdx]);
                itemCross[i] = std::clamp(cr, isCol ? sp.minW : sp.minH, isCol ? sp.maxW : sp.maxH);
                (void)stageW; (void)stageH;
            }

            // Partition into Flex lines [lineStart .. lineEnd)
            struct FlexLine { u32 start; u32 end; double crossDim; };
            u32 lineCount = 0u;
            u32 lineStart = 0u;
            while (lineStart < inFlowCount)
            {
                u32 lineEnd = lineStart;
                double sumOuter = 0.0;
                while (lineEnd < inFlowCount)
                {
                    const ChildBoxSpec &sp = scratch.childSpecs[ord[lineEnd]];
                    const double outer = hypMain[lineEnd] + sp.margin[mStartIdx] + sp.margin[mEndIdx];
                    const double nextSum = sumOuter + outer + ((lineEnd > lineStart) ? mainGap : 0.0);
                    if (wrapMode != 0u && lineEnd > lineStart && nextSum > mainSize + 1e-4)
                        break;
                    sumOuter = nextSum;
                    ++lineEnd;
                }

                // Pass 2: W3C §9.7 Flexible Lengths Freeze Loop on line [lineStart .. lineEnd)
                const double lineGapTotal = static_cast<double>(lineEnd - lineStart - 1u) * mainGap;
                const bool growing = (sumOuter <= mainSize);
                for (u32 k = lineStart; k < lineEnd; ++k)
                {
                    const ChildBoxSpec &sp = scratch.childSpecs[ord[k]];
                    const double minM = isCol ? sp.minH : sp.minW;
                    const double maxM = isCol ? sp.maxH : sp.maxW;
                    const double flexFactor = growing ? sp.grow : sp.shrink;
                    frozen[k] = (flexFactor <= 0.0 ||
                                 (growing && baseMain[k] >= hypMain[k] && hypMain[k] >= maxM) ||
                                 (!growing && baseMain[k] <= hypMain[k] && hypMain[k] <= minM)) ? 1u : 0u;
                    targetMain[k] = hypMain[k];
                }
                for (u32 iter = 0u; iter < (lineEnd - lineStart) + 1u; ++iter)
                {
                    bool anyUnfrozen = false;
                    double used = lineGapTotal;
                    double factorSum = 0.0;
                    for (u32 k = lineStart; k < lineEnd; ++k)
                    {
                        const ChildBoxSpec &sp = scratch.childSpecs[ord[k]];
                        const double marg = sp.margin[mStartIdx] + sp.margin[mEndIdx];
                        if (frozen[k])
                        {
                            used += targetMain[k] + marg;
                        }
                        else
                        {
                            anyUnfrozen = true;
                            used += baseMain[k] + marg;
                            factorSum += growing ? sp.grow : (sp.shrink * std::max(1.0, baseMain[k]));
                        }
                    }
                    if (!anyUnfrozen || factorSum <= 0.0) break;
                    const double remFree = mainSize - used;
                    double clampDelta = 0.0;
                    for (u32 k = lineStart; k < lineEnd; ++k)
                    {
                        if (frozen[k]) continue;
                        const ChildBoxSpec &sp = scratch.childSpecs[ord[k]];
                        const double minM = isCol ? sp.minH : sp.minW;
                        const double maxM = isCol ? sp.maxH : sp.maxW;
                        const double w = growing ? sp.grow : (sp.shrink * std::max(1.0, baseMain[k]));
                        const double unc = baseMain[k] + remFree * (w / factorSum);
                        const double clp = std::clamp(unc, minM, maxM);
                        clampDelta += (clp - unc);
                        targetMain[k] = clp;
                    }
                    if (std::fabs(clampDelta) <= 1e-4) break;
                    for (u32 k = lineStart; k < lineEnd; ++k)
                    {
                        if (frozen[k]) continue;
                        const ChildBoxSpec &sp = scratch.childSpecs[ord[k]];
                        const double minM = isCol ? sp.minH : sp.minW;
                        const double maxM = isCol ? sp.maxH : sp.maxW;
                        if ((clampDelta > 0.0 && targetMain[k] <= minM + 1e-4) ||
                            (clampDelta < 0.0 && targetMain[k] >= maxM - 1e-4))
                        {
                            frozen[k] = 1u;
                        }
                    }
                }

                // Recompute aspect-ratio-dependent cross sizes + line cross extent
                double maxCross = 0.0;
                for (u32 k = lineStart; k < lineEnd; ++k)
                {
                    const ChildBoxSpec &sp = scratch.childSpecs[ord[k]];
                    const bool hasExpCross = isCol ? sp.hasW : sp.hasH;
                    if (!hasExpCross && sp.aspectRatio > 0.0)
                    {
                        double cr = isCol ? (targetMain[k] * sp.aspectRatio) : (targetMain[k] / sp.aspectRatio);
                        itemCross[k] = std::clamp(cr, isCol ? sp.minW : sp.minH, isCol ? sp.maxW : sp.maxH);
                    }
                    maxCross = std::max(maxCross, itemCross[k] + sp.margin[cStartIdx] + sp.margin[cEndIdx]);
                }
                if (wrapMode == 0u) maxCross = crossSize;
                lineCross[lineCount] = maxCross;
                lineOff[lineCount] = static_cast<double>(lineStart); // store start index temporarily
                ++lineCount;
                lineStart = lineEnd;
            }

            // Cross-axis align-content distribution across lines
            double totalLinesCross = static_cast<double>(lineCount > 1u ? lineCount - 1u : 0u) * crossGap;
            for (u32 li = 0u; li < lineCount; ++li) totalLinesCross += lineCross[li];
            double crossCursor = 0.0, effCrossGap = crossGap;
            if (wrapMode != 0u && alignContent == AlignMode::Stretch && totalLinesCross < crossSize && lineCount > 0u)
            {
                const double extraPerLine = (crossSize - totalLinesCross) / static_cast<double>(lineCount);
                for (u32 li = 0u; li < lineCount; ++li) lineCross[li] += extraPerLine;
            }
            else if (wrapMode != 0u)
            {
                distributeAxisTracks(lineCount, crossSize, totalLinesCross, crossGap, alignContent, wrapMode == 2u, crossCursor, effCrossGap);
            }

            // Place items per line
            double curCrossPos = crossOrigin + crossCursor;
            for (u32 li = 0u; li < lineCount; ++li)
            {
                const u32 physLi = (wrapMode == 2u) ? (lineCount - 1u - li) : li;
                const u32 lStart = static_cast<u32>(lineOff[physLi]);
                const u32 lEnd   = (physLi + 1u < lineCount) ? static_cast<u32>(lineOff[physLi + 1u]) : inFlowCount;
                const u32 lCnt   = lEnd - lStart;
                const double lCrossSize = lineCross[physLi];

                double lineUsedMain = static_cast<double>(lCnt > 1u ? lCnt - 1u : 0u) * mainGap;
                u32 autoMarginCnt = 0u;
                for (u32 k = lStart; k < lEnd; ++k)
                {
                    const ChildBoxSpec &sp = scratch.childSpecs[ord[k]];
                    lineUsedMain += targetMain[k] + sp.margin[mStartIdx] + sp.margin[mEndIdx];
                    if (sp.marginAuto[mStartIdx]) ++autoMarginCnt;
                    if (sp.marginAuto[mEndIdx])   ++autoMarginCnt;
                }
                double mLead = 0.0, mStepGap = mainGap;
                double perAutoMargin = 0.0;
                if (autoMarginCnt > 0u && mainSize > lineUsedMain)
                {
                    perAutoMargin = (mainSize - lineUsedMain) / static_cast<double>(autoMarginCnt);
                }
                else
                {
                    distributeAxisTracks(lCnt, mainSize, lineUsedMain, mainGap, justifyMode, isRev, mLead, mStepGap);
                }

                double mCursor = isRev ? (mainOrigin + mainSize - mLead) : (mainOrigin + mLead);
                for (u32 k = lStart; k < lEnd; ++k)
                {
                    const u32 rawIdx = ord[k];
                    const ChildBoxSpec &sp = scratch.childSpecs[rawIdx];
                    const double mA = sp.marginAuto[mStartIdx] ? perAutoMargin : sp.margin[mStartIdx];
                    const double mB = sp.marginAuto[mEndIdx]   ? perAutoMargin : sp.margin[mEndIdx];
                    double mainPos = 0.0;
                    if (isRev)
                    {
                        mCursor -= (mA + targetMain[k]);
                        mainPos = mCursor;
                        mCursor -= (mB + mStepGap);
                    }
                    else
                    {
                        mainPos = mCursor + mA;
                        mCursor += mA + targetMain[k] + mB + mStepGap;
                    }
                    double crPos = curCrossPos;
                    double crSz  = itemCross[k];
                    const AlignMode effSelf = (sp.alignSelf != 0u) ? static_cast<AlignMode>(sp.alignSelf) : alignItems;
                    alignItemInSlot(curCrossPos, lCrossSize,
                                    sp.margin[cStartIdx], sp.margin[cEndIdx],
                                    sp.marginAuto[cStartIdx], sp.marginAuto[cEndIdx],
                                    isCol ? sp.hasW : sp.hasH, effSelf,
                                    isCol ? sp.minW : sp.minH, isCol ? sp.maxW : sp.maxH,
                                    crPos, crSz);

                    double fx = isCol ? crPos : mainPos;
                    double fy = isCol ? mainPos : crPos;
                    const double fw = isCol ? crSz : targetMain[k];
                    const double fh = isCol ? targetMain[k] : crSz;
                    resolveRelativeOffset(sp, fx, fy);
                    SceneEntry &ce = children[sp.childIndex];
                    ce.x = fx;
                    ce.y = fy;
                    ce.width = fw;
                    ce.height = fh;
                    ce.centerAnchored = false;
                }
                curCrossPos += lCrossSize + effCrossGap;
            }
        }

        inline u32 parseGridTemplateAreas(
            StringSpan raw,
            StringSpan *outNames,
            Rect<u32> *outBounds,
            u32 maxAreas,
            u32 &outAreaRows,
            u32 &outAreaCols) noexcept
        {
            outAreaRows = 0u;
            outAreaCols = 0u;
            raw = trim_span(raw);
            if (raw.empty() || span_equals_icase_n(raw, "none", 4u)) return 0u;
            u32 areaCount = 0u;
            u32 pos = 0u;
            while (pos < raw.length)
            {
                while (pos < raw.length && (is_ascii_space(raw.data[pos]) || raw.data[pos] == ',')) ++pos;
                if (pos >= raw.length) break;
                char quote = '\0';
                if (raw.data[pos] == '"' || raw.data[pos] == '\'')
                {
                    quote = raw.data[pos++];
                }
                const u32 rowSt = pos;
                if (quote != '\0')
                {
                    while (pos < raw.length && raw.data[pos] != quote) ++pos;
                }
                else
                {
                    while (pos < raw.length && raw.data[pos] != '\n' && raw.data[pos] != ',') ++pos;
                }
                const StringSpan rowSpan = trim_span(StringSpan{raw.data + rowSt, pos - rowSt});
                if (pos < raw.length && quote != '\0' && raw.data[pos] == quote) ++pos;
                if (rowSpan.empty()) continue;

                u32 colIdx = 0u, rPos = 0u;
                while (rPos < rowSpan.length)
                {
                    while (rPos < rowSpan.length && is_ascii_space(rowSpan.data[rPos])) ++rPos;
                    if (rPos >= rowSpan.length) break;
                    const u32 cSt = rPos;
                    while (rPos < rowSpan.length && !is_ascii_space(rowSpan.data[rPos])) ++rPos;
                    const StringSpan cell{rowSpan.data + cSt, rPos - cSt};
                    bool allDots = true;
                    for (u32 di = 0u; di < cell.length; ++di)
                    {
                        if (cell.data[di] != '.') { allDots = false; break; }
                    }
                    if (!allDots)
                    {
                        i32 found = -1;
                        for (u32 ai = 0u; ai < areaCount; ++ai)
                        {
                            if (outNames[ai].length == cell.length &&
                                std::memcmp(outNames[ai].data, cell.data, cell.length) == 0)
                            {
                                found = static_cast<i32>(ai);
                                break;
                            }
                        }
                        if (found >= 0)
                        {
                            Rect<u32> &b = outBounds[found];
                            b.x0 = std::min(b.x0, colIdx);
                            b.y0 = std::min(b.y0, outAreaRows);
                            b.x1 = std::max(b.x1, colIdx + 1u);
                            b.y1 = std::max(b.y1, outAreaRows + 1u);
                        }
                        else if (areaCount < maxAreas)
                        {
                            outNames[areaCount]    = cell;
                            outBounds[areaCount++] = Rect<u32>{colIdx, outAreaRows, colIdx + 1u, outAreaRows + 1u};
                        }
                    }
                    ++colIdx;
                }
                if (colIdx > 0u)
                {
                    outAreaCols = std::max(outAreaCols, colIdx);
                    ++outAreaRows;
                }
            }
            return areaCount;
        }

        // Dynamic Bitmask Grid Solver (O(1) multi-word >64 col bitmask occupancy, dense auto-flow, minmax, fit-content, named areas, W3C fr freeze loop)
        inline void solveGridLayout(
            const JsonReader &json,
            const prop::Bag &divBag,
            double contentX, double contentY, double contentW, double contentH,
            double stageW, double stageH,
            double gapX, double gapY,
            u32 inFlowCount,
            SceneEntry *children,
            CompileScratch &scratch) noexcept
        {
            if (inFlowCount == 0u) return;
            bool colAutoFit = false, rowAutoFit = false;
            StringSpan colSpan{}, rowSpan{};
            u16 tmplPrec = 0u;
            if (divBag.has(prop::PROP_GRID_TEMPLATE))
            {
                tmplPrec = divBag.precedence(prop::PROP_GRID_TEMPLATE);
                const StringSpan gt = trim_span(divBag.span(prop::PROP_GRID_TEMPLATE));
                u32 slash = 0u, depth = 0u;
                while (slash < gt.length)
                {
                    if (gt.data[slash] == '(') ++depth;
                    else if (gt.data[slash] == ')') { if (depth) --depth; }
                    else if (gt.data[slash] == '/' && depth == 0u) break;
                    ++slash;
                }
                if (slash < gt.length)
                {
                    rowSpan = trim_span(StringSpan{gt.data, slash});
                    colSpan = trim_span(StringSpan{gt.data + slash + 1u, gt.length - slash - 1u});
                }
            }
            if (divBag.has(prop::PROP_GRID_TEMPLATE_COLS) && divBag.precedence(prop::PROP_GRID_TEMPLATE_COLS) >= tmplPrec)
                colSpan = divBag.span(prop::PROP_GRID_TEMPLATE_COLS);
            if (divBag.has(prop::PROP_GRID_TEMPLATE_ROWS) && divBag.precedence(prop::PROP_GRID_TEMPLATE_ROWS) >= tmplPrec)
                rowSpan = divBag.span(prop::PROP_GRID_TEMPLATE_ROWS);

            MultiArray<StringSpan, 64> namedAreaNames{};
            MultiArray<Rect<u32>, 64>  namedAreaBounds{};
            u32 areaRows = 0u, areaCols = 0u;
            const u32 namedAreaCount = divBag.has(prop::PROP_GRID_TEMPLATE_AREAS)
                ? parseGridTemplateAreas(divBag.span(prop::PROP_GRID_TEMPLATE_AREAS), namedAreaNames.data(), namedAreaBounds.data(), 64u, areaRows, areaCols)
                : 0u;

            const u32 fallbackCols = (areaCols > 0u) ? areaCols
                : std::max(1u, static_cast<u32>(std::ceil(std::sqrt(static_cast<double>(inFlowCount)))));
            parseGridTrackTemplate(colSpan, contentW, gapX, stageW, stageH, fallbackCols, true, scratch.columns, colAutoFit);
            const u32 defRows = (areaRows > 0u) ? areaRows
                : std::max(1u, (inFlowCount + scratch.columns.count - 1u) / scratch.columns.count);
            parseGridTrackTemplate(rowSpan, contentH, gapY, stageW, stageH, defRows, false, scratch.rows, rowAutoFit);

            bool flowColumn = false, flowDense = false;
            if (divBag.has(prop::PROP_GRID_AUTO_FLOW))
            {
                const StringSpan af = trim_span(divBag.span(prop::PROP_GRID_AUTO_FLOW));
                if (spanContainsWordIcase(af, "column", 6u)) flowColumn = true;
                if (spanContainsWordIcase(af, "dense",  5u)) flowDense  = true;
            }
            TrackList autoColsList{}, autoRowsList{};
            bool dummyFitC = false, dummyFitR = false;
            if (divBag.has(prop::PROP_GRID_AUTO_COLS))
                parseGridTrackTemplate(divBag.span(prop::PROP_GRID_AUTO_COLS), contentW, gapX, stageW, stageH, 1u, false, autoColsList, dummyFitC);
            if (divBag.has(prop::PROP_GRID_AUTO_ROWS))
                parseGridTrackTemplate(divBag.span(prop::PROP_GRID_AUTO_ROWS), contentH, gapY, stageW, stageH, 1u, false, autoRowsList, dummyFitR);

            // Parse per-child grid-area / grid-column(-start/-end) / grid-row(-start/-end)
            const i32 expCols = static_cast<i32>(scratch.columns.count);
            const i32 expRows = static_cast<i32>(scratch.rows.count);
            u32 maxCols = std::max(scratch.columns.count, areaCols);
            scratch.orderBuf.ensure_capacity(inFlowCount, 0u);
            for (u32 i = 0u; i < inFlowCount; ++i)
            {
                ChildBoxSpec &sp = scratch.childSpecs[i];
                scratch.orderBuf[i] = i;
                const SceneEntry &ce = children[sp.childIndex];
                scanScenePropsSinglePass<false>(json, ce.start, ce.end, scratch.workBag);
                u16 areaPrec = 0u;
                if (scratch.workBag.has(prop::PROP_GRID_AREA))
                {
                    areaPrec = scratch.workBag.precedence(prop::PROP_GRID_AREA);
                    const StringSpan ga = trim_span(scratch.workBag.span(prop::PROP_GRID_AREA));
                    bool matchedNamed = false;
                    for (u32 ai = 0u; ai < namedAreaCount; ++ai)
                    {
                        if (namedAreaNames[ai].length == ga.length &&
                            std::memcmp(namedAreaNames[ai].data, ga.data, ga.length) == 0)
                        {
                            const Rect<u32> &ab = namedAreaBounds[ai];
                            sp.rowStart = static_cast<i32>(ab.y0);
                            sp.colStart = static_cast<i32>(ab.x0);
                            sp.rowSpan  = std::max(1u, ab.y1 - ab.y0);
                            sp.colSpan  = std::max(1u, ab.x1 - ab.x0);
                            sp.rowDefinite = true;
                            sp.colDefinite = true;
                            matchedNamed = true;
                            break;
                        }
                    }
                    if (!matchedNamed)
                    {
                        StringSpan parts[4]{};
                        u32 pCnt = 0u, cur = 0u;
                        while (cur < ga.length && pCnt < 4u)
                        {
                            const u32 st = cur;
                            while (cur < ga.length && ga.data[cur] != '/') ++cur;
                            parts[pCnt++] = trim_span(StringSpan{ga.data + st, cur - st});
                            if (cur < ga.length && ga.data[cur] == '/') ++cur;
                        }
                        MultiArray<char, MAX_STYLE_VALUE_TEXT> tmpRow{}, tmpCol{};
                        if (pCnt >= 1u)
                        {
                            if (pCnt >= 3u) std::snprintf(tmpRow.data(), tmpRow.size(), "%.*s / %.*s", static_cast<int>(parts[0].length), parts[0].data, static_cast<int>(parts[2].length), parts[2].data);
                            else            std::snprintf(tmpRow.data(), tmpRow.size(), "%.*s", static_cast<int>(parts[0].length), parts[0].data);
                            parseGridLineSpec(StringSpan::from_cstr(tmpRow.data()), expRows, sp.rowStart, sp.rowSpan, sp.rowDefinite);
                        }
                        if (pCnt >= 2u)
                        {
                            if (pCnt >= 4u) std::snprintf(tmpCol.data(), tmpCol.size(), "%.*s / %.*s", static_cast<int>(parts[1].length), parts[1].data, static_cast<int>(parts[3].length), parts[3].data);
                            else            std::snprintf(tmpCol.data(), tmpCol.size(), "%.*s", static_cast<int>(parts[1].length), parts[1].data);
                            parseGridLineSpec(StringSpan::from_cstr(tmpCol.data()), expCols, sp.colStart, sp.colSpan, sp.colDefinite);
                        }
                    }
                }
                u16 colPrec = areaPrec, rowPrec = areaPrec;
                if (scratch.workBag.has(prop::PROP_GRID_COLUMN) && scratch.workBag.precedence(prop::PROP_GRID_COLUMN) >= areaPrec)
                {
                    colPrec = scratch.workBag.precedence(prop::PROP_GRID_COLUMN);
                    sp.colStart = -1; sp.colSpan = 1u; sp.colDefinite = false;
                    parseGridLineSpec(scratch.workBag.span(prop::PROP_GRID_COLUMN), expCols, sp.colStart, sp.colSpan, sp.colDefinite);
                }
                if (scratch.workBag.has(prop::PROP_GRID_ROW) && scratch.workBag.precedence(prop::PROP_GRID_ROW) >= areaPrec)
                {
                    rowPrec = scratch.workBag.precedence(prop::PROP_GRID_ROW);
                    sp.rowStart = -1; sp.rowSpan = 1u; sp.rowDefinite = false;
                    parseGridLineSpec(scratch.workBag.span(prop::PROP_GRID_ROW), expRows, sp.rowStart, sp.rowSpan, sp.rowDefinite);
                }
                // Apply CSS Grid longhands: grid-column-start / grid-column-end / grid-row-start / grid-row-end
                const auto applyStartEndLonghands = [&](prop::Key kStart, prop::Key kEnd, u16 shortP, i32 expN,
                                                        i32 &ioStart, u32 &ioSpan, bool &ioDef) noexcept {
                    const bool hasS = scratch.workBag.has(kStart) && scratch.workBag.precedence(kStart) >= shortP;
                    const bool hasE = scratch.workBag.has(kEnd)   && scratch.workBag.precedence(kEnd)   >= shortP;
                    if (!hasS && !hasE) return;
                    MultiArray<char, MAX_STYLE_VALUE_TEXT> comb{};
                    const StringSpan sSpan = hasS ? trim_span(scratch.workBag.span(kStart)) : StringSpan{};
                    const StringSpan eSpan = hasE ? trim_span(scratch.workBag.span(kEnd))   : StringSpan{};
                    if (hasS && hasE)
                    {
                        ioStart = -1; ioSpan = 1u; ioDef = false;
                        std::snprintf(comb.data(), comb.size(), "%.*s / %.*s",
                                      static_cast<int>(sSpan.length), sSpan.data,
                                      static_cast<int>(eSpan.length), eSpan.data);
                        parseGridLineSpec(StringSpan::from_cstr(comb.data()), expN, ioStart, ioSpan, ioDef);
                    }
                    else if (hasS)
                    {
                        i32 newSt = -1; u32 newSp = ioSpan; bool newDef = false;
                        parseGridLineSpec(sSpan, expN, newSt, newSp, newDef);
                        if (newDef) { ioStart = newSt; ioDef = true; }
                        else if (newSp > 1u) { ioSpan = newSp; }
                    }
                    else
                    {
                        if (ioDef)
                        {
                            std::snprintf(comb.data(), comb.size(), "%d / %.*s",
                                          ioStart + 1, static_cast<int>(eSpan.length), eSpan.data);
                            parseGridLineSpec(StringSpan::from_cstr(comb.data()), expN, ioStart, ioSpan, ioDef);
                        }
                        else
                        {
                            std::snprintf(comb.data(), comb.size(), "auto / %.*s",
                                          static_cast<int>(eSpan.length), eSpan.data);
                            parseGridLineSpec(StringSpan::from_cstr(comb.data()), expN, ioStart, ioSpan, ioDef);
                        }
                    }
                };
                applyStartEndLonghands(prop::PROP_GRID_COLUMN_START, prop::PROP_GRID_COLUMN_END, colPrec, expCols, sp.colStart, sp.colSpan, sp.colDefinite);
                applyStartEndLonghands(prop::PROP_GRID_ROW_START,    prop::PROP_GRID_ROW_END,    rowPrec, expRows, sp.rowStart, sp.rowSpan, sp.rowDefinite);

                sp.colSpan = std::max(1u, sp.colSpan);
                sp.rowSpan = std::max(1u, sp.rowSpan);
                if (sp.colDefinite)
                    maxCols = std::max(maxCols, static_cast<u32>(std::max(0, sp.colStart)) + sp.colSpan);
                else if (flowColumn)
                    maxCols = std::max(maxCols, 1u + sp.colSpan);
            }
            if (flowColumn)
            {
                u32 estCells = 0u;
                for (u32 i = 0u; i < inFlowCount; ++i)
                    estCells += scratch.childSpecs[i].colSpan * scratch.childSpecs[i].rowSpan;
                maxCols = std::max(maxCols, (estCells + scratch.rows.count - 1u) / std::max(1u, scratch.rows.count) + 2u);
            }
            if (maxCols > scratch.columns.count)
            {
                const u32 oldC = scratch.columns.count;
                TrackList ext{};
                ext.resize_clear(maxCols);
                for (u32 c = 0u; c < oldC; ++c)
                {
                    ext.minSize[c] = scratch.columns.minSize[c];
                    ext.maxSize[c] = scratch.columns.maxSize[c];
                    ext.frWeight[c] = scratch.columns.frWeight[c];
                }
                for (u32 c = oldC; c < maxCols; ++c)
                {
                    if (autoColsList.count > 0u)
                    {
                        const u32 ai = (c - oldC) % autoColsList.count;
                        ext.minSize[c]  = autoColsList.minSize[ai];
                        ext.maxSize[c]  = autoColsList.maxSize[ai];
                        ext.frWeight[c] = autoColsList.frWeight[ai];
                    }
                    else
                    {
                        ext.minSize[c] = 0.0; ext.maxSize[c] = 1e18; ext.frWeight[c] = 0.0;
                    }
                }
                scratch.columns = std::move(ext);
            }

            // Stable sort by `order`
            u32 *ord = scratch.orderBuf.data();
            for (u32 i = 1u; i < inFlowCount; ++i)
            {
                const u32 idx = ord[i];
                const i32 oVal = scratch.childSpecs[idx].order;
                u32 j = i;
                while (j > 0u && scratch.childSpecs[ord[j - 1u]].order > oVal)
                {
                    ord[j] = ord[j - 1u];
                    --j;
                }
                ord[j] = idx;
            }

            scratch.gridPlaceBuf.ensure_capacity(static_cast<usize>(inFlowCount) * 4u, 0u);
            u32 *places = scratch.gridPlaceBuf.data();
            scratch.gridOcc.init(maxCols, std::max(expRows, 4));
            u32 usedMaxRow = scratch.rows.count;
            u32 usedMaxCol = colSpan.empty() ? scratch.columns.count : (colAutoFit ? 0u : scratch.columns.count);

            // CSS Grid §8.5 Pass 1: definite both axes; Pass 2: definite major axis; Pass 3: auto items
            for (u32 i = 0u; i < inFlowCount; ++i)
            {
                const ChildBoxSpec &sp = scratch.childSpecs[ord[i]];
                if (!sp.colDefinite || !sp.rowDefinite) continue;
                const u32 r0 = static_cast<u32>(std::max(0, sp.rowStart));
                const u32 c0 = static_cast<u32>(std::max(0, sp.colStart));
                scratch.gridOcc.mark(r0, c0, sp.rowSpan, sp.colSpan);
                places[i * 4u + 0u] = r0; places[i * 4u + 1u] = c0;
                places[i * 4u + 2u] = sp.rowSpan; places[i * 4u + 3u] = sp.colSpan;
                usedMaxRow = std::max(usedMaxRow, r0 + sp.rowSpan);
                usedMaxCol = std::max(usedMaxCol, c0 + sp.colSpan);
            }
            for (u32 i = 0u; i < inFlowCount; ++i)
            {
                const ChildBoxSpec &sp = scratch.childSpecs[ord[i]];
                if (sp.colDefinite == sp.rowDefinite) continue; // already done or purely auto
                u32 r0 = 0u, c0 = 0u;
                if (!flowColumn && sp.rowDefinite)
                {
                    r0 = static_cast<u32>(std::max(0, sp.rowStart));
                    while (c0 + sp.colSpan <= maxCols && !scratch.gridOcc.fits(r0, c0, sp.rowSpan, sp.colSpan)) ++c0;
                    if (c0 + sp.colSpan > maxCols) c0 = 0u;
                }
                else if (sp.colDefinite)
                {
                    c0 = static_cast<u32>(std::max(0, sp.colStart));
                    while (!scratch.gridOcc.fits(r0, c0, sp.rowSpan, sp.colSpan)) ++r0;
                }
                else
                {
                    c0 = 0u;
                    while (true)
                    {
                        while (r0 + sp.rowSpan <= scratch.rows.count && !scratch.gridOcc.fits(r0, c0, sp.rowSpan, sp.colSpan)) ++r0;
                        if (r0 + sp.rowSpan <= scratch.rows.count) break;
                        r0 = 0u;
                        ++c0;
                        if (c0 + sp.colSpan > maxCols) { c0 = maxCols - sp.colSpan; break; }
                    }
                }
                scratch.gridOcc.mark(r0, c0, sp.rowSpan, sp.colSpan);
                places[i * 4u + 0u] = r0; places[i * 4u + 1u] = c0;
                places[i * 4u + 2u] = sp.rowSpan; places[i * 4u + 3u] = sp.colSpan;
                usedMaxRow = std::max(usedMaxRow, r0 + sp.rowSpan);
                usedMaxCol = std::max(usedMaxCol, c0 + sp.colSpan);
            }
            u32 cursorR = 0u, cursorC = 0u;
            for (u32 i = 0u; i < inFlowCount; ++i)
            {
                const ChildBoxSpec &sp = scratch.childSpecs[ord[i]];
                if (sp.colDefinite || sp.rowDefinite) continue;
                u32 r = flowDense ? 0u : cursorR;
                u32 c = flowDense ? 0u : cursorC;
                const u32 cSpanEff = std::min(sp.colSpan, maxCols);
                if (!flowColumn)
                {
                    while (true)
                    {
                        if (c + cSpanEff <= maxCols && scratch.gridOcc.fits(r, c, sp.rowSpan, cSpanEff)) break;
                        ++c;
                        if (c + cSpanEff > maxCols) { c = 0u; ++r; }
                    }
                    cursorR = r;
                    cursorC = c + cSpanEff;
                }
                else
                {
                    const u32 maxR = std::max(scratch.rows.count, sp.rowSpan);
                    while (true)
                    {
                        if (r + sp.rowSpan <= maxR && scratch.gridOcc.fits(r, c, sp.rowSpan, cSpanEff)) break;
                        ++r;
                        if (r + sp.rowSpan > maxR) { r = 0u; ++c; }
                    }
                    cursorR = r + sp.rowSpan;
                    cursorC = c;
                }
                scratch.gridOcc.mark(r, c, sp.rowSpan, cSpanEff);
                places[i * 4u + 0u] = r; places[i * 4u + 1u] = c;
                places[i * 4u + 2u] = sp.rowSpan; places[i * 4u + 3u] = cSpanEff;
                usedMaxRow = std::max(usedMaxRow, r + sp.rowSpan);
                usedMaxCol = std::max(usedMaxCol, c + cSpanEff);
            }

            // Expand implicit rows if items spilled beyond explicit template
            if (usedMaxRow > scratch.rows.count)
            {
                const u32 oldR = scratch.rows.count;
                TrackList ext{};
                ext.resize_clear(usedMaxRow);
                for (u32 r = 0u; r < oldR; ++r)
                {
                    ext.minSize[r] = scratch.rows.minSize[r];
                    ext.maxSize[r] = scratch.rows.maxSize[r];
                    ext.frWeight[r] = scratch.rows.frWeight[r];
                }
                for (u32 r = oldR; r < usedMaxRow; ++r)
                {
                    if (autoRowsList.count > 0u)
                    {
                        const u32 ai = (r - oldR) % autoRowsList.count;
                        ext.minSize[r]  = autoRowsList.minSize[ai];
                        ext.maxSize[r]  = autoRowsList.maxSize[ai];
                        ext.frWeight[r] = autoRowsList.frWeight[ai];
                    }
                    else
                    {
                        ext.minSize[r] = 0.0; ext.maxSize[r] = 1e18; ext.frWeight[r] = 0.0;
                    }
                }
                scratch.rows = std::move(ext);
            }
            // auto-fit: collapse unused columns at end
            const u32 activeCols = colAutoFit ? std::max(1u, usedMaxCol) : scratch.columns.count;
            const u32 activeRows = rowAutoFit ? std::max(1u, usedMaxRow) : scratch.rows.count;

            // W3C CSS Grid §11.5-11.7 Track Sizing (Span=1 intrinsic + Span>1 distribution + Iterative `fr` Freeze Loop!)
            const auto sizeGridAxis = [&](TrackList &tl, u32 axisCnt, double avail, double gap, bool isColAxis) noexcept {
                for (u32 t = 0u; t < axisCnt; ++t) tl.resolved[t] = tl.minSize[t];
                // Step 1: Span == 1 intrinsic/explicit items
                for (u32 i = 0u; i < inFlowCount; ++i)
                {
                    const u32 r0 = places[i * 4u + 0u], c0 = places[i * 4u + 1u];
                    const u32 rS = places[i * 4u + 2u], cS = places[i * 4u + 3u];
                    const u32 span = isColAxis ? cS : rS;
                    if (span != 1u) continue;
                    const u32 idx = isColAxis ? c0 : r0;
                    if (idx >= axisCnt) continue;
                    const ChildBoxSpec &sp = scratch.childSpecs[ord[i]];
                    const bool hasExp = isColAxis ? sp.hasW : sp.hasH;
                    const double req = (hasExp ? (isColAxis ? sp.explicitW : sp.explicitH)
                                               : (isColAxis ? sp.intrW : sp.intrH)) +
                                       (isColAxis ? (sp.margin[3] + sp.margin[1]) : (sp.margin[0] + sp.margin[2]));
                    if (tl.frWeight[idx] == 0.0 && tl.maxSize[idx] > tl.minSize[idx])
                        tl.resolved[idx] = std::max(tl.resolved[idx], std::min(req, tl.maxSize[idx]));
                }
                // Step 2: Span > 1 distribution across flexible intrinsic tracks (`auto` / `minmax(a, b)`)
                for (u32 i = 0u; i < inFlowCount; ++i)
                {
                    const u32 r0 = places[i * 4u + 0u], c0 = places[i * 4u + 1u];
                    const u32 rS = places[i * 4u + 2u], cS = places[i * 4u + 3u];
                    const u32 span = isColAxis ? cS : rS;
                    if (span <= 1u) continue;
                    const u32 st = isColAxis ? c0 : r0;
                    if (st >= axisCnt) continue;
                    const u32 en = std::min(st + span, axisCnt);
                    if (en <= st) continue;
                    const ChildBoxSpec &sp = scratch.childSpecs[ord[i]];
                    const bool hasExp = isColAxis ? sp.hasW : sp.hasH;
                    const double req = (hasExp ? (isColAxis ? sp.explicitW : sp.explicitH)
                                               : (isColAxis ? sp.intrW : sp.intrH)) +
                                       (isColAxis ? (sp.margin[3] + sp.margin[1]) : (sp.margin[0] + sp.margin[2]));
                    double curSum = static_cast<double>(en - st - 1u) * gap;
                    u32 growableCnt = 0u;
                    bool touchesFr = false;
                    for (u32 t = st; t < en; ++t)
                    {
                        curSum += tl.resolved[t];
                        if (tl.frWeight[t] > 0.0) touchesFr = true;
                        else if (tl.maxSize[t] > tl.resolved[t] + 1e-6) ++growableCnt;
                    }
                    if (!touchesFr && req > curSum + 1e-6 && growableCnt > 0u)
                    {
                        const double share = (req - curSum) / static_cast<double>(growableCnt);
                        for (u32 t = st; t < en; ++t)
                        {
                            if (tl.frWeight[t] == 0.0 && tl.maxSize[t] > tl.resolved[t] + 1e-6)
                                tl.resolved[t] = std::min(tl.maxSize[t], tl.resolved[t] + share);
                        }
                    }
                }
                // Step 3: W3C §11.7.1 Iterative `fr` Freeze Loop (prevents overflow when `minmax(minPx, 1fr)` hits `minPx`)
                scratch.frozenBuf.ensure_capacity(axisCnt, u8{0});
                u8 *frz = scratch.frozenBuf.data();
                double fixedSum = static_cast<double>(axisCnt > 1u ? axisCnt - 1u : 0u) * gap;
                u32 frCnt = 0u;
                for (u32 t = 0u; t < axisCnt; ++t)
                {
                    if (tl.frWeight[t] > 0.0)
                    {
                        frz[t] = 0u;
                        ++frCnt;
                    }
                    else
                    {
                        frz[t] = 1u;
                        fixedSum += tl.resolved[t];
                    }
                }
                if (frCnt > 0u)
                {
                    for (u32 iter = 0u; iter <= frCnt; ++iter)
                    {
                        double rem = avail - fixedSum;
                        double frSum = 0.0;
                        for (u32 t = 0u; t < axisCnt; ++t)
                        {
                            if (!frz[t]) frSum += tl.frWeight[t];
                        }
                        if (frSum <= 0.0) break;
                        const double unitFr = std::max(0.0, rem) / frSum;
                        bool anyFrozenNow = false;
                        for (u32 t = 0u; t < axisCnt; ++t)
                        {
                            if (frz[t]) continue;
                            const double rawSz = unitFr * tl.frWeight[t];
                            if (rawSz < tl.minSize[t] - 1e-6)
                            {
                                tl.resolved[t] = tl.minSize[t];
                                fixedSum += tl.minSize[t];
                                frz[t] = 1u;
                                anyFrozenNow = true;
                            }
                            else if (rawSz > tl.maxSize[t] + 1e-6)
                            {
                                tl.resolved[t] = tl.maxSize[t];
                                fixedSum += tl.maxSize[t];
                                frz[t] = 1u;
                                anyFrozenNow = true;
                            }
                            else
                            {
                                tl.resolved[t] = rawSz;
                            }
                        }
                        if (!anyFrozenNow) break;
                    }
                }
            };
            sizeGridAxis(scratch.columns, activeCols, contentW, gapX, true);
            sizeGridAxis(scratch.rows, activeRows, contentH, gapY, false);

            // Container justify-content / align-content & items alignment
            AlignMode aCont = AlignMode::Start, jCont = AlignMode::Start;
            AlignMode aItems = AlignMode::Stretch, jItems = AlignMode::Stretch;
            parsePlacePair(divBag, prop::PROP_PLACE_CONTENT, prop::PROP_ALIGN_CONTENT, prop::PROP_JUSTIFY_CONTENT,
                           AlignMode::Start, AlignMode::Start, aCont, jCont);
            parsePlacePair(divBag, prop::PROP_PLACE_ITEMS, prop::PROP_ALIGN_ITEMS, prop::PROP_JUSTIFY_ITEMS,
                           AlignMode::Stretch, AlignMode::Stretch, aItems, jItems);

            const auto computeTrackOffsets = [&](const TrackList &tl, u32 cnt, double origin, double avail, double gap, AlignMode mode,
                                                 double *outStarts) noexcept {
                double sum = static_cast<double>(cnt > 1u ? cnt - 1u : 0u) * gap;
                for (u32 t = 0u; t < cnt; ++t) sum += tl.resolved[t];
                double lead = 0.0, stepGap = gap;
                distributeAxisTracks(cnt, avail, sum, gap, mode, false, lead, stepGap);
                double cur = origin + lead;
                for (u32 t = 0u; t < cnt; ++t)
                {
                    outStarts[t] = cur;
                    cur += tl.resolved[t] + stepGap;
                }
            };
            scratch.flexBuf.ensure_capacity(static_cast<usize>(activeCols + activeRows), 0.0);
            double *colStarts = scratch.flexBuf.data();
            double *rowStarts = colStarts + activeCols;
            computeTrackOffsets(scratch.columns, activeCols, contentX, contentW, gapX, jCont, colStarts);
            computeTrackOffsets(scratch.rows, activeRows, contentY, contentH, gapY, aCont, rowStarts);

            for (u32 i = 0u; i < inFlowCount; ++i)
            {
                const ChildBoxSpec &sp = scratch.childSpecs[ord[i]];
                const u32 r0 = places[i * 4u + 0u], c0 = places[i * 4u + 1u];
                const u32 rS = places[i * 4u + 2u], cS = places[i * 4u + 3u];
                const u32 rEnd = std::min(r0 + rS, activeRows);
                const u32 cEnd = std::min(c0 + cS, activeCols);
                const double areaX = colStarts[std::min(c0, activeCols - 1u)];
                const double areaY = rowStarts[std::min(r0, activeRows - 1u)];
                double areaW = 0.0, areaH = 0.0;
                if (cEnd > c0)
                    areaW = (colStarts[cEnd - 1u] + scratch.columns.resolved[cEnd - 1u]) - areaX;
                if (rEnd > r0)
                    areaH = (rowStarts[rEnd - 1u] + scratch.rows.resolved[rEnd - 1u]) - areaY;

                double cw = sp.hasW ? sp.explicitW : (jItems == AlignMode::Stretch && sp.justifySelf == 0u ? std::max(0.0, areaW - sp.margin[3] - sp.margin[1]) : sp.intrW);
                double ch = sp.hasH ? sp.explicitH : (aItems == AlignMode::Stretch && sp.alignSelf == 0u ? std::max(0.0, areaH - sp.margin[0] - sp.margin[2]) : sp.intrH);
                applyBoxConstraints(sp.minW, sp.maxW, sp.minH, sp.maxH, sp.aspectRatio, sp.hasW || cw > 0.0, sp.hasH, cw, ch);
                double cx = areaX, cy = areaY;
                const AlignMode effJ = (sp.justifySelf != 0u) ? static_cast<AlignMode>(sp.justifySelf) : jItems;
                const AlignMode effA = (sp.alignSelf != 0u) ? static_cast<AlignMode>(sp.alignSelf) : aItems;
                alignItemInSlot(areaX, areaW, sp.margin[3], sp.margin[1], sp.marginAuto[3], sp.marginAuto[1], sp.hasW, effJ, sp.minW, sp.maxW, cx, cw);
                alignItemInSlot(areaY, areaH, sp.margin[0], sp.margin[2], sp.marginAuto[0], sp.marginAuto[2], sp.hasH, effA, sp.minH, sp.maxH, cy, ch);
                resolveRelativeOffset(sp, cx, cy);
                SceneEntry &ce = children[sp.childIndex];
                ce.x = cx; ce.y = cy;
                ce.width = cw; ce.height = ch;
                ce.centerAnchored = false;
            }
        }
        bool copySceneValueToBuffer(
            char *destination,
            u32 capacity,
            const char *text,
            u32 &length)
        {
            length = 0;
            while (text[length])
            {
                if (length >= capacity)
                    return false;
                destination[length] = text[length];
                ++length;
            }
            return true;
        }
        bool sceneGeometry(
            const JsonReader &json,
            u32 objectStart,
            u32 objectEnd,
            const SceneEntry &frame,
            double stageW,
            double stageH,
            SceneLayout &layout)
        {
            if (frame.resolved)
            {
                layout = {
                    frame.x, frame.y,
                    std::max(0.0, frame.width), std::max(0.0, frame.height),
                    frame.groupContext, frame.groupContext, true, false, false, !frame.centerAnchored};
                return true;
            }
            SceneStyleValue width, height, left, top, transform, translate;
            findSceneStyleProperty<prop::PROP_WIDTH>(json, objectStart, objectEnd, width);
            findSceneStyleProperty<prop::PROP_HEIGHT>(json, objectStart, objectEnd, height);
            findSceneStyleProperty<prop::PROP_LEFT>(json, objectStart, objectEnd, left);
            findSceneStyleProperty<prop::PROP_TOP>(json, objectStart, objectEnd, top);
            findSceneStyleProperty<prop::PROP_TRANSFORM>(json, objectStart, objectEnd, transform);
            findSceneStyleProperty<prop::PROP_TRANSLATE>(json, objectStart, objectEnd, translate);
            MultiArray<char, MAX_TOKEN_TEXT> widthDefault;
            MultiArray<char, MAX_TOKEN_TEXT> heightDefault;
            std::snprintf(widthDefault.data(), widthDefault.size(), "%.17gpx", frame.width);
            std::snprintf(heightDefault.data(), heightDefault.size(), "%.17gpx", frame.height);
            const char *widthText = frame.resolved || !width.found ? widthDefault.data() : width.text.data();
            const char *heightText = frame.resolved || !height.found ? heightDefault.data() : height.text.data();
            const char *leftText = frame.resolved ? "0px" : (left.found ? left.text.data() : "0px");
            const char *topText = frame.resolved ? "0px" : (top.found ? top.text.data() : "0px");
            const char *transformText = transform.found ? transform.text.data() : "";
            const char *translateText = translate.found ? translate.text.data() : (frame.resolved ? "0 0" : "");
            EngineManager &manager = geom_scratch();
            char *input = manager.timelineSetupInputBuffer();
            if (!input)
                return false;
            MultiArray<u32, 6> lengths;
            char *cursor = input;
            const MultiArray<const char *, 6> values = {{
                widthText, heightText, leftText, topText, transformText, translateText}};
            for (u32 index = 0; index < 6; ++index)
            {
                if (!copySceneValueToBuffer(
                        cursor, manager.timelineSetupInputCapacity(),
                        values[index], lengths[index]))
                    return false;
                cursor += lengths[index];
            }
            double *result = manager.computeTimelineGeometry(
                TIMELINE_GEOMETRY_HAS_WIDTH | TIMELINE_GEOMETRY_HAS_HEIGHT |
                    TIMELINE_GEOMETRY_HAS_LEFT | TIMELINE_GEOMETRY_HAS_TOP,
                frame.width, frame.height, frame.width, frame.height,
                lengths[0], lengths[1], lengths[2], lengths[3], lengths[4], lengths[5]);
            if (!result)
                return false;
            const bool isText = json.stringFieldEquals(objectStart, "type", "text");
            if (isText && frame.resolved && (!width.found || !height.found))
            {
                // Đối với text con trong container div không có explicit width/height:
                // Bảo toàn authoring origin frame.x, frame.y để translate() và HarfBuzz shaping
                // re-anchor chính xác 100% trong runtime C++ Engine mà không bị double translation.
                layout = {
                    frame.x, frame.y,
                    std::max(0.0, frame.width), std::max(0.0, frame.height),
                    frame.groupContext, frame.groupContext, true, false, false};
            }
            else
            {
                layout = {
                    frame.x + result[0], frame.y + result[1],
                    std::max(0.0, result[2]), std::max(0.0, result[3]),
                    frame.groupContext, frame.groupContext, true, false, false};
            }
            (void)stageW;
            (void)stageH;
            return true;
        }
        double sceneOpacity(
            const JsonReader &json,
            u32 objectStart,
            u32 objectEnd)
        {
            SceneStyleValue value{};
            if (!findSceneStyleProperty<prop::PROP_OPACITY>(
                    json, objectStart, objectEnd, value))
                return 1.0;
            if (!value.text[0])
                return 1.0;
            bool isImp = false;
            const StringSpan clean = strip_important_suffix(StringSpan::from_cstr(value.text.data()), isImp);
            MultiArray<char, 64> numBuf;
            if (clean.length == 0u || clean.length >= numBuf.size()) return 1.0;
            std::memcpy(numBuf.data(), clean.data, clean.length);
            numBuf[clean.length] = '\0';
            char *end = nullptr;
            double opacity = std::strtod(numBuf.data(), &end);
            while (end && is_ascii_space(*end))
                ++end;
            if (!end || *end || !std::isfinite(opacity))
                return 1.0;
            if (value.numericSource && opacity > 1.0)
                opacity /= 100.0;
            return std::clamp(opacity, 0.0, 1.0);
        }
        // Resolve deterministic Per-Scope LocalOrderKey (NEVER adds child zIndex to parent zIndex!)
        LocalOrderKey resolveNodeLocalOrderKey(
            const JsonReader &json,
            u32 objStart,
            u32 objEnd,
            u16 sourceOrder) noexcept
        {
            MultiArray<char, MAX_TEMPLATE_TYPE> typeName;
            typeName[0] = '\0';
            readItemType(json, objStart, typeName.data(), static_cast<u32>(typeName.size()));
            bool isEffect = false;
            const MediaType mType = resolveCtrlMediaType(typeName.data(), nullptr, &isEffect);
            double z = (mType == MediaType::Audio)      ? 0.0
                     : (mType == MediaType::Background) ? DEFAULT_BG_Z_INDEX
                     : (isEffect)                       ? DEFAULT_EFFECT_Z_INDEX
                                                        : 0.0;
            if (mType != MediaType::Audio)
            {
                SceneStyleValue zVal{};
                if (findSceneStyleProperty<prop::PROP_Z_INDEX>(json, objStart, objEnd, zVal) && zVal.text[0])
                {
                    char *end = nullptr;
                    const double parsed = std::strtod(zVal.text.data(), &end);
                    while (end && is_ascii_space(*end))
                        ++end;
                    if (end && !*end && std::isfinite(parsed))
                        z = parsed;
                }
                else if (templateLength > 0u)
                {
                    MultiArray<char, MAX_TEMPLATE_EFFECT> effectName;
                    effectName[0] = '\0';
                    readItemEffect(json, objStart, effectName.data(), static_cast<u32>(effectName.size()));
                    MultiArray<char, MAX_CLASS_LIST_TEXT> classList;
                    classList[0] = '\0';
                    readFirstStringField(json, objStart, "class", "className", classList.data(), static_cast<u32>(classList.size()));
                    for (i32 ti = static_cast<i32>(templateLength) - 1; ti >= 0; --ti)
                    {
                        const TemplateSpec &spec = templates[static_cast<u32>(ti)];
                        const bool typeOk = !spec.type[0] || cstr_equal(spec.type.data(), typeName.data());
                        const bool effOk = !spec.effect[0] || cstr_equal(spec.effect.data(), effectName.data());
                        const bool clsOk = !spec.hasName || hasClassToken(classList.data(), spec.name.data());
                        if (typeOk && effOk && clsOk)
                        {
                            SceneStyleValue tz{};
                            if (findSceneStyleProperty<prop::PROP_Z_INDEX>(json, spec.start, spec.end, tz) && tz.text[0])
                            {
                                char *end = nullptr;
                                const double parsed = std::strtod(tz.text.data(), &end);
                                while (end && is_ascii_space(*end))
                                    ++end;
                                if (end && !*end && std::isfinite(parsed))
                                {
                                    z = parsed;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            if (!std::isfinite(z))
                z = 0.0;
            z = std::clamp(std::trunc(z), -MAX_SAFE_Z_INDEX, MAX_SAFE_Z_INDEX);
            const u8 phase = isEffect ? 2u : 1u; // 0=DivSurface, 1=Visual/Div, 2=ScopedEffect
            return LocalOrderKey{static_cast<i32>(z), phase, 0u, sourceOrder};
        }
        bool collectGroupInheritance(
            const JsonReader &json,
            u32 groupContext,
            GroupInheritance &inheritance)
        {
            if (groupContext == INVALID_U32)
            {
                inheritance.hasGroups = false;
                return true;
            }
            MultiArray<u32[], 0> chainBuf{};
            u32 chainLength = 0u;
            u32 context = groupContext;
            while (context != INVALID_U32)
            {
                if (context >= sceneGroupContextCount || chainLength > sceneGroupContextCount)
                    return false;
                if (chainLength >= chainBuf.capacity()) [[unlikely]]
                    chainBuf.ensure_capacity(chainLength + 1u);
                chainBuf[chainLength++] = context;
                context = sceneGroupContexts[context].parent;
            }
            inheritance.hasGroups = chainLength != 0u;
            if (chainLength > 0u)
            {
                // Scoped Stacking Context: outermost root div's Stage Z (NEVER additive!)
                inheritance.rootZIndex = sceneGroupContexts[chainBuf[chainLength - 1u]].stageRootZ;
            }
            InheritMask allInheritedMask;
            allInheritedMask.clear();
            for (u32 idx = 0u; idx < INHERITED_STYLE_COUNT; ++idx)
                allInheritedMask.set_bit(idx);
            for (u32 chainIndex = 0u; chainIndex < chainLength; ++chainIndex)
            {
                const SceneGroupContext &entry = sceneGroupContexts[chainBuf[chainIndex]];
                if (!inheritance.hasStart && json.field(
                                                 entry.sourceStart, "start", inheritance.startStart,
                                                 inheritance.startEnd))
                    inheritance.hasStart = true;
                if (!inheritance.hasEnd && json.field(
                                               entry.sourceStart, "end", inheritance.endStart,
                                               inheritance.endEnd))
                    inheritance.hasEnd = true;
                inheritance.opacity *= sceneOpacity(
                    json, entry.sourceStart, entry.sourceEnd);
                InheritMask missing = allInheritedMask & ~inheritance.foundMask;
                while (missing.any())
                {
                    const u32 styleIndex = missing.pop_lsb();
                    bool owned = false;
                    if (findStyleField(
                            json, entry.sourceStart, entry.sourceEnd,
                            stockcut::prop::kInheritablePropIds[styleIndex],
                            inheritance.styles[styleIndex], owned))
                    {
                        inheritance.foundMask.set_bit(styleIndex);
                        if (owned)
                            inheritance.sourceOwnedMask.set_bit(styleIndex);
                    }
                }
            }
            return true;
        }
        struct GroupTimeWindow
        {
            bool hasStart = false;
            bool hasEnd = false;
            u32 startStart = 0;
            u32 startEnd = 0;
            u32 endStart = 0;
            u32 endEnd = 0;
        };
        bool collectGroupTimeWindow(
            const JsonReader &json,
            u32 groupContext,
            GroupTimeWindow &window)
        {
            u32 depth = 0u;
            u32 context = groupContext;
            while (context != INVALID_U32)
            {
                if (context >= sceneGroupContextCount || depth > sceneGroupContextCount)
                    return false;
                const SceneGroupContext &entry = sceneGroupContexts[context];
                if (!window.hasStart && json.field(
                                            entry.sourceStart, "start", window.startStart,
                                            window.startEnd))
                    window.hasStart = true;
                if (!window.hasEnd && json.field(
                                          entry.sourceStart, "end", window.endStart,
                                          window.endEnd))
                    window.hasEnd = true;
                if (window.hasStart && window.hasEnd)
                    return true;
                context = entry.parent;
                ++depth;
            }
            return true;
        }
        DurationResult computeExpandedSceneDuration(
            const JsonReader &json)
        {
            DurationResult result{-1.0, 0, 0};
            u32 configStart = 0;
            u32 configEnd = 0;
            double configuredDuration = 0.0;
            if (json.field(0, "config", configStart, configEnd) &&
                json.isObject(configStart, configEnd) &&
                json.numberField(configStart, "durationMs", configuredDuration) &&
                configuredDuration > 0.0)
            {
                result.durationMs = configuredDuration;
                return result;
            }
            double maxItem = 0.0;
            double maxAudio = 0.0;
            for (u32 index = 0; index < sceneNodeCount; ++index)
            {
                const CompNode &node = sceneNodes[index];
                MultiArray<char, MAX_TEMPLATE_TYPE> itemType;
                if (!readItemType(json, node.sourceStart, itemType.data(), static_cast<u32>(itemType.size())))
                    itemType[0] = '\0';
                const char *type = itemType.data();
                GroupTimeWindow inheritance;
                if (!collectGroupTimeWindow(
                        json, sceneLayouts[index].groupContext, inheritance))
                    continue;
                u32 startStart = 0;
                u32 startEnd = 0;
                bool hasStart = json.field(
                    node.sourceStart, "start", startStart, startEnd);
                if (!hasStart && inheritance.hasStart)
                {
                    startStart = inheritance.startStart;
                    startEnd = inheritance.startEnd;
                    hasStart = true;
                }
                u32 endStart = 0;
                u32 endEnd = 0;
                bool hasEnd = json.field(node.sourceStart, "end", endStart, endEnd);
                if (!hasEnd && inheritance.hasEnd)
                {
                    endStart = inheritance.endStart;
                    endEnd = inheritance.endEnd;
                    hasEnd = true;
                }
                const bool audio = (resolveCtrlMediaType(type) == MediaType::Audio);
                for (u32 endpoint = 0; endpoint < 2; ++endpoint)
                {
                    const bool exists = endpoint == 0 ? hasStart : hasEnd;
                    if (!exists)
                        continue;
                    const u32 valueStart = endpoint == 0 ? startStart : endStart;
                    const u32 valueEnd = endpoint == 0 ? startEnd : endEnd;
                    if (json.valueIsPercent(valueStart, valueEnd))
                    {
                        result.flags |= PROJECT_DURATION_HAS_PERCENT_TIMES;
                        continue;
                    }
                    double value = 0.0;
                    if (!json.valueNumber(valueStart, valueEnd, value) ||
                        value <= 0.0 || value >= PROJECT_TIME_SENTINEL_MS)
                        continue;
                    double &maximum = audio ? maxAudio : maxItem;
                    if (value > maximum)
                        maximum = value;
                }
                double itemStartMs = 0.0;
                if (hasStart && !json.timeValue(startStart, startEnd, itemStartMs))
                    itemStartMs = 0.0;
                u32 tracksStart = 0;
                u32 tracksEnd = 0;
                if (!json.field(node.sourceStart, "tracks", tracksStart, tracksEnd) ||
                    !json.isObject(tracksStart, tracksEnd))
                    continue;
                u32 trCur = jsonContainerBodyStart(json, tracksStart, tracksEnd);
                u32 tKs = 0u, tKe = 0u, arrS = 0u, arrE = 0u;
                while (json.nextObjectField(trCur, tracksEnd, tKs, tKe, arrS, arrE))
                {
                    if (!json.isArray(arrS, arrE)) continue;
                    u32 ptCur = jsonContainerBodyStart(json, arrS, arrE);
                    u32 ptS = 0u, ptE = 0u;
                    while (json.nextArrayValue(ptCur, arrE, ptS, ptE))
                    {
                        if (!json.isObject(ptS, ptE)) continue;
                        u32 atS = 0u, atE = 0u;
                        double keyframeMs = 0.0;
                        if (json.field(ptS, "at", atS, atE) &&
                            !json.valueIsPercent(atS, atE) &&
                            json.timeValue(atS, atE, keyframeMs))
                        {
                            const double candidate = itemStartMs + keyframeMs;
                            if (keyframeMs > 0.0 && candidate > maxItem &&
                                candidate < PROJECT_TIME_SENTINEL_MS)
                                maxItem = candidate;
                        }
                    }
                }
            }
            result.durationMs = maxItem > maxAudio ? maxItem : maxAudio;
            return result;
        }
        bool applyGroupInheritedStyles(
            const JsonReader &json,
            u32 itemStart,
            u32 itemEnd,
            FieldSpan *rootFields,
            u32 &rootCount,
            GroupInheritance &inheritance)
        {
            InheritMask pending = inheritance.foundMask;
            if (pending.empty())
                return true;
            InheritedStyleState ownTmp;
            bool ownOwned = false;
            while (pending.any())
            {
                const u32 styleIndex = pending.pop_lsb();
                if (findStyleField(
                        json, itemStart, itemEnd, stockcut::prop::kInheritablePropIds[styleIndex], ownTmp, ownOwned))
                    continue;
                if (!inheritance.sourceOwnedMask.test_bit(styleIndex) &&
                    !setMergedField(json, rootFields, rootCount, inheritance.styles[styleIndex].source))
                    return false;
                inheritance.appliedMask.set_bit(styleIndex);
            }
            return true;
        }
        bool fieldExists(
            const JsonReader &json,
            u32 objectStart,
            const char *name)
        {
            u32 valueStart = 0;
            u32 valueEnd = 0;
            return json.field(objectStart, name, valueStart, valueEnd);
        }
        bool writeSignedInteger(i64 value)
        {
            MultiArray<char, 24> digits;
            u32 count = 0;
            const bool negative = value < 0;
            u64 magnitude = negative
                                ? static_cast<u64>(-(value + 1)) + 1
                                : static_cast<u64>(value);
            do
            {
                digits[count++] = static_cast<char>('0' + magnitude % 10);
                magnitude /= 10;
            } while (magnitude);
            if (negative && !writeChar('-'))
                return false;
            while (count)
                if (!writeChar(digits[--count]))
                    return false;
            return true;
        }
        bool writeJsonNumber(double value)
        {
            MultiArray<char, MAX_SHORT_TEXT> text;
            const int length = std::snprintf(text.data(), text.size(), "%.17g", value);
            if (length < 0 || static_cast<u32>(length) >= text.size())
                return false;
            for (int index = 0; index < length; ++index)
                if (!writeChar(text[index]))
                    return false;
            return true;
        }
        bool sceneLayoutKey(
            const JsonReader &json,
            const FieldSpan &field)
        {
            constexpr MultiArray<const char *, 8> names = {{
                "left", "x", "top", "y", "width", "height",
                "transform", "translate"}};
            for (const char *name : names)
                if (keyEquals(json, field, name))
                    return true;
            return false;
        }
        void stripPercentTranslations(const char *input, char *output, u32 capacity)
        {
            u32 source = 0;
            u32 written = 0;
            bool pendingSpace = false;
            while (input[source] && written + 1 < capacity)
            {
                if (cstr_equal_icase_n(input + source, "translate", 9))
                {
                    u32 nameEnd = source + 9;
                    if (input[nameEnd] == 'X' || input[nameEnd] == 'x' ||
                        input[nameEnd] == 'Y' || input[nameEnd] == 'y')
                        ++nameEnd;
                    else if (input[nameEnd] == '3' &&
                             (input[nameEnd + 1] == 'd' || input[nameEnd + 1] == 'D'))
                    {
                        nameEnd += 2;
                    }
                    while (input[nameEnd] == ' ' || input[nameEnd] == '\t')
                        ++nameEnd;
                    if (input[nameEnd] == '(')
                    {
                        u32 depth = 1;
                        u32 end = nameEnd + 1;
                        bool hasPercent = false;
                        while (input[end] && depth)
                        {
                            if (input[end] == '(')
                                ++depth;
                            else if (input[end] == ')')
                                --depth;
                            if (input[end] == '%')
                                hasPercent = true;
                            ++end;
                        }
                        if (!depth && hasPercent)
                        {
                            source = end;
                            pendingSpace = written != 0;
                            continue;
                        }
                    }
                }
                if (pendingSpace && !is_ascii_space(input[source]) && written &&
                    output[written - 1] != ' ' && written + 1 < capacity)
                {
                    output[written++] = ' ';
                }
                pendingSpace = false;
                output[written++] = input[source++];
            }
            while (written && is_ascii_space(output[written - 1]))
                --written;
            output[written] = '\0';
        }
        bool writePxField(const char *name, double value)
        {
            MultiArray<char, MAX_TOKEN_TEXT> text;
            const int length = std::snprintf(text.data(), text.size(), "%.17gpx", value);
            return length >= 0 && static_cast<u32>(length) < text.size() &&
                   writeJsonString(name) && writeChar(':') && writeJsonString(text.data());
        }
        bool writeSurfaceId(const JsonReader &json, u32 itemStart)
        {
            MultiArray<char, MAX_TEMPLATE_NAME> base;
            u32 idStart = 0;
            u32 idEnd = 0;
            if (json.field(itemStart, "id", idStart, idEnd))
            {
                if (!json.readStringValue(idStart, idEnd, base.data(), static_cast<u32>(base.size())))
                {
                    u32 used = 0;
                    if (!json.copySpan(idStart, idEnd, base.data(), static_cast<u32>(base.size()), used) ||
                        used >= base.size())
                        return false;
                    base[used] = '\0';
                }
            }
            else
            {
                copy_cstr_bounded(base.data(), base.size(), "group");
            }
            u32 baseLength = 0;
            while (base[baseLength])
                ++baseLength;
            constexpr const char *suffix = "_surface";
            constexpr u32 suffixLength = 8u;
            if (baseLength + suffixLength >= base.size())
                baseLength = static_cast<u32>(base.size()) - suffixLength - 1u;
            for (u32 index = 0; index < suffixLength; ++index)
                base[baseLength + index] = suffix[index];
            base[baseLength + suffixLength] = '\0';
            return writeJsonString(base.data());
        }
        bool writeSceneLayoutFields(
            const SceneLayout &layout,
            const SceneStyleValue &transform,
            const SceneStyleValue &translate,
            bool isText = false,
            bool explicitWidth = true,
            bool explicitHeight = true)
        {
            MultiArray<char, MAX_STYLE_VALUE_TEXT> strippedTransform;
            if (transform.found && !layout.surface)
            {
                if (layout.topLeft)
                    copy_cstr_bounded(strippedTransform.data(), strippedTransform.size(), transform.text.data());
                else
                    stripPercentTranslations(transform.text.data(), strippedTransform.data(),
                                             static_cast<u32>(strippedTransform.size()));
            }
            else
                strippedTransform[0] = '\0';
            const char *translateText = translate.found && !layout.surface
                                            ? translate.text.data()
                                            : "";
            bool hasTranslatePercent = false;
            for (u32 index = 0; translateText[index]; ++index)
                if (translateText[index] == '%')
                    hasTranslatePercent = true;

            const bool preserveTranslate = isText && (!explicitWidth || !explicitHeight) && !layout.topLeft;
            const char *outTranslate = (layout.surface || layout.topLeft)
                ? "0 0"
                : ((hasTranslatePercent && !preserveTranslate) ? "" : translateText);

            bool ok = writePxField("left", layout.x) && writeChar(',') &&
                      writePxField("top", layout.y) && writeChar(',') &&
                      writePxField("width", layout.width) && writeChar(',') &&
                      writePxField("height", layout.height);
            return ok && writeChar(',') &&
                   writeJsonString("transform") && writeChar(':') &&
                   writeJsonString(transform.found && !layout.surface
                                       ? strippedTransform.data()
                                       : "") &&
                   writeChar(',') && writeJsonString("translate") && writeChar(':') &&
                   writeJsonString(outTranslate);
        }
        double parseIntegerPrefix(const JsonReader &json, const FieldSpan *field)
        {
            if (!field)
                return 0.0;
            MultiArray<char, MAX_TEMPLATE_NAME> value;
            if (!json.readStringValue(
                    field->valueStart, field->valueEnd, value.data(), static_cast<u32>(value.size())))
            {
                double number = 0.0;
                return json.valueNumber(field->valueStart, field->valueEnd, number)
                           ? std::trunc(number)
                           : 0.0;
            }
            u32 position = 0;
            while (is_ascii_space(value[position]))
                ++position;
            double sign = 1.0;
            if (value[position] == '+' || value[position] == '-')
            {
                if (value[position] == '-')
                    sign = -1.0;
                ++position;
            }
            double result = 0.0;
            bool hasDigits = false;
            while (value[position] >= '0' && value[position] <= '9')
            {
                result = result * 10.0 + static_cast<double>(value[position] - '0');
                ++position;
                hasDigits = true;
            }
            return hasDigits ? sign * result : 0.0;
        }
        bool resolveTimelineField(
            const JsonReader &json,
            const FieldSpan *field,
            double projectDurationMs,
            double missingValue,
            double &resolved)
        {
            if (!field)
            {
                resolved = missingValue;
                return true;
            }
            const bool isPercent =
                json.valueIsPercent(field->valueStart, field->valueEnd);
            if (isPercent && !(projectDurationMs > 0.0))
                return false;
            if (!json.timeValue(field->valueStart, field->valueEnd, resolved))
                return false;
            if (isPercent)
            {
                resolved = resolved * projectDurationMs / DEFAULT_DURATION_1H_MS;
            }
            return true;
        }
        bool resolveItemOrder(
            const JsonReader &json,
            const FieldSpan *fields,
            u32 count,
            const char *type,
            double projectDurationMs,
            const FieldSpan *startOverride,
            const FieldSpan *endOverride,
            double &startMs,
            double &endMs,
            double &zIndex)
        {
            const FieldSpan *start = startOverride
                                         ? startOverride
                                         : findMergedField(json, fields, count, "start");
            if (!resolveTimelineField(json, start, projectDurationMs, 0.0, startMs))
                return false;
            const FieldSpan *end = endOverride
                                       ? endOverride
                                       : findMergedField(json, fields, count, "end");
            bool isEffect = false;
            const MediaType mType = resolveCtrlMediaType(type, nullptr, &isEffect);
            const double defaultEnd = (mType == MediaType::Audio) &&
                                              projectDurationMs > startMs
                                          ? projectDurationMs
                                          : startMs + DEFAULT_ITEM_DURATION_MS;
            if (!resolveTimelineField(
                    json, end, projectDurationMs, defaultEnd, endMs))
                return false;
            if (startMs < 0.0 || endMs < startMs)
                return false;
            zIndex = (mType == MediaType::Audio)      ? 0.0
                   : (mType == MediaType::Background) ? DEFAULT_BG_Z_INDEX
                   : (isEffect)                       ? DEFAULT_EFFECT_Z_INDEX
                                                      : 0.0;
            if (mType == MediaType::Audio)
                return true;
            const FieldSpan *explicitZ = findMergedField(
                json, fields, count, "z-index");
            if (explicitZ)
                zIndex = parseIntegerPrefix(json, explicitZ);
            return true;
        }
        bool writeChar(char value)
        {
            if (!ensureOutputCapacity(outputLength + 1u))
                return false;
            outputJson[outputLength++] = value;
            return true;
        }
        bool writeJsonString(const char *value)
        {
            static constexpr const char *hex = "0123456789abcdef";
            if (!writeChar('"'))
                return false;
            for (u32 i = 0; value[i]; ++i)
            {
                const u8 ch = static_cast<u8>(value[i]);
                if (ch == '"' || ch == '\\')
                {
                    if (!writeChar('\\') || !writeChar(static_cast<char>(ch)))
                        return false;
                }
                else if (ch == '\b')
                {
                    if (!writeChar('\\') || !writeChar('b'))
                        return false;
                }
                else if (ch == '\f')
                {
                    if (!writeChar('\\') || !writeChar('f'))
                        return false;
                }
                else if (ch == '\n')
                {
                    if (!writeChar('\\') || !writeChar('n'))
                        return false;
                }
                else if (ch == '\r')
                {
                    if (!writeChar('\\') || !writeChar('r'))
                        return false;
                }
                else if (ch == '\t')
                {
                    if (!writeChar('\\') || !writeChar('t'))
                        return false;
                }
                else if (ch < 0x20)
                {
                    if (!writeChar('\\') || !writeChar('u') ||
                        !writeChar('0') || !writeChar('0') ||
                        !writeChar(hex[ch >> 4]) || !writeChar(hex[ch & 0x0f]))
                        return false;
                }
                else if (!writeChar(static_cast<char>(ch)))
                {
                    return false;
                }
            }
            return writeChar('"');
        }
        bool writeSpan(
            const JsonReader &json,
            u32 start,
            u32 end)
        {
            const u32 spanLen = (end > start) ? (end - start) : 0u;
            if (!ensureOutputCapacity(outputLength + spanLen + 1u))
                return false;
            return json.copySpan(
                start, end, outputJson.data(), outputJson.capacity(), outputLength);
        }
        template <bool StripOpacity>
        bool writeObjectFields(
            const JsonReader &json,
            FieldSpan *fields,
            u32 count,
            const InheritMask &appliedInheritedMask,
            const SceneLayout &sceneLayout)
        {
            if (!writeChar('{'))
                return false;
            bool wroteField = false;
            for (u32 i = 0; i < count; ++i)
            {
                if constexpr (StripOpacity)
                {
                    if (keyEquals(json, fields[i], "opacity"))
                        continue;
                }
                if (sceneLayout.hasGeometry && sceneLayoutKey(json, fields[i]))
                    continue;
                bool stripStyle = false;
                InheritMask mask = appliedInheritedMask;
                while (mask.any())
                {
                    const u32 styleIndex = mask.pop_lsb();
                    if (keyEquals(json, fields[i], scenePropertyByEnum[static_cast<u32>(stockcut::prop::kInheritablePropIds[styleIndex])].kebab))
                    {
                        stripStyle = true;
                        break;
                    }
                }
                if (stripStyle)
                    continue;
                if (wroteField && !writeChar(','))
                    return false;
                if (!writeSpan(json, fields[i].keyStart, fields[i].keyEnd) ||
                    !writeChar(':') ||
                    !writeSpan(json, fields[i].valueStart, fields[i].valueEnd))
                    return false;
                wroteField = true;
            }
            return writeChar('}');
        }
        bool writeNativeOverrides(
            const JsonReader &json,
            const GroupInheritance &inheritance,
            const SceneLayout &layout,
            const SceneStyleValue &transform,
            const SceneStyleValue &translate,
            double opacity,
            MediaType itemMediaType = MediaType::None,
            double startMs = 0.0)
        {
            if (!writeJsonString("_nativeOverrides") || !writeChar(':') ||
                !writeChar('{'))
                return false;
            bool wroteField = false;
            if (layout.hasGeometry)
            {
                if (!writeSceneLayoutFields(layout, transform, translate))
                    return false;
                wroteField = true;
            }
            if (inheritance.hasGroups)
            {
                if ((wroteField && !writeChar(',')) ||
                    !writeJsonString("opacity") || !writeChar(':') ||
                    !writeJsonNumber(opacity))
                    return false;
                wroteField = true;
            }
            InheritMask appMask = inheritance.appliedMask;
            while (appMask.any())
            {
                const u32 index = appMask.pop_lsb();
                if ((wroteField && !writeChar(',')) ||
                    !writeJsonString(scenePropertyByEnum[static_cast<u32>(stockcut::prop::kInheritablePropIds[index])].kebab) || !writeChar(':'))
                    return false;
                if (inheritance.sourceOwnedMask.test_bit(index))
                {
                    if (!writeJsonString(inheritance.styles[index].sourceText.data()))
                        return false;
                }
                else if (!writeSpan(
                             json, inheritance.styles[index].source.valueStart,
                             inheritance.styles[index].source.valueEnd))
                {
                    return false;
                }
                wroteField = true;
            }
            const StyleRuleTargetOffset* matchedRule = (itemMediaType != MediaType::None) ? findMatchingStyleRule(itemMediaType, startMs) : nullptr;
            if (matchedRule != nullptr && sourceJsonPtr_ != nullptr && sourceJsonLen_ > 0)
            {
                const JsonReader srcJson(sourceJsonPtr_, sourceJsonLen_);
                u32 cursor = matchedRule->ruleStart + 1;
                u32 keyStart = 0, keyEnd = 0, valStart = 0, valEnd = 0;
                while (cursor < matchedRule->ruleEnd && srcJson.nextObjectField(cursor, matchedRule->ruleEnd, keyStart, keyEnd, valStart, valEnd))
                {
                    const u32 keyLen = (keyEnd > keyStart) ? (keyEnd - keyStart) : 0;
                    if (keyLen == 6 && std::memcmp(sourceJsonPtr_ + keyStart, "\"type\"", 6) == 0)
                    {
                        continue;
                    }
                    if (wroteField && !writeChar(',')) return false;
                    if (!writeSpan(srcJson, keyStart, keyEnd) || !writeChar(':') || !writeSpan(srcJson, valStart, valEnd))
                        return false;
                    wroteField = true;

                    // Emit camelCase alias if key contains hyphen (e.g., "stroke-width" -> "strokeWidth")
                    const u32 rawKeyLen = (keyLen > 2) ? (keyLen - 2) : 0;
                    if (rawKeyLen > 0 && rawKeyLen < 60)
                    {
                        const char* keyChars = sourceJsonPtr_ + keyStart + 1;
                        bool hasHyphen = false;
                        for (u32 k = 0; k < rawKeyLen; ++k)
                        {
                            if (keyChars[k] == '-') { hasHyphen = true; break; }
                        }
                        if (hasHyphen)
                        {
                            MultiArray<char, 64> camelBuf;
                            camelBuf[0] = '\0';
                            u32 cOut = 0;
                            bool cap = false;
                            for (u32 k = 0; k < rawKeyLen && cOut + 1 < camelBuf.size(); ++k)
                            {
                                if (keyChars[k] == '-')
                                {
                                    cap = true;
                                }
                                else
                                {
                                    if (cap && keyChars[k] >= 'a' && keyChars[k] <= 'z')
                                        camelBuf[cOut++] = static_cast<char>(keyChars[k] - 'a' + 'A');
                                    else
                                        camelBuf[cOut++] = keyChars[k];
                                    cap = false;
                                }
                            }
                            camelBuf[cOut] = '\0';
                            if (wroteField && !writeChar(',')) return false;
                            if (!writeJsonString(camelBuf.data()) || !writeChar(':') || !writeSpan(srcJson, valStart, valEnd))
                                return false;
                            wroteField = true;
                        }
                    }
                }
            }
            return writeChar('}');
        }
        bool writeMergedItem(
            const JsonReader &json,
            u32 itemStart,
            u32 itemEnd,
            const char *type,
            const char *effect,
            double projectDurationMs,
            GroupInheritance &groupInheritance,
            const SceneLayout &sceneLayout,
            double &startMs,
            double &endMs,
            double &zIndex,
            bool &invalidTimelineTime)
        {
            invalidTimelineTime = false;
            MultiArray<FieldSpan, MAX_OBJECT_FIELDS> rootFields;  // KHONG CO {}
            MultiArray<FieldSpan, MAX_OBJECT_FIELDS> cssFields;   // KHONG CO {}
            MultiArray<FieldSpan, MAX_OBJECT_FIELDS> styleFields; // KHONG CO {}
            MultiArray<FieldSpan, MAX_OBJECT_FIELDS> paramsFields;// KHONG CO {}
            u32 rootCount = 0;
            u32 cssCount = 0;
            u32 styleCount = 0;
            u32 paramsCount = 0;
            MultiArray<char, MAX_TEMPLATE_NAME> syntheticClass;   // KHONG CO {}
            syntheticClass[0] = '\0';
            bool hasSyntheticClass = false;
            bool isEffect = false;
            u16 itemCtrlId = 0u;
            const MediaType itemMediaType = resolveCtrlMediaType(type, &itemCtrlId, &isEffect);
            const char* builtinKindType = type;
            if (const CtrlDef* cd = CtrlReg::get().def(itemCtrlId))
            {
                builtinKindType = ctrl_kind_name(cd->kind());
            }
            const i32 defaultIndex = findDefaultTemplate(builtinKindType);
            const bool applyDefault = defaultIndex >= 0 &&
                                      (!isEffect ||
                                       !templates[defaultIndex].effect[0] ||
                                       cstr_equal(templates[defaultIndex].effect.data(), effect));
            if (applyDefault)
            {
                const TemplateSpec &entry = templates[defaultIndex];
                if (entry.hasSyntheticName)
                {
                    syntheticClass = entry.mapClass;
                    hasSyntheticClass = true;
                }
                if (!mergeTemplateHierarchy(json, defaultIndex, rootFields.data(), rootCount,
                                            cssFields.data(), cssCount, styleFields.data(), styleCount,
                                            paramsFields.data(), paramsCount))
                    return false;
            }
            // Custom named Control in "controls" referenced directly via "type": "<ControlName>"
            const i32 namedCtrlIndex = findGeneralTemplate(type);
            if (namedCtrlIndex >= 0)
            {
                if (!mergeTemplateHierarchy(json, namedCtrlIndex, rootFields.data(), rootCount,
                                            cssFields.data(), cssCount, styleFields.data(), styleCount,
                                            paramsFields.data(), paramsCount))
                    return false;
            }
            if (isEffect && effect[0])
            {
                const i32 effectIndex = findEffectTemplate(effect);
                if (effectIndex >= 0)
                {
                    const TemplateSpec &entry = templates[effectIndex];
                    if (entry.hasSyntheticName)
                    {
                        syntheticClass = entry.mapClass;
                        hasSyntheticClass = true;
                    }
                    if (!mergeTemplateHierarchy(json, effectIndex, rootFields.data(), rootCount,
                                                cssFields.data(), cssCount, styleFields.data(), styleCount,
                                                paramsFields.data(), paramsCount))
                        return false;
                }
            }
            MultiArray<char, MAX_CLASS_LIST_TEXT> classNames; // KHONG CO {}
            if (!readFirstStringField(
                    json, itemStart, "class", "className",
                    classNames.data(), static_cast<u32>(classNames.size())))
                classNames[0] = '\0';
            u32 tokenCount = 0;
            u32 pos = 0;
            while (classNames[pos])
            {
                while (classNames[pos] && is_ascii_space(classNames[pos]))
                    ++pos;
                if (!classNames[pos])
                    break;
                const u32 begin = pos;
                while (classNames[pos] && !is_ascii_space(classNames[pos]))
                    ++pos;
                const u32 length = pos - begin;
                if (length >= MAX_TEMPLATE_NAME || tokenCount == MAX_CLASS_TOKENS)
                    return false;
                MultiArray<char, MAX_TEMPLATE_NAME> token; // KHONG CO {}
                for (u32 i = 0; i < length; ++i)
                    token[i] = classNames[begin + i];
                token[length] = '\0';
                ++tokenCount;
                i32 templateIndex = findTypedTemplate(builtinKindType, token.data());
                if (templateIndex < 0)
                    templateIndex = findGeneralTemplate(token.data());
                if (templateIndex >= 0)
                {
                    const TemplateSpec &entry = templates[templateIndex];
                    if (entry.hasSyntheticName)
                    {
                        syntheticClass = entry.mapClass;
                        hasSyntheticClass = true;
                    }
                    if (!mergeTemplateHierarchy(json, templateIndex, rootFields.data(), rootCount,
                                                cssFields.data(), cssCount, styleFields.data(), styleCount,
                                                paramsFields.data(), paramsCount))
                        return false;
                }
            }
            if (!mergeLayer(json, itemStart, itemEnd, rootFields.data(), rootCount,
                            cssFields.data(), cssCount, styleFields.data(), styleCount,
                            paramsFields.data(), paramsCount))
                return false;
            if (!applyGroupInheritedStyles(
                    json, itemStart, itemEnd, rootFields.data(), rootCount,
                    groupInheritance))
                return false;
            const bool hasItemStart = fieldExists(json, itemStart, "start");
            const bool hasItemEnd = fieldExists(json, itemStart, "end");
            const bool useInheritedStart = groupInheritance.hasStart && !hasItemStart;
            const bool useInheritedEnd = groupInheritance.hasEnd && !hasItemEnd;
            FieldSpan inheritedStart{};
            const FieldSpan *startOverride = nullptr;
            if (useInheritedStart)
            {
                inheritedStart.valueStart = groupInheritance.startStart;
                inheritedStart.valueEnd = groupInheritance.startEnd;
                startOverride = &inheritedStart;
            }
            FieldSpan inheritedEnd{};
            const FieldSpan *endOverride = nullptr;
            if (useInheritedEnd)
            {
                inheritedEnd.valueStart = groupInheritance.endStart;
                inheritedEnd.valueEnd = groupInheritance.endEnd;
                endOverride = &inheritedEnd;
            }
            if (!resolveItemOrder(
                    json, rootFields.data(), rootCount, type, projectDurationMs,
                    startOverride, endOverride, startMs, endMs, zIndex))
            {
                invalidTimelineTime = true;
                return false;
            }
            const StyleRuleTargetOffset* matchedStyleRule = (itemMediaType != MediaType::None)
                ? findMatchingStyleRule(itemMediaType, startMs)
                : nullptr;
            if (matchedStyleRule != nullptr && sourceJsonPtr_ != nullptr && sourceJsonLen_ > 0)
            {
                const JsonReader srcJson(sourceJsonPtr_, sourceJsonLen_);
                if (!mergeStyleRule(srcJson, matchedStyleRule->ruleStart, matchedStyleRule->ruleEnd,
                                    rootFields.data(), rootCount,
                                    cssFields.data(), cssCount,
                                    styleFields.data(), styleCount,
                                    paramsFields.data(), paramsCount))
                    return false;
            }
            if (resolveCtrlMediaType(type) == MediaType::Audio)
            {
                zIndex = 0.0;
            }
            else if (groupInheritance.hasGroups && sceneLayout.memberGroupContext != INVALID_U32)
            {
                // Scoped Stacking Context: outermost div's Stage Z (NEVER additive!)
                zIndex = static_cast<double>(groupInheritance.rootZIndex);
            }
            if (!std::isfinite(zIndex))
                zIndex = 0.0;
            zIndex = std::clamp(std::trunc(zIndex), -MAX_SAFE_Z_INDEX, MAX_SAFE_Z_INDEX);
            double opacity = groupInheritance.opacity *
                             sceneOpacity(json, itemStart, itemEnd);
            if (!std::isfinite(opacity))
                opacity = 1.0;
            opacity = std::clamp(opacity, 0.0, 1.0);
            SceneStyleValue transform{};
            SceneStyleValue translate{};
            if (sceneLayout.hasGeometry)
            {
                findSceneStyleProperty<prop::PROP_TRANSFORM>(
                    json, itemStart, itemEnd, transform);
                findSceneStyleProperty<prop::PROP_TRANSLATE>(
                    json, itemStart, itemEnd, translate);
            }
            bool hasClassField = false;
            bool hasIdField = false;
            for (u32 i = 0; i < rootCount; ++i)
                if (keyEquals(json, rootFields[i], "class"))
                    hasClassField = true;
                else if (keyEquals(json, rootFields[i], "id"))
                    hasIdField = true;
            if (!writeChar('{'))
                return false;
            bool wroteField = false;
            if (hasSyntheticClass && !hasClassField)
            {
                if (!writeJsonString("class") || !writeChar(':') ||
                    !writeJsonString(syntheticClass.data()))
                    return false;
                wroteField = true;
            }
            if (sceneLayout.surface && !hasIdField)
            {
                if ((wroteField && !writeChar(',')) ||
                    !writeJsonString("id") || !writeChar(':') ||
                    !writeSurfaceId(json, itemStart))
                    return false;
                wroteField = true;
            }
            if ((wroteField && !writeChar(',')) ||
                !writeJsonString("start") || !writeChar(':') ||
                !writeJsonNumber(startMs) || !writeChar(',') ||
                !writeJsonString("end") || !writeChar(':') ||
                !writeJsonNumber(endMs) || !writeChar(',') ||
                !writeJsonString("durationMs") || !writeChar(':') ||
                !writeJsonNumber(endMs - startMs))
                return false;
            wroteField = true;
            if ((wroteField && !writeChar(',')) || !writeJsonString("z-index") ||
                !writeChar(':') || !writeSignedInteger(static_cast<i64>(zIndex)))
                return false;
            wroteField = true;
            if ((sceneLayout.surface || sceneLayout.forceBackground) &&
                (!writeChar(',') || !writeJsonString("_divSurface") || !writeChar(':') ||
                 !writeSignedInteger(1)))
                return false;
            if (groupInheritance.hasGroups &&
                (!writeChar(',') || !writeJsonString("opacity") ||
                 !writeChar(':') || !writeJsonNumber(opacity)))
                return false;
            if (sceneLayout.hasGeometry)
            {
                const MediaType resolvedT = resolveCtrlMediaType(type);
                const bool isText = (resolvedT == MediaType::Text);
                SceneStyleValue explicitW{}, explicitH{};
                findSceneStyleProperty<prop::PROP_WIDTH>(json, itemStart, itemEnd, explicitW);
                findSceneStyleProperty<prop::PROP_HEIGHT>(json, itemStart, itemEnd, explicitH);
                if (!writeChar(',') ||
                    !writeSceneLayoutFields(sceneLayout, transform, translate,
                                           isText, explicitW.found, explicitH.found))
                    return false;
            }
            for (u32 i = 0; i < rootCount; ++i)
            {
                if (sceneLayout.surface && (keyEquals(json, rootFields[i], "inlines") ||
                                            keyEquals(json, rootFields[i], "effects") ||
                                            keyEquals(json, rootFields[i], "tracks") ||
                                            keyEquals(json, rootFields[i], "curves") ||
                                            keyEquals(json, rootFields[i], "filter") ||
                                            keyEquals(json, rootFields[i], "overflow") ||
                                            keyEquals(json, rootFields[i], "mix-blend-mode") ||
                                            keyEquals(json, rootFields[i], "blend-mode") ||
                                            keyEquals(json, rootFields[i], "blendMode")))
                    continue;
                if (keyEquals(json, rootFields[i], "z-index") ||
                    keyEquals(json, rootFields[i], "start") ||
                    keyEquals(json, rootFields[i], "end") ||
                    keyEquals(json, rootFields[i], "durationMs") ||
                    keyEquals(json, rootFields[i], "_nativeSlot") ||
                    keyEquals(json, rootFields[i], "_topLevelIndex") ||
                    (groupInheritance.hasGroups &&
                     keyEquals(json, rootFields[i], "opacity")) ||
                    (sceneLayout.hasGeometry && sceneLayoutKey(json, rootFields[i])))
                    continue;
                if (wroteField && !writeChar(','))
                    return false;
                if (!writeSpan(json, rootFields[i].keyStart, rootFields[i].keyEnd) ||
                    !writeChar(':'))
                    return false;
                wroteField = true;
                if (keyEquals(json, rootFields[i], "type") &&
                    sceneLayout.forceBackground)
                {
                    if (!writeJsonString("background"))
                        return false;
                }
                else if (keyEquals(json, rootFields[i], "id") &&
                         sceneLayout.surface)
                {
                    if (!writeSurfaceId(json, itemStart))
                        return false;
                }
                else if (rootFields[i].kind != 1)
                {
                    if (!writeSpan(
                            json, rootFields[i].valueStart, rootFields[i].valueEnd))
                        return false;
                }
                else
                {
                    FieldSpan *fields = nullptr;
                    u32 fieldCount = 0;
                    if (keyEquals(json, rootFields[i], "css"))
                    {
                        fields = cssFields.data();
                        fieldCount = cssCount;
                    }
                    else if (keyEquals(json, rootFields[i], "style"))
                    {
                        fields = styleFields.data();
                        fieldCount = styleCount;
                    }
                    else
                    {
                        fields = paramsFields.data();
                        fieldCount = paramsCount;
                    }
                    const bool isStyleMap =
                        keyEquals(json, rootFields[i], "css") ||
                        keyEquals(json, rootFields[i], "style");
                    const SceneLayout emptyLayout{};
                    const InheritMask emptyMask{};
                    const InheritMask &appliedMask = isStyleMap ? groupInheritance.appliedMask : emptyMask;
                    const SceneLayout &targetLayout =
                        isStyleMap ? sceneLayout : emptyLayout;
                    const bool ok = (isStyleMap && groupInheritance.hasGroups)
                                        ? writeObjectFields<true>(json, fields, fieldCount, appliedMask, targetLayout)
                                        : writeObjectFields<false>(json, fields, fieldCount, appliedMask, targetLayout);
                    if (!ok)
                        return false;
                }
            }
            if (wroteField && !writeChar(','))
                return false;
            if (!writeNativeOverrides(
                    json, groupInheritance, sceneLayout,
                    transform, translate, opacity,
                    itemMediaType, startMs))
                return false;
            return writeChar('}');
        }
        static bool outputItemBefore(const OutputItemSpan &left, const OutputItemSpan &right)
        {
            if (left.timelineStart != right.timelineStart)
                return left.timelineStart < right.timelineStart;
            return left.zRank < right.zRank;
        }
        struct alignas(64) CompiledSpan {
            double gx        = 0.0;
            double gy        = 0.0;
            double gw        = 0.0;
            double gh        = 0.0;
            u32   start      = 0u;
            u32   end        = 0u;
            i32   stageRootZ = 0;
            float ownOpacity = 1.0f;
            u16   zRank      = 0u;
            i16   groupId    = -1;
            u8    flags      = 0u; // bit0=audioOrVideo, bit1=hasGeom, bit2=topLeft
            u8    pad_[11]{};

            [[nodiscard]] [[gnu::always_inline]] constexpr i32 order_key() const noexcept {
                return (stageRootZ < -1)
                    ? (-1000000 + static_cast<i32>(zRank))
                    : static_cast<i32>(zRank);
            }
            [[nodiscard]] [[gnu::always_inline]] constexpr bool is_audio_or_video() const noexcept { return (flags & 1u) != 0u; }
            [[nodiscard]] [[gnu::always_inline]] constexpr bool has_top_left_geom() const noexcept { return (flags & 6u) == 6u; }
        };
        static_assert(sizeof(CompiledSpan) == 64, "CompiledSpan must be exactly 1 L1 cacheline (64B)");
        MultiArray<CompiledSpan[], 0> compiledSpans_{};
        MultiArray<char[], 0> sortedScratchJson_{};
        u32 compiledItemCount_ = 0u;
        u32 compiledAudioVideoCount_ = 0u;
        bool emitCompiledItems(
            const JsonReader &json,
            double projectDurationMs,
            u32 &status,
            CompileScratch &scratch)
        {
            auto &outputItems = scratch.outputItems;
            outputLength = 0;
            compiledAudioVideoCount_ = 0u;
            if (!writeChar('['))
            {
                status = PROJECT_COMPILE_OUTPUT_CAPACITY_EXCEEDED;
                return false;
            }
            for (u32 i = 0; i < sceneNodeCount; ++i)
            {
                MultiArray<char, MAX_TEMPLATE_TYPE> type;
                type[0] = '\0';
                MultiArray<char, MAX_TEMPLATE_EFFECT> effect;
                effect[0] = '\0';
                double timelineStart = 0.0;
                double timelineEnd = 0.0;
                double zIndex = 0.0;
                readItemType(json, sceneNodes[i].sourceStart, type.data(), static_cast<u32>(type.size()));
                readItemEffect(json, sceneNodes[i].sourceStart, effect.data(), static_cast<u32>(effect.size()));
                const SceneLayout &sceneLayout = sceneLayouts[i];
                if (sceneLayout.forceBackground)
                {
                    copy_cstr_bounded(type.data(), type.size(), "background");
                }
                const bool isAudioOrVideo = cstr_equal(type.data(), "audio") || cstr_equal(type.data(), "video");
                if (isAudioOrVideo) ++compiledAudioVideoCount_;
                GroupInheritance groupInheritance;
                if (!collectGroupInheritance(
                        json, sceneLayout.groupContext, groupInheritance))
                {
                    status = PROJECT_COMPILE_SCENE_CAPACITY_EXCEEDED;
                    return false;
                }
                if (sceneLayout.memberGroupContext != INVALID_U32 &&
                    sceneLayout.memberGroupContext < sceneGroupContextCount)
                {
                    groupInheritance.rootZIndex = sceneGroupContexts[sceneLayout.memberGroupContext].stageRootZ;
                }
                if (sceneLayout.hasGeometry)
                    groupInheritance.hasGroups = true;
                const u32 itemStart = outputLength;
                bool invalidTimelineTime = false;
                if (!writeMergedItem(
                        json, sceneNodes[i].sourceStart, sceneNodes[i].sourceEnd,
                        type.data(), effect.data(), projectDurationMs, groupInheritance,
                        sceneLayout, timelineStart, timelineEnd, zIndex,
                        invalidTimelineTime))
                {
                    status = invalidTimelineTime
                                 ? PROJECT_COMPILE_INVALID_TIMELINE_TIME
                             : outputLength == PROJECT_COMPILE_OUTPUT_CAPACITY
                                 ? PROJECT_COMPILE_OUTPUT_CAPACITY_EXCEEDED
                                 : PROJECT_COMPILE_FIELD_CAPACITY_EXCEEDED;
                    return false;
                }
                if (!writeChar(','))
                {
                    status = PROJECT_COMPILE_OUTPUT_CAPACITY_EXCEEDED;
                    return false;
                }
                // Single Source of Truth hierarchical paint order: sceneNodes[i] is ALREADY
                // emitted in exact Per-Scope Tree Sort order -> zRank = i (ZERO GROUP_SUB_Z_STEP!)
                const i32 groupId = (sceneLayout.memberGroupContext != INVALID_U32)
                                        ? static_cast<i32>(sceneLayout.memberGroupContext)
                                        : -1;
                const i32 stageRootZ = (sceneLayout.memberGroupContext != INVALID_U32 &&
                                        sceneLayout.memberGroupContext < sceneGroupContextCount)
                                           ? sceneGroupContexts[sceneLayout.memberGroupContext].stageRootZ
                                           : static_cast<i32>(zIndex);
                const float ownOpacity = sceneLayout.surface
                                             ? 1.0f
                                             : static_cast<float>(sceneOpacity(json, sceneNodes[i].sourceStart, sceneNodes[i].sourceEnd));
                const u8 spanFlags =
                    (isAudioOrVideo ? 1u : 0u) |
                    (sceneLayout.hasGeometry ? 2u : 0u) |
                    (sceneLayout.topLeft ? 4u : 0u);
                outputItems[i] = {
                    itemStart, outputLength, timelineStart,
                    sceneLayout.x, sceneLayout.y, sceneLayout.width, sceneLayout.height,
                    i, groupId, stageRootZ,
                    sceneNodes[i].topLevelIndex, ownOpacity,
                    spanFlags,
                    (sceneNodes[i].depth > 0u) || (groupId >= 0 && !sceneLayout.surface)};
            }
            if (sceneNodeCount == 0u)
            {
                if (!writeChar(']'))
                {
                    status = PROJECT_COMPILE_OUTPUT_CAPACITY_EXCEEDED;
                    return false;
                }
                compiledItemCount_ = 0u;
                return true;
            }
            // O(N log N) metadata-only sort (replaces O(N^2) in-place byte-reversal bubble sort!)
            std::sort(outputItems.data(), outputItems.data() + sceneNodeCount, outputItemBefore);

            // Single O(bytes) forward gather + native metadata tag injection + CompiledSpan recording (reused scratch!)
            const u32 worstNeeded = outputLength + sceneNodeCount * 128u + 4u;
            if (worstNeeded > sortedScratchJson_.capacity()) [[unlikely]]
            {
                sortedScratchJson_.ensure_capacity(worstNeeded, '\0');
            }
            compiledItemCount_ = sceneNodeCount;
            if (sceneNodeCount > compiledSpans_.capacity()) [[unlikely]]
            {
                compiledSpans_.ensure_capacity(sceneNodeCount, CompiledSpan{});
            }
            char *const dst = sortedScratchJson_.data();
            const char *const src = outputJson.data();
            u32 dstPos = 0u;
            dst[dstPos++] = '[';
            for (u32 i = 0u; i < sceneNodeCount; ++i)
            {
                const OutputItemSpan &it = outputItems[i];
                const u32 bodyLen = (it.end - 2u) - it.start;
                const u32 spanStart = dstPos;
                std::memcpy(dst + dstPos, src + it.start, bodyLen);
                dstPos += bodyLen;
                const int tagLen = std::snprintf(
                    dst + dstPos, 128u,
                    ",\"_nativeSlot\":%u,\"_topLevelIndex\":%u,\"_isGroupChild\":%u,\"_zRank\":%u,\"_groupId\":%d}",
                    i, it.topLevelIndex, it.isGroupChild ? 1u : 0u, it.zRank, it.groupId);
                if (tagLen <= 0 || static_cast<u32>(tagLen) >= 128u)
                {
                    status = PROJECT_COMPILE_OUTPUT_CAPACITY_EXCEEDED;
                    return false;
                }
                dstPos += static_cast<u32>(tagLen);
                const u32 spanEnd = dstPos;
                dst[dstPos++] = (i + 1u < sceneNodeCount) ? ',' : ']';
                compiledSpans_[i] = CompiledSpan{
                    it.gx, it.gy, it.gw, it.gh,
                    spanStart,
                    spanEnd,
                    it.stageRootZ,
                    it.ownOpacity,
                    static_cast<u16>(it.zRank),
                    static_cast<i16>(it.groupId),
                    it.flags,
                    {}
                };
            }
            if (!ensureOutputCapacity(dstPos + 1u))
            {
                status = PROJECT_COMPILE_OUTPUT_CAPACITY_EXCEEDED;
                return false;
            }
            std::memcpy(outputJson.data(), dst, dstPos);
            outputJson[dstPos] = '\0';
            outputLength = dstPos;
            return true;
        }
        bool countArrayValues(
            const JsonReader &json,
            u32 start,
            u32 end,
            u32 &count)
        {
            if (!json.isArray(start, end))
                return false;
            u32 cursor = start + 1;
            count = 0;
            while (cursor < end)
            {
                u32 valueStart = 0;
                u32 valueEnd = 0;
                if (!json.nextArrayValue(cursor, end, valueStart, valueEnd))
                    break;
                ++count;
            }
            return true;
        }
        template <bool LogicalLeaf>
        bool appendSceneNode(
            const SceneEntry &entry,
            const SceneLayout &layout,
            u32 &leafCount)
        {
            if (sceneNodeCount == PROJECT_COMPILE_MAX_SCENE_LEAVES)
                return false;
            sceneNodes[sceneNodeCount] = {
                entry.start, entry.end, entry.topLevelIndex, sceneNodeCount,
                static_cast<u16>(entry.depth)};
            sceneLayouts[sceneNodeCount] = layout;
            ++sceneNodeCount;
            if constexpr (LogicalLeaf)
                ++leafCount;
            return true;
        }
        bool expandSceneGroups(
            const JsonReader &json,
            u32 timelineStart,
            u32 timelineEnd,
            double stageW,
            double stageH,
            u32 &leafCount,
            CompileScratch &scratch)
        {
            auto &stack = scratch.stack;
            auto &roots = scratch.roots;
            u32 stackSize = 0;
            u32 rootCount = 0;
            sceneNodeCount = 0;
            sceneLeafCount = 0;
            sceneGroupContextCount = 0;
            u32 cursor = timelineStart + 1;
            u32 rawIndex = 0;
            while (cursor < timelineEnd)
            {
                u32 itemStart = 0;
                u32 itemEnd = 0;
                if (!json.nextArrayValue(cursor, timelineEnd, itemStart, itemEnd))
                    break;
                const u32 currentRawIndex = rawIndex++;
                if (json.stringFieldEquals(itemStart, "type", "style"))
                {
                    continue;
                }
                if (rootCount >= roots.capacity()) [[unlikely]]
                    roots.ensure_capacity(rootCount + 1u);
                const u32 topLevelIndex = currentRawIndex;
                const LocalOrderKey orderKey = resolveNodeLocalOrderKey(
                    json, itemStart, itemEnd, static_cast<u16>(rootCount));
                roots[rootCount++] = {
                    itemStart, itemEnd, topLevelIndex, 0, INVALID_U32,
                    0.0, 0.0, stageW, stageH, orderKey, false, false, 0u};
            }
            sceneRootCount = rootCount;
            // Per-Scope Tree Sort at Stage Root: deterministic (localZ, phase, sourceOrder)
            for (u32 i = 1u; i < rootCount; ++i)
            {
                const SceneEntry cur = roots[i];
                u32 j = i;
                while (j > 0u && cur.orderKey < roots[j - 1u].orderKey)
                {
                    roots[j] = roots[j - 1u];
                    --j;
                }
                roots[j] = cur;
            }
            if (rootCount > stack.capacity()) [[unlikely]]
                stack.ensure_capacity(rootCount);
            while (rootCount)
                stack[stackSize++] = roots[--rootCount];

            const auto findPositionedCb = [&](u32 startGc, double &cbX, double &cbY, double &cbW, double &cbH) noexcept {
                u32 gc = startGc;
                while (gc != INVALID_U32 && gc < sceneGroupContextCount)
                {
                    if (sceneGroupContexts[gc].positioned)
                    {
                        cbX = sceneGroupContexts[gc].padX;
                        cbY = sceneGroupContexts[gc].padY;
                        cbW = sceneGroupContexts[gc].padW;
                        cbH = sceneGroupContexts[gc].padH;
                        return;
                    }
                    gc = sceneGroupContexts[gc].parent;
                }
                cbX = 0.0; cbY = 0.0; cbW = stageW; cbH = stageH;
            };

            leafCount = 0;
            while (stackSize)
            {
                const SceneEntry entry = stack[--stackSize];
                if (!json.isObject(entry.start, entry.end))
                    continue;
                scanScenePropsSinglePass<false>(json, entry.start, entry.end, scratch.divBag);
                const DisplayMode nodeDisp = parseDisplayMode(scratch.divBag);
                if (nodeDisp == DisplayMode::None &&
                    !hasAnimatedDisplayOrLayout(json, entry.start, scratch.workBag, true))
                {
                    continue;
                }
                const PosMode nodePos = entry.resolved
                    ? static_cast<PosMode>(entry.posMode)
                    : parsePosMode(scratch.divBag);
                const bool isGroup = json.stringFieldEquals(entry.start, "type", "div");
                if (entry.depth == 0 && !isGroup)
                {
                    SceneLayout layout{};
                    layout.groupContext = entry.groupContext;
                    layout.memberGroupContext = entry.groupContext;
                    const bool needsOutOfFlowCss = (nodePos == PosMode::Fixed || nodePos == PosMode::Absolute) ||
                        scratch.divBag.has(prop::PROP_RIGHT) || scratch.divBag.has(prop::PROP_BOTTOM) ||
                        scratch.divBag.has(prop::PROP_INSET) || scratch.divBag.has(prop::PROP_ASPECT_RATIO) ||
                        scratch.divBag.has(prop::PROP_MIN_WIDTH) || scratch.divBag.has(prop::PROP_MAX_WIDTH) ||
                        scratch.divBag.has(prop::PROP_MIN_HEIGHT) || scratch.divBag.has(prop::PROP_MAX_HEIGHT) ||
                        (scratch.divBag.has(prop::PROP_BOX_SIZING) &&
                         span_equals_icase_n(trim_span(scratch.divBag.span(prop::PROP_BOX_SIZING)), "content-box", 11u));
                    if (needsOutOfFlowCss)
                    {
                        ChildBoxSpec sp{};
                        sp.isText = json.stringFieldEquals(entry.start, "type", "text");
                        if (sp.isText)
                            estimateTextDimensions(json, entry.start, entry.end, stageW, sp.intrW, sp.intrH);
                        else
                        {
                            sp.intrW = stageW;
                            sp.intrH = stageH;
                        }
                        resolveBagBoxGeometry(scratch.divBag, stageW, stageH, stageW, stageH, sp.intrW, sp.intrH, sp, false);
                        double gx = 0.0, gy = 0.0, gw = sp.intrW, gh = sp.intrH;
                        resolveOutOfFlowBox(sp, 0.0, 0.0, stageW, stageH, 0.5 * stageW - 0.5 * gw, 0.5 * stageH - 0.5 * gh, gx, gy, gw, gh);
                        resolveRelativeOffset(sp, gx, gy);
                        layout.x = gx; layout.y = gy; layout.width = gw; layout.height = gh;
                        layout.hasGeometry = true;
                        layout.topLeft = (nodePos == PosMode::Fixed || nodePos == PosMode::Absolute) || sp.insetSet[0] || sp.insetSet[1] || sp.insetSet[2] || sp.insetSet[3];
                    }
                    if (!appendSceneNode<true>(entry, layout, leafCount))
                        return false;
                    continue;
                }
                u32 childrenStart = 0;
                u32 childrenEnd = 0;
                // Hop dong duy nhat: chi dung "inlines" cho container div (dong bo voi Text & Effect).
                const bool hasChildren =
                    json.field(entry.start, "inlines", childrenStart, childrenEnd) &&
                    json.isArray(childrenStart, childrenEnd);
                SceneLayout box{};
                if (entry.depth == 0u && (nodePos == PosMode::Fixed || nodePos == PosMode::Absolute || scratch.divBag.has(prop::PROP_RIGHT) ||
                                          scratch.divBag.has(prop::PROP_BOTTOM) || scratch.divBag.has(prop::PROP_INSET)))
                {
                    ChildBoxSpec sp{};
                    sp.intrW = stageW; sp.intrH = stageH;
                    resolveBagBoxGeometry(scratch.divBag, stageW, stageH, stageW, stageH, stageW, stageH, sp, false);
                    double gx = 0.0, gy = 0.0, gw = stageW, gh = stageH;
                    resolveOutOfFlowBox(sp, 0.0, 0.0, stageW, stageH, 0.0, 0.0, gx, gy, gw, gh);
                    box = {gx, gy, gw, gh, entry.groupContext, entry.groupContext, true, false, false, true};
                }
                else
                {
                    if (!sceneGeometry(json, entry.start, entry.end, entry, stageW, stageH, box))
                        return false;
                    if (!entry.resolved && nodePos == PosMode::Relative)
                    {
                        ChildBoxSpec relSp{};
                        resolveBagBoxGeometry(scratch.divBag, stageW, stageH, stageW, stageH, box.width, box.height, relSp, false);
                        resolveRelativeOffset(relSp, box.x, box.y);
                        applyBoxConstraints(relSp.minW, relSp.maxW, relSp.minH, relSp.maxH, relSp.aspectRatio,
                                            scratch.divBag.has(prop::PROP_WIDTH), scratch.divBag.has(prop::PROP_HEIGHT),
                                            box.width, box.height);
                    }
                }
                if (!isGroup || !hasChildren)
                {
                    box.forceBackground = isGroup;
                    if (nodePos == PosMode::Fixed && entry.depth > 0u)
                    {
                        // Anchor fixed element to stage [0,0,stageW,stageH] outside parent FBO/clip while preserving groupContext inheritance
                        box.memberGroupContext = INVALID_U32;
                        box.topLeft = true;
                    }
                    if (!appendSceneNode<true>(entry, box, leafCount))
                        return false;
                    continue;
                }
                if (entry.resolved && entry.centerAnchored)
                {
                    double anchorX = 0.5, anchorY = 0.5, txPx = 0.0, tyPx = 0.0;
                    if (scratch.divBag.has(prop::PROP_TRANSLATE))
                        parse_css_translate_property(scratch.divBag.span(prop::PROP_TRANSLATE), anchorX, anchorY, &txPx, &tyPx, stageW, stageH);
                    if (scratch.divBag.has(prop::PROP_TRANSFORM))
                        parse_css_transform_translate(scratch.divBag.span(prop::PROP_TRANSFORM), anchorX, anchorY, &txPx, &tyPx, stageW, stageH);
                    box.x = box.x - anchorX * box.width + txPx;
                    box.y = box.y - anchorY * box.height + tyPx;
                }

                // Resolve padding via unified cascade helper before storing padding box on SceneGroupContext
                double padding[4]{};
                bool padAuto[4]{}, padSet[4]{};
                resolveCssEdges<prop::PROP_PADDING, prop::PROP_PADDING_TOP, prop::PROP_PADDING_RIGHT,
                                prop::PROP_PADDING_BOTTOM, prop::PROP_PADDING_LEFT, true, true>(
                    scratch.divBag, box.width, box.height, stageW, stageH, padding, padAuto, padSet);
                const double divBw = scratch.divBag.has(prop::PROP_BORDER_WIDTH)
                    ? std::max(0.0, scratch.divBag.lead_num(prop::PROP_BORDER_WIDTH, 0.0)) : 0.0;

                const u32 groupContext = sceneGroupContextCount++;
                if (sceneGroupContextCount > sceneGroupContexts.capacity()) [[unlikely]]
                    sceneGroupContexts.ensure_capacity(sceneGroupContextCount, SceneGroupContext{});

                SceneGroupContext gctx{};
                gctx.sourceStart   = entry.start;
                gctx.sourceEnd     = entry.end;
                gctx.parent        = (nodePos == PosMode::Fixed) ? INVALID_U32 : entry.groupContext;
                gctx.topLevelIndex = entry.topLevelIndex;
                gctx.depth         = entry.depth + 1u;
                gctx.localZIndex   = entry.orderKey.zIndex;
                gctx.stageRootZ    = (gctx.parent == INVALID_U32)
                                         ? entry.orderKey.zIndex
                                         : sceneGroupContexts[gctx.parent].stageRootZ;
                gctx.localX        = static_cast<float>(box.x);
                gctx.localY        = static_cast<float>(box.y);
                gctx.localW        = static_cast<float>(box.width);
                gctx.localH        = static_cast<float>(box.height);
                gctx.padX          = static_cast<float>(box.x + divBw);
                gctx.padY          = static_cast<float>(box.y + divBw);
                gctx.padW          = static_cast<float>(std::max(0.0, box.width - divBw * 2.0));
                gctx.padH          = static_cast<float>(std::max(0.0, box.height - divBw * 2.0));
                gctx.positioned    = (nodePos != PosMode::Static);
                gctx.baseOpacity   = static_cast<float>(sceneOpacity(json, entry.start, entry.end));
                if (gctx.baseOpacity < 0.9999f)
                    gctx.isoFlags |= GRP_ISO_OPACITY_LT_1;

                if (scratch.divBag.has(prop::PROP_BLEND_MODE))
                {
                    gctx.blendMode = parse_blend(scratch.divBag.cstr(prop::PROP_BLEND_MODE));
                    if (gctx.blendMode != 0u)
                        gctx.isoFlags |= GRP_ISO_NON_NORMAL_BLD;
                }

                bool hasOverflowClip = false;
                if (scratch.divBag.has(prop::PROP_OVERFLOW))
                {
                    const StringSpan ov = trim_span(scratch.divBag.span(prop::PROP_OVERFLOW));
                    hasOverflowClip = span_equals_icase_n(ov, "hidden", 6u) || span_equals_icase_n(ov, "clip", 4u);
                }
                if (scratch.divBag.has(prop::PROP_BORDER_RADIUS))
                {
                    const StringSpan brSp = trim_span(scratch.divBag.span(prop::PROP_BORDER_RADIUS));
                    if (span_equals_icase_n(brSp, "50%", 3u) || span_equals_icase_n(brSp, "50% 50%", 7u))
                    {
                        gctx.borderRadiusPx = 0.5f * std::min(gctx.localW, gctx.localH);
                        gctx.clipShape = hasOverflowClip ? GroupClipShape::Circle : GroupClipShape::None;
                    }
                    else
                    {
                        double br = 0.0;
                        (void)resolveStageLen(brSp, std::min(box.width, box.height), stageW, stageH, 0.0, br);
                        gctx.borderRadiusPx = static_cast<float>(std::max(0.0, br));
                        if (hasOverflowClip)
                            gctx.clipShape = (gctx.borderRadiusPx > 0.5f) ? GroupClipShape::RoundedRect : GroupClipShape::Rect;
                    }
                }
                else if (hasOverflowClip)
                {
                    gctx.clipShape = GroupClipShape::Rect;
                }
                if (hasOverflowClip)
                {
                    gctx.isoFlags |= GRP_ISO_HAS_CLIP;
                    gctx.extraFlags |= GRP_EX_OVERFLOW_HIDDEN;
                }

                // Div-attached effects & CSS filter: [...]
                u32 divFxS = 0u, divFxE = 0u;
                if (json.field(entry.start, "effects", divFxS, divFxE) && json.isArray(divFxS, divFxE))
                {
                    u32 divFxCnt = 0u;
                    if (countArrayValues(json, divFxS, divFxE, divFxCnt) && divFxCnt > 0u)
                        gctx.isoFlags |= GRP_ISO_HAS_FX;
                }
                if (scratch.divBag.has(prop::PROP_FILTER))
                    gctx.isoFlags |= GRP_ISO_HAS_FX;

                // Div-level static/dynamic transform (tracks / spin / rotate / scale / transform)
                u32 divTrS = 0u, divTrE = 0u;
                double divSpin = 0.0;
                const bool hasDivKf = json.field(entry.start, "tracks", divTrS, divTrE) && json.isObject(divTrS, divTrE);
                const bool hasDivSpin = json.numberField(entry.start, "spin", divSpin) && std::isfinite(divSpin) && divSpin != 0.0;
                if (hasDivKf || hasDivSpin)
                {
                    gctx.isoFlags |= GRP_ISO_DYNAMIC_XFORM;
                }
                else
                {
                    const bool hasR = scratch.divBag.has(prop::PROP_ROTATE);
                    const bool hasS = scratch.divBag.has(prop::PROP_SCALE);
                    const char *xfS = scratch.divBag.cstr(prop::PROP_TRANSFORM);
                    if (hasR || hasS || (xfS[0] && (std::strstr(xfS, "rotate") != nullptr || std::strstr(xfS, "scale") != nullptr)))
                        gctx.extraFlags |= GRP_EX_HAS_STATIC_XFORM;
                }

                const bool hasPaint = scratch.divBag.has(prop::PROP_BACKGROUND) ||
                                      scratch.divBag.has(prop::PROP_BACKGROUND_COLOR) ||
                                      scratch.divBag.has(prop::PROP_BORDER) ||
                                      scratch.divBag.has(prop::PROP_BORDER_WIDTH) ||
                                      scratch.divBag.has(prop::PROP_BORDER_COLOR) ||
                                      scratch.divBag.has(prop::PROP_BOX_SHADOW);
                if (hasPaint)
                    gctx.extraFlags |= GRP_EX_HAS_PAINT_SURF;

                const bool isFlex = (nodeDisp == DisplayMode::Flex);
                const bool isGrid = (nodeDisp == DisplayMode::Grid);
                const bool isCssBlock = (nodeDisp == DisplayMode::Block);
                if ((isFlex || isGrid || isCssBlock) &&
                    hasAnimatedDisplayOrLayout(json, entry.start, scratch.workBag, false))
                {
                    gctx.extraFlags |= timeline::GRP_EX_DYN_LAYOUT;
                }

                sceneGroupContexts[groupContext] = gctx;

                if (hasPaint)
                {
                    SceneLayout surfaceLayout = box;
                    surfaceLayout.groupContext = entry.groupContext;       // Inheritance parent (no double opacity!)
                    surfaceLayout.memberGroupContext = groupContext;       // Owned inside THIS div (phase = 0)
                    surfaceLayout.hasGeometry = true;
                    surfaceLayout.forceBackground = true;
                    surfaceLayout.surface = true;
                    surfaceLayout.topLeft = true;
                    if (!appendSceneNode<false>(entry, surfaceLayout, leafCount))
                        return false;
                }

                const double contentX = box.x + padding[3] + divBw;
                const double contentY = box.y + padding[0] + divBw;
                const double contentW = std::max(0.0, box.width - padding[1] - padding[3] - divBw * 2.0);
                const double contentH = std::max(0.0, box.height - padding[0] - padding[2] - divBw * 2.0);

                // Resolve gap shorthand ("<row-gap> [<column-gap>]") + longhand overrides
                double gapX = 0.0, gapY = 0.0;
                u16 gapPrec = 0u;
                if (scratch.divBag.has(prop::PROP_GAP))
                {
                    gapPrec = scratch.divBag.precedence(prop::PROP_GAP);
                    const StringSpan gs = trim_span(scratch.divBag.span(prop::PROP_GAP));
                    u32 spPos = 0u;
                    while (spPos < gs.length && !is_ascii_space(gs.data[spPos])) ++spPos;
                    const StringSpan g0{gs.data, spPos};
                    (void)resolveStageLen(g0, contentH, stageW, stageH, 0.0, gapY);
                    if (spPos < gs.length)
                    {
                        const StringSpan g1 = trim_span(StringSpan{gs.data + spPos, gs.length - spPos});
                        (void)resolveStageLen(g1, contentW, stageW, stageH, 0.0, gapX);
                    }
                    else
                    {
                        gapX = gapY;
                    }
                }
                if (scratch.divBag.has(prop::PROP_COLUMN_GAP) && scratch.divBag.precedence(prop::PROP_COLUMN_GAP) >= gapPrec)
                    (void)resolveStageLen(scratch.divBag.span(prop::PROP_COLUMN_GAP), contentW, stageW, stageH, gapX, gapX);
                if (scratch.divBag.has(prop::PROP_ROW_GAP) && scratch.divBag.precedence(prop::PROP_ROW_GAP) >= gapPrec)
                    (void)resolveStageLen(scratch.divBag.span(prop::PROP_ROW_GAP), contentH, stageW, stageH, gapY, gapY);
                gapX = std::max(0.0, gapX);
                gapY = std::max(0.0, gapY);

                bool flexDirCol = false, flexDirRev = false;
                u8 flexWrapDummy = 0u;
                if (isFlex) parseFlexFlowAxes(scratch.divBag, flexDirCol, flexDirRev, flexWrapDummy);
                const bool flexIsCol = isFlex && flexDirCol;

                u32 childCount = 0u;
                u32 inFlowCount = 0u;
                u32 oofCount = 0u;
                auto &children = scratch.children;
                MultiArray<u32, 16, 2> iterStack{};
                u32 iterTop = 0u;
                iterStack[iterTop][0] = childrenStart + 1u;
                iterStack[iterTop][1] = childrenEnd;
                ++iterTop;
                while (iterTop > 0u)
                {
                    auto &topF = iterStack[iterTop - 1u];
                    u32 childStart = 0u, childEnd = 0u;
                    if (!json.nextArrayValue(topF[0], topF[1], childStart, childEnd))
                    {
                        --iterTop;
                        continue;
                    }
                    if (!json.isObject(childStart, childEnd) || json.stringFieldEquals(childStart, "type", "style"))
                        continue;
                    scanScenePropsSinglePass<false>(json, childStart, childEnd, scratch.workBag);
                    const DisplayMode childDisp = parseDisplayMode(scratch.workBag);
                    if (childDisp == DisplayMode::None)
                    {
                        prop::Bag tmpKfBag;
                        if (!hasAnimatedDisplayOrLayout(json, childStart, tmpKfBag, true))
                            continue; // Prune static display:none child + subtree
                    }
                    // CSS Display Level 3 `display: contents`: box disappears, inlines participate directly in parent layout!
                    if (childDisp == DisplayMode::Contents && iterTop < 16u)
                    {
                        u32 subS = 0u, subE = 0u;
                        if (json.field(childStart, "inlines", subS, subE) && json.isArray(subS, subE))
                        {
                            iterStack[iterTop][0] = subS + 1u;
                            iterStack[iterTop][1] = subE;
                            ++iterTop;
                            continue;
                        }
                    }
                    if (childCount >= children.capacity()) [[unlikely]]
                        children.ensure_capacity(childCount + 1u);
                    const LocalOrderKey childKey = resolveNodeLocalOrderKey(
                        json, childStart, childEnd, static_cast<u16>(childCount));
                    if (childKey.phase == 2u)
                        sceneGroupContexts[groupContext].isoFlags |= GRP_ISO_HAS_INNER_FX;

                    const u32 cIdx = childCount++;
                    children[cIdx] = {
                        childStart, childEnd, entry.topLevelIndex, entry.depth + 1u,
                        groupContext, contentX, contentY, contentW, contentH, childKey, true, false, 0u};

                    if (childKey.phase == 2u)
                    {
                        children[cIdx].x = contentX;
                        children[cIdx].y = contentY;
                        children[cIdx].width = contentW;
                        children[cIdx].height = contentH;
                        continue;
                    }

                    ChildBoxSpec spec{};
                    spec.childIndex = cIdx;
                    spec.isText = json.stringFieldEquals(childStart, "type", "text");
                    double defW = contentW, defH = contentH;
                    if (spec.isText)
                        estimateTextDimensions(json, childStart, childEnd, stageW, spec.intrW, spec.intrH);
                    else
                    {
                        spec.intrW = isFlex ? (flexIsCol ? contentW : 0.0) : (isGrid ? 0.0 : contentW);
                        spec.intrH = isFlex ? (flexIsCol ? 0.0 : contentH) : (isGrid ? 0.0 : contentH);
                    }
                    resolveBagBoxGeometry(scratch.workBag, contentW, contentH, stageW, stageH, defW, defH, spec, true);
                    if (isFlex && flexIsCol && scratch.workBag.has(prop::PROP_FLEX_BASIS) && !spec.basisAuto)
                    {
                        (void)resolveStageLen(scratch.workBag.span(prop::PROP_FLEX_BASIS), contentH, stageW, stageH, spec.basis, spec.basis);
                        spec.basis = std::max(0.0, spec.basis);
                    }
                    children[cIdx].posMode = spec.posMode;

                    if (spec.outOfFlow)
                    {
                        ++oofCount;
                    }
                    else
                    {
                        if ((isFlex || isGrid || isCssBlock) &&
                            ((gctx.extraFlags & timeline::GRP_EX_DYN_LAYOUT) == 0u))
                        {
                            prop::Bag tmpDynBag;
                            if (hasAnimatedDisplayOrLayout(json, childStart, tmpDynBag, false))
                                sceneGroupContexts[groupContext].extraFlags |= timeline::GRP_EX_DYN_LAYOUT;
                        }
                        if (inFlowCount + 1u > scratch.childSpecs.cap_) [[unlikely]]
                            scratch.childSpecs.ensure_capacity(inFlowCount + 1u, ChildBoxSpec{});
                        scratch.childSpecs[inFlowCount++] = spec;
                    }
                }

                // Collect out-of-flow specs contiguously after [0 .. inFlowCount - 1]
                if (oofCount > 0u)
                {
                    scratch.childSpecs.ensure_capacity(inFlowCount + oofCount, ChildBoxSpec{});
                    for (u32 cIdx = 0u; cIdx < childCount; ++cIdx)
                    {
                        const u8 pm = children[cIdx].posMode;
                        if (pm != static_cast<u8>(PosMode::Absolute) && pm != static_cast<u8>(PosMode::Fixed))
                            continue;
                        const SceneEntry &ce = children[cIdx];
                        scanScenePropsSinglePass<false>(json, ce.start, ce.end, scratch.workBag);
                        double cbX = 0.0, cbY = 0.0, cbW = stageW, cbH = stageH;
                        if (pm == static_cast<u8>(PosMode::Absolute))
                        {
                            findPositionedCb(groupContext, cbX, cbY, cbW, cbH);
                        }
                        ChildBoxSpec osp{};
                        osp.childIndex = cIdx;
                        osp.isText = json.stringFieldEquals(ce.start, "type", "text");
                        if (osp.isText)
                            estimateTextDimensions(json, ce.start, ce.end, stageW, osp.intrW, osp.intrH);
                        else
                        {
                            osp.intrW = cbW * 0.5;
                            osp.intrH = cbH * 0.5;
                        }
                        resolveBagBoxGeometry(scratch.workBag, cbW, cbH, stageW, stageH, osp.intrW, osp.intrH, osp, true);
                        double ox = 0.0, oy = 0.0, ow = osp.intrW, oh = osp.intrH;
                        resolveOutOfFlowBox(osp, cbX, cbY, cbW, cbH, contentX + osp.margin[3], contentY + osp.margin[0], ox, oy, ow, oh);
                        children[cIdx].x = ox;
                        children[cIdx].y = oy;
                        children[cIdx].width = ow;
                        children[cIdx].height = oh;
                        children[cIdx].centerAnchored = false;
                    }
                }

                if (isFlex)
                {
                    solveFlexLayout(scratch.divBag, contentX, contentY, contentW, contentH,
                                    stageW, stageH, gapX, gapY, inFlowCount, children.data(), scratch);
                }
                else if (isGrid)
                {
                    solveGridLayout(json, scratch.divBag, contentX, contentY, contentW, contentH,
                                    stageW, stageH, gapX, gapY, inFlowCount, children.data(), scratch);
                }
                else if (isCssBlock)
                {
                    double blockY = contentY;
                    for (u32 i = 0u; i < inFlowCount; ++i)
                    {
                        const ChildBoxSpec &sp = scratch.childSpecs[i];
                        double cw = sp.hasW ? sp.explicitW : (sp.isText ? sp.intrW : std::max(0.0, contentW - sp.margin[3] - sp.margin[1]));
                        double ch = sp.hasH ? sp.explicitH : (sp.isText ? sp.intrH : 0.0);
                        applyBoxConstraints(sp.minW, sp.maxW, sp.minH, sp.maxH, sp.aspectRatio, sp.hasW, sp.hasH, cw, ch);
                        double cx = box::solve_axis_margin_auto(
                                        contentX, contentW, cw,
                                        sp.margin[3], sp.margin[1],
                                        sp.marginAuto[3], sp.marginAuto[1]).pos;
                        double cy = blockY + sp.margin[0];
                        resolveRelativeOffset(sp, cx, cy);
                        SceneEntry &ce = children[sp.childIndex];
                        ce.x = cx; ce.y = cy; ce.width = cw; ce.height = ch;
                        ce.centerAnchored = false;
                        blockY += sp.margin[0] + ch + sp.margin[2] + gapY;
                    }
                }
                else
                {
                    // Default div: preserve 100% center-anchored semantics when no auto margin;
                    // apply Axiom A1/A2 branchless margin & margin: auto inside div for ALL types!
                    for (u32 i = 0u; i < inFlowCount; ++i)
                    {
                        const ChildBoxSpec &sp = scratch.childSpecs[i];
                        SceneEntry &ce = children[sp.childIndex];
                        double cw = sp.hasW ? sp.explicitW : (sp.isText ? sp.intrW : std::max(0.0, contentW - sp.margin[3] - sp.margin[1]));
                        double ch = sp.hasH ? sp.explicitH : (sp.isText ? sp.intrH : std::max(0.0, contentH - sp.margin[0] - sp.margin[2]));
                        applyBoxConstraints(sp.minW, sp.maxW, sp.minH, sp.maxH, sp.aspectRatio, sp.hasW, sp.hasH, cw, ch);
                        ce.width = cw;
                        ce.height = ch;
                        const bool hasAutoX = sp.marginAuto[3] || sp.marginAuto[1];
                        const bool hasAutoY = sp.marginAuto[0] || sp.marginAuto[2];
                        if (hasAutoX || hasAutoY)
                        {
                            double cx = hasAutoX
                                ? box::solve_axis_margin_auto(contentX, contentW, cw, sp.margin[3], sp.margin[1], sp.marginAuto[3], sp.marginAuto[1]).pos
                                : (contentX + ((sp.insetSet[3] && !sp.insetAuto[3]) ? sp.inset[3] : 0.0) + sp.margin[3]);
                            double cy = hasAutoY
                                ? box::solve_axis_margin_auto(contentY, contentH, ch, sp.margin[0], sp.margin[2], sp.marginAuto[0], sp.marginAuto[2]).pos
                                : (contentY + ((sp.insetSet[0] && !sp.insetAuto[0]) ? sp.inset[0] : 0.0) + sp.margin[0]);
                            resolveRelativeOffset(sp, cx, cy);
                            ce.x = cx;
                            ce.y = cy;
                            ce.centerAnchored = false;
                        }
                        else
                        {
                            const double posX = (sp.insetSet[3] && !sp.insetAuto[3]) ? sp.inset[3] : (0.5 * contentW);
                            const double posY = (sp.insetSet[0] && !sp.insetAuto[0]) ? sp.inset[0] : (0.5 * contentH);
                            ce.x = contentX + posX + sp.margin[3] - sp.margin[1];
                            ce.y = contentY + posY + sp.margin[0] - sp.margin[2];
                            resolveRelativeOffset(sp, ce.x, ce.y);
                            ce.centerAnchored = true;
                        }
                    }
                }

                // Per-Scope Tree Sort inside this div: deterministic (localZ, phase, sourceOrder)
                for (u32 i = 1u; i < childCount; ++i)
                {
                    const SceneEntry cur = children[i];
                    u32 j = i;
                    while (j > 0u && cur.orderKey < children[j - 1u].orderKey)
                    {
                        children[j] = children[j - 1u];
                        --j;
                    }
                    children[j] = cur;
                }
                if (stackSize + childCount > stack.capacity()) [[unlikely]]
                    stack.ensure_capacity(stackSize + childCount);
                while (childCount)
                {
                    stack[stackSize++] = children[--childCount];
                }
            }
            sceneLeafCount = leafCount;
            return true;
        }
        static bool parseCssNumber(const char *first, const char *last, double &result)
        {
            while (first < last && is_ascii_space(*first))
                ++first;
            while (last > first && is_ascii_space(last[-1]))
                --last;
            if (first == last)
                return false;
            MultiArray<char, MAX_TEMPLATE_NAME> text;
            const u32 length = static_cast<u32>(last - first);
            if (length >= text.size())
                return false;
            for (u32 i = 0; i < length; ++i)
                text[i] = first[i];
            text[length] = '\0';
            char *end = nullptr;
            result = std::strtod(text.data(), &end);
            while (end && *end && is_ascii_space(*end))
                ++end;
            return end && end != text.data() && !*end && std::isfinite(result);
        }
        // Authoring values are normalized once, before configuring audio slots.
        static bool readAudioVolumeValue(const JsonReader& json, u32 start, u32 end, double& value)
        {
            if (json.valueIsPercent(start, end))
            {
                if (!json.timeValue(start, end, value)) return false;
                value /= DEFAULT_DURATION_1H_MS;
                return std::isfinite(value);
            }
            return json.valueNumber(start, end, value) && std::isfinite(value);
        }
        static void parseInlineVolumeDeclaration(
            const char *text,
            u32 start,
            u32 end,
            bool &found,
            bool &valid,
            double &value)
        {
            u32 colon = start;
            while (colon < end && text[colon] != ':')
                ++colon;
            if (colon == end)
                return;
            u32 keyStart = start;
            u32 keyEnd = colon;
            while (keyStart < keyEnd && is_ascii_space(text[keyStart]))
                ++keyStart;
            while (keyEnd > keyStart && is_ascii_space(text[keyEnd - 1]))
                --keyEnd;
            constexpr const char *property = "--volume";
            constexpr u32 propertyLength = 8u;
            if (keyEnd - keyStart != propertyLength)
                return;
            for (u32 i = 0; i < propertyLength; ++i)
                if (text[keyStart + i] != property[i])
                    return;
            found = true;
            u32 valueEnd = end;
            while (valueEnd > colon + 1 && is_ascii_space(text[valueEnd - 1])) --valueEnd;
            const bool percent = valueEnd > colon + 1 && text[valueEnd - 1] == '%';
            valid = parseCssNumber(text + colon + 1, text + valueEnd - (percent ? 1u : 0u), value);
            if (percent && valid) value *= 0.01;
        }
        static bool readInlineVolume(
            const JsonReader &json,
            u32 valueStart,
            u32 valueEnd,
            bool &found,
            bool &valid,
            double &value)
        {
            MultiArray<char, MAX_INLINE_VOLUME_TEXT> text;
            if (!json.readStringValue(valueStart, valueEnd, text.data(), static_cast<u32>(text.size())))
                return false;
            u32 declarationStart = 0;
            u32 depth = 0;
            char quote = '\0';
            for (u32 i = 0;; ++i)
            {
                const char ch = text[i];
                if (!ch || (ch == ';' && !depth && !quote))
                {
                    parseInlineVolumeDeclaration(
                        text.data(), declarationStart, i, found, valid, value);
                    declarationStart = i + 1;
                    if (!ch)
                        break;
                    continue;
                }
                if (quote)
                {
                    if (ch == quote)
                        quote = '\0';
                }
                else if (ch == '\'' || ch == '"')
                {
                    quote = ch;
                }
                else if (ch == '(')
                {
                    ++depth;
                }
                else if (ch == ')' && depth)
                {
                    --depth;
                }
            }
            return true;
        }
        static bool readStyleVolume(
            const JsonReader &json,
            u32 objectStart,
            const char *styleField,
            bool &found,
            bool &valid,
            double &value)
        {
            u32 styleStart = 0;
            u32 styleEnd = 0;
            if (!json.field(objectStart, styleField, styleStart, styleEnd))
                return true;
            if (json.isObject(styleStart, styleEnd))
            {
                u32 volumeStart = 0;
                u32 volumeEnd = 0;
                if (!json.field(styleStart, "--volume", volumeStart, volumeEnd) &&
                    !json.field(styleStart, "volume", volumeStart, volumeEnd) &&
                    !json.field(styleStart, "volunm", volumeStart, volumeEnd))
                    return true;
                found = true;
                valid = readAudioVolumeValue(json, volumeStart, volumeEnd, value);
                return true;
            }
            return readInlineVolume(json, styleStart, styleEnd, found, valid, value);
        }
        static bool readKeyframeVolume(
            const JsonReader &json,
            u32 keyframeStart,
            bool &hasVolume,
            double &volume)
        {
            hasVolume = false;
            bool valid = true;
            if (!readStyleVolume(
                    json, keyframeStart, "css", hasVolume, valid, volume))
                return false;
            if (!readStyleVolume(
                    json, keyframeStart, "style", hasVolume, valid, volume))
                return false;
            u32 rootVolumeStart = 0;
            u32 rootVolumeEnd = 0;
            if (json.field(
                    keyframeStart, "volume", rootVolumeStart, rootVolumeEnd) ||
                json.field(
                    keyframeStart, "volunm", rootVolumeStart, rootVolumeEnd) ||
                json.field(
                    keyframeStart, "vol", rootVolumeStart, rootVolumeEnd) ||
                json.field(
                    keyframeStart, "level", rootVolumeStart, rootVolumeEnd) ||
                json.field(keyframeStart, "gain", rootVolumeStart, rootVolumeEnd) ||
                json.field(keyframeStart, "value", rootVolumeStart, rootVolumeEnd) ||
                json.field(keyframeStart, "val", rootVolumeStart, rootVolumeEnd) ||
                json.field(keyframeStart, "v", rootVolumeStart, rootVolumeEnd))
            {
                hasVolume = true;
                valid = readAudioVolumeValue(json, rootVolumeStart, rootVolumeEnd, volume);
            }
            if (hasVolume && valid) volume = std::clamp(volume, 0.0, MAX_AUDIO_VOLUME);
            return !hasVolume || valid;
        }
        static bool readAudioTracks(
            const JsonReader &json,
            u32 itemStart,
            double durationMs,
            const CurveTable &parentCurves,
            CompiledAudioTrackSetup &setup)
        {
            u32 tracksStart = 0u, tracksEnd = 0u;
            if (!json.field(itemStart, "tracks", tracksStart, tracksEnd) ||
                !json.isObject(tracksStart, tracksEnd))
                return true;
            u32 volArrS = 0u, volArrE = 0u;
            if (!json.field(tracksStart, "volume", volArrS, volArrE) ||
                !json.isArray(volArrS, volArrE))
                return true;

            KfArena& kfArena = audio_kf_arena();
            CurveTable itemCurves(&parentCurves);
            (void)itemCurves.load(json, itemStart, kfArena);

            MultiArray<ParsedTrackPointMeta, MAX_AUDIO_VOL_KF> metas{};
            MultiArray<u32, MAX_AUDIO_VOL_KF> segCurves{};
            u32 ptCount = 0u;
            u32 cursor = jsonContainerBodyStart(json, volArrS, volArrE);
            u32 ptS = 0u, ptE = 0u;
            while (ptCount < MAX_AUDIO_VOL_KF && json.nextArrayValue(cursor, volArrE, ptS, ptE))
            {
                if (!parseStrictTrackPoint(json, ptS, ptE, ptCount, durationMs, false, itemCurves, kfArena, metas[ptCount]))
                    return false;
                ++ptCount;
            }
            if (ptCount == 0u) return true;

            sortAndResolveTrackSegments(metas.data(), ptCount, kfArena, segCurves.data());
            for (u32 i = 0u; i < ptCount; ++i)
            {
                double volume = 1.0;
                if (!readAudioVolumeValue(json, metas[i].valueStart, metas[i].valueEnd, volume))
                    return false;
                volume = std::clamp(volume, 0.0, MAX_AUDIO_VOLUME);
                setup.keyframes[i] = { metas[i].offsetMs, static_cast<float>(volume) };
                setup.curves[i]    = segCurves[i];
            }
            setup.keyframeCount = ptCount;
            return true;
        }
        static bool readOptionalNumber(
            const JsonReader &json,
            u32 objectStart,
            const char *field,
            double defaultValue,
            double &value)
        {
            u32 valueStart = 0;
            u32 valueEnd = 0;
            if (!json.field(objectStart, field, valueStart, valueEnd))
            {
                value = defaultValue;
                return true;
            }
            return json.valueNumber(valueStart, valueEnd, value) &&
                   std::isfinite(value);
        }
        static bool collectAudioTrackSetup(
            const JsonReader &json,
            u32 itemStart,
            u32 slot,
            const CurveTable &parentCurves,
            CompiledAudioTrackSetup &setup)
        {
            const bool isAudio = json.stringFieldEquals(itemStart, "type", "audio");
            setup.slot = slot;
            setup.type = isAudio ? MediaType::Audio : MediaType::Video;
            setup.keyframeCount = 0u;
            double startMs = 0.0;
            double endMs = 0.0;
            double durationMs = 0.0;
            double volume = 1.0;
            double trim = 0.0;
            if (!json.numberField(itemStart, "start", startMs) ||
                !json.numberField(itemStart, "end", endMs) ||
                !readOptionalNumber(json, itemStart, "durationMs", std::max(0.0, endMs - startMs), durationMs) ||
                !readOptionalNumber(json, itemStart, "trimStart", 0.0, trim))
                return false;
            bool hasVolume = false;
            if (!readKeyframeVolume(json, itemStart, hasVolume, volume)) return false;
            if (trim == 0.0 && !readOptionalNumber(
                                   json, itemStart, "offset", 0.0, trim))
                return false;
            volume = std::clamp(volume, 0.0, MAX_AUDIO_VOLUME);
            if (durationMs <= 0.0) durationMs = std::max(0.0, endMs - startMs);
            if (trim < -static_cast<double>(std::numeric_limits<float>::max()) ||
                trim > static_cast<double>(std::numeric_limits<float>::max()) ||
                startMs < static_cast<double>(std::numeric_limits<i64>::min()) ||
                startMs > static_cast<double>(std::numeric_limits<i64>::max()) ||
                endMs < static_cast<double>(std::numeric_limits<i64>::min()) ||
                endMs > static_cast<double>(std::numeric_limits<i64>::max()) ||
                startMs < 0.0 || endMs < startMs)
                return false;
            setup.startMs = static_cast<i64>(std::llround(startMs));
            setup.endMs = static_cast<i64>(std::llround(endMs));
            setup.trimOffsetSec = static_cast<float>(trim);
            setup.baseVolume = static_cast<float>(volume);
            return readAudioTracks(json, itemStart, durationMs, parentCurves, setup);
        }
        double leadingNumberCstr(const char *text, double fallback)
        {
            return text ? parse_leading_number(StringSpan::from_cstr(text), fallback) : fallback;
        }
        bool extractRotateDegFromTransformCstr(
            const char *transformText,
            double &angleOut)
        {
            if (!transformText)
                return false;
            for (u32 index = 0; transformText[index]; ++index)
            {
                if (std::strncmp(transformText + index, "rotate(", 7) != 0)
                    continue;
                const char *valueStart = transformText + index + 7;
                char *valueEnd = nullptr;
                const double angle = std::strtod(valueStart, &valueEnd);
                if (valueEnd != valueStart && std::isfinite(angle))
                {
                    angleOut = angle;
                    return true;
                }
                break;
            }
            return false;
        }
        u32 parseStagedTimelineColor(
            EngineManager &manager,
            char *setupInput,
            const char *colorText,
            u32 fallback,
            const char *fieldName = "color")
        {
            (void)manager;
            (void)setupInput;
            bool isImp = false;
            const StringSpan clean = strip_important_suffix(StringSpan::from_cstr(colorText), isImp);
            return parse_cold_json_color(clean, fieldName, fallback);
        }
        void resolveItemFontFamilyCstr(
            const JsonReader &json,
            u32 itemStart,
            const char *fontFamilyText,
            bool hasFontFamily,
            char *out,
            u32 cap)
        {
            out[0] = '\0';
            readFirstStringField(json, itemStart, "font-family", "fontFamily", out, cap);
            if (!out[0] && hasFontFamily && fontFamilyText)
            {
                copy_cstr_bounded(out, cap, fontFamilyText);
            }
        }

        // Maps a CSS prop::Bits (!important set) into Block registers & bits via SSOT Schema (0 manual switches)
        inline void mapPropMaskToRegAndBits(
            const prop::Bits &mask,
            MediaType mediaType,
            u32 &outRegMask,
            u64 &outBitMask) noexcept
        {
            prop::project_masks(mask, mediaType == MediaType::Background, outRegMask, outBitMask);
        }

        // Splits CSS property values into top-level whitespace tokens while keeping (...) balanced.
        template <u32 MaxTok>
        [[nodiscard]] inline u32 splitCssTopTokens(StringSpan s, StringSpan (&out)[MaxTok]) noexcept
        {
            u32 count = 0u, pos = 0u;
            while (pos < s.length && count < MaxTok)
            {
                while (pos < s.length && is_ascii_space(s.data[pos])) ++pos;
                if (pos >= s.length) break;
                const u32 tokStart = pos;
                i32 parenDepth = 0;
                while (pos < s.length)
                {
                    const char ch = s.data[pos];
                    if (ch == '(') ++parenDepth;
                    else if (ch == ')' && parenDepth > 0) --parenDepth;
                    else if (parenDepth == 0 && is_ascii_space(ch)) break;
                    ++pos;
                }
                if (pos > tokStart) out[count++] = StringSpan{s.data + tokStart, pos - tokStart};
            }
            return count;
        }

        inline void expandCssFourValues(const double (&vals)[4], u32 n, double (&out)[4]) noexcept
        {
            if (n == 0u)      { out[0] = out[1] = out[2] = out[3] = 0.0; }
            else if (n == 1u) { out[0] = out[1] = out[2] = out[3] = vals[0]; }
            else if (n == 2u) { out[0] = out[2] = vals[0]; out[1] = out[3] = vals[1]; }
            else if (n == 3u) { out[0] = vals[0]; out[1] = out[3] = vals[1]; out[2] = vals[2]; }
            else              { out[0] = vals[0]; out[1] = vals[1]; out[2] = vals[2]; out[3] = vals[3]; }
        }

        [[nodiscard]] inline bool parseCssRadius4(
            StringSpan raw, double boxW, double boxH, float (&outR)[4]) noexcept
        {
            u32 slashPos = raw.length;
            for (u32 i = 0u; i < raw.length; ++i)
            {
                if (raw.data[i] == '/') { slashPos = i; break; }
            }
            StringSpan toks[4];
            const u32 n = splitCssTopTokens(trim_span(StringSpan{raw.data, slashPos}), toks);
            if (n == 0u) return false;
            const double refDim = std::max(0.0, std::min(boxW, boxH));
            double v[4]{};
            for (u32 i = 0u; i < n; ++i)
            {
                double px = 0.0;
                (void)resolveStageLen(toks[i], refDim, boxW, boxH, 0.0, px);
                v[i] = std::max(0.0, px);
            }
            double expV[4]{};
            expandCssFourValues(v, n, expV);
            for (u32 i = 0u; i < 4u; ++i) outR[i] = static_cast<float>(expV[i]);
            return true;
        }

        [[nodiscard]] inline bool parseCssStrokeKeyword(StringSpan tok, surf::Stroke &outStyle) noexcept
        {
            if (span_equals_icase_n(tok, "none", 4u) || span_equals_icase_n(tok, "hidden", 6u))
            {
                outStyle = surf::Stroke::None;
                return true;
            }
            if (span_equals_icase_n(tok, "solid", 5u))  { outStyle = surf::Stroke::Solid;  return true; }
            if (span_equals_icase_n(tok, "dashed", 6u)) { outStyle = surf::Stroke::Dashed; return true; }
            if (span_equals_icase_n(tok, "dotted", 6u)) { outStyle = surf::Stroke::Dotted; return true; }
            return false;
        }

        inline void parseCssBorderDecl(
            StringSpan raw,
            double boxW,
            double boxH,
            double stageW,
            double stageH,
            float &outW,
            surf::Stroke &outStyle,
            u32 &outColor,
            bool &hasW,
            bool &hasS,
            bool &hasC) noexcept
        {
            StringSpan toks[8];
            const u32 n = splitCssTopTokens(raw, toks);
            for (u32 i = 0u; i < n; ++i)
            {
                const StringSpan tok = toks[i];
                surf::Stroke st = surf::Stroke::None;
                if (parseCssStrokeKeyword(tok, st))
                {
                    outStyle = st;
                    hasS = true;
                    if (st == surf::Stroke::None) { outW = 0.0f; hasW = true; }
                    continue;
                }
                if (span_equals_icase_n(tok, "thin", 4u))   { outW = 1.0f; hasW = true; continue; }
                if (span_equals_icase_n(tok, "medium", 6u)) { outW = 3.0f; hasW = true; continue; }
                if (span_equals_icase_n(tok, "thick", 5u))  { outW = 5.0f; hasW = true; continue; }

                const ColorParseResult cp = parse_css_color(tok);
                if (cp.ok)
                {
                    outColor = cp.rgba;
                    hasC = true;
                    continue;
                }

                double lenPx = 0.0;
                if (parse_css_number_prefix(tok, lenPx))
                {
                    (void)resolveStageLen(tok, std::min(boxW, boxH), stageW, stageH, lenPx, lenPx);
                    outW = static_cast<float>(std::max(0.0, lenPx));
                    hasW = true;
                }
            }
        }

        inline void parseCssBoxShadow(
            StringSpan raw,
            double boxW,
            double boxH,
            double stageW,
            double stageH,
            float &outOx,
            float &outOy,
            float &outBlur,
            float &outSpread,
            u32 &outColor,
            bool &outInset,
            bool &outValid) noexcept
        {
            raw = trim_span(raw);
            outValid = false;
            outInset = false;
            outOx = outOy = outBlur = outSpread = 0.0f;
            outColor = RGBA_OPAQUE_BLACK;
            if (raw.empty() || span_equals_icase_n(raw, "none", 4u)) return;

            // Keep first top-level comma-separated shadow layer
            i32 pDepth = 0;
            u32 segEnd = raw.length;
            for (u32 i = 0u; i < raw.length; ++i)
            {
                if (raw.data[i] == '(') ++pDepth;
                else if (raw.data[i] == ')' && pDepth > 0) --pDepth;
                else if (pDepth == 0 && raw.data[i] == ',') { segEnd = i; break; }
            }

            StringSpan toks[8];
            const u32 n = splitCssTopTokens(trim_span(StringSpan{raw.data, segEnd}), toks);
            double nums[4]{0.0, 0.0, 0.0, 0.0};
            u32 numCount = 0u;
            bool gotColor = false;
            for (u32 i = 0u; i < n; ++i)
            {
                const StringSpan tok = toks[i];
                if (span_equals_icase_n(tok, "inset", 5u)) { outInset = true; continue; }
                const ColorParseResult cp = parse_css_color(tok);
                if (cp.ok) { outColor = cp.rgba; gotColor = true; continue; }
                double val = 0.0;
                if (numCount < 4u && parse_css_number_prefix(tok, val))
                {
                    const double ref = (numCount == 1u) ? boxH : boxW;
                    (void)resolveStageLen(tok, ref, stageW, stageH, val, val);
                    nums[numCount++] = val;
                }
            }
            if (numCount < 2u) return;
            outOx     = static_cast<float>(nums[0]);
            outOy     = static_cast<float>(nums[1]);
            outBlur   = static_cast<float>(std::max(0.0, nums[2]));
            outSpread = static_cast<float>(nums[3]);
            if (!gotColor) outColor = RGBA_OPAQUE_BLACK;
            outValid = true;
        }

        // Shared 2D CSS position resolver (object-position & clip-path "at <x> <y>").
        [[nodiscard]] inline bool resolveCssPos2DNorm(
            StringSpan posSpan, double boxW, double boxH, float &outNx, float &outNy) noexcept
        {
            CssTransformOrigin orig{};
            if (!parse_css_transform_origin(posSpan, orig)) return false;
            outNx = static_cast<float>(orig.isPixelX ? (boxW > 0.0 ? orig.x / boxW : 0.5) : orig.x);
            outNy = static_cast<float>(orig.isPixelY ? (boxH > 0.0 ? orig.y / boxH : 0.5) : orig.y);
            return true;
        }

        inline void parseCssClipPath(
            StringSpan raw,
            double boxW,
            double boxH,
            double stageW,
            double stageH,
            Surface &surf,
            bool &outValid) noexcept
        {
            raw = trim_span(raw);
            outValid = false;
            if (raw.empty() || span_equals_icase_n(raw, "none", 4u))
            {
                surf.set_value<surf::bit::HAS_CLIP, 1>(false);
                surf.set_value<surf::bit::CLIP_LO, 2>(static_cast<u8>(surf::Clip::None));
                return;
            }
            u32 op = 0u;
            while (op < raw.length && raw.data[op] != '(') ++op;
            u32 cl = raw.length;
            while (cl > op && raw.data[cl - 1u] != ')') --cl;
            if (op == 0u || cl <= op + 2u) {
                JsonColorDiag::instance().report_invalid("clip-path", raw);
                return;
            }

            const StringSpan fn = trim_span(StringSpan{raw.data, op});
            const StringSpan args = trim_span(StringSpan{raw.data + op + 1u, cl - op - 2u});
            StringSpan toks[12];
            const u32 n = splitCssTopTokens(args, toks);

            auto splitAtKeyword = [&](const char *kw, u32 kwLen) noexcept -> u32 {
                for (u32 i = 0u; i < n; ++i)
                {
                    if (span_equals_icase_n(toks[i], kw, kwLen)) return i;
                }
                return n;
            };

            if (span_equals_icase_n(fn, "circle", 6u))
            {
                const u32 atIdx = splitAtKeyword("at", 2u);
                float rPx = -1.0f; // negative sentinel -> shader resolves closest-side
                if (atIdx > 0u)
                {
                    const StringSpan rt = toks[0];
                    if (span_equals_icase_n(rt, "closest-side", 12u)) rPx = -1.0f;
                    else if (span_equals_icase_n(rt, "farthest-side", 13u))
                        rPx = static_cast<float>(0.5 * std::max(boxW, boxH));
                    else
                    {
                        const double diagRef = std::hypot(boxW, boxH) * 0.7071067811865475;
                        double v = 0.0;
                        if (resolveStageLen(rt, diagRef, stageW, stageH, -1.0, v))
                            rPx = static_cast<float>(std::max(0.0, v));
                    }
                }
                float cx = 0.5f, cy = 0.5f;
                if (atIdx + 1u < n)
                {
                    const StringSpan tail{toks[atIdx + 1u].data,
                                          static_cast<u32>((toks[n - 1u].data + toks[n - 1u].length) - toks[atIdx + 1u].data)};
                    (void)resolveCssPos2DNorm(tail, boxW, boxH, cx, cy);
                }
                surf.reg[surf::reg::CLIP_P0] = cx;
                surf.reg[surf::reg::CLIP_P1] = cy;
                surf.reg[surf::reg::CLIP_P2] = rPx;
                surf.set_value<surf::bit::CLIP_LO, 2>(static_cast<u8>(surf::Clip::Circle));
                surf.set_value<surf::bit::HAS_CLIP, 1>(true);
                outValid = true;
            }
            else if (span_equals_icase_n(fn, "ellipse", 7u))
            {
                const u32 atIdx = splitAtKeyword("at", 2u);
                auto resolveEllipseR = [&](StringSpan rt, double axisDim) noexcept -> float {
                    if (span_equals_icase_n(rt, "closest-side", 12u)) return -1.0f;
                    if (span_equals_icase_n(rt, "farthest-side", 13u)) return static_cast<float>(0.5 * std::max(boxW, boxH));
                    double v = 0.0;
                    return resolveStageLen(rt, axisDim, stageW, stageH, -1.0, v) ? static_cast<float>(std::max(0.0, v)) : -1.0f;
                };
                const float rx = (atIdx >= 1u) ? resolveEllipseR(toks[0], boxW) : -1.0f;
                const float ry = (atIdx >= 2u) ? resolveEllipseR(toks[1], boxH) : -1.0f;
                float cx = 0.5f, cy = 0.5f;
                if (atIdx + 1u < n)
                {
                    const StringSpan tail{toks[atIdx + 1u].data,
                                          static_cast<u32>((toks[n - 1u].data + toks[n - 1u].length) - toks[atIdx + 1u].data)};
                    (void)resolveCssPos2DNorm(tail, boxW, boxH, cx, cy);
                }
                surf.reg[surf::reg::CLIP_P0] = rx;
                surf.reg[surf::reg::CLIP_P1] = ry;
                surf.reg[surf::reg::CLIP_P2] = cx;
                surf.reg[surf::reg::CLIP_P3] = cy;
                surf.set_value<surf::bit::CLIP_LO, 2>(static_cast<u8>(surf::Clip::Ellipse));
                surf.set_value<surf::bit::HAS_CLIP, 1>(true);
                outValid = true;
            }
            else if (span_equals_icase_n(fn, "inset", 5u))
            {
                const u32 rndIdx = splitAtKeyword("round", 5u);
                const u32 insetCnt = std::min(rndIdx, 4u);
                double rawIn[4]{};
                for (u32 i = 0u; i < insetCnt; ++i)
                {
                    const double ref = ((i & 1u) != 0u) ? boxW : boxH;
                    (void)resolveStageLen(toks[i], ref, stageW, stageH, 0.0, rawIn[i]);
                    rawIn[i] = std::max(0.0, rawIn[i]);
                }
                double expIn[4]{};
                expandCssFourValues(rawIn, insetCnt, expIn);
                double roundPx = 0.0;
                if (rndIdx + 1u < n)
                {
                    (void)resolveStageLen(toks[rndIdx + 1u], std::min(boxW, boxH), stageW, stageH, 0.0, roundPx);
                    roundPx = std::max(0.0, roundPx);
                }
                surf.reg[surf::reg::CLIP_P0] = static_cast<float>(expIn[0]);
                surf.reg[surf::reg::CLIP_P1] = static_cast<float>(expIn[1]);
                surf.reg[surf::reg::CLIP_P2] = static_cast<float>(expIn[2]);
                surf.reg[surf::reg::CLIP_P3] = static_cast<float>(expIn[3]);
                surf.reg[surf::reg::CLIP_P4] = static_cast<float>(roundPx);
                surf.set_value<surf::bit::CLIP_LO, 2>(static_cast<u8>(surf::Clip::Inset));
                surf.set_value<surf::bit::HAS_CLIP, 1>(true);
                outValid = true;
            }
            else
            {
                JsonColorDiag::instance().report_invalid("clip-path", raw);
            }
        }

        // Populates universal CSS Surface Block<20, 1> from Cascade Bag via schema precedences & table loops.
        inline void populateSurfaceFromBag(
            const prop::Bag &eff,
            MediaType mediaType,
            double boxW,
            double boxH,
            double stageW,
            double stageH,
            EngineManager &mgr,
            char *setupInput,
            const prop::Bits *blocked,
            Surface &outSurf,
            bool &outHasSurf,
            u32 *outModifiedRegMask = nullptr) noexcept
        {
            (void)mediaType;
            auto allow = [&](prop::Id id) noexcept -> bool {
                return eff.has(id) && (!blocked || !blocked->test_bit(id));
            };
            auto touchReg = [&](usize regIdx) noexcept {
                if (outModifiedRegMask) *outModifiedRegMask |= (1u << regIdx);
            };

            // 1. Corner radii (shorthand + 4 table-driven longhands obeying CSS Cascade order/!important)
            bool radiiTouched = false;
            if (allow(prop::PROP_BORDER_RADIUS))
            {
                float r4[4]{};
                if (parseCssRadius4(eff.span(prop::PROP_BORDER_RADIUS), boxW, boxH, r4))
                {
                    for (usize i = 0; i < 4; ++i)
                    {
                        outSurf.reg[surf::reg::RADIUS_TL + i] = r4[i];
                        touchReg(surf::reg::RADIUS_TL + i);
                    }
                    radiiTouched = true;
                }
            }
            const double cornerRef = std::max(0.0, std::min(boxW, boxH));
            for (u32 ci = 0u; ci < 4u; ++ci)
            {
                const prop::Key pid = static_cast<prop::Key>(prop::kSurfPropBase + surf::reg::RADIUS_TL + ci);
                if (!allow(pid)) continue;
                if (allow(prop::PROP_BORDER_RADIUS) &&
                    eff.best_of(prop::PROP_BORDER_RADIUS, pid) == prop::PROP_BORDER_RADIUS)
                    continue;
                const usize regIdx = prop::surf_reg_addr(pid);
                double v = 0.0;
                (void)resolveStageLen(eff.span(pid), cornerRef, stageW, stageH, 0.0, v);
                outSurf.reg[regIdx] = static_cast<float>(std::max(0.0, v));
                touchReg(regIdx);
                radiiTouched = true;
            }
            if (radiiTouched)
            {
                const bool anyR = (outSurf.reg[surf::reg::RADIUS_TL] > 0.0f) ||
                                  (outSurf.reg[surf::reg::RADIUS_TR] > 0.0f) ||
                                  (outSurf.reg[surf::reg::RADIUS_BR] > 0.0f) ||
                                  (outSurf.reg[surf::reg::RADIUS_BL] > 0.0f);
                outSurf.set_value<surf::bit::HAS_RADIUS, 1>(anyR);
            }

            // 2. Border shorthand + longhands (width, style, color)
            bool hasW = false, hasS = false, hasC = false;
            float bw = outSurf.reg[surf::reg::BORDER_WIDTH];
            surf::Stroke bStyle = static_cast<surf::Stroke>(outSurf.get_value<u8, surf::bit::STROKE_LO, 2>());
            u32 bCol = outSurf.get_value<u32, surf::reg::BORDER_COLOR>();
            if (allow(prop::PROP_BORDER))
            {
                parseCssBorderDecl(eff.span(prop::PROP_BORDER), boxW, boxH, stageW, stageH,
                                   bw, bStyle, bCol, hasW, hasS, hasC);
            }
            if (allow(prop::PROP_BORDER_WIDTH) &&
                (!allow(prop::PROP_BORDER) || eff.best_of(prop::PROP_BORDER, prop::PROP_BORDER_WIDTH) == prop::PROP_BORDER_WIDTH))
            {
                double v = 0.0;
                (void)resolveStageLen(eff.span(prop::PROP_BORDER_WIDTH), std::min(boxW, boxH), stageW, stageH, 0.0, v);
                bw = static_cast<float>(std::max(0.0, v));
                hasW = true;
            }
            if (allow(prop::PROP_BORDER_STYLE) &&
                (!allow(prop::PROP_BORDER) || eff.best_of(prop::PROP_BORDER, prop::PROP_BORDER_STYLE) == prop::PROP_BORDER_STYLE))
            {
                if (parseCssStrokeKeyword(trim_span(eff.span(prop::PROP_BORDER_STYLE)), bStyle))
                    hasS = true;
            }
            if (allow(prop::PROP_BORDER_COLOR) &&
                (!allow(prop::PROP_BORDER) || eff.best_of(prop::PROP_BORDER, prop::PROP_BORDER_COLOR) == prop::PROP_BORDER_COLOR))
            {
                bCol = parseStagedTimelineColor(mgr, setupInput, eff.cstr(prop::PROP_BORDER_COLOR), bCol, "border-color");
                hasC = true;
            }
            // Table-driven per-side border & outline expansion (reuses parseCssBorderDecl — 0 duplicate parser!)
            for (u32 side = 0u; side < 4u; ++side)
            {
                const prop::Key sideP = static_cast<prop::Key>(prop::PROP_BORDER_TOP + side);
                if (allow(sideP))
                {
                    float sw = bw; surf::Stroke ss = bStyle; u32 sc = bCol;
                    bool fw = false, fs = false, fc = false;
                    parseCssBorderDecl(eff.span(sideP), boxW, boxH, stageW, stageH, sw, ss, sc, fw, fs, fc);
                    if (fw) { bw = std::max(bw, sw); hasW = true; }
                    if (fs) { bStyle = ss; hasS = true; }
                    if (fc) { bCol = sc; hasC = true; }
                }
                const prop::Key sideW = static_cast<prop::Key>(prop::PROP_BORDER_TOP_WIDTH + side);
                if (allow(sideW))
                {
                    double v = 0.0;
                    (void)resolveStageLen(eff.span(sideW), std::min(boxW, boxH), stageW, stageH, 0.0, v);
                    bw = std::max(bw, static_cast<float>(std::max(0.0, v)));
                    hasW = true;
                }
            }
            if (!hasW && !hasS && !hasC &&
                (allow(prop::PROP_OUTLINE) || allow(prop::PROP_OUTLINE_WIDTH) || allow(prop::PROP_OUTLINE_STYLE) || allow(prop::PROP_OUTLINE_COLOR)))
            {
                if (allow(prop::PROP_OUTLINE))
                {
                    parseCssBorderDecl(eff.span(prop::PROP_OUTLINE), boxW, boxH, stageW, stageH,
                                       bw, bStyle, bCol, hasW, hasS, hasC);
                }
                if (allow(prop::PROP_OUTLINE_WIDTH))
                {
                    double v = 0.0;
                    (void)resolveStageLen(eff.span(prop::PROP_OUTLINE_WIDTH), std::min(boxW, boxH), stageW, stageH, 0.0, v);
                    bw = static_cast<float>(std::max(0.0, v));
                    hasW = true;
                }
                if (allow(prop::PROP_OUTLINE_STYLE) && parseCssStrokeKeyword(trim_span(eff.span(prop::PROP_OUTLINE_STYLE)), bStyle))
                    hasS = true;
                if (allow(prop::PROP_OUTLINE_COLOR))
                {
                    bCol = parseStagedTimelineColor(mgr, setupInput, eff.cstr(prop::PROP_OUTLINE_COLOR), bCol, "outline-color");
                    hasC = true;
                }
            }
            if (hasW || hasS || hasC)
            {
                if (hasW && !hasS && bStyle == surf::Stroke::None && bw > 0.0f)
                    bStyle = surf::Stroke::Solid;
                if ((hasW || hasS) && !hasC && (bCol >> 24) == 0u && bw > 0.0f && bStyle != surf::Stroke::None)
                {
                    bCol = eff.has(prop::PROP_COLOR)
                               ? parseStagedTimelineColor(mgr, setupInput, eff.cstr(prop::PROP_COLOR), RGBA_OPAQUE_WHITE, "color")
                               : RGBA_OPAQUE_WHITE;
                    hasC = true;
                }
                if (hasW) { outSurf.reg[surf::reg::BORDER_WIDTH] = bw; touchReg(surf::reg::BORDER_WIDTH); }
                if (hasS || (bStyle != surf::Stroke::None)) outSurf.set_value<surf::bit::STROKE_LO, 2>(static_cast<u8>(bStyle));
                if (hasC) { outSurf.set_value<surf::reg::BORDER_COLOR>(bCol); touchReg(surf::reg::BORDER_COLOR); }
                const bool activeB = (bw > 0.0f) && (bStyle != surf::Stroke::None) && ((bCol >> 24) != 0u);
                outSurf.set_value<surf::bit::HAS_BORDER, 1>(activeB);
            }

            // 3. CSS Box Shadow + standalone shadow-* keyframes
            if (allow(prop::PROP_BOX_SHADOW))
            {
                const StringSpan bsRaw = trim_span(eff.span(prop::PROP_BOX_SHADOW));
                float ox = 0.0f, oy = 0.0f, bl = 0.0f, sp = 0.0f;
                u32 sc = RGBA_OPAQUE_BLACK;
                bool inset = false, valid = false;
                parseCssBoxShadow(bsRaw, boxW, boxH, stageW, stageH,
                                  ox, oy, bl, sp, sc, inset, valid);
                if (!valid && !bsRaw.empty() && !span_equals_icase_n(bsRaw, "none", 4u))
                {
                    JsonColorDiag::instance().report_invalid("box-shadow", bsRaw);
                }
                outSurf.reg[surf::reg::SHADOW_OFF_X]  = ox;
                outSurf.reg[surf::reg::SHADOW_OFF_Y]  = oy;
                outSurf.reg[surf::reg::SHADOW_BLUR]   = bl;
                outSurf.reg[surf::reg::SHADOW_SPREAD] = sp;
                outSurf.set_value<surf::reg::SHADOW_COLOR>(sc);
                outSurf.set_value<surf::bit::SHADOW_IN, 1>(inset);
                outSurf.set_value<surf::bit::HAS_SHADOW, 1>(valid && ((sc >> 24) != 0u));
                touchReg(surf::reg::SHADOW_OFF_X); touchReg(surf::reg::SHADOW_OFF_Y);
                touchReg(surf::reg::SHADOW_BLUR);  touchReg(surf::reg::SHADOW_SPREAD);
                touchReg(surf::reg::SHADOW_COLOR);
            }
            bool legacyShadowTouched = false;
            for (u32 si = 0u; si < 3u; ++si)
            {
                const prop::Key pid = static_cast<prop::Key>(prop::kSurfPropBase + surf::reg::SHADOW_BLUR + si);
                if (!allow(pid)) continue;
                if (allow(prop::PROP_BOX_SHADOW) && eff.best_of(prop::PROP_BOX_SHADOW, pid) == prop::PROP_BOX_SHADOW)
                    continue;
                const prop::Schema &sc = prop::kSchemas[pid];
                const usize regIdx = prop::surf_reg_addr(pid);
                double v = 0.0;
                (void)resolveStageLen(eff.span(pid), std::min(boxW, boxH), stageW, stageH, 0.0, v);
                if ((sc.flags & prop::PROP_FLAG_NON_NEG) != 0u && v < 0.0) v = 0.0;
                outSurf.reg[regIdx] = static_cast<float>(v);
                touchReg(regIdx);
                legacyShadowTouched = true;
            }
            if (allow(prop::PROP_SHADOW_COLOR) &&
                (!allow(prop::PROP_BOX_SHADOW) || eff.best_of(prop::PROP_BOX_SHADOW, prop::PROP_SHADOW_COLOR) == prop::PROP_BOX_SHADOW ? false : true))
            {
                const u32 cur = outSurf.get_value<u32, surf::reg::SHADOW_COLOR>();
                const u32 sc = parseStagedTimelineColor(mgr, setupInput, eff.cstr(prop::PROP_SHADOW_COLOR), cur, "shadow-color");
                outSurf.set_value<surf::reg::SHADOW_COLOR>(sc);
                touchReg(surf::reg::SHADOW_COLOR);
                legacyShadowTouched = true;
            }
            if (legacyShadowTouched)
            {
                if ((outSurf.get_value<u32, surf::reg::SHADOW_COLOR>() >> 24) == 0u &&
                    (outSurf.reg[surf::reg::SHADOW_BLUR] > 0.0f || outSurf.reg[surf::reg::SHADOW_OFF_X] != 0.0f || outSurf.reg[surf::reg::SHADOW_OFF_Y] != 0.0f))
                {
                    outSurf.set_value<surf::reg::SHADOW_COLOR>(RGBA_OPAQUE_BLACK);
                    touchReg(surf::reg::SHADOW_COLOR);
                }
                const bool act = (outSurf.get_value<u32, surf::reg::SHADOW_COLOR>() >> 24) != 0u &&
                                 (outSurf.reg[surf::reg::SHADOW_BLUR] > 0.0f || outSurf.reg[surf::reg::SHADOW_SPREAD] != 0.0f ||
                                  outSurf.reg[surf::reg::SHADOW_OFF_X] != 0.0f || outSurf.reg[surf::reg::SHADOW_OFF_Y] != 0.0f);
                outSurf.set_value<surf::bit::HAS_SHADOW, 1>(act);
            }

            // 4. CSS object-fit & object-position
            if (allow(prop::PROP_OBJECT_FIT))
            {
                const StringSpan fs = trim_span(eff.span(prop::PROP_OBJECT_FIT));
                surf::Fit fit = surf::Fit::Fill;
                if (span_equals_icase_n(fs, "contain", 7u))         fit = surf::Fit::Contain;
                else if (span_equals_icase_n(fs, "cover", 5u))      fit = surf::Fit::Cover;
                else if (span_equals_icase_n(fs, "none", 4u))       fit = surf::Fit::None;
                else if (span_equals_icase_n(fs, "scale-down", 10u)) fit = surf::Fit::ScaleDown;
                outSurf.set_value<surf::bit::FIT_LO, 3>(static_cast<u8>(fit));
            }
            if (allow(prop::PROP_OBJECT_POSITION))
            {
                float nx = 0.5f, ny = 0.5f;
                if (resolveCssPos2DNorm(eff.span(prop::PROP_OBJECT_POSITION), boxW, boxH, nx, ny))
                {
                    outSurf.reg[surf::reg::OBJ_POS_X] = nx;
                    outSurf.reg[surf::reg::OBJ_POS_Y] = ny;
                    touchReg(surf::reg::OBJ_POS_X);
                    touchReg(surf::reg::OBJ_POS_Y);
                }
            }

            // 5. CSS clip-path
            if (allow(prop::PROP_CLIP_PATH))
            {
                bool valid = false;
                parseCssClipPath(eff.span(prop::PROP_CLIP_PATH), boxW, boxH, stageW, stageH, outSurf, valid);
                touchReg(surf::reg::CLIP_P0); touchReg(surf::reg::CLIP_P1);
                touchReg(surf::reg::CLIP_P2); touchReg(surf::reg::CLIP_P3);
                touchReg(surf::reg::CLIP_P4);
            }

            if (surf::has_alpha_cut(outSurf)) outHasSurf = true;
        }

        // Splits CSS property values at top-level commas while preserving nested (...) and quotes.
        template <u32 MaxItems>
        [[nodiscard]] inline u32 splitCssCommaSpans(StringSpan s, StringSpan (&out)[MaxItems]) noexcept
        {
            u32 count = 0u, start = 0u;
            i32 depth = 0;
            char quote = 0;
            for (u32 i = 0u; i < s.length; ++i)
            {
                const char ch = s.data[i];
                if (quote)
                {
                    if (ch == quote && (i == 0u || s.data[i - 1u] != '\\')) quote = 0;
                    continue;
                }
                if (ch == '\'' || ch == '"') { quote = ch; continue; }
                if (ch == '(') { ++depth; continue; }
                if (ch == ')' && depth > 0) { --depth; continue; }
                if (ch == ',' && depth == 0)
                {
                    if (count < MaxItems)
                        out[count++] = trim_span(StringSpan{s.data + start, i - start});
                    start = i + 1u;
                }
            }
            if (start <= s.length && count < MaxItems)
            {
                const StringSpan tail = trim_span(StringSpan{s.data + start, s.length - start});
                if (!tail.empty()) out[count++] = tail;
            }
            return count;
        }

        [[nodiscard]] inline bool parseCssAngleToken(StringSpan tok, float &outRad) noexcept
        {
            tok = trim_span(tok);
            if (tok.empty()) return false;
            double v = 0.0;
            u32 consumed = 0u;
            if (!parse_css_number_prefix(tok, v, &consumed)) return false;
            const StringSpan u = trim_span(StringSpan{tok.data + consumed, tok.length - consumed});
            if (u.empty())
            {
                if (std::fabs(v) <= 1e-9) { outRad = 0.0f; return true; }
                return false;
            }
            if (span_equals_icase_n(u, "deg", 3u) && u.length == 3u)  { outRad = static_cast<float>(v * DEG_TO_RAD_F64); return true; }
            if (span_equals_icase_n(u, "rad", 3u) && u.length == 3u)  { outRad = static_cast<float>(v); return true; }
            if (span_equals_icase_n(u, "grad", 4u) && u.length == 4u) { outRad = static_cast<float>(v * (PI_F64 / 200.0)); return true; }
            if (span_equals_icase_n(u, "turn", 4u) && u.length == 4u) { outRad = static_cast<float>(v * (2.0 * PI_F64)); return true; }
            return false;
        }

        [[nodiscard]] inline bool parseCssMaskCoordToken(
            StringSpan tok, double boxDim, float &outVal, u8 &outIsPct) noexcept
        {
            tok = trim_span(tok);
            if (tok.empty()) return false;
            if (span_equals_icase_n(tok, "left", 4u) && tok.length == 4u)   { outVal = 0.0f; outIsPct = 1u; return true; }
            if (span_equals_icase_n(tok, "top", 3u) && tok.length == 3u)    { outVal = 0.0f; outIsPct = 1u; return true; }
            if (span_equals_icase_n(tok, "center", 6u) && tok.length == 6u) { outVal = 0.5f; outIsPct = 1u; return true; }
            if (span_equals_icase_n(tok, "right", 5u) && tok.length == 5u)  { outVal = 1.0f; outIsPct = 1u; return true; }
            if (span_equals_icase_n(tok, "bottom", 6u) && tok.length == 6u) { outVal = 1.0f; outIsPct = 1u; return true; }
            double v = 0.0;
            u32 c = 0u;
            if (!parse_css_number_prefix(tok, v, &c)) return false;
            const StringSpan u = trim_span(StringSpan{tok.data + c, tok.length - c});
            if (!u.empty() && u.data[0] == '%' && u.length == 1u)
            {
                outVal = static_cast<float>(v * 0.01);
                outIsPct = 1u;
                return true;
            }
            if (u.empty() && std::fabs(v) <= 1e-9)
            {
                outVal = 0.0f;
                outIsPct = 1u;
                return true;
            }
            double px = 0.0;
            if (resolveStageLen(tok, boxDim, boxDim, boxDim, 0.0, px))
            {
                outVal = static_cast<float>(px);
                outIsPct = 0u;
                return true;
            }
            return false;
        }

        [[nodiscard]] inline bool parseCssStopPosToken(
            StringSpan tok, bool isConic, double stageW, double stageH, float &outPos, u8 &outIsPx) noexcept
        {
            tok = trim_span(tok);
            if (tok.empty()) return false;
            double v = 0.0;
            u32 c = 0u;
            if (!parse_css_number_prefix(tok, v, &c)) return false;
            const StringSpan u = trim_span(StringSpan{tok.data + c, tok.length - c});
            if (isConic)
            {
                if (!u.empty() && u.data[0] == '%' && u.length == 1u) { outPos = static_cast<float>(v * 0.01); outIsPx = 0u; return true; }
                float rad = 0.0f;
                if (parseCssAngleToken(tok, rad))
                {
                    outPos = static_cast<float>(static_cast<double>(rad) / (2.0 * PI_F64));
                    outIsPx = 0u;
                    return true;
                }
                return false;
            }
            if (!u.empty() && u.data[0] == '%' && u.length == 1u)
            {
                outPos = static_cast<float>(v * 0.01);
                outIsPx = 0u;
                return true;
            }
            if (u.empty() && std::fabs(v) <= 1e-9)
            {
                outPos = 0.0f;
                outIsPx = 0u;
                return true;
            }
            double px = 0.0;
            if (resolveStageLen(tok, 100.0, stageW, stageH, 0.0, px))
            {
                outPos = static_cast<float>(px);
                outIsPx = 1u;
                return true;
            }
            return false;
        }

        // Compiles real W3C CSS mask-image / -webkit-mask-image & mask-mode/size/position/repeat cleanly into surf::Slab.
        inline bool parseCssMaskFromBag(
            const prop::Bag &eff,
            double boxW,
            double boxH,
            double stageW,
            double stageH,
            Surface &outSurf,
            bool &outHasSurf,
            surf::Slab &slab) noexcept
        {
            if (!eff.has(prop::PROP_MASK_IMAGE)) return false;

            const StringSpan rawImg = trim_span(eff.span(prop::PROP_MASK_IMAGE));
            if (rawImg.empty() || span_equals_icase_n(rawImg, "none", 4u))
            {
                outSurf.set_value<surf::bit::HAS_MASK, 1>(false);
                outSurf.set_value<surf::reg::MASK_HANDLE>(0u);
                return false;
            }

            StringSpan layerSpans[surf::kMaxLayers]{};
            const u32 rawLayerCount = splitCssCommaSpans(rawImg, layerSpans);
            if (rawLayerCount == 0u) return false;

            // Optional companion mask-* properties
            StringSpan modeSpans[surf::kMaxLayers]{};
            const u32 modeCount = eff.has(prop::PROP_MASK_MODE)
                ? splitCssCommaSpans(eff.span(prop::PROP_MASK_MODE), modeSpans) : 0u;
            StringSpan repeatSpans[surf::kMaxLayers]{};
            const u32 repeatCount = eff.has(prop::PROP_MASK_REPEAT)
                ? splitCssCommaSpans(eff.span(prop::PROP_MASK_REPEAT), repeatSpans) : 0u;
            StringSpan sizeSpans[surf::kMaxLayers]{};
            const u32 sizeCount = eff.has(prop::PROP_MASK_SIZE)
                ? splitCssCommaSpans(eff.span(prop::PROP_MASK_SIZE), sizeSpans) : 0u;
            StringSpan posSpans[surf::kMaxLayers]{};
            const u32 posCount = eff.has(prop::PROP_MASK_POSITION)
                ? splitCssCommaSpans(eff.span(prop::PROP_MASK_POSITION), posSpans) : 0u;

            surf::Layer tmpLayers[surf::kMaxLayers]{};
            surf::Stop  tmpStops[surf::kMaxStops]{};
            MultiArray<char, MAX_SOURCE_PATH_TEXT> urlBufs[surf::kMaxLayers];
            const char* tmpUrls[surf::kMaxLayers]{};
            u32         tmpUrlLens[surf::kMaxLayers]{};
            u32 layerCount = 0u;
            u32 stopTotal  = 0u;

            auto parseCoordBit = [&](StringSpan tok, double refPx, float &outVal, surf::Layer &l, u32 pctBit) noexcept -> bool {
                u8 isPct = 0u;
                if (!parseCssMaskCoordToken(tok, refPx, outVal, isPct)) return false;
                l.set_flag(pctBit, isPct != 0u);
                return true;
            };

            for (u32 li = 0u; li < rawLayerCount && layerCount < surf::kMaxLayers; ++li)
            {
                const StringSpan ls = trim_span(layerSpans[li]);
                if (ls.empty() || span_equals_icase_n(ls, "none", 4u)) continue;

                surf::Layer layer{};
                // Apply companion mask-mode / mask-repeat / mask-size / mask-position
                if (modeCount > 0u)
                {
                    const StringSpan ms = trim_span(modeSpans[li % modeCount]);
                    if (span_equals_icase_n(ms, "luminance", 9u))      layer.set_mode(surf::Mode::Luminance);
                    else if (span_equals_icase_n(ms, "alpha", 5u))     layer.set_mode(surf::Mode::Alpha);
                    else                                               layer.set_mode(surf::Mode::MatchSource);
                }
                if (repeatCount > 0u)
                {
                    const StringSpan rs = trim_span(repeatSpans[li % repeatCount]);
                    if (span_equals_icase_n(rs, "no-repeat", 9u))      layer.set_repeat(surf::Repeat::NoRepeat);
                    else if (span_equals_icase_n(rs, "repeat-x", 8u))  layer.set_repeat(surf::Repeat::RepeatX);
                    else if (span_equals_icase_n(rs, "repeat-y", 8u))  layer.set_repeat(surf::Repeat::RepeatY);
                    else                                               layer.set_repeat(surf::Repeat::Repeat);
                }
                if (sizeCount > 0u)
                {
                    const StringSpan ss = trim_span(sizeSpans[li % sizeCount]);
                    if (span_equals_icase_n(ss, "contain", 7u))      layer.set_size_kind(surf::Size::Contain);
                    else if (span_equals_icase_n(ss, "cover", 5u))   layer.set_size_kind(surf::Size::Cover);
                    else if (!span_equals_icase_n(ss, "auto", 4u))
                    {
                        StringSpan stoks[2]{};
                        const u32 sn = splitCssTopTokens(ss, stoks);
                        if (sn >= 1u)
                        {
                            layer.set_size_kind(surf::Size::Explicit);
                            if (span_equals_icase_n(stoks[0], "auto", 4u)) {
                                layer.maskSizeW = -1.0f;
                                layer.set_flag(surf::lf::SIZE_W_PCT_BIT, false);
                            } else if (!parseCoordBit(stoks[0], boxW, layer.maskSizeW, layer, surf::lf::SIZE_W_PCT_BIT)) {
                                layer.set_size_kind(surf::Size::Auto);
                            }
                            if (sn >= 2u)
                            {
                                if (span_equals_icase_n(stoks[1], "auto", 4u)) {
                                    layer.maskSizeH = -1.0f;
                                    layer.set_flag(surf::lf::SIZE_H_PCT_BIT, false);
                                } else {
                                    (void)parseCoordBit(stoks[1], boxH, layer.maskSizeH, layer, surf::lf::SIZE_H_PCT_BIT);
                                }
                            }
                            else
                            {
                                layer.maskSizeH = -1.0f;
                                layer.set_flag(surf::lf::SIZE_H_PCT_BIT, false);
                            }
                        }
                    }
                }
                if (posCount > 0u)
                {
                    const StringSpan ps = trim_span(posSpans[li % posCount]);
                    StringSpan ptoks[2]{};
                    const u32 pn = splitCssTopTokens(ps, ptoks);
                    if (pn == 1u)
                    {
                        if (span_equals_icase_n(ptoks[0], "top", 3u) || span_equals_icase_n(ptoks[0], "bottom", 6u))
                        {
                            layer.maskPosX = 0.5f; layer.set_flag(surf::lf::MPOS_X_PCT_BIT, true);
                            (void)parseCoordBit(ptoks[0], boxH, layer.maskPosY, layer, surf::lf::MPOS_Y_PCT_BIT);
                        }
                        else
                        {
                            (void)parseCoordBit(ptoks[0], boxW, layer.maskPosX, layer, surf::lf::MPOS_X_PCT_BIT);
                            layer.maskPosY = 0.5f; layer.set_flag(surf::lf::MPOS_Y_PCT_BIT, true);
                        }
                    }
                    else if (pn >= 2u)
                    {
                        const bool firstVert = span_equals_icase_n(ptoks[0], "top", 3u) || span_equals_icase_n(ptoks[0], "bottom", 6u);
                        const bool secHoriz  = span_equals_icase_n(ptoks[1], "left", 4u) || span_equals_icase_n(ptoks[1], "right", 5u);
                        if (firstVert || secHoriz)
                        {
                            (void)parseCoordBit(ptoks[1], boxW, layer.maskPosX, layer, surf::lf::MPOS_X_PCT_BIT);
                            (void)parseCoordBit(ptoks[0], boxH, layer.maskPosY, layer, surf::lf::MPOS_Y_PCT_BIT);
                        }
                        else
                        {
                            (void)parseCoordBit(ptoks[0], boxW, layer.maskPosX, layer, surf::lf::MPOS_X_PCT_BIT);
                            (void)parseCoordBit(ptoks[1], boxH, layer.maskPosY, layer, surf::lf::MPOS_Y_PCT_BIT);
                        }
                    }
                }

                // Parse function name and outer parens
                u32 lp = 0u;
                while (lp < ls.length && ls.data[lp] != '(') ++lp;
                if (lp >= ls.length) {
                    JsonColorDiag::instance().report_invalid("mask-image", ls);
                    continue;
                }
                u32 rp = ls.length;
                while (rp > lp + 1u && ls.data[rp - 1u] != ')') --rp;
                if (rp <= lp + 1u || ls.data[rp - 1u] != ')') {
                    JsonColorDiag::instance().report_invalid("mask-image", ls);
                    continue;
                }
                const StringSpan fn = trim_span(StringSpan{ls.data, lp});
                const StringSpan inner = trim_span(StringSpan{ls.data + lp + 1u, rp - lp - 2u});

                if (span_equals_icase_n(fn, "url", 3u) && fn.length == 3u)
                {
                    StringSpan uSpan = inner;
                    if (uSpan.length >= 2u &&
                        ((uSpan.data[0] == '"' && uSpan.data[uSpan.length - 1u] == '"') ||
                         (uSpan.data[0] == '\'' && uSpan.data[uSpan.length - 1u] == '\'')))
                    {
                        uSpan = trim_span(StringSpan{uSpan.data + 1u, uSpan.length - 2u});
                    }
                    if (!uSpan.empty())
                    {
                        auto &pathBuf = urlBufs[layerCount];
                        const u32 cLen = std::min<u32>(uSpan.length, static_cast<u32>(pathBuf.size() - 1u));
                        std::memcpy(pathBuf.data(), uSpan.data, cLen);
                        pathBuf[cLen] = '\0';
                        u32 resId = hash31_str(pathBuf.data());
                        if (ResEntry *res = resource_registry().find(pathBuf.data()))
                            resId = res->resourceId;
                        if (resId != 0u)
                        {
                            layer.set_kind(surf::Kind::Texture);
                            layer.resourceId = resId;
                            tmpUrls[layerCount]    = pathBuf.data();
                            tmpUrlLens[layerCount] = cLen;
                            tmpLayers[layerCount++] = layer;
                        }
                    }
                    else
                    {
                        JsonColorDiag::instance().report_invalid("mask-image", ls);
                    }
                    continue;
                }

                StringSpan fnBase = fn;
                if (fnBase.length > 10u && cstr_equal_icase_n(fnBase.data, "repeating-", 10u))
                {
                    layer.set_repeating(true);
                    fnBase = StringSpan{fnBase.data + 10u, fnBase.length - 10u};
                }
                else if (fnBase.length > 8u && cstr_equal_icase_n(fnBase.data, "-webkit-", 8u))
                {
                    fnBase = StringSpan{fnBase.data + 8u, fnBase.length - 8u};
                    if (fnBase.length > 10u && cstr_equal_icase_n(fnBase.data, "repeating-", 10u))
                    {
                        layer.set_repeating(true);
                        fnBase = StringSpan{fnBase.data + 10u, fnBase.length - 10u};
                    }
                }

                if (span_equals_icase_n(fnBase, "linear-gradient", 15u) && fnBase.length == 15u)
                    layer.set_kind(surf::Kind::Linear);
                else if (span_equals_icase_n(fnBase, "radial-gradient", 15u) && fnBase.length == 15u)
                    layer.set_kind(surf::Kind::Radial);
                else if (span_equals_icase_n(fnBase, "conic-gradient", 14u) && fnBase.length == 14u)
                    layer.set_kind(surf::Kind::Conic);
                else {
                    JsonColorDiag::instance().report_invalid("mask-image", ls);
                    continue;
                }

                StringSpan args[40]{};
                const u32 argCount = splitCssCommaSpans(inner, args);
                if (argCount == 0u) {
                    JsonColorDiag::instance().report_invalid("mask-image", ls);
                    continue;
                }

                u32 stopStartIdx = 0u;
                const surf::Kind gKind = layer.kind();
                if (gKind == surf::Kind::Linear)
                {
                    layer.set_kw_dir(0, 1);
                    StringSpan toks[8]{};
                    const u32 n = splitCssTopTokens(args[0], toks);
                    float ang = 0.0f;
                    if (n == 1u && parseCssAngleToken(toks[0], ang))
                    {
                        layer.set_angle_rad(ang);
                        stopStartIdx = 1u;
                    }
                    else if (n >= 2u && span_equals_icase_n(toks[0], "to", 2u) && toks[0].length == 2u)
                    {
                        i8 dx = 0, dy = 0;
                        bool allOk = true;
                        for (u32 k = 1u; k < n; ++k)
                        {
                            if (span_equals_icase_n(toks[k], "left", 4u) && toks[k].length == 4u)        dx = -1;
                            else if (span_equals_icase_n(toks[k], "right", 5u) && toks[k].length == 5u)  dx = 1;
                            else if (span_equals_icase_n(toks[k], "top", 3u) && toks[k].length == 3u)    dy = -1;
                            else if (span_equals_icase_n(toks[k], "bottom", 6u) && toks[k].length == 6u) dy = 1;
                            else { allOk = false; break; }
                        }
                        if (allOk && (dx != 0 || dy != 0))
                        {
                            layer.set_kw_dir(dx, dy);
                            stopStartIdx = 1u;
                        }
                    }
                }
                else if (gKind == surf::Kind::Radial)
                {
                    StringSpan toks[12]{};
                    const u32 n = splitCssTopTokens(args[0], toks);
                    bool isPreamble = false;
                    if (n > 0u && !parse_css_color(toks[0]).ok)
                    {
                        isPreamble = true;
                        u32 atPos = n;
                        for (u32 k = 0u; k < n; ++k)
                        {
                            if (span_equals_icase_n(toks[k], "at", 2u) && toks[k].length == 2u) { atPos = k; break; }
                        }
                        u32 explicitRCount = 0u;
                        for (u32 k = 0u; k < atPos; ++k)
                        {
                            const StringSpan tk = toks[k];
                            if (span_equals_icase_n(tk, "circle", 6u) && tk.length == 6u)
                                layer.set_shape(surf::Shape::Circle);
                            else if (span_equals_icase_n(tk, "ellipse", 7u) && tk.length == 7u)
                                layer.set_shape(surf::Shape::Ellipse);
                            else if (span_equals_icase_n(tk, "closest-side", 12u) && tk.length == 12u)
                                layer.set_extent(surf::Extent::ClosestSide);
                            else if (span_equals_icase_n(tk, "closest-corner", 14u) && tk.length == 14u)
                                layer.set_extent(surf::Extent::ClosestCorner);
                            else if (span_equals_icase_n(tk, "farthest-side", 13u) && tk.length == 13u)
                                layer.set_extent(surf::Extent::FarthestSide);
                            else if (span_equals_icase_n(tk, "farthest-corner", 15u) && tk.length == 15u)
                                layer.set_extent(surf::Extent::FarthestCorner);
                            else
                            {
                                float rv = 0.0f; u8 rPct = 0u;
                                const double refD = (explicitRCount == 0u) ? boxW : boxH;
                                if (parseCssMaskCoordToken(tk, refD, rv, rPct))
                                {
                                    layer.set_extent(surf::Extent::Explicit);
                                    if (explicitRCount == 0u) { layer.rxVal = rv; layer.set_flag(surf::lf::RX_PCT_BIT, rPct != 0u); }
                                    else if (explicitRCount == 1u) { layer.ryVal = rv; layer.set_flag(surf::lf::RY_PCT_BIT, rPct != 0u); }
                                    ++explicitRCount;
                                }
                            }
                        }
                        if (explicitRCount == 1u)
                            layer.set_shape(surf::Shape::Circle);
                        else if (explicitRCount >= 2u)
                            layer.set_shape(surf::Shape::Ellipse);
                        if (atPos + 1u < n)
                        {
                            const u32 rem = n - (atPos + 1u);
                            if (rem == 1u)
                            {
                                const StringSpan tk = toks[atPos + 1u];
                                if (span_equals_icase_n(tk, "top", 3u) || span_equals_icase_n(tk, "bottom", 6u))
                                {
                                    layer.cxVal = 0.5f; layer.set_flag(surf::lf::POS_X_PCT_BIT, true);
                                    (void)parseCoordBit(tk, boxH, layer.cyVal, layer, surf::lf::POS_Y_PCT_BIT);
                                }
                                else
                                {
                                    (void)parseCoordBit(tk, boxW, layer.cxVal, layer, surf::lf::POS_X_PCT_BIT);
                                    layer.cyVal = 0.5f; layer.set_flag(surf::lf::POS_Y_PCT_BIT, true);
                                }
                            }
                            else
                            {
                                const StringSpan tx = toks[atPos + 1u];
                                const StringSpan ty = toks[atPos + 2u];
                                const bool swap = span_equals_icase_n(tx, "top", 3u) || span_equals_icase_n(tx, "bottom", 6u) ||
                                                  span_equals_icase_n(ty, "left", 4u) || span_equals_icase_n(ty, "right", 5u);
                                (void)parseCoordBit(swap ? ty : tx, boxW, layer.cxVal, layer, surf::lf::POS_X_PCT_BIT);
                                (void)parseCoordBit(swap ? tx : ty, boxH, layer.cyVal, layer, surf::lf::POS_Y_PCT_BIT);
                            }
                        }
                    }
                    if (isPreamble) stopStartIdx = 1u;
                }
                else if (gKind == surf::Kind::Conic)
                {
                    layer.angleRad = 0.0f;
                    StringSpan toks[10]{};
                    const u32 n = splitCssTopTokens(args[0], toks);
                    if (n > 0u && !parse_css_color(toks[0]).ok)
                    {
                        bool matched = false;
                        u32 k = 0u;
                        if (k + 1u < n && span_equals_icase_n(toks[k], "from", 4u) && toks[k].length == 4u)
                        {
                            float ang = 0.0f;
                            if (parseCssAngleToken(toks[k + 1u], ang)) { layer.set_angle_rad(ang); matched = true; k += 2u; }
                        }
                        if (k + 1u < n && span_equals_icase_n(toks[k], "at", 2u) && toks[k].length == 2u)
                        {
                            matched = true;
                            const u32 rem = n - (k + 1u);
                            if (rem == 1u)
                            {
                                (void)parseCoordBit(toks[k + 1u], boxW, layer.cxVal, layer, surf::lf::POS_X_PCT_BIT);
                                layer.cyVal = 0.5f; layer.set_flag(surf::lf::POS_Y_PCT_BIT, true);
                            }
                            else
                            {
                                (void)parseCoordBit(toks[k + 1u], boxW, layer.cxVal, layer, surf::lf::POS_X_PCT_BIT);
                                (void)parseCoordBit(toks[k + 2u], boxH, layer.cyVal, layer, surf::lf::POS_Y_PCT_BIT);
                            }
                        }
                        if (matched) stopStartIdx = 1u;
                    }
                }

                // Parse color/alpha stops directly into surf::Stop[] + W3C positioning fixup (zero duplicate RawStop!)
                surf::Stop rawStops[surf::kMaxStops]{};
                u8         rawHasPos[surf::kMaxStops]{};
                u32 rawCnt = 0u;
                bool hasPendingHint = false;
                float pendingHintPos = 0.0f;
                u8 pendingHintPx = 0u;
                const bool isConic = (gKind == surf::Kind::Conic);
                const bool useLum = (layer.mode() == surf::Mode::Luminance);

                for (u32 ai = stopStartIdx; ai < argCount && rawCnt < surf::kMaxStops; ++ai)
                {
                    StringSpan toks[6]{};
                    const u32 n = splitCssTopTokens(args[ai], toks);
                    if (n == 0u) continue;
                    // Color transition midpoint hint (lone position token)
                    float hp = 0.0f; u8 hPx = 0u;
                    if (n == 1u && !parse_css_color(toks[0]).ok &&
                        parseCssStopPosToken(toks[0], isConic, stageW, stageH, hp, hPx))
                    {
                        hasPendingHint = true;
                        pendingHintPos = hp;
                        pendingHintPx = hPx;
                        continue;
                    }
                    const ColorParseResult cp = parse_css_color(toks[0]);
                    if (!cp.ok) {
                        JsonColorDiag::instance().report_invalid("mask-image", toks[0]);
                        continue;
                    }
                    const u32 c = cp.rgba;
                    const float cr = static_cast<float>(c & 0xFFu) / 255.0f;
                    const float cg = static_cast<float>((c >> 8) & 0xFFu) / 255.0f;
                    const float cb = static_cast<float>((c >> 16) & 0xFFu) / 255.0f;
                    const float ca = static_cast<float>((c >> 24) & 0xFFu) / 255.0f;
                    const float mAlpha = useLum ? ((0.2126f * cr + 0.7152f * cg + 0.0722f * cb) * ca) : ca;

                    if (hasPendingHint && rawCnt > 0u && rawCnt + 1u < surf::kMaxStops)
                    {
                        const float midA = 0.5f * (rawStops[rawCnt - 1u].alpha + mAlpha);
                        rawStops[rawCnt]  = surf::Stop{pendingHintPos, midA, pendingHintPx};
                        rawHasPos[rawCnt] = 1u;
                        ++rawCnt;
                        hasPendingHint = false;
                    }
                    else
                    {
                        hasPendingHint = false;
                    }

                    u32 addedPos = 0u;
                    for (u32 ti = 1u; ti < n && rawCnt < surf::kMaxStops; ++ti)
                    {
                        float sp = 0.0f; u8 sPx = 0u;
                        if (parseCssStopPosToken(toks[ti], isConic, stageW, stageH, sp, sPx))
                        {
                            rawStops[rawCnt]  = surf::Stop{sp, mAlpha, sPx};
                            rawHasPos[rawCnt] = 1u;
                            ++rawCnt;
                            ++addedPos;
                        }
                    }
                    if (addedPos == 0u && rawCnt < surf::kMaxStops)
                    {
                        rawStops[rawCnt]  = surf::Stop{0.0f, mAlpha, 0u};
                        rawHasPos[rawCnt] = 0u;
                        ++rawCnt;
                    }
                }

                if (rawCnt == 0u) {
                    JsonColorDiag::instance().report_invalid("mask-image", ls);
                    continue;
                }
                // Single-stop radial cutout shorthand (e.g. "radial-gradient(circle, transparent 28%)")
                // Normalized cleanly at compile time into standard W3C ClosestSide + 2 stops (zero runtime legacy branch!)
                if (rawCnt == 1u && gKind == surf::Kind::Radial && !layer.repeating() &&
                    rawHasPos[0] && rawStops[0].alpha < 0.05f &&
                    stopTotal + 2u <= surf::kMaxStops)
                {
                    layer.set_extent(surf::Extent::ClosestSide);
                    layer.stopBegin = static_cast<u16>(stopTotal);
                    layer.stopCount = 2u;
                    tmpStops[stopTotal++] = surf::Stop{rawStops[0].pos, 0.0f, rawStops[0].isPx};
                    tmpStops[stopTotal++] = surf::Stop{rawStops[0].pos + (rawStops[0].isPx ? 0.5f : 0.002f), 1.0f, rawStops[0].isPx};
                    tmpLayers[layerCount++] = layer;
                    continue;
                }

                // W3C Color Stop Fixup Algorithm
                if (!rawHasPos[0]) { rawStops[0].pos = 0.0f; rawStops[0].isPx = 0u; rawHasPos[0] = 1u; }
                if (rawCnt > 1u && !rawHasPos[rawCnt - 1u]) { rawStops[rawCnt - 1u].pos = 1.0f; rawStops[rawCnt - 1u].isPx = 0u; rawHasPos[rawCnt - 1u] = 1u; }
                const float refLen = static_cast<float>(std::max(1.0, std::max(boxW, boxH)));
                auto normPos = [&](const surf::Stop &rs) noexcept -> float {
                    return rs.isPx ? (rs.pos / refLen) : rs.pos;
                };
                for (u32 i = 1u; i < rawCnt; ++i)
                {
                    if (!rawHasPos[i]) continue;
                    float prevMax = normPos(rawStops[0]);
                    for (u32 j = 1u; j < i; ++j)
                        if (rawHasPos[j]) prevMax = std::max(prevMax, normPos(rawStops[j]));
                    if (normPos(rawStops[i]) < prevMax)
                    {
                        rawStops[i].pos = prevMax;
                        rawStops[i].isPx = 0u;
                    }
                }
                for (u32 i = 0u; i < rawCnt; ++i)
                {
                    if (rawHasPos[i]) continue;
                    u32 prevIdx = i - 1u;
                    u32 nextIdx = i + 1u;
                    while (nextIdx < rawCnt && !rawHasPos[nextIdx]) ++nextIdx;
                    const float p0 = normPos(rawStops[prevIdx]);
                    const float p1 = normPos(rawStops[nextIdx]);
                    const float span = p1 - p0;
                    const u32 countMiss = nextIdx - prevIdx;
                    for (u32 m = 1u; m < countMiss; ++m)
                    {
                        rawStops[prevIdx + m].pos = p0 + span * (static_cast<float>(m) / static_cast<float>(countMiss));
                        rawStops[prevIdx + m].isPx = 0u;
                        rawHasPos[prevIdx + m] = 1u;
                    }
                }

                layer.stopBegin = static_cast<u16>(stopTotal);
                u8 emitted = 0u;
                for (u32 i = 0u; i < rawCnt && stopTotal < surf::kMaxStops; ++i)
                {
                    tmpStops[stopTotal++] = rawStops[i];
                    ++emitted;
                }
                layer.stopCount = emitted;
                tmpLayers[layerCount++] = layer;
            }

            if (layerCount > 0u)
            {
                const u32 handle = slab.push(tmpLayers, layerCount, tmpStops, stopTotal, tmpUrls, tmpUrlLens);
                if (handle != 0u)
                {
                    outSurf.set_value<surf::reg::MASK_HANDLE>(handle);
                    outSurf.set_value<surf::bit::HAS_MASK, 1>(true);
                    outHasSurf = true;
                    return true;
                }
            }
            outSurf.set_value<surf::bit::HAS_MASK, 1>(false);
            outSurf.set_value<surf::reg::MASK_HANDLE>(0u);
            return false;
        }

        // Registers built-in CSS filter shaders once per EffectRegistry lifetime (safe across clear())
        inline void ensureCssFilterSchemas(
            u16 &outColorMatId, u16 &outAlphaId, u16 &outBlurId, u16 &outDropShadowId) noexcept
        {
            auto &reg = effect_registry::EffectRegistry::instance();
            static constexpr const char kCssColorMatGlsl[] = R"(//@fx abi=COLOR
#ifdef FRAGMENT
uniform vec4 _m0;
uniform vec4 _m1;
uniform vec4 _m2;
void main() {
    vec4 col = _fx_inCol;
    col.rgb = clamp(vec3(
        dot(col.rgb, _m0.xyz) + _m0.w * col.a,
        dot(col.rgb, _m1.xyz) + _m1.w * col.a,
        dot(col.rgb, _m2.xyz) + _m2.w * col.a
    ), vec3(0.0), vec3(col.a));
    SV_Target0 = col;
}
#endif
)";
            static constexpr const char kCssAlphaGlsl[] = R"(//@fx abi=COLOR
#ifdef FRAGMENT
uniform float _alpha;
void main() {
    SV_Target0 = _fx_inCol * clamp(_alpha, 0.0, 1.0);
}
#endif
)";
            outColorMatId = reg.find_by_name("css_color_mat");
            if (!outColorMatId)
                outColorMatId = reg.register_glsl("css_color_mat", 0u, kCssColorMatGlsl, static_cast<u32>(sizeof(kCssColorMatGlsl) - 1u));
            outAlphaId = reg.find_by_name("css_alpha");
            if (!outAlphaId)
                outAlphaId = reg.register_glsl("css_alpha", 0u, kCssAlphaGlsl, static_cast<u32>(sizeof(kCssAlphaGlsl) - 1u));
            // Single SSOT schemas from EffectRegistry: separable 1D Gaussian blur + unified projective parallel shadow!
            outBlurId       = reg.find_or_builtin("css_blur_1d");
            outDropShadowId = reg.find_or_builtin("shadow");
        }

        // Compiles ALL W3C CSS `filter:` chains + standalone grading longhands + `text-shadow` uniformly onto `Specs`.
        inline bool compileCssFilterToSpec(
            StringSpan rawFilter,
            u32 targetSlot,
            u32 positionSlot,
            Position<> *position,
            Surface *optSurf,
            bool *optHasSurf,
            bool shadowLocked,
            EngineManager &mgr,
            char *setupInput,
            double boxW,
            double boxH,
            double stageW,
            double stageH,
            const prop::Bag *optBag = nullptr,
            bool allowTextShadow = false) noexcept
        {
            rawFilter = trim_span(rawFilter);
            const bool hasFilterStr = !rawFilter.empty() && !span_equals_icase_n(rawFilter, "none", 4u);
            const bool hasBagGrading = optBag && (
                optBag->has(prop::PROP_BRIGHTNESS) || optBag->has(prop::PROP_CONTRAST) ||
                optBag->has(prop::PROP_SATURATE)   || optBag->has(prop::PROP_GRAYSCALE) ||
                optBag->has(prop::PROP_SEPIA)      || optBag->has(prop::PROP_INVERT) ||
                optBag->has(prop::PROP_HUE_ROTATE) ||
                (allowTextShadow && optBag->has(prop::PROP_TEXT_SHADOW))
            );
            if ((!hasFilterStr && !hasBagGrading) || targetSlot == INVALID_U32)
                return false;

            double mat[3][4] = {
                {1.0, 0.0, 0.0, 0.0},
                {0.0, 1.0, 0.0, 0.0},
                {0.0, 0.0, 1.0, 0.0}
            };
            auto mulLeft = [&](const double (&f)[3][4]) noexcept {
                double out[3][4]{};
                for (u32 r = 0u; r < 3u; ++r)
                {
                    for (u32 c = 0u; c < 3u; ++c)
                        out[r][c] = f[r][0] * mat[0][c] + f[r][1] * mat[1][c] + f[r][2] * mat[2][c];
                    out[r][3] = f[r][0] * mat[0][3] + f[r][1] * mat[1][3] + f[r][2] * mat[2][3] + f[r][3];
                }
                std::memcpy(mat, out, sizeof(mat));
            };
            auto parseUnitRatio = [](StringSpan a, double defVal) noexcept -> double {
                a = trim_span(a);
                if (a.empty()) return defVal;
                double v = defVal;
                u32 c = 0u;
                if (!parse_css_number_prefix(a, v, &c)) return defVal;
                const StringSpan u = trim_span(StringSpan{a.data + c, a.length - c});
                if (!u.empty() && u.data[0] == '%') v *= 0.01;
                return v;
            };
            auto parseAngleRad = [](StringSpan a) noexcept -> double {
                a = trim_span(a);
                double v = 0.0;
                u32 c = 0u;
                if (!parse_css_number_prefix(a, v, &c)) return 0.0;
                const StringSpan u = trim_span(StringSpan{a.data + c, a.length - c});
                if (span_equals_icase_n(u, "rad", 3u))  return v;
                if (span_equals_icase_n(u, "grad", 4u)) return v * (PI_F64 / 200.0);
                if (span_equals_icase_n(u, "turn", 4u)) return v * (2.0 * PI_F64);
                return v * DEG_TO_RAD_F64;
            };

            enum class FilterStepKind : u8 { ColorMat = 0u, Alpha = 1u, Blur = 2u, DropShadow = 3u };
            struct FilterStep {
                FilterStepKind kind = FilterStepKind::ColorMat;
                union {
                    float mat[12];
                    struct { float p0, p1, p2; u32 col; } ds;
                } u{};
            };
            FilterStep steps[16]{};
            u32 stepCount = 0u;
            bool hasColorMat = false, hasAlpha = false, hasBlur = false;
            double alphaMul = 1.0;

            auto resetMat = [&]() noexcept {
                mat[0][0] = 1.0; mat[0][1] = 0.0; mat[0][2] = 0.0; mat[0][3] = 0.0;
                mat[1][0] = 0.0; mat[1][1] = 1.0; mat[1][2] = 0.0; mat[1][3] = 0.0;
                mat[2][0] = 0.0; mat[2][1] = 0.0; mat[2][2] = 1.0; mat[2][3] = 0.0;
                hasColorMat = false;
            };
            auto flushPendingLinear = [&]() noexcept {
                if (hasColorMat && stepCount < 16u)
                {
                    FilterStep &s = steps[stepCount++];
                    s.kind = FilterStepKind::ColorMat;
                    for (u32 r = 0u; r < 3u; ++r)
                        for (u32 c = 0u; c < 4u; ++c)
                            s.u.mat[r * 4u + c] = static_cast<float>(mat[r][c]);
                    resetMat();
                }
                if (hasAlpha && alphaMul < 0.9999 && stepCount < 16u)
                {
                    FilterStep &s = steps[stepCount++];
                    s.kind = FilterStepKind::Alpha;
                    s.u.ds.p0 = static_cast<float>(alphaMul);
                    alphaMul = 1.0;
                    hasAlpha = false;
                }
            };
            u32 pos = 0u;
            while (hasFilterStr && pos < rawFilter.length)
            {
                while (pos < rawFilter.length && (is_ascii_space(rawFilter.data[pos]) || rawFilter.data[pos] == ',')) ++pos;
                if (pos >= rawFilter.length) break;
                const u32 fnS = pos;
                while (pos < rawFilter.length && rawFilter.data[pos] != '(' && !is_ascii_space(rawFilter.data[pos])) ++pos;
                const StringSpan fn{rawFilter.data + fnS, pos - fnS};
                while (pos < rawFilter.length && is_ascii_space(rawFilter.data[pos])) ++pos;
                if (pos >= rawFilter.length || rawFilter.data[pos] != '(') {
                    JsonColorDiag::instance().report_invalid("filter", fn);
                    break;
                }
                ++pos;
                const u32 argS = pos;
                i32 depth = 1;
                while (pos < rawFilter.length && depth > 0)
                {
                    if (rawFilter.data[pos] == '(') ++depth;
                    else if (rawFilter.data[pos] == ')') --depth;
                    ++pos;
                }
                const u32 argE = (depth == 0 && pos > argS) ? (pos - 1u) : pos;
                const StringSpan arg = trim_span(StringSpan{rawFilter.data + argS, argE - argS});

                if (span_equals_icase_n(fn, "grayscale", 9u))
                {
                    const double s = 1.0 - std::clamp(parseUnitRatio(arg, 1.0), 0.0, 1.0);
                    const double f[3][4] = {
                        {0.2126 + 0.7874 * s, 0.7152 - 0.7152 * s, 0.0722 - 0.0722 * s, 0.0},
                        {0.2126 - 0.2126 * s, 0.7152 + 0.2848 * s, 0.0722 - 0.0722 * s, 0.0},
                        {0.2126 - 0.2126 * s, 0.7152 - 0.7152 * s, 0.0722 + 0.9278 * s, 0.0}
                    };
                    mulLeft(f); hasColorMat = true;
                }
                else if (span_equals_icase_n(fn, "sepia", 5u))
                {
                    const double s = 1.0 - std::clamp(parseUnitRatio(arg, 1.0), 0.0, 1.0);
                    const double f[3][4] = {
                        {0.393 + 0.607 * s, 0.769 - 0.769 * s, 0.189 - 0.189 * s, 0.0},
                        {0.349 - 0.349 * s, 0.686 + 0.314 * s, 0.168 - 0.168 * s, 0.0},
                        {0.272 - 0.272 * s, 0.534 - 0.534 * s, 0.131 + 0.869 * s, 0.0}
                    };
                    mulLeft(f); hasColorMat = true;
                }
                else if (span_equals_icase_n(fn, "saturate", 8u))
                {
                    const double s = std::max(0.0, parseUnitRatio(arg, 1.0));
                    const double f[3][4] = {
                        {0.2126 + 0.7874 * s, 0.7152 - 0.7152 * s, 0.0722 - 0.0722 * s, 0.0},
                        {0.2126 - 0.2126 * s, 0.7152 + 0.2848 * s, 0.0722 - 0.0722 * s, 0.0},
                        {0.2126 - 0.2126 * s, 0.7152 - 0.7152 * s, 0.0722 + 0.9278 * s, 0.0}
                    };
                    mulLeft(f); hasColorMat = true;
                }
                else if (span_equals_icase_n(fn, "hue-rotate", 10u))
                {
                    const double a = parseAngleRad(arg);
                    const double c = std::cos(a), s = std::sin(a);
                    const double f[3][4] = {
                        {0.213 + 0.787 * c - 0.213 * s, 0.715 - 0.715 * c - 0.715 * s, 0.072 - 0.072 * c + 0.928 * s, 0.0},
                        {0.213 - 0.213 * c + 0.143 * s, 0.715 + 0.285 * c + 0.140 * s, 0.072 - 0.072 * c - 0.283 * s, 0.0},
                        {0.213 - 0.213 * c - 0.787 * s, 0.715 - 0.715 * c + 0.715 * s, 0.072 + 0.928 * c + 0.072 * s, 0.0}
                    };
                    mulLeft(f); hasColorMat = true;
                }
                else if (span_equals_icase_n(fn, "brightness", 10u))
                {
                    const double p = std::max(0.0, parseUnitRatio(arg, 1.0));
                    const double f[3][4] = {{p, 0.0, 0.0, 0.0}, {0.0, p, 0.0, 0.0}, {0.0, 0.0, p, 0.0}};
                    mulLeft(f); hasColorMat = true;
                }
                else if (span_equals_icase_n(fn, "contrast", 8u))
                {
                    const double p = std::max(0.0, parseUnitRatio(arg, 1.0));
                    const double b = 0.5 * (1.0 - p);
                    const double f[3][4] = {{p, 0.0, 0.0, b}, {0.0, p, 0.0, b}, {0.0, 0.0, p, b}};
                    mulLeft(f); hasColorMat = true;
                }
                else if (span_equals_icase_n(fn, "invert", 6u))
                {
                    const double p = std::clamp(parseUnitRatio(arg, 1.0), 0.0, 1.0);
                    const double d = 1.0 - 2.0 * p;
                    const double f[3][4] = {{d, 0.0, 0.0, p}, {0.0, d, 0.0, p}, {0.0, 0.0, d, p}};
                    mulLeft(f); hasColorMat = true;
                }
                else if (span_equals_icase_n(fn, "opacity", 7u))
                {
                    alphaMul *= std::clamp(parseUnitRatio(arg, 1.0), 0.0, 1.0);
                    hasAlpha = true;
                }
                else if (span_equals_icase_n(fn, "blur", 4u))
                {
                    double px = 0.0;
                    if (resolveStageLen(arg, std::min(boxW, boxH), stageW, stageH, 0.0, px) && px > 0.0)
                    {
                        flushPendingLinear();
                        hasBlur = true;
                        if (stepCount < 16u)
                        {
                            FilterStep &s = steps[stepCount++];
                            s.kind = FilterStepKind::Blur;
                            s.u.ds.p0 = static_cast<float>(px);
                        }
                    }
                }
                else if (span_equals_icase_n(fn, "drop-shadow", 11u))
                {
                    float ox = 0.0f, oy = 0.0f, bl = 0.0f, sp = 0.0f;
                    u32 sc = RGBA_OPAQUE_BLACK;
                    bool inset = false, valid = false;
                    parseCssBoxShadow(arg, boxW, boxH, stageW, stageH, ox, oy, bl, sp, sc, inset, valid);
                    if (valid && (sc >> 24) != 0u && stepCount < 16u)
                    {
                        flushPendingLinear();
                        FilterStep &s = steps[stepCount++];
                        s.kind = FilterStepKind::DropShadow;
                        s.u.ds.p0 = ox; s.u.ds.p1 = oy; s.u.ds.p2 = bl; s.u.ds.col = sc;
                    }
                    else if (!valid)
                    {
                        JsonColorDiag::instance().report_invalid("filter", arg);
                    }
                }
                else
                {
                    JsonColorDiag::instance().report_invalid("filter", fn);
                }
            }
            // Unified Standalone CSS Color Grading & Text-Shadow Law (shares exact same 3x4 matrix + DropShadow GPU spec!)
            if (optBag)
            {
                if (optBag->has(prop::PROP_BRIGHTNESS))
                {
                    const double p = std::max(0.0, parseUnitRatio(optBag->span(prop::PROP_BRIGHTNESS), 1.0));
                    const double f[3][4] = {{p, 0.0, 0.0, 0.0}, {0.0, p, 0.0, 0.0}, {0.0, 0.0, p, 0.0}};
                    mulLeft(f); hasColorMat = true;
                }
                if (optBag->has(prop::PROP_CONTRAST))
                {
                    const double p = std::max(0.0, parseUnitRatio(optBag->span(prop::PROP_CONTRAST), 1.0));
                    const double b = 0.5 * (1.0 - p);
                    const double f[3][4] = {{p, 0.0, 0.0, b}, {0.0, p, 0.0, b}, {0.0, 0.0, p, b}};
                    mulLeft(f); hasColorMat = true;
                }
                if (optBag->has(prop::PROP_SATURATE))
                {
                    const double s = std::max(0.0, parseUnitRatio(optBag->span(prop::PROP_SATURATE), 1.0));
                    const double f[3][4] = {
                        {0.2126 + 0.7874 * s, 0.7152 - 0.7152 * s, 0.0722 - 0.0722 * s, 0.0},
                        {0.2126 - 0.2126 * s, 0.7152 + 0.2848 * s, 0.0722 - 0.0722 * s, 0.0},
                        {0.2126 - 0.2126 * s, 0.7152 - 0.7152 * s, 0.0722 + 0.9278 * s, 0.0}
                    };
                    mulLeft(f); hasColorMat = true;
                }
                if (optBag->has(prop::PROP_GRAYSCALE))
                {
                    const double s = 1.0 - std::clamp(parseUnitRatio(optBag->span(prop::PROP_GRAYSCALE), 0.0), 0.0, 1.0);
                    const double f[3][4] = {
                        {0.2126 + 0.7874 * s, 0.7152 - 0.7152 * s, 0.0722 - 0.0722 * s, 0.0},
                        {0.2126 - 0.2126 * s, 0.7152 + 0.2848 * s, 0.0722 - 0.0722 * s, 0.0},
                        {0.2126 - 0.2126 * s, 0.7152 - 0.7152 * s, 0.0722 + 0.9278 * s, 0.0}
                    };
                    mulLeft(f); hasColorMat = true;
                }
                if (optBag->has(prop::PROP_SEPIA))
                {
                    const double s = 1.0 - std::clamp(parseUnitRatio(optBag->span(prop::PROP_SEPIA), 0.0), 0.0, 1.0);
                    const double f[3][4] = {
                        {0.393 + 0.607 * s, 0.769 - 0.769 * s, 0.189 - 0.189 * s, 0.0},
                        {0.349 - 0.349 * s, 0.686 + 0.314 * s, 0.168 - 0.168 * s, 0.0},
                        {0.272 - 0.272 * s, 0.534 - 0.534 * s, 0.131 + 0.869 * s, 0.0}
                    };
                    mulLeft(f); hasColorMat = true;
                }
                if (optBag->has(prop::PROP_INVERT))
                {
                    const double p = std::clamp(parseUnitRatio(optBag->span(prop::PROP_INVERT), 0.0), 0.0, 1.0);
                    const double d = 1.0 - 2.0 * p;
                    const double f[3][4] = {{d, 0.0, 0.0, p}, {0.0, d, 0.0, p}, {0.0, 0.0, d, p}};
                    mulLeft(f); hasColorMat = true;
                }
                if (optBag->has(prop::PROP_HUE_ROTATE))
                {
                    const double a = parseAngleRad(optBag->span(prop::PROP_HUE_ROTATE));
                    const double c = std::cos(a), s = std::sin(a);
                    const double f[3][4] = {
                        {0.213 + 0.787 * c - 0.213 * s, 0.715 - 0.715 * c - 0.715 * s, 0.072 - 0.072 * c + 0.928 * s, 0.0},
                        {0.213 - 0.213 * c + 0.143 * s, 0.715 + 0.285 * c + 0.140 * s, 0.072 - 0.072 * c - 0.283 * s, 0.0},
                        {0.213 - 0.213 * c - 0.787 * s, 0.715 - 0.715 * c + 0.715 * s, 0.072 + 0.928 * c + 0.072 * s, 0.0}
                    };
                    mulLeft(f); hasColorMat = true;
                }
                if (allowTextShadow && optBag->has(prop::PROP_TEXT_SHADOW))
                {
                    const StringSpan ts = trim_span(optBag->span(prop::PROP_TEXT_SHADOW));
                    if (!ts.empty() && !span_equals_icase_n(ts, "none", 4u))
                    {
                        float ox = 0.0f, oy = 0.0f, bl = 0.0f, sp = 0.0f;
                        u32 sc = RGBA_OPAQUE_BLACK;
                        bool inset = false, valid = false;
                        parseCssBoxShadow(ts, boxW, boxH, stageW, stageH, ox, oy, bl, sp, sc, inset, valid);
                        if (valid && (sc >> 24) != 0u && stepCount < 16u)
                        {
                            flushPendingLinear();
                            FilterStep &s = steps[stepCount++];
                            s.kind = FilterStepKind::DropShadow;
                            s.u.ds.p0 = ox; s.u.ds.p1 = oy; s.u.ds.p2 = bl; s.u.ds.col = sc;
                        }
                    }
                }
            }
            (void)optSurf;
            (void)shadowLocked;
            flushPendingLinear();

            if (stepCount == 0u) return false;

            (void)mgr; (void)setupInput;
            assert(position != nullptr && "compileCssFilterToSpec requires owning Position<>");
            u16 sidColor = 0u, sidAlpha = 0u, sidBlur = 0u, sidDrop = 0u;
            ensureCssFilterSchemas(sidColor, sidAlpha, sidBlur, sidDrop);
            auto &fxArena = position->fx_arena();
            auto &specs   = position->specs();
            Spec &spec    = specs.mut(targetSlot);
            const u16 ownerArg = (positionSlot != INVALID_U32) ? static_cast<u16>(positionSlot) : 0xFFFFu;
            bool admittedAny = false;

            for (u32 si = 0u; si < stepCount; ++si)
            {
                const FilterStep &st = steps[si];
                if (st.kind == FilterStepKind::Blur && sidBlur != 0u)
                {
                    // True 2-pass separable 1D Gaussian blur (9+9 = 18 taps @ 100% full resolution!)
                    const u16 pad = static_cast<u16>(std::ceil(static_cast<double>(st.u.ds.p0) * 1.5));
                    const u16 halo = std::max<u16>(pad, 16u);
                    static constexpr float kAxes[2][2] = {{1.0f, 0.0f}, {0.0f, 1.0f}};
                    for (u32 axisIdx = 0u; axisIdx < 2u; ++axisIdx)
                    {
                        const u16 fxSlot = fxArena.instantiate_from_schema(sidBlur, ownerArg);
                        if (fxSlot != effect_catalog::FxArena::kInvalidSlot)
                        {
                            fxArena.set_param_by_name(fxSlot, "axis", kAxes[axisIdx][0], kAxes[axisIdx][1], 0.0f, 0.0f, 2u);
                            fxArena.set_param_by_name(fxSlot, "radius", st.u.ds.p0);
                            if (positionSlot != INVALID_U32) position->effects(positionSlot).attach(fxSlot);
                            if (effect::admit_item_gpu_fx(specs, fxArena, spec, sidBlur, fxSlot, pad, halo, 0u, 0u))
                                admittedAny = true;
                        }
                    }
                }
                else if (st.kind == FilterStepKind::DropShadow && sidDrop != 0u)
                {
                    // Unified Surface Projection Law (parallel = 1, BehindSelf = 1, 2-pass separable Gaussian blur!)
                    const u16 fxSlot = fxArena.instantiate_from_schema(sidDrop, ownerArg);
                    if (fxSlot != effect_catalog::FxArena::kInvalidSlot)
                    {
                        const ColorRGBA c = ColorRGBA::from_packed(st.u.ds.col);
                        fxArena.set_param_by_name(fxSlot, "offset", st.u.ds.p0, st.u.ds.p1, 0.0f, 0.0f, 2u);
                        fxArena.set_param_by_name(fxSlot, "blur", st.u.ds.p2);
                        fxArena.set_param_by_name(fxSlot, "opacity", 1.0f);
                        fxArena.set_param_by_name(fxSlot, "silhouette", 1.0f);
                        fxArena.set_param_by_name(fxSlot, "layer_mode", 1.0f);
                        fxArena.set_param_by_name(fxSlot, "color", c.r, c.g, c.b, c.a, 4u);
                        if (positionSlot != INVALID_U32) position->effects(positionSlot).attach(fxSlot);
                        const double ext = std::max(0.0, static_cast<double>(st.u.ds.p2) * 1.6 + 2.0);
                        const u16 pad = static_cast<u16>(std::ceil(ext + std::max(std::fabs(st.u.ds.p0), std::fabs(st.u.ds.p1))));
                        const u16 halo = std::max<u16>(pad, 16u);
                        if (effect::admit_item_gpu_fx(specs, fxArena, spec, sidDrop, fxSlot, pad, halo, 0u, 0u))
                            admittedAny = true;
                    }
                }
                else if (st.kind == FilterStepKind::ColorMat && sidColor != 0u)
                {
                    const u16 fxSlot = fxArena.instantiate_from_schema(sidColor, ownerArg);
                    if (fxSlot != effect_catalog::FxArena::kInvalidSlot)
                    {
                        fxArena.set_param_by_name(fxSlot, "m0", st.u.mat[0], st.u.mat[1], st.u.mat[2], st.u.mat[3], 4u);
                        fxArena.set_param_by_name(fxSlot, "m1", st.u.mat[4], st.u.mat[5], st.u.mat[6], st.u.mat[7], 4u);
                        fxArena.set_param_by_name(fxSlot, "m2", st.u.mat[8], st.u.mat[9], st.u.mat[10], st.u.mat[11], 4u);
                        if (positionSlot != INVALID_U32) position->effects(positionSlot).attach(fxSlot);
                        if (effect::admit_item_gpu_fx(specs, fxArena, spec, sidColor, fxSlot, 0u, 0u, 0u, 0u))
                            admittedAny = true;
                    }
                }
                else if (st.kind == FilterStepKind::Alpha && sidAlpha != 0u)
                {
                    const u16 fxSlot = fxArena.instantiate_from_schema(sidAlpha, ownerArg);
                    if (fxSlot != effect_catalog::FxArena::kInvalidSlot)
                    {
                        fxArena.set_param_by_name(fxSlot, "alpha", st.u.ds.p0);
                        if (positionSlot != INVALID_U32) position->effects(positionSlot).attach(fxSlot);
                        if (effect::admit_item_gpu_fx(specs, fxArena, spec, sidAlpha, fxSlot, 0u, 0u, 0u, 0u))
                            admittedAny = true;
                    }
                }
            }

            if (admittedAny)
            {
                if (hasBlur && optHasSurf) *optHasSurf = true;
                spec.rehash();
                if (position && positionSlot != INVALID_U32)
                {
                    cn::set_spec(position->ctrl(positionSlot), true);
                    if (spec.has_time_fx()) position->mark_slot_intrinsic_visual(positionSlot);
                }
            }
            return admittedAny;
        }

        struct KeyframeCompileContext
        {
            const JsonReader &json;
            u32 itemStart = 0;
            u32 tracksStart = 0;
            u32 tracksEnd = 0;
            double durationMs = 0.0;
            u32 slot = 0;
            const TimelineItem &item;
            float baseOpacity = 1.0f;
            double baseScaleX = 1.0;
            double baseScaleY = 1.0;
            const double *geometry = nullptr;
            const CssTransformOrigin &baseOrigin;
            double stageWidth = 0.0;
            double stageHeight = 0.0;
            EngineManager &manager;
            char *setupInput = nullptr;
            Position<> *position = nullptr;
            const char *baseContentUtf8 = nullptr;
            u32 baseContentLen = 0;
            char *scratchBuf = nullptr;
            u32 scratchCap = 0;
            prop::Bits blockedKfProps{};
            Surface baseSurface{};
            bool hasBaseSurface = false;
            const CurveTable *parentCurves = nullptr;
        };

        struct KeyframeCompileResult
        {
            u32 contentMask = 0;
            u32 hasSpatial = 0;
            prop::Bits kfProps{};
        };

        inline void storeSceneJsonSpanValue(
            const JsonReader &json,
            u32 valueStart,
            u32 valueEnd,
            prop::Id propId,
            prop::Bag &out,
            u8 origin)
        {
            if (propId >= prop::STANDARD_PROP_COUNT || spanIsNull(json, valueStart, valueEnd))
                return;
            constexpr u32 kStackTmp = 2048u;
            MultiArray<char, kStackTmp> tmp;
            if (valueStart < valueEnd && json.readStringValue(valueStart, valueEnd, tmp.data(), kStackTmp))
            {
                out.set(propId, StringSpan::from_cstr(tmp.data()), origin);
                return;
            }
            const u32 spanLen = (valueEnd > valueStart) ? (valueEnd - valueStart) : 0u;
            if (spanLen >= kStackTmp) [[unlikely]]
            {
                AlignedPtr<char[]> big = make_unique_aligned_uninit<char[]>(spanLen + 1u);
                if (big && json.readStringValue(valueStart, valueEnd, big.get(), spanLen + 1u))
                {
                    out.set(propId, StringSpan::from_cstr(big.get()), origin);
                    return;
                }
            }
            u32 used = 0u;
            if (!json.copySpan(valueStart, valueEnd, tmp.data(), kStackTmp, used) || used >= kStackTmp)
                return;
            tmp[used] = '\0';
            out.set(propId, StringSpan{tmp.data(), used}, origin);
        }

        template <bool RootPass, bool CaptureMeta, u8 Origin>
        void scanSceneObjectFields(
            const JsonReader &json,
            u32 objectStart,
            u32 objectEnd,
            prop::Bag &out)
        {
            if (!json.isObject(objectStart, objectEnd))
                return;
            u32 cursor = objectStart + 1;
            MultiArray<char, MAX_TOKEN_TEXT> keyBuf;
            while (cursor < objectEnd)
            {
                u32 ks = 0, ke = 0, vs = 0, ve = 0;
                if (!json.nextObjectField(cursor, objectEnd, ks, ke, vs, ve))
                    break;
                if (!json.readStringValue(ks, ke, keyBuf.data(), static_cast<u32>(keyBuf.size())))
                    continue;
                const u32 keyLen = static_cast<u32>(std::strlen(keyBuf.data()));
                if constexpr (RootPass)
                {
                    if constexpr (CaptureMeta)
                    {
                        if (keyLen == 6 && std::memcmp(keyBuf.data(), "offset", 6) == 0)
                        {
                            if (!out.hasOffset)
                            {
                                out.offsetStart = vs;
                                out.offsetEnd = ve;
                                out.hasOffset = true;
                            }
                            continue;
                        }
                        if (keyLen == 7 && std::memcmp(keyBuf.data(), "content", 7) == 0)
                        {
                            if (!out.hasContent)
                            {
                                out.contentStart = vs;
                                out.contentEnd = ve;
                                out.hasContent = true;
                            }
                            continue;
                        }
                    }
                    if (keyLen == 5 && std::memcmp(keyBuf.data(), "style", 5) == 0)
                    {
                        if (!out.hasStyle)
                        {
                            out.styleStart = vs;
                            out.styleEnd = ve;
                            out.hasStyle = true;
                        }
                        continue;
                    }
                    if (keyLen == 3 && std::memcmp(keyBuf.data(), "css", 3) == 0)
                    {
                        if (!out.hasCss)
                        {
                            out.cssStart = vs;
                            out.cssEnd = ve;
                            out.hasCss = true;
                        }
                        continue;
                    }
                }
                const StringSpan keySpan{keyBuf.data(), keyLen};
                if (prop::is_custom_var_name(keySpan))
                {
                    if (!spanIsNull(json, vs, ve))
                    {
                        MultiArray<char, 512> vTmp;
                        u32 used = 0u;
                        if (json.readStringValue(vs, ve, vTmp.data(), static_cast<u32>(vTmp.size())))
                            out.set_var(keySpan, StringSpan::from_cstr(vTmp.data()), Origin);
                        else if (json.copySpan(vs, ve, vTmp.data(), static_cast<u32>(vTmp.size()), used) && used < vTmp.size())
                            out.set_var(keySpan, StringSpan{vTmp.data(), used}, Origin);
                    }
                    continue;
                }
                const prop::Id propId = prop::find_prop_id(keySpan);
                if (propId < prop::STANDARD_PROP_COUNT)
                    storeSceneJsonSpanValue(json, vs, ve, propId, out, Origin);
            }
        }

        template <u8 Origin>
        void scanSceneCssDeclarations(
            const JsonReader &json,
            u32 valueStart,
            u32 valueEnd,
            prop::Bag &out)
        {
            MultiArray<char, MAX_CSS_DECLARATION_TEXT> declarations;
            declarations[0] = '\0';
            if (!json.readStringValue(valueStart, valueEnd, declarations.data(), static_cast<u32>(declarations.size())))
                return;
            const u32 length = static_cast<u32>(std::strlen(declarations.data()));
            u32 declarationStart = 0;
            u32 depth = 0;
            char quote = '\0';
            for (u32 pos = 0; pos <= length; ++pos)
            {
                const char current = (pos < length) ? declarations[pos] : ';';
                if (quote)
                {
                    if (current == quote) quote = '\0';
                    continue;
                }
                if (current == '\'' || current == '"')
                {
                    quote = current;
                    continue;
                }
                if (current == '(') ++depth;
                else if (current == ')' && depth) --depth;
                if (current != ';' || depth)
                    continue;

                u32 colon = declarationStart;
                while (colon < pos && declarations[colon] != ':') ++colon;
                if (colon < pos)
                {
                    u32 ks = declarationStart;
                    while (ks < colon && is_ascii_space(declarations[ks])) ++ks;
                    u32 ke = colon;
                    while (ke > ks && is_ascii_space(declarations[ke - 1])) --ke;

                    const StringSpan declKey{declarations.data() + ks, ke - ks};
                    if (prop::is_custom_var_name(declKey))
                    {
                        u32 vs = colon + 1;
                        while (vs < pos && is_ascii_space(declarations[vs])) ++vs;
                        u32 ve = pos;
                        while (ve > vs && is_ascii_space(declarations[ve - 1])) --ve;
                        if (ve > vs)
                            out.set_var(declKey, StringSpan{declarations.data() + vs, ve - vs}, Origin);
                        declarationStart = pos + 1;
                        continue;
                    }
                    prop::Id propId = prop::find_prop_id(declKey);
                    if (propId == prop::INVALID_PROPERTY_ID)
                    {
                        MultiArray<char, MAX_TEMPLATE_NAME> normalizedKey;
                        u32 normLen = 0;
                        bool overflowed = false;
                        for (u32 i = ks; i < ke; ++i)
                        {
                            const char ch = declarations[i];
                            if (ch >= 'A' && ch <= 'Z')
                            {
                                if (normLen + 2 >= normalizedKey.size()) { overflowed = true; break; }
                                normalizedKey[normLen++] = '-';
                                normalizedKey[normLen++] = ascii_lower(ch);
                            }
                            else
                            {
                                if (normLen + 1 >= normalizedKey.size()) { overflowed = true; break; }
                                normalizedKey[normLen++] = ascii_lower(ch);
                            }
                        }
                        if (!overflowed)
                            propId = prop::find_prop_id(StringSpan{normalizedKey.data(), normLen});
                    }
                    if (propId < prop::STANDARD_PROP_COUNT)
                    {
                        u32 vs = colon + 1;
                        while (vs < pos && is_ascii_space(declarations[vs])) ++vs;
                        u32 ve = pos;
                        while (ve > vs && is_ascii_space(declarations[ve - 1])) --ve;
                        if (ve > vs)
                        {
                            out.set(propId, StringSpan{declarations.data() + vs, ve - vs}, Origin);
                        }
                    }
                }
                declarationStart = pos + 1;
            }
        }

        template <bool CaptureMeta, u8 BaseOrigin = prop::ORIGIN_ITEM>
        inline void scanScenePropsSinglePass(
            const JsonReader &json,
            u32 objectStart,
            u32 objectEnd,
            prop::Bag &out)
        {
            constexpr u8 StyleOrig = (BaseOrigin > prop::ORIGIN_STYLE) ? BaseOrigin : prop::ORIGIN_STYLE;
            constexpr u8 CssOrig   = (BaseOrigin > prop::ORIGIN_CSS)   ? BaseOrigin : prop::ORIGIN_CSS;
            out.reset();
            scanSceneObjectFields<true, CaptureMeta, BaseOrigin>(json, objectStart, objectEnd, out);
            if (out.hasStyle)
            {
                if (json.isObject(out.styleStart, out.styleEnd))
                    scanSceneObjectFields<false, false, StyleOrig>(json, out.styleStart, out.styleEnd, out);
                else
                    scanSceneCssDeclarations<StyleOrig>(json, out.styleStart, out.styleEnd, out);
            }
            if (out.hasCss)
            {
                if (json.isObject(out.cssStart, out.cssEnd))
                    scanSceneObjectFields<false, false, CssOrig>(json, out.cssStart, out.cssEnd, out);
                else
                    scanSceneCssDeclarations<CssOrig>(json, out.cssStart, out.cssEnd, out);
            }
            if (out.varCount > 0u && !out.hasVarRef.empty())
                out.resolve_vars_inplace();
        }

        using UniversalKfMedia = Media<MediaType::Text, TextBlock>;

        [[nodiscard]] inline bool isSpatialTrackPropId(prop::Id pid) noexcept
        {
            return pid == prop::PROP_LEFT || pid == prop::PROP_TOP ||
                   pid == prop::PROP_WIDTH || pid == prop::PROP_HEIGHT ||
                   pid == prop::PROP_TRANSLATE_X || pid == prop::PROP_TRANSLATE_Y ||
                   pid == prop::PROP_SCALE || pid == prop::PROP_SCALE_X || pid == prop::PROP_SCALE_Y;
        }

        [[nodiscard]] inline bool checkObjectTracksHaveSpatial(
            const JsonReader &json,
            u32 tracksStart,
            u32 tracksEnd) noexcept
        {
            if (!json.isObject(tracksStart, tracksEnd)) return false;
            u32 cur = jsonContainerBodyStart(json, tracksStart, tracksEnd);
            u32 ks = 0u, ke = 0u, vs = 0u, ve = 0u;
            MultiArray<char, 64> pk{};
            while (json.nextObjectField(cur, tracksEnd, ks, ke, vs, ve))
            {
                if (!json.readStringValue(ks, ke, pk.data(), static_cast<u32>(pk.size()))) continue;
                const prop::Id pid = prop::find_prop_id(StringSpan::from_cstr(pk.data()));
                if (isSpatialTrackPropId(pid)) return true;
            }
            return false;
        }

        KeyframeCompileResult compileItemTracks(
            KeyframeCompileContext &ctx,
            MediaType mediaType)
        {
            KeyframeCompileResult res{};
            if (!ctx.position) return res;
            ctx.position->clear_slot_tracks(ctx.slot);

            const bool hasSpatialGroup    = (mediaType != MediaType::Audio && mediaType != MediaType::None);
            const bool hasStyleColorGroup = (mediaType != MediaType::Audio && mediaType != MediaType::None);
            const bool hasTypographyGroup = (mediaType == MediaType::Text);
            if (!hasSpatialGroup || ctx.tracksStart >= ctx.tracksEnd ||
                !ctx.json.isObject(ctx.tracksStart, ctx.tracksEnd))
            {
                ctx.position->finalize_slot_tracks(ctx.slot, &res.kfProps, 0u);
                return res;
            }

            const prop::Bits &blocked = ctx.blockedKfProps;
            auto isBlocked = [&](prop::Id id) noexcept -> bool {
                return id < prop::STANDARD_PROP_COUNT && blocked.test_bit(id);
            };
            static const prop::Bits kSurfaceKfMask = []() noexcept {
                prop::Bits m{};
                for (u32 i = 0u; i < prop::STANDARD_PROP_COUNT; ++i)
                {
                    const auto &sc = prop::kSchemas[i];
                    if ((sc.flags & (prop::PROP_FLAG_SURFACE | prop::PROP_FLAG_KEYFRAMABLE)) ==
                            (prop::PROP_FLAG_SURFACE | prop::PROP_FLAG_KEYFRAMABLE) &&
                        sc.id != prop::PROP_BACKGROUND)
                    {
                        m.set_bit(i);
                    }
                }
                return m;
            }();

            KfArena &kfArena = ctx.position->keyframe_arena_mut();
            CurveTable itemCurves(ctx.parentCurves);
            (void)itemCurves.load(ctx.json, ctx.itemStart, kfArena);

            const TextBlock &bSlot = ctx.position->base_slot_block(ctx.slot);
            UniversalKfMedia baseUniversal{};
            static_cast<TextBlock&>(baseUniversal) = bSlot;
            baseUniversal.reg[0] = ctx.item.baseX;
            baseUniversal.reg[1] = ctx.item.baseY;
            baseUniversal.reg[2] = ctx.item.baseX + ctx.item.baseW;
            baseUniversal.reg[3] = ctx.item.baseY + ctx.item.baseH;
            baseUniversal.reg[4] = ctx.item.rotateDeg;
            baseUniversal.reg[5] = static_cast<float>(ctx.baseScaleX);
            baseUniversal.reg[6] = ctx.baseOpacity;
            baseUniversal.reg[text_reg::SHADOW_BLUR] = 0.0f;

            const Surface baseSurf = ctx.hasBaseSurface ? ctx.baseSurface : surf::make_default();

            constexpr u32 kMaxTracks = 64u;
            struct ParsedItemTrack {
                prop::Id propId = prop::INVALID_PROPERTY_ID;
                u32 count = 0u;
                MultiArray<ParsedTrackPointMeta, MAX_KEYFRAMES_PER_SLOT> metas{};
                MultiArray<u32, MAX_KEYFRAMES_PER_SLOT> segCurves{};
            };
            AlignedPtr<ParsedItemTrack[]> trArrPtr = make_unique_aligned_uninit<ParsedItemTrack[]>(kMaxTracks);
            auto *trArr = trArrPtr.get();
            u32 trCount = 0u;
            bool hasExplicitFillOrColorTrack = false;

            MultiArray<char, 64> propKey{};
            u32 tCur = jsonContainerBodyStart(ctx.json, ctx.tracksStart, ctx.tracksEnd);
            u32 pKs = 0u, pKe = 0u, arrS = 0u, arrE = 0u;
            while (trCount < kMaxTracks && ctx.json.nextObjectField(tCur, ctx.tracksEnd, pKs, pKe, arrS, arrE))
            {
                if (!ctx.json.readStringValue(pKs, pKe, propKey.data(), static_cast<u32>(propKey.size()))) continue;
                if (!ctx.json.isArray(arrS, arrE)) continue;
                const u32 keyLen = static_cast<u32>(std::strlen(propKey.data()));
                prop::Id pid = prop::find_prop_id(StringSpan{propKey.data(), keyLen});
                if (pid == prop::INVALID_PROPERTY_ID && cstr_equal(propKey.data(), "text"))
                    pid = prop::PROP_CONTENT;
                if (pid >= prop::STANDARD_PROP_COUNT || isBlocked(pid))
                    continue;
                if ((pid == prop::PROP_COLOR || pid == prop::PROP_FILL) &&
                    (isBlocked(prop::PROP_COLOR) || isBlocked(prop::PROP_FILL)))
                    continue;
                if ((pid == prop::PROP_BACKGROUND_COLOR || pid == prop::PROP_BACKGROUND) &&
                    (isBlocked(prop::PROP_BACKGROUND_COLOR) || isBlocked(prop::PROP_BACKGROUND)))
                    continue;
                if ((pid == prop::PROP_STROKE || pid == prop::PROP_STROKE_COLOR) &&
                    (isBlocked(prop::PROP_STROKE) || isBlocked(prop::PROP_STROKE_COLOR)))
                    continue;

                ParsedItemTrack &pt = trArr[trCount];
                pt.propId = pid;
                pt.count  = 0u;
                u32 ptCur = jsonContainerBodyStart(ctx.json, arrS, arrE);
                u32 ptS = 0u, ptE = 0u;
                while (pt.count < MAX_KEYFRAMES_PER_SLOT && ctx.json.nextArrayValue(ptCur, arrE, ptS, ptE))
                {
                    ParsedTrackPointMeta meta{};
                    if (!parseStrictTrackPoint(ctx.json, ptS, ptE, pt.count, ctx.durationMs, false, itemCurves, kfArena, meta))
                    {
                        pt.count = 0u;
                        break;
                    }
                    pt.metas[pt.count++] = meta;
                }
                if (pt.count == 0u) continue;
                sortAndResolveTrackSegments(pt.metas.data(), pt.count, kfArena, pt.segCurves.data());
                if (pid == prop::PROP_COLOR || pid == prop::PROP_FILL)
                    hasExplicitFillOrColorTrack = true;
                ++trCount;
            }

            if (trCount == 0u)
            {
                ctx.position->finalize_slot_tracks(ctx.slot, &res.kfProps, 0u);
                return res;
            }

            // Helpers for reading scalar/length/color track point values into registers
            auto readValSpan = [&](u32 vs, u32 ve, char *buf, u32 cap, u32 &outLen) noexcept -> bool {
                if (ctx.json.readStringValue(vs, ve, buf, cap))
                {
                    outLen = static_cast<u32>(std::strlen(buf));
                    return true;
                }
                u32 used = 0u;
                if (ctx.json.copySpan(vs, ve, buf, cap, used) && used < cap)
                {
                    buf[used] = '\0';
                    outLen = used;
                    return true;
                }
                return false;
            };
            auto stageSingleBoxGeom = [&](u32 flags, u32 widthS, u32 widthE, u32 heightS, u32 heightE,
                                          u32 leftS, u32 leftE, u32 topS, u32 topE) noexcept -> const double* {
                MultiArray<char, 128> tmp{};
                u32 kfInputOffset = 0u;
                auto stageField = [&](bool present, u32 fs, u32 fe) noexcept -> u32 {
                    if (!present || fs >= fe) return 0u;
                    u32 len = 0u;
                    if (!readValSpan(fs, fe, tmp.data(), static_cast<u32>(tmp.size()), len) || len == 0u) return 0u;
                    if (kfInputOffset + len > TIMELINE_SETUP_INPUT_CAPACITY) return 0u;
                    std::memcpy(ctx.setupInput + kfInputOffset, tmp.data(), len);
                    kfInputOffset += len;
                    return len;
                };
                const u32 wL = stageField((flags & TIMELINE_GEOMETRY_HAS_WIDTH) != 0u, widthS, widthE);
                const u32 hL = stageField((flags & TIMELINE_GEOMETRY_HAS_HEIGHT) != 0u, heightS, heightE);
                const u32 lL = stageField((flags & TIMELINE_GEOMETRY_HAS_LEFT) != 0u, leftS, leftE);
                const u32 tL = stageField((flags & TIMELINE_GEOMETRY_HAS_TOP) != 0u, topS, topE);
                return ctx.manager.computeTimelineKeyframeGeometry(
                    flags, ctx.stageWidth, ctx.stageHeight, ctx.geometry[4], ctx.geometry[5],
                    ctx.geometry[0], ctx.geometry[1], ctx.geometry[2], ctx.geometry[3],
                    wL, hL, lL, tL);
            };
            auto parseTranslateVal = [&](u32 vs, u32 ve, double refLen, double &outPx) noexcept -> bool {
                double n = 0.0;
                if (ctx.json.valueNumber(vs, ve, n) && std::isfinite(n))
                {
                    outPx = n;
                    return true;
                }
                MultiArray<char, 128> tmp{};
                u32 len = 0u;
                if (!readValSpan(vs, ve, tmp.data(), static_cast<u32>(tmp.size()), len) || len == 0u)
                    return false;
                return resolveStageLen(StringSpan{tmp.data(), len}, refLen, ctx.stageWidth, ctx.stageHeight, 0.0, outPx, ctx.stageWidth, ctx.stageHeight);
            };
            auto parseScalePairVal = [&](u32 vs, u32 ve, double &outSx, double &outSy) noexcept -> void {
                double n = 0.0;
                if (ctx.json.valueNumber(vs, ve, n) && std::isfinite(n))
                {
                    outSx = n;
                    outSy = n;
                    return;
                }
                MultiArray<char, 128> tmp{};
                u32 len = 0u;
                if (readValSpan(vs, ve, tmp.data(), static_cast<u32>(tmp.size()), len) && len > 0u)
                {
                    parse_css_scale_property(StringSpan{tmp.data(), len}, outSx, outSy);
                }
            };

            // Partition tracks: spatial vs non-spatial (UniversalKfMedia, Surface, Content)
            MultiArray<u32, kMaxTracks> spatialIdx{};
            u32 spatialCount = 0u;
            u32 surfTrackIdx = 0u;

            AlignedPtr<Keyframe<UniversalKfMedia>[]> kfBufPtr =
                make_unique_aligned_uninit<Keyframe<UniversalKfMedia>[]>(MAX_KEYFRAMES_PER_SLOT);
            auto *kfBuf = kfBufPtr.get();

            for (u32 ti = 0u; ti < trCount; ++ti)
            {
                const ParsedItemTrack &pt = trArr[ti];
                const prop::Id pid = pt.propId;
                if (isSpatialTrackPropId(pid))
                {
                    spatialIdx[spatialCount++] = ti;
                    continue;
                }

                // 1. Leaf Text Content Step Track
                if (pid == prop::PROP_CONTENT)
                {
                    if (hasTypographyGroup && ctx.scratchBuf)
                    {
                        auto &stepArena = ctx.position->steps();
                        stepArena.begin_slot(ctx.slot);
                        i32 earliest = std::numeric_limits<i32>::max();
                        for (u32 k = 0u; k < pt.count; ++k)
                        {
                            if (pt.metas[k].offsetMs < earliest) earliest = pt.metas[k].offsetMs;
                        }
                        if (ctx.baseContentUtf8 && ctx.baseContentLen > 0u && earliest > 0)
                        {
                            stepArena.add_step(ctx.slot, 0, ctx.baseContentUtf8, ctx.baseContentLen);
                        }
                        for (u32 k = 0u; k < pt.count; ++k)
                        {
                            if (ctx.json.readStringValue(pt.metas[k].valueStart, pt.metas[k].valueEnd, ctx.scratchBuf, ctx.scratchCap))
                            {
                                const u32 slen = static_cast<u32>(std::strlen(ctx.scratchBuf));
                                stepArena.add_step(ctx.slot, pt.metas[k].offsetMs, ctx.scratchBuf, slen);
                                res.contentMask |= (1u << k);
                            }
                        }
                        stepArena.finalize_slot(ctx.slot);
                        res.kfProps.set_bit(prop::PROP_CONTENT);
                    }
                    continue;
                }

                // 2. Surface Track (borderRadius, border, boxShadow, clipPath, objectPosition, ...)
                if (kSurfaceKfMask.test_bit(pid))
                {
                    AlignedPtr<Keyframe<surf::TrackCodec>[]> skfPtr =
                        make_unique_aligned_uninit<Keyframe<surf::TrackCodec>[]>(MAX_KEYFRAMES_PER_SLOT);
                    auto *skfArr = skfPtr.get();
                    u32 unionSurfModReg = 0u;
                    bool surfChangedBits = false;
                    prop::Bag tmpBag;
                    for (u32 k = 0u; k < pt.count; ++k)
                    {
                        Surface sFrame = baseSurf;
                        bool kfSurfFlag = ctx.hasBaseSurface;
                        u32 modReg = 0u;
                        tmpBag.reset();
                        storeSceneJsonSpanValue(ctx.json, pt.metas[k].valueStart, pt.metas[k].valueEnd, pid, tmpBag, prop::ORIGIN_STYLE);
                        populateSurfaceFromBag(tmpBag, mediaType, ctx.geometry[2], ctx.geometry[3],
                                               ctx.stageWidth, ctx.stageHeight, ctx.manager, ctx.setupInput,
                                               &blocked, sFrame, kfSurfFlag, &modReg);
                        unionSurfModReg |= modReg;
                        if (sFrame.bits.words[0] != baseSurf.bits.words[0]) surfChangedBits = true;
                        skfArr[k].offsetMs = pt.metas[k].offsetMs;
                        skfArr[k].curve    = pt.segCurves[k];
                        static_cast<Surface&>(skfArr[k].state) = sFrame;
                    }
                    Mask<u64[Surface::kRegBlocks]> surfForceMask{};
                    for (u32 r = 0u; r < Surface::kFloatCount; ++r)
                    {
                        if ((unionSurfModReg & (1u << r)) != 0u) surfForceMask.set_bit(r);
                    }
                    if (unionSurfModReg != 0u || surfChangedBits)
                    {
                        ctx.position->add_surface_track(
                            ctx.slot, skfArr, pt.count, baseSurf, curve::CURVE_LINEAR, surfForceMask, surfTrackIdx == 0u);
                        ++surfTrackIdx;
                        res.kfProps.set_bit(pid);
                        res.hasSpatial = 1u;
                    }
                    continue;
                }

                // 3. UniversalKfMedia Non-Spatial Properties (opacity, rotate, colors, visibility, Channel::Scalar)
                Mask<u64[1]> propForceMask{};
                MultiArray<char, 256> txtVal{};
                u32 txtLen = 0u;
                bool touched = false;

                const bool isNonTextBgAsFill = (!hasTypographyGroup && !hasExplicitFillOrColorTrack &&
                                                (pid == prop::PROP_BACKGROUND_COLOR || pid == prop::PROP_BACKGROUND));
                const bool isFillProp = (pid == prop::PROP_FILL || pid == prop::PROP_COLOR || isNonTextBgAsFill);
                const bool isBgProp   = (hasTypographyGroup && (pid == prop::PROP_BACKGROUND_COLOR || pid == prop::PROP_BACKGROUND));
                const bool isStkProp  = (pid == prop::PROP_STROKE || pid == prop::PROP_STROKE_COLOR);
                const prop::Schema &sc = prop::kSchemas[pid];
                const bool isScalarSchema = (!isFillProp && !isBgProp && !isStkProp &&
                                             pid != prop::PROP_OPACITY && pid != prop::PROP_ROTATE &&
                                             pid != prop::PROP_VISIBILITY && pid != prop::PROP_DISPLAY &&
                                             sc.chan == prop::Channel::Scalar &&
                                             (((sc.flags & prop::PROP_FLAG_INHERITABLE) == 0u) || hasTypographyGroup));

                for (u32 k = 0u; k < pt.count; ++k)
                {
                    kfBuf[k].offsetMs = pt.metas[k].offsetMs;
                    kfBuf[k].curve    = pt.segCurves[k];
                    kfBuf[k].state    = baseUniversal;
                    const u32 vs = pt.metas[k].valueStart;
                    const u32 ve = pt.metas[k].valueEnd;

                    if (pid == prop::PROP_OPACITY)
                    {
                        double op = ctx.baseOpacity;
                        if (parseTrackScalarOrPercent(ctx.json, vs, ve, true, op))
                        {
                            kfBuf[k].state.reg[text_reg::OPACITY] = static_cast<float>(op);
                        }
                        propForceMask.set_bit(text_reg::OPACITY);
                        touched = true;
                    }
                    else if (pid == prop::PROP_ROTATE)
                    {
                        double deg = ctx.item.rotateDeg;
                        if (parseTrackAngleDeg(ctx.json, vs, ve, deg))
                        {
                            kfBuf[k].state.reg[text_reg::ROTATE_DEG] = static_cast<float>(deg);
                        }
                        propForceMask.set_bit(text_reg::ROTATE_DEG);
                        touched = true;
                    }
                    else if (isFillProp)
                    {
                        if (readValSpan(vs, ve, txtVal.data(), static_cast<u32>(txtVal.size()), txtLen))
                        {
                            const u32 packed = parseStagedTimelineColor(
                                ctx.manager, ctx.setupInput, txtVal.data(), baseUniversal.template get_value<u32, text_reg::COLOR>());
                            kfBuf[k].state.template set_value<text_reg::COLOR>(packed);
                        }
                        propForceMask.set_bit(text_reg::COLOR);
                        touched = true;
                    }
                    else if (isBgProp)
                    {
                        if (readValSpan(vs, ve, txtVal.data(), static_cast<u32>(txtVal.size()), txtLen))
                        {
                            const u32 packed = parseStagedTimelineColor(
                                ctx.manager, ctx.setupInput, txtVal.data(), baseUniversal.template get_value<u32, text_reg::BG_COLOR>());
                            kfBuf[k].state.template set_value<text_reg::BG_COLOR>(packed);
                        }
                        propForceMask.set_bit(text_reg::BG_COLOR);
                        touched = true;
                    }
                    else if (isStkProp)
                    {
                        if (readValSpan(vs, ve, txtVal.data(), static_cast<u32>(txtVal.size()), txtLen))
                        {
                            const u32 packed = parseStagedTimelineColor(
                                ctx.manager, ctx.setupInput, txtVal.data(), baseUniversal.template get_value<u32, text_reg::STROKE_COLOR>());
                            kfBuf[k].state.template set_value<text_reg::STROKE_COLOR>(packed);
                        }
                        propForceMask.set_bit(text_reg::STROKE_COLOR);
                        touched = true;
                    }
                    else if (pid == prop::PROP_VISIBILITY || pid == prop::PROP_DISPLAY)
                    {
                        if (readValSpan(vs, ve, txtVal.data(), static_cast<u32>(txtVal.size()), txtLen))
                        {
                            const StringSpan vSp{txtVal.data(), txtLen};
                            const bool hid = (pid == prop::PROP_VISIBILITY)
                                ? (span_equals_icase_n(vSp, "hidden", 6u) || span_equals_icase_n(vSp, "collapse", 8u) ||
                                   span_equals_icase_n(vSp, "false", 5u))
                                : span_equals_icase_n(vSp, "none", 4u);
                            kfBuf[k].state.template set_value<text_bit::CSS_HIDDEN, 1>(hid);
                        }
                        touched = true;
                    }
                    else if (pid == prop::PROP_START_OFFSET)
                    {
                        double offVal = 0.0;
                        bool isPct = false;
                        if (ctx.json.valueNumber(vs, ve, offVal) && std::isfinite(offVal))
                        {
                        }
                        else if (readValSpan(vs, ve, txtVal.data(), static_cast<u32>(txtVal.size()), txtLen))
                        {
                            const StringSpan s = trim_span(StringSpan{txtVal.data(), txtLen});
                            u32 consumed = 0u;
                            if (parse_css_number_prefix(s, offVal, &consumed))
                            {
                                const StringSpan u = trim_span(StringSpan{s.data + consumed, s.length - consumed});
                                if (!u.empty() && u.data[0] == '%')
                                {
                                    isPct = true;
                                    offVal *= 0.01;
                                }
                            }
                        }
                        if (auto *cv = ctx.position->curves().find_mut(ctx.slot))
                        {
                            cv->flags |= 2u;
                            if (isPct) cv->startOffsetPct = 1.0f;
                        }
                        kfBuf[k].state.reg[text_reg::FLOW_WEIGHT] = static_cast<float>(offVal);
                        propForceMask.set_bit(text_reg::FLOW_WEIGHT);
                        touched = true;
                    }
                    else if (isScalarSchema)
                    {
                        double val = static_cast<double>(baseUniversal.reg[sc.slot]);
                        bool gotVal = ctx.json.valueNumber(vs, ve, val);
                        if (!gotVal && readValSpan(vs, ve, txtVal.data(), static_cast<u32>(txtVal.size()), txtLen))
                        {
                            double parsed = val;
                            if (parse_css_number_prefix(StringSpan{txtVal.data(), txtLen}, parsed))
                            {
                                val = parsed;
                                gotVal = true;
                            }
                        }
                        if (gotVal && std::isfinite(val))
                        {
                            if ((sc.flags & prop::PROP_FLAG_POS_GT0) != 0u)
                            {
                                const double minV = (pid == prop::PROP_FONT_SIZE) ? 1.0 : 0.1;
                                if (val < minV) val = minV;
                            }
                            else if ((sc.flags & prop::PROP_FLAG_NON_NEG) != 0u)
                            {
                                if (val < 0.0) val = 0.0;
                            }
                            kfBuf[k].state.reg[sc.slot] = static_cast<float>(val);
                        }
                        propForceMask.set_bit(sc.slot);
                        touched = true;
                    }
                }

                if (touched)
                {
                    ctx.position->add_slot_track<UniversalKfMedia>(
                        ctx.slot, kfBuf, pt.count, baseUniversal, curve::CURVE_LINEAR, false, true, propForceMask);
                    if (isFillProp) res.kfProps.set_bit(prop::PROP_COLOR);
                    else if (isBgProp) res.kfProps.set_bit(prop::PROP_BACKGROUND_COLOR);
                    else if (isStkProp) res.kfProps.set_bit(prop::PROP_STROKE_COLOR);
                    else if (pid == prop::PROP_VISIBILITY || pid == prop::PROP_DISPLAY) res.kfProps.set_bit(prop::PROP_VISIBILITY);
                    else res.kfProps.set_bit(pid);
                    res.hasSpatial = 1u;
                }
            }

            // 4. Spatial Geometry Tracks: Case 1 (Unified Pure Box Fast Path) vs Case 2 (SpatialFrame Decomp)
            if (spatialCount > 0u)
            {
                bool useUnifiedFastPath = true;
                const ParsedItemTrack &refTr = trArr[spatialIdx[0]];
                for (u32 k = 0u; k + 1u < refTr.count; ++k)
                {
                    if ((refTr.segCurves[k] & curve::CURVE_FLAG_DYNAMIC) != 0u)
                    {
                        useUnifiedFastPath = false;
                        break;
                    }
                }
                for (u32 si = 1u; si < spatialCount && useUnifiedFastPath; ++si)
                {
                    const ParsedItemTrack &other = trArr[spatialIdx[si]];
                    if (other.count != refTr.count)
                    {
                        useUnifiedFastPath = false;
                        break;
                    }
                    for (u32 k = 0u; k < refTr.count; ++k)
                    {
                        if (other.metas[k].offsetMs != refTr.metas[k].offsetMs ||
                            other.segCurves[k] != refTr.segCurves[k])
                        {
                            useUnifiedFastPath = false;
                            break;
                        }
                    }
                }

                Position<>::SpatialFrame baseSf{};
                baseSf.reg[0] = static_cast<float>(ctx.geometry[0]);
                baseSf.reg[1] = static_cast<float>(ctx.geometry[1]);
                baseSf.reg[2] = static_cast<float>(ctx.geometry[2]);
                baseSf.reg[3] = static_cast<float>(ctx.geometry[3]);
                baseSf.reg[4] = 0.0f;
                baseSf.reg[5] = 0.0f;
                baseSf.reg[6] = static_cast<float>(ctx.baseScaleX);
                baseSf.reg[7] = static_cast<float>(ctx.baseScaleY);
                baseSf.reg[8] = static_cast<float>(ctx.baseOrigin.x);
                baseSf.reg[9] = static_cast<float>(ctx.baseOrigin.y);
                baseSf.bits.set_bit(0u, ctx.baseOrigin.isPixelX);
                baseSf.bits.set_bit(1u, ctx.baseOrigin.isPixelY);

                if (useUnifiedFastPath)
                {
                    Mask<u64[1]> spatialForceMask{};
                    for (u32 k = 0u; k < refTr.count; ++k)
                    {
                        u32 geomFlags = 0u;
                        u32 wS = 0u, wE = 0u, hS = 0u, hE = 0u, lS = 0u, lE = 0u, tS = 0u, tE = 0u;
                        double tx = 0.0, ty = 0.0;
                        double sx = ctx.baseScaleX, sy = ctx.baseScaleY;

                        for (u32 si = 0u; si < spatialCount; ++si)
                        {
                            const ParsedItemTrack &spTr = trArr[spatialIdx[si]];
                            const u32 vs = spTr.metas[k].valueStart;
                            const u32 ve = spTr.metas[k].valueEnd;
                            switch (spTr.propId)
                            {
                                case prop::PROP_LEFT:        geomFlags |= TIMELINE_GEOMETRY_HAS_LEFT;   lS = vs; lE = ve; break;
                                case prop::PROP_TOP:         geomFlags |= TIMELINE_GEOMETRY_HAS_TOP;    tS = vs; tE = ve; break;
                                case prop::PROP_WIDTH:       geomFlags |= TIMELINE_GEOMETRY_HAS_WIDTH;  wS = vs; wE = ve; break;
                                case prop::PROP_HEIGHT:      geomFlags |= TIMELINE_GEOMETRY_HAS_HEIGHT; hS = vs; hE = ve; break;
                                case prop::PROP_TRANSLATE_X: (void)parseTranslateVal(vs, ve, ctx.geometry[2], tx); break;
                                case prop::PROP_TRANSLATE_Y: (void)parseTranslateVal(vs, ve, ctx.geometry[3], ty); break;
                                case prop::PROP_SCALE:       parseScalePairVal(vs, ve, sx, sy); break;
                                case prop::PROP_SCALE_X:     (void)parseTrackScalarOrPercent(ctx.json, vs, ve, false, sx); break;
                                case prop::PROP_SCALE_Y:     (void)parseTrackScalarOrPercent(ctx.json, vs, ve, false, sy); break;
                                default: break;
                            }
                        }

                        double ux = ctx.geometry[0], uy = ctx.geometry[1];
                        double uw = ctx.geometry[2], uh = ctx.geometry[3];
                        if (geomFlags != 0u)
                        {
                            if (const double *g = stageSingleBoxGeom(geomFlags, wS, wE, hS, hE, lS, lE, tS, tE))
                            {
                                ux = g[0]; uy = g[1]; uw = g[2]; uh = g[3];
                            }
                        }
                        ux += tx;
                        uy += ty;

                        double oxPx = 0.0, oyPx = 0.0;
                        ctx.baseOrigin.resolve(uw, uh, oxPx, oyPx);
                        const double stageOx = ux + oxPx;
                        const double stageOy = uy + oyPx;
                        const float fx = static_cast<float>(stageOx + (ux - stageOx) * sx);
                        const float fy = static_cast<float>(stageOy + (uy - stageOy) * sy);
                        const float fw = static_cast<float>(uw * sx);
                        const float fh = static_cast<float>(uh * sy);

                        kfBuf[k].offsetMs = refTr.metas[k].offsetMs;
                        kfBuf[k].curve    = refTr.segCurves[k];
                        kfBuf[k].state    = baseUniversal;
                        kfBuf[k].state.reg[0] = fx;
                        kfBuf[k].state.reg[1] = fy;
                        kfBuf[k].state.reg[2] = fx + fw;
                        kfBuf[k].state.reg[3] = fy + fh;
                        kfBuf[k].state.reg[5] = static_cast<float>(sx);
                    }
                    for (u32 si = 0u; si < spatialCount; ++si)
                    {
                        const prop::Id pid = trArr[spatialIdx[si]].propId;
                        res.kfProps.set_bit(pid);
                        if (pid == prop::PROP_TRANSLATE_X || pid == prop::PROP_LEFT) {
                            res.kfProps.set_bit(prop::PROP_LEFT);
                            spatialForceMask.set_bit(0u);
                            spatialForceMask.set_bit(2u);
                        } else if (pid == prop::PROP_TRANSLATE_Y || pid == prop::PROP_TOP) {
                            res.kfProps.set_bit(prop::PROP_TOP);
                            spatialForceMask.set_bit(1u);
                            spatialForceMask.set_bit(3u);
                        } else if (pid == prop::PROP_WIDTH) {
                            spatialForceMask.set_bit(0u);
                            spatialForceMask.set_bit(2u);
                        } else if (pid == prop::PROP_HEIGHT) {
                            spatialForceMask.set_bit(1u);
                            spatialForceMask.set_bit(3u);
                        } else if (pid == prop::PROP_SCALE || pid == prop::PROP_SCALE_X || pid == prop::PROP_SCALE_Y) {
                            spatialForceMask.words[0] |= 0x2Fu; // scale shifts x0/y0/x1/y1 around origin + reg[5]
                        }
                    }
                    ctx.position->add_slot_track<UniversalKfMedia>(
                        ctx.slot, kfBuf, refTr.count, baseUniversal, curve::CURVE_LINEAR, false, true, spatialForceMask);
                    res.hasSpatial = 1u;
                }
                else
                {
                    // Case 2: Multiple independent or dynamic spatial tracks -> SpatialFrame decomposition!
                    ctx.position->set_slot_spatial_decomp(ctx.slot, baseSf);
                    AlignedPtr<Keyframe<Position<>::SpatialFrame>[]> sfArrPtr =
                        make_unique_aligned_uninit<Keyframe<Position<>::SpatialFrame>[]>(MAX_KEYFRAMES_PER_SLOT);
                    auto *sfArr = sfArrPtr.get();

                    for (u32 si = 0u; si < spatialCount; ++si)
                    {
                        const ParsedItemTrack &spTr = trArr[spatialIdx[si]];
                        Mask<u64[Position<>::SpatialFrame::kRegBlocks]> sfMask{};
                        for (u32 k = 0u; k < spTr.count; ++k)
                        {
                            sfArr[k].offsetMs = spTr.metas[k].offsetMs;
                            sfArr[k].curve    = spTr.segCurves[k];
                            sfArr[k].state    = baseSf;
                            const u32 vs = spTr.metas[k].valueStart;
                            const u32 ve = spTr.metas[k].valueEnd;

                            switch (spTr.propId)
                            {
                                case prop::PROP_LEFT:
                                    if (const double *g = stageSingleBoxGeom(TIMELINE_GEOMETRY_HAS_LEFT, 0u, 0u, 0u, 0u, vs, ve, 0u, 0u))
                                        sfArr[k].state.reg[0] = static_cast<float>(g[0]);
                                    sfMask.set_bit(0u);
                                    break;
                                case prop::PROP_TOP:
                                    if (const double *g = stageSingleBoxGeom(TIMELINE_GEOMETRY_HAS_TOP, 0u, 0u, 0u, 0u, 0u, 0u, vs, ve))
                                        sfArr[k].state.reg[1] = static_cast<float>(g[1]);
                                    sfMask.set_bit(1u);
                                    break;
                                case prop::PROP_WIDTH:
                                    if (const double *g = stageSingleBoxGeom(TIMELINE_GEOMETRY_HAS_WIDTH, vs, ve, 0u, 0u, 0u, 0u, 0u, 0u))
                                        sfArr[k].state.reg[2] = static_cast<float>(g[2]);
                                    sfMask.set_bit(2u);
                                    break;
                                case prop::PROP_HEIGHT:
                                    if (const double *g = stageSingleBoxGeom(TIMELINE_GEOMETRY_HAS_HEIGHT, 0u, 0u, vs, ve, 0u, 0u, 0u, 0u))
                                        sfArr[k].state.reg[3] = static_cast<float>(g[3]);
                                    sfMask.set_bit(3u);
                                    break;
                                case prop::PROP_TRANSLATE_X: {
                                    double tx = 0.0;
                                    if (parseTranslateVal(vs, ve, ctx.geometry[2], tx))
                                        sfArr[k].state.reg[4] = static_cast<float>(tx);
                                    sfMask.set_bit(4u);
                                    break;
                                }
                                case prop::PROP_TRANSLATE_Y: {
                                    double ty = 0.0;
                                    if (parseTranslateVal(vs, ve, ctx.geometry[3], ty))
                                        sfArr[k].state.reg[5] = static_cast<float>(ty);
                                    sfMask.set_bit(5u);
                                    break;
                                }
                                case prop::PROP_SCALE: {
                                    double sx = ctx.baseScaleX, sy = ctx.baseScaleY;
                                    parseScalePairVal(vs, ve, sx, sy);
                                    sfArr[k].state.reg[6] = static_cast<float>(sx);
                                    sfArr[k].state.reg[7] = static_cast<float>(sy);
                                    sfMask.set_bit(6u);
                                    sfMask.set_bit(7u);
                                    break;
                                }
                                case prop::PROP_SCALE_X: {
                                    double sx = ctx.baseScaleX;
                                    if (parseTrackScalarOrPercent(ctx.json, vs, ve, false, sx))
                                        sfArr[k].state.reg[6] = static_cast<float>(sx);
                                    sfMask.set_bit(6u);
                                    break;
                                }
                                case prop::PROP_SCALE_Y: {
                                    double sy = ctx.baseScaleY;
                                    if (parseTrackScalarOrPercent(ctx.json, vs, ve, false, sy))
                                        sfArr[k].state.reg[7] = static_cast<float>(sy);
                                    sfMask.set_bit(7u);
                                    break;
                                }
                                default: break;
                            }
                        }
                        ctx.position->add_slot_track<Position<>::SpatialFrame>(
                            ctx.slot, sfArr, spTr.count, baseSf, curve::CURVE_LINEAR, true, true, sfMask);
                        res.kfProps.set_bit(spTr.propId);
                        if (spTr.propId == prop::PROP_TRANSLATE_X) res.kfProps.set_bit(prop::PROP_LEFT);
                        if (spTr.propId == prop::PROP_TRANSLATE_Y) res.kfProps.set_bit(prop::PROP_TOP);
                    }
                    res.hasSpatial = 1u;
                }
            }

            ctx.position->finalize_slot_tracks(ctx.slot, &res.kfProps, res.contentMask);
            return res;
        }

        // Compiles Autonomous Text-Span Flow through the Single Construction Gate (SpanBuilder):
        //   1. JSON "spans" (or implicit "content") -> builder.add(SpanDesc)
        //   2. JSON "onInit" (DSL "add('for', 0); add('get', 350);" or JSON array) + C++ HK_INIT(SpanBuilder&)
        //   3. Every builder.add() applies CtrlAddDefaults (JSON "onAdd") + fires C++ HK_ADD(SpanMeta&)
        //   4. Fires HK_READY once spans are finalized (ZERO layoutMode, ZERO legacy inlines/charRanges!)
        u32 compileTextFlow(
            const JsonReader &json,
            const JsonReader &sourceJson,
            u32 itemStart,
            u32 itemEnd,
            u32 slot,
            u16 ctrlTypeId,
            const CtrlAddDefaults &itemPresetDef,
            const PresetParseMask &itemPresetMask,
            const txt::VisualPreset *itemVisualPreset,
            double parentStartMs,
            double parentEndMs,
            const TextBlock &parentBlock,
            u8 textAlign,
            u8 flowFlags,
            float explicitW,
            float explicitH,
            float wordGap,
            const char *fontFamily,
            EngineManager &manager,
            Position<> *position,
            char *setupInput,
            char *scratchBuf,
            u32 scratchCap)
        {
            assert(position != nullptr);
            auto &fa = position->flows();
            fa.begin_flow(slot, parentStartMs, parentEndMs, textAlign, flowFlags, explicitW, explicitH, wordGap, fontFamily);

            const double parentDurationMs = std::max(0.0, parentEndMs - parentStartMs);
            CurveTable rootCurves(nullptr);
            if (sourceJson.size() > 0u)
                (void)rootCurves.load(sourceJson, 0u, fa.span_kf_arena_mut());
            CurveTable itemCurves(&rootCurves);
            (void)itemCurves.load(json, itemStart, fa.span_kf_arena_mut());

            // Resolve active CtrlAddDefaults (control-level + 2-Axis TextPreset + optional item-level "onAdd")
            CtrlAddDefaults addDefaults = itemPresetDef;
            AlignedPtr<char[]> itemSpanLogicPtr = make_unique_aligned_uninit<char[]>(2048u);
            AlignedPtr<char[]> itemUnitLogicPtr = make_unique_aligned_uninit<char[]>(2048u);
            itemSpanLogicPtr[0] = '\0';
            itemUnitLogicPtr[0] = '\0';
            {
                u32 oaS = 0u, oaE = 0u;
                if (json.field(itemStart, "onAdd", oaS, oaE))
                {
                    parseJsonOnAddSpec(json, oaS, oaE, addDefaults,
                                       itemSpanLogicPtr.get(), 2048u,
                                       itemUnitLogicPtr.get(), 2048u);
                }
            }
            if (addDefaults.inPresetId != 0u || addDefaults.loopPresetId != 0u || addDefaults.outPresetId != 0u)
            {
                addDefaults.spanTape = 0u;
                addDefaults.unitTape = 0u;
                addDefaults.flags &= static_cast<u8>(~(4u | 8u));
                txt::compose_motion_into_defaults(
                    addDefaults,
                    itemSpanLogicPtr[0] ? itemSpanLogicPtr.get() : nullptr,
                    itemUnitLogicPtr[0] ? itemUnitLogicPtr.get() : nullptr);
            }
            else if ((itemPresetMask.explicitMask & (2u | 4u | 8u)) != 0u &&
                     !itemSpanLogicPtr[0] && !itemUnitLogicPtr[0])
            {
                // Item explicitly cleared inherited motion phases via "none"
                addDefaults.spanTape = 0u;
                addDefaults.unitTape = 0u;
                addDefaults.flags &= static_cast<u8>(~(4u | 8u));
            }

            txt::SpanBuilder builder{};
            builder.arena       = &fa;
            builder.fxArena     = &position->fx_arena();
            builder.specs       = &position->specs();
            builder.posPtr      = position;
            builder.parentStyle = &parentBlock;
            builder.slot        = slot;
            builder.ctrlTypeId  = ctrlTypeId;
            builder.parentStart = parentStartMs;
            builder.parentEnd   = parentEndMs;
            builder.addDefaults = addDefaults;

            // Span start/end are PARENT-RELATIVE from 0 (i32 ms):
            auto resolveSpanRelMs = [&](const JsonReader &jr, u32 objStart, const char *fieldName, i32 defaultRelMs) noexcept -> i32 {
                u32 vs = 0u, ve = 0u;
                if (!jr.field(objStart, fieldName, vs, ve))
                    return defaultRelMs;
                double num = 0.0;
                if (jr.valueNumber(vs, ve, num) && std::isfinite(num))
                    return static_cast<i32>(std::llround(std::clamp(num, 0.0, parentDurationMs)));
                MultiArray<char, 64> tBuf;
                if (jr.readStringValue(vs, ve, tBuf.data(), static_cast<u32>(tBuf.size())))
                {
                    const StringSpan trimmed = trim_span(StringSpan::from_cstr(tBuf.data()));
                    double pct = 0.0;
                    if (span_ends_with(trimmed, "%", 1))
                    {
                        const StringSpan numSpan{trimmed.data, trimmed.length - 1u};
                        if (parse_css_number_prefix(numSpan, pct) && std::isfinite(pct))
                            return static_cast<i32>(std::llround(std::clamp((pct * 0.01) * parentDurationMs, 0.0, parentDurationMs)));
                    }
                    double parsed = 0.0;
                    if (parse_css_number_prefix(trimmed, parsed) && std::isfinite(parsed))
                        return static_cast<i32>(std::llround(std::clamp(parsed, 0.0, parentDurationMs)));
                }
                return defaultRelMs;
            };

            auto parseTranslateXY = [](StringSpan sp, float &outTx, float &outTy) noexcept {
                const char *s = sp.data;
                const u32 n = sp.length;
                for (u32 i = 0u; i + 9u < n; ++i)
                {
                    if (std::memcmp(s + i, "translate", 9) != 0) continue;
                    u32 p = i + 9u;
                    bool onlyX = false, onlyY = false;
                    if (p < n && (s[p] == 'X' || s[p] == 'x')) { onlyX = true; ++p; }
                    else if (p < n && (s[p] == 'Y' || s[p] == 'y')) { onlyY = true; ++p; }
                    if (p >= n || s[p] != '(') continue;
                    ++p;
                    u32 q = p;
                    while (q < n && s[q] != ')') ++q;
                    if (q >= n) break;
                    double v0 = 0.0, v1 = 0.0;
                    if (onlyX) {
                        if (parse_css_number_prefix(trim_span(StringSpan{s + p, q - p}), v0)) outTx = static_cast<float>(v0);
                    } else if (onlyY) {
                        if (parse_css_number_prefix(trim_span(StringSpan{s + p, q - p}), v0)) outTy = static_cast<float>(v0);
                    } else {
                        u32 comma = p;
                        while (comma < q && s[comma] != ',') ++comma;
                        if (parse_css_number_prefix(trim_span(StringSpan{s + p, comma - p}), v0)) outTx = static_cast<float>(v0);
                        if (comma < q && parse_css_number_prefix(trim_span(StringSpan{s + comma + 1u, q - comma - 1u}), v1)) outTy = static_cast<float>(v1);
                    }
                    i = q;
                }
            };

            // Shared Span Tracks compiler (used for per-span "tracks" AND inherited "spanTracks")
            auto compileSpanTracksObject = [&](
                const JsonReader &trJr, u32 trObjS, u32 trObjE,
                const CurveTable &scopeCurves,
                const TextBlock &baseSpanBlock, const prop::Bag &runProps,
                float baseTx, float baseTy, double rDur,
                u32 targetLocalIdx) noexcept -> u32
            {
                if (!trJr.isObject(trObjS, trObjE)) return 0u;
                KfArena &spanKfArena = fa.span_kf_arena_mut();
                const float refFontPx = std::max(1.0f, baseSpanBlock.get_value<float, text_reg::FONT_SIZE>());

                MultiArray<ParsedTrackPointMeta, MAX_KEYFRAMES_PER_SLOT> metas{};
                MultiArray<u32, MAX_KEYFRAMES_PER_SLOT> segCurves{};
                MultiArray<Keyframe<txt::SpanMedia>, MAX_KEYFRAMES_PER_SLOT> outKfs{};
                MultiArray<char, 64> pKey{};

                u32 addedTracks = 0u;
                u32 tCur = jsonContainerBodyStart(trJr, trObjS, trObjE);
                u32 pKs = 0u, pKe = 0u, arrS = 0u, arrE = 0u;
                while (trJr.nextObjectField(tCur, trObjE, pKs, pKe, arrS, arrE))
                {
                    if (!trJr.readStringValue(pKs, pKe, pKey.data(), static_cast<u32>(pKey.size()))) continue;
                    if (!trJr.isArray(arrS, arrE)) continue;
                    const prop::Id pid = prop::find_prop_id(StringSpan::from_cstr(pKey.data()));
                    if (pid >= prop::STANDARD_PROP_COUNT || runProps.is_important(pid)) continue;
                    if ((pid == prop::PROP_COLOR || pid == prop::PROP_FILL) &&
                        (runProps.is_important(prop::PROP_COLOR) || runProps.is_important(prop::PROP_FILL)))
                        continue;
                    if ((pid == prop::PROP_BACKGROUND_COLOR || pid == prop::PROP_BACKGROUND) &&
                        (runProps.is_important(prop::PROP_BACKGROUND_COLOR) || runProps.is_important(prop::PROP_BACKGROUND)))
                        continue;
                    if ((pid == prop::PROP_TRANSLATE_X && runProps.is_important(prop::PROP_TRANSLATE)) ||
                        (pid == prop::PROP_TRANSLATE_Y && runProps.is_important(prop::PROP_TRANSLATE)) ||
                        (pid == prop::PROP_SCALE_X && runProps.is_important(prop::PROP_SCALE)) ||
                        (pid == prop::PROP_SCALE_Y && runProps.is_important(prop::PROP_SCALE)))
                        continue;

                    u32 ptCount = 0u;
                    u32 ptCur = jsonContainerBodyStart(trJr, arrS, arrE);
                    u32 ptS = 0u, ptE = 0u;
                    while (ptCount < MAX_KEYFRAMES_PER_SLOT && trJr.nextArrayValue(ptCur, arrE, ptS, ptE))
                    {
                        ParsedTrackPointMeta meta{};
                        if (!parseStrictTrackPoint(trJr, ptS, ptE, ptCount, rDur, false, scopeCurves, spanKfArena, meta))
                        {
                            ptCount = 0u;
                            break;
                        }
                        metas[ptCount++] = meta;
                    }
                    if (ptCount == 0u) continue;
                    sortAndResolveTrackSegments(metas.data(), ptCount, spanKfArena, segCurves.data());

                    Mask<u64[1]> propForceMask{};
                    MultiArray<char, 128> valStr{};
                    auto readSpanValStr = [&](u32 vs, u32 ve, u32 &outLen) noexcept -> bool {
                        if (trJr.readStringValue(vs, ve, valStr.data(), static_cast<u32>(valStr.size())))
                        {
                            outLen = static_cast<u32>(std::strlen(valStr.data()));
                            return true;
                        }
                        u32 used = 0u;
                        if (trJr.copySpan(vs, ve, valStr.data(), static_cast<u32>(valStr.size()), used) && used < valStr.size())
                        {
                            valStr[used] = '\0';
                            outLen = used;
                            return true;
                        }
                        return false;
                    };

                    for (u32 i = 0u; i < ptCount; ++i)
                    {
                        Keyframe<txt::SpanMedia> &kf = outKfs[i];
                        kf.offsetMs = metas[i].offsetMs;
                        kf.curve    = segCurves[i];
                        static_cast<TextBlock &>(kf.state) = baseSpanBlock;
                        const u32 vs = metas[i].valueStart;
                        const u32 ve = metas[i].valueEnd;

                        if (pid == prop::PROP_OPACITY)
                        {
                            double op = 1.0;
                            if (parseTrackScalarOrPercent(trJr, vs, ve, true, op))
                                kf.state.set_value<text_reg::OPACITY>(static_cast<float>(op));
                            propForceMask.set_bit(text_reg::OPACITY);
                        }
                        else if (pid == prop::PROP_COLOR || pid == prop::PROP_FILL)
                        {
                            u32 vl = 0u;
                            if (readSpanValStr(vs, ve, vl))
                                kf.state.set_value<text_reg::COLOR>(
                                    parseStagedTimelineColor(manager, setupInput, valStr.data(), RGBA_OPAQUE_WHITE));
                            propForceMask.set_bit(text_reg::COLOR);
                        }
                        else if (pid == prop::PROP_BACKGROUND_COLOR || pid == prop::PROP_BACKGROUND)
                        {
                            u32 vl = 0u;
                            if (readSpanValStr(vs, ve, vl))
                                kf.state.set_value<text_reg::BG_COLOR>(
                                    parseStagedTimelineColor(manager, setupInput, valStr.data(), 0u));
                            propForceMask.set_bit(text_reg::BG_COLOR);
                        }
                        else if (pid == prop::PROP_FLOW_WEIGHT)
                        {
                            double fw = 1.0;
                            if (parseTrackScalarOrPercent(trJr, vs, ve, true, fw))
                                kf.state.set_value<text_reg::FLOW_WEIGHT>(static_cast<float>(fw));
                            propForceMask.set_bit(text_reg::FLOW_WEIGHT);
                        }
                        else if (pid == prop::PROP_SCALE)
                        {
                            double sx = 1.0, sy = 1.0, num = 1.0;
                            u32 vl = 0u;
                            if (trJr.valueNumber(vs, ve, num) && std::isfinite(num))
                            {
                                sx = num; sy = num;
                            }
                            else if (readSpanValStr(vs, ve, vl) && vl > 0u)
                            {
                                parse_css_scale_property(StringSpan{valStr.data(), vl}, sx, sy);
                            }
                            kf.state.set_value<text_reg::SCALE_X>(static_cast<float>(sx));
                            kf.state.set_value<text_reg::Y1>(static_cast<float>(sy));
                            propForceMask.set_bit(text_reg::SCALE_X);
                            propForceMask.set_bit(text_reg::Y1);
                        }
                        else if (pid == prop::PROP_SCALE_X)
                        {
                            double sx = 1.0;
                            if (parseTrackScalarOrPercent(trJr, vs, ve, false, sx))
                                kf.state.set_value<text_reg::SCALE_X>(static_cast<float>(sx));
                            propForceMask.set_bit(text_reg::SCALE_X);
                        }
                        else if (pid == prop::PROP_SCALE_Y)
                        {
                            double sy = 1.0;
                            if (parseTrackScalarOrPercent(trJr, vs, ve, false, sy))
                                kf.state.set_value<text_reg::Y1>(static_cast<float>(sy));
                            propForceMask.set_bit(text_reg::Y1);
                        }
                        else if (pid == prop::PROP_ROTATE)
                        {
                            double rot = 0.0;
                            if (parseTrackAngleDeg(trJr, vs, ve, rot))
                                kf.state.set_value<text_reg::ROTATE_DEG>(static_cast<float>(rot));
                            propForceMask.set_bit(text_reg::ROTATE_DEG);
                        }
                        else if (pid == prop::PROP_TRANSLATE_X)
                        {
                            double tx = baseTx;
                            u32 vl = 0u;
                            if (trJr.valueNumber(vs, ve, tx) && std::isfinite(tx)) {}
                            else if (readSpanValStr(vs, ve, vl) && vl > 0u)
                            {
                                (void)resolveStageLen(StringSpan{valStr.data(), vl}, refFontPx,
                                                      1920.0, 1080.0, baseTx, tx, 1920.0, 1080.0);
                            }
                            kf.state.set_value<text_reg::X0>(static_cast<float>(tx));
                            propForceMask.set_bit(text_reg::X0);
                        }
                        else if (pid == prop::PROP_TRANSLATE_Y)
                        {
                            double ty = baseTy;
                            u32 vl = 0u;
                            if (trJr.valueNumber(vs, ve, ty) && std::isfinite(ty)) {}
                            else if (readSpanValStr(vs, ve, vl) && vl > 0u)
                            {
                                (void)resolveStageLen(StringSpan{valStr.data(), vl}, refFontPx,
                                                      1920.0, 1080.0, baseTy, ty, 1920.0, 1080.0);
                            }
                            kf.state.set_value<text_reg::Y0>(static_cast<float>(ty));
                            propForceMask.set_bit(text_reg::Y0);
                        }
                    }

                    if (propForceMask.words[0] != 0ULL &&
                        builder.add_track(targetLocalIdx, outKfs.data(), ptCount,
                                          curve::CURVE_LINEAR, propForceMask, addedTracks == 0u))
                    {
                        ++addedTracks;
                    }
                }
                return addedTracks;
            };

            // Single shared Span JSON object compiler (reused by both item."spans" AND control."onInit" array!)
            auto addJsonSpanObject = [&](const JsonReader &jr, u32 rStart, u32 rEnd) noexcept -> bool {
                if (!jr.isObject(rStart, rEnd)) return false;

                // 1. Verbatim UTF-8 text (ZERO auto-space!)
                scratchBuf[0] = '\0';
                u32 rTextStart = 0u, rTextEnd = 0u;
                if (jr.field(rStart, "content", rTextStart, rTextEnd) ||
                    jr.field(rStart, "text", rTextStart, rTextEnd))
                {
                    jr.readStringValue(rTextStart, rTextEnd, scratchBuf, scratchCap);
                }
                const u32 utf8Len = static_cast<u32>(std::strlen(scratchBuf));

                txt::SpanDesc desc{};
                desc.text       = StringSpan{scratchBuf, utf8Len};
                desc.startRelMs = resolveSpanRelMs(jr, rStart, "start", 0);
                desc.endRelMs   = resolveSpanRelMs(jr, rStart, "end", static_cast<i32>(std::llround(parentDurationMs)));
                if (desc.endRelMs < desc.startRelMs) desc.endRelMs = desc.startRelMs;

                // 1b. Per-span 2-Axis TextPreset parsing ("preset", "in", "loop", "out", "class")
                CtrlAddDefaults spanLocalDef{};
                const PresetParseMask spMask = parsePresetMotionFields(jr, rStart, rEnd, spanLocalDef, true, false, true);
                const txt::VisualPreset *spanVp = itemVisualPreset;
                bool spanOverridesVisual = false;
                if (spMask.explicitMask & 1u)
                {
                    spanVp = (spanLocalDef.visualPresetId != 0u) ? txt::visual_preset_by_id(spanLocalDef.visualPresetId) : nullptr;
                    spanOverridesVisual = (spanVp != nullptr);
                }
                else if (spanLocalDef.visualPresetId != 0u)
                {
                    spanVp = txt::visual_preset_by_id(spanLocalDef.visualPresetId);
                    spanOverridesVisual = true;
                }

                // 2. Continuous flowWeight parameters (NO legacy layoutMode / reserve!)
                double numF = 0.0;
                if (jr.numberField(rStart, "flowBefore", numF) && std::isfinite(numF))
                {
                    desc.flowBefore    = static_cast<float>(std::clamp(numF, 0.0, 1.0));
                    desc.hasFlowBefore = true;
                }
                if ((jr.numberField(rStart, "flow", numF) || jr.numberField(rStart, "flowWeight", numF) ||
                     jr.numberField(rStart, "flowDefault", numF)) && std::isfinite(numF))
                {
                    desc.flowDefault    = static_cast<float>(std::clamp(numF, 0.0, 1.0));
                    desc.hasFlowDefault = true;
                }

                // 3. Lazy SpanStyle: allocated ONLY if this Span overrides any style/transform/font/kf/preset!
                prop::Bag runProps;
                scanScenePropsSinglePass<false>(jr, rStart, rEnd, runProps);

                TextBlock spanBlock = parentBlock;
                spanBlock.set_value<text_reg::X0>(0.0f);
                spanBlock.set_value<text_reg::Y0>(0.0f);
                spanBlock.set_value<text_reg::X1>(1.0f);
                spanBlock.set_value<text_reg::Y1>(1.0f);
                spanBlock.set_value<text_reg::OPACITY>(1.0f);
                spanBlock.set_value<text_reg::SCALE_X>(1.0f);
                spanBlock.set_value<text_reg::ROTATE_DEG>(0.0f);
                spanBlock.set_value<text_reg::FLOW_WEIGHT>(desc.hasFlowDefault ? desc.flowDefault : 1.0f);

                bool needStyle = false;
                if (runProps.has(prop::PROP_COLOR))
                {
                    const u32 cCol = parseStagedTimelineColor(manager, setupInput, runProps.cstr(prop::PROP_COLOR), RGBA_OPAQUE_WHITE);
                    spanBlock.set_value<text_reg::COLOR>(cCol);
                    desc.styleFlags |= txt::SF_COLOR;
                    needStyle = true;
                }
                else if (spanOverridesVisual && spanVp && spanVp->colorCss)
                {
                    const u32 cCol = parseStagedTimelineColor(manager, setupInput, spanVp->colorCss, RGBA_OPAQUE_WHITE);
                    spanBlock.set_value<text_reg::COLOR>(cCol);
                    desc.styleFlags |= txt::SF_COLOR;
                    needStyle = true;
                }
                if (runProps.has(prop::PROP_BACKGROUND_COLOR) || runProps.has(prop::PROP_BACKGROUND))
                {
                    const char *bgTxt = runProps.has(prop::PROP_BACKGROUND_COLOR) ? runProps.cstr(prop::PROP_BACKGROUND_COLOR) : runProps.cstr(prop::PROP_BACKGROUND);
                    const u32 cBg = parseStagedTimelineColor(manager, setupInput, bgTxt, 0u);
                    if ((cBg >> 24) != 0u)
                    {
                        spanBlock.set_value<text_reg::BG_COLOR>(cBg);
                        desc.styleFlags |= txt::SF_BG;
                        needStyle = true;
                    }
                }
                else if (spanOverridesVisual && spanVp && spanVp->bgColorCss)
                {
                    const u32 cBg = parseStagedTimelineColor(manager, setupInput, spanVp->bgColorCss, 0u);
                    if ((cBg >> 24) != 0u)
                    {
                        spanBlock.set_value<text_reg::BG_COLOR>(cBg);
                        desc.styleFlags |= txt::SF_BG;
                        needStyle = true;
                    }
                }
                if (runProps.has(prop::PROP_OPACITY))
                {
                    double op = runProps.lead_num(prop::PROP_OPACITY, 1.0);
                    if (op > 1.0) op *= 0.01;
                    spanBlock.set_value<text_reg::OPACITY>(static_cast<float>(std::clamp(op, 0.0, 1.0)));
                    needStyle = true;
                }
                if (runProps.has(prop::PROP_FONT_SIZE))
                {
                    spanBlock.set_value<text_reg::FONT_SIZE>(static_cast<float>(runProps.lead_num(prop::PROP_FONT_SIZE, DEFAULT_FONT_SIZE)));
                    needStyle = true;
                }
                if (runProps.has(prop::PROP_LETTER_SPACING))
                {
                    spanBlock.set_value<text_reg::LETTER_SPACING>(static_cast<float>(runProps.lead_num(prop::PROP_LETTER_SPACING, 0.0)));
                    needStyle = true;
                }
                else if (spanOverridesVisual && spanVp && spanVp->letterSpacing != 0.0f)
                {
                    spanBlock.set_value<text_reg::LETTER_SPACING>(spanVp->letterSpacing);
                    needStyle = true;
                }
                if (runProps.has(prop::PROP_LINE_HEIGHT))
                {
                    spanBlock.set_value<text_reg::LINE_HEIGHT>(static_cast<float>(runProps.lead_num(prop::PROP_LINE_HEIGHT, 1.25)));
                    needStyle = true;
                }

                // Mixed-Font / Font-Weight / Font-Style per Span (respecting VisualPreset override defaults)
                MultiArray<char, 48> runFontName;
                runFontName[0] = '\0';
                const bool hasRunFont   = runProps.has(prop::PROP_FONT_FAMILY) || (spanOverridesVisual && spanVp && spanVp->fontFamily && spanVp->fontFamily[0]);
                const bool hasRunWeight = runProps.has(prop::PROP_FONT_WEIGHT) || (spanOverridesVisual && spanVp && spanVp->fontWeight != 0u);
                u16 runWeight = static_cast<u16>(spanBlock.get_value<u32, text_reg::FONT_WEIGHT>());
                if (runProps.has(prop::PROP_FONT_WEIGHT))
                {
                    const char *wStr = runProps.cstr(prop::PROP_FONT_WEIGHT);
                    if (std::strstr(wStr, "bold") != nullptr || std::strstr(wStr, "Bold") != nullptr) runWeight = 700u;
                    else if (std::strstr(wStr, "normal") != nullptr) runWeight = 400u;
                    else runWeight = static_cast<u16>(std::clamp(runProps.lead_num(prop::PROP_FONT_WEIGHT, 400.0), 100.0, 900.0));
                    spanBlock.set_value<text_reg::FONT_WEIGHT>(static_cast<u32>(runWeight));
                    needStyle = true;
                }
                else if (spanOverridesVisual && spanVp && spanVp->fontWeight != 0u)
                {
                    runWeight = spanVp->fontWeight;
                    spanBlock.set_value<text_reg::FONT_WEIGHT>(static_cast<u32>(runWeight));
                    needStyle = true;
                }
                const bool hasRunStyle = runProps.has(prop::PROP_FONT_STYLE);
                const char *rFontStyle = hasRunStyle ? runProps.cstr(prop::PROP_FONT_STYLE) : "";
                bool runItalic = spanBlock.get_value<bool, text_bit::IS_ITALIC, 1>();
                if (hasRunStyle)
                {
                    runItalic = (std::strstr(rFontStyle, "italic") != nullptr || std::strstr(rFontStyle, "oblique") != nullptr);
                    spanBlock.set_value<text_bit::IS_ITALIC, 1>(runItalic);
                    needStyle = true;
                }
                else if (spanOverridesVisual && spanVp && (spanVp->flags & txt::vp_f::ITALIC))
                {
                    runItalic = true;
                    spanBlock.set_value<text_bit::IS_ITALIC, 1>(true);
                    needStyle = true;
                }
                if (hasRunFont || hasRunWeight || hasRunStyle || (spanOverridesVisual && spanVp && (spanVp->flags & txt::vp_f::ITALIC)))
                {
                    if (runProps.has(prop::PROP_FONT_FAMILY))
                    {
                        resolveItemFontFamilyCstr(jr, rStart, runProps.cstr(prop::PROP_FONT_FAMILY), true, runFontName.data(), static_cast<u32>(runFontName.size()));
                    }
                    else if (spanOverridesVisual && spanVp && spanVp->fontFamily && spanVp->fontFamily[0])
                    {
                        copy_cstr_bounded(runFontName.data(), runFontName.size(), spanVp->fontFamily);
                    }
                    if (hasRunFont)
                    {
                        if (!hasRunStyle && runFontName[0] &&
                            (std::strstr(runFontName.data(), "Italic") != nullptr || std::strstr(runFontName.data(), "italic") != nullptr))
                        {
                            runItalic = true;
                            spanBlock.set_value<text_bit::IS_ITALIC, 1>(true);
                        }
                        spanBlock.set_value<text_reg::FONT_HASH>(hash31_str(runFontName.data()));
                        desc.fontFamily = runFontName.data();
                        desc.styleFlags |= txt::SF_FONT;
                    }
                    const char *effFamily = (hasRunFont && runFontName[0]) ? runFontName.data() : (fontFamily ? fontFamily : "sans-serif");
                    const u16 rFontId = runItalic
                        ? font::FontMap::instance().resolveFontFileId<true>(effFamily, runWeight)
                        : font::FontMap::instance().resolveFontFileId<false>(effFamily, runWeight);
                    spanBlock.set_value<text_reg::RESOLVED_FONT_ID>(static_cast<u32>(rFontId));
                    needStyle = true;
                }

                // Per-span transform (translateX/Y, scaleX/Y, rotate)
                double rScaleX = 1.0, rScaleY = 1.0;
                bool hasXform = false;
                if (runProps.has(prop::PROP_SCALE))
                {
                    parse_css_scale_property(runProps.span(prop::PROP_SCALE), rScaleX, rScaleY);
                    hasXform = true;
                }
                if (runProps.has(prop::PROP_SCALE_X)) { rScaleX = runProps.lead_num(prop::PROP_SCALE_X, rScaleX); hasXform = true; }
                if (runProps.has(prop::PROP_SCALE_Y)) { rScaleY = runProps.lead_num(prop::PROP_SCALE_Y, rScaleY); hasXform = true; }
                double rRot = 0.0;
                if (runProps.has(prop::PROP_ROTATE)) { rRot = runProps.lead_num(prop::PROP_ROTATE, 0.0); hasXform = true; }
                float rTx = 0.0f, rTy = 0.0f;
                if (runProps.has(prop::PROP_TRANSFORM))
                {
                    parse_css_transform_scale(runProps.span(prop::PROP_TRANSFORM), rScaleX, rScaleY);
                    if (!runProps.has(prop::PROP_ROTATE))
                        extractRotateDegFromTransformCstr(runProps.cstr(prop::PROP_TRANSFORM), rRot);
                    parseTranslateXY(runProps.span(prop::PROP_TRANSFORM), rTx, rTy);
                    hasXform = true;
                }
                if (runProps.has(prop::PROP_TRANSLATE_X)) { rTx = static_cast<float>(runProps.lead_num(prop::PROP_TRANSLATE_X, rTx)); hasXform = true; }
                if (runProps.has(prop::PROP_TRANSLATE_Y)) { rTy = static_cast<float>(runProps.lead_num(prop::PROP_TRANSLATE_Y, rTy)); hasXform = true; }
                if (hasXform)
                {
                    spanBlock.set_value<text_reg::X0>(rTx);
                    spanBlock.set_value<text_reg::Y0>(rTy);
                    spanBlock.set_value<text_reg::SCALE_X>(static_cast<float>(rScaleX));
                    spanBlock.set_value<text_reg::Y1>(static_cast<float>(rScaleY));
                    spanBlock.set_value<text_reg::ROTATE_DEG>(static_cast<float>(rRot));
                    needStyle = true;
                }

                if (runProps.has(prop::PROP_TEXT_DECORATION))
                {
                    const char *rDeco = runProps.cstr(prop::PROP_TEXT_DECORATION);
                    const u8 u = static_cast<u8>(std::strstr(rDeco, "underline") != nullptr);
                    const u8 s = static_cast<u8>(std::strstr(rDeco, "line-through") != nullptr ||
                                                 std::strstr(rDeco, "strikethrough") != nullptr);
                    spanBlock.set_value<text_bit::DECORATION_UNDERLINE, 3>(
                        static_cast<u8>((u * TextDecoration::Underline) | (s * TextDecoration::Strikethrough)));
                    needStyle = true;
                }

                // Per-span blendMode, split, stagger, logic/onUnit & 3-Phase Motion Preset override
                MultiArray<char, 64> tokBuf{};
                if (readFirstStringField(jr, rStart, "blendMode", "mix-blend-mode", tokBuf.data(), static_cast<u32>(tokBuf.size())))
                {
                    desc.blendMode = parse_blend(tokBuf.data());
                }
                if (readStringField(jr, rStart, "split", tokBuf.data(), static_cast<u32>(tokBuf.size())))
                {
                    desc.splitMode = unit::parse_split(tokBuf.data());
                    desc.hasSplit  = true;
                }
                double stagNum = 0.0;
                if (jr.numberField(rStart, "stagger", stagNum) && std::isfinite(stagNum))
                {
                    desc.staggerMs = static_cast<u16>(std::clamp(stagNum, 0.0, 65535.0));
                    desc.hasSplit  = true;
                }
                bool hasSpanMotionSwap = false;
                CtrlAddDefaults spanMergedDef = addDefaults;
                {
                    AlignedPtr<char[]> spSpanCode = make_unique_aligned_uninit<char[]>(2048u);
                    AlignedPtr<char[]> spUnitCode = make_unique_aligned_uninit<char[]>(2048u);
                    spSpanCode[0] = '\0';
                    spUnitCode[0] = '\0';
                    u32 lgS = 0u, lgE = 0u;
                    if (jr.field(rStart, "onAdd", lgS, lgE) || jr.field(rStart, "logic", lgS, lgE))
                    {
                        if (jr.isObject(lgS, lgE))
                        {
                            parseJsonOnAddSpec(jr, lgS, lgE, spanMergedDef, spSpanCode.get(), 2048u, spUnitCode.get(), 2048u);
                            hasSpanMotionSwap = true;
                        }
                        else
                        {
                            jr.readStringValue(lgS, lgE, spSpanCode.get(), 2048u);
                        }
                    }
                    if ((jr.field(rStart, "onUnit", lgS, lgE) || jr.field(rStart, "unitLogic", lgS, lgE)) &&
                        jr.readStringValue(lgS, lgE, spUnitCode.get(), 2048u) && spUnitCode[0])
                    {
                        // captured in spUnitCode
                    }

                    const bool spanHasMotionPreset =
                        ((spMask.explicitMask & (2u | 4u | 8u | 16u | 32u)) != 0u) ||
                        (spanLocalDef.inPresetId != 0u) || (spanLocalDef.loopPresetId != 0u) || (spanLocalDef.outPresetId != 0u);
                    if (spanHasMotionPreset || hasSpanMotionSwap)
                    {
                        hasSpanMotionSwap = true;
                        if ((spMask.explicitMask & 2u) || spanLocalDef.inPresetId != 0u)
                        {
                            spanMergedDef.inPresetId = spanLocalDef.inPresetId;
                            if (spanMergedDef.inPresetId) spanMergedDef.flags |= 16u;
                            else spanMergedDef.flags &= static_cast<u8>(~16u);
                        }
                        if ((spMask.explicitMask & 4u) || spanLocalDef.loopPresetId != 0u)
                        {
                            spanMergedDef.loopPresetId = spanLocalDef.loopPresetId;
                            if (spanMergedDef.loopPresetId) spanMergedDef.flags |= 32u;
                            else spanMergedDef.flags &= static_cast<u8>(~32u);
                        }
                        if ((spMask.explicitMask & 8u) || spanLocalDef.outPresetId != 0u)
                        {
                            spanMergedDef.outPresetId = spanLocalDef.outPresetId;
                            if (spanMergedDef.outPresetId) spanMergedDef.flags |= 64u;
                            else spanMergedDef.flags &= static_cast<u8>(~64u);
                        }
                        if (spMask.explicitMask & 16u) spanMergedDef.inDurMs  = spanLocalDef.inDurMs;
                        if (spMask.explicitMask & 32u) spanMergedDef.outDurMs = spanLocalDef.outDurMs;
                        spanMergedDef.spanTape = 0u;
                        spanMergedDef.unitTape = 0u;
                        spanMergedDef.flags &= static_cast<u8>(~(4u | 8u));
                        txt::compose_motion_into_defaults(
                            spanMergedDef,
                            spSpanCode[0] ? spSpanCode.get() : nullptr,
                            spUnitCode[0] ? spUnitCode.get() : nullptr);
                    }
                    else
                    {
                        if (spSpanCode[0])
                        {
                            const u16 tid = vm::VM::get().compile(spSpanCode.get(), static_cast<u8>(HK_ADD));
                            if (const vm::Tape *tp = vm::VM::get().at(tid))
                            {
                                desc.spanTape = tid;
                                if (!desc.hasFlowBefore && (tp->flags & vm::tf::FLOW))
                                {
                                    desc.flowBefore    = 0.0f;
                                    desc.hasFlowBefore = true;
                                }
                            }
                        }
                        if (spUnitCode[0])
                        {
                            const u16 utid = vm::VM::get().compile(spUnitCode.get(), static_cast<u8>(HK_UNIT));
                            if (vm::VM::get().at(utid))
                            {
                                desc.unitTape = utid;
                                if (!desc.hasSplit) { desc.splitMode = 2u; desc.hasSplit = true; }
                            }
                        }
                    }
                }

                // 4. Scoped "curves" & per-span "tracks" (or inherited "spanTracks")
                CurveTable spanCurves(&itemCurves);
                (void)spanCurves.load(jr, rStart, fa.span_kf_arena_mut());

                u32 rTrS = 0u, rTrE = 0u;
                const double rDur = std::max(0.0, static_cast<double>(desc.endRelMs - desc.startRelMs));
                const bool hasSpanTr = jr.field(rStart, "tracks", rTrS, rTrE) && jr.isObject(rTrS, rTrE);
                const bool hasInheritedSpanTr = !hasSpanTr && (addDefaults.flags & 128u) != 0u &&
                                                addDefaults.spanTracksJsonEnd > addDefaults.spanTracksJsonStart;
                if (hasSpanTr || hasInheritedSpanTr)
                {
                    needStyle = true;
                }

                // 5. VisualPreset GPU FX + Per-span .effects[] attached into intrusive EffectArena head on SpanDesc
                compileVisualPresetEffectsToSpan(spanVp, slot, desc, *position);
                {
                    auto &fxArena = position->fx_arena();
                    compileEffectsArrayInto(jr, rStart, [&](u32 h) noexcept -> u16 {
                        const u16 fxSlot = fxArena.instantiate_by_hash(h);
                        if (fxSlot != effect_catalog::FxArena::kInvalidSlot)
                        {
                            fxArena.attach_head(desc.fxHead, desc.fxCount, fxSlot, static_cast<u16>(slot));
                        }
                        return fxSlot;
                    }, *position, INVALID_U32, nullptr, effect_catalog::FxArena::kInvalidSlot, 0u,
                       &desc, &spanCurves);
                }

                if (needStyle)
                {
                    desc.hasStyle = true;
                    desc.style    = spanBlock;
                }

                const u32 targetLocalIdx = builder.span_count();
                u32 addedGIdx = INVALID_U32;
                if (hasSpanMotionSwap)
                {
                    const CtrlAddDefaults savedDef = builder.addDefaults;
                    builder.addDefaults = spanMergedDef;
                    addedGIdx = builder.add(desc);
                    builder.addDefaults = savedDef;
                }
                else
                {
                    addedGIdx = builder.add(desc);
                }
                if (addedGIdx == INVALID_U32) return false;

                if (hasSpanTr)
                {
                    compileSpanTracksObject(jr, rTrS, rTrE, spanCurves, spanBlock, runProps,
                                            rTx, rTy, rDur, targetLocalIdx);
                }
                else if (hasInheritedSpanTr)
                {
                    const JsonReader &kfSrcJr = ((itemPresetMask.explicitMask & 64u) != 0u) ? json : sourceJson;
                    const CurveTable &inhCurves = ((itemPresetMask.explicitMask & 64u) != 0u) ? itemCurves : rootCurves;
                    compileSpanTracksObject(kfSrcJr, addDefaults.spanTracksJsonStart, addDefaults.spanTracksJsonEnd,
                                            inhCurves, spanBlock, runProps, rTx, rTy, rDur, targetLocalIdx);
                }
                return true;
            };

            // Cold-Path executor for JSON "onInit": supports BOTH array of Span objects AND DSL "add('for', 0); add('get', 350);"
            auto executeJsonOnInit = [&](const JsonReader &jr, u32 initStart, u32 initEnd) noexcept {
                if (jr.isArray(initStart, initEnd))
                {
                    u32 cur = initStart + 1u;
                    u32 s = 0u, e = 0u;
                    while (jr.nextArrayValue(cur, initEnd, s, e) && builder.span_count() < txt::MAX_SPANS_PER_SLOT)
                    {
                        addJsonSpanObject(jr, s, e);
                    }
                    return;
                }
                AlignedPtr<char[]> dslPtr = make_unique_aligned_uninit<char[]>(4096u);
                if (!jr.readStringValue(initStart, initEnd, dslPtr.get(), 4096u)) return;
                const char *s = dslPtr.get();
                const u32 n = static_cast<u32>(std::strlen(s));
                u32 pos = 0u;
                while (pos < n && builder.span_count() < txt::MAX_SPANS_PER_SLOT)
                {
                    while (pos < n && (is_ascii_space(s[pos]) || s[pos] == ';')) ++pos;
                    if (pos >= n) break;
                    // Expect add(...) / onAdd(...)
                    u32 idSt = pos;
                    while (pos < n && ((s[pos] >= 'a' && s[pos] <= 'z') || (s[pos] >= 'A' && s[pos] <= 'Z') || s[pos] == '_')) ++pos;
                    const StringSpan fn{s + idSt, pos - idSt};
                    while (pos < n && is_ascii_space(s[pos])) ++pos;
                    if (pos >= n || s[pos] != '(') break;
                    ++pos;
                    if (!span_iequals_lit(fn, "add") && !span_iequals_lit(fn, "onadd"))
                    {
                        std::fprintf(stderr, "[StockCut OnInit] Unknown call '%.*s' in onInit DSL\n",
                                     static_cast<int>(fn.length), fn.data);
                        break;
                    }
                    while (pos < n && is_ascii_space(s[pos])) ++pos;
                    if (pos >= n || (s[pos] != '\'' && s[pos] != '"')) break;
                    const char quote = s[pos++];
                    u32 txtLen = 0u;
                    while (pos < n && s[pos] != quote)
                    {
                        if (s[pos] == '\\' && pos + 1u < n)
                        {
                            ++pos;
                            const char esc = s[pos++];
                            char outC = esc;
                            if (esc == 'n') outC = '\n';
                            else if (esc == 't') outC = '\t';
                            if (txtLen + 1u < scratchCap) scratchBuf[txtLen++] = outC;
                        }
                        else
                        {
                            if (txtLen + 1u < scratchCap) scratchBuf[txtLen++] = s[pos];
                            ++pos;
                        }
                    }
                    if (pos < n && s[pos] == quote) ++pos;
                    scratchBuf[txtLen] = '\0';

                    txt::SpanDesc d{};
                    d.text       = StringSpan{scratchBuf, txtLen};
                    d.startRelMs = 0;
                    d.endRelMs   = -1;

                    auto readNextNumArg = [&](double &outVal) noexcept -> bool {
                        while (pos < n && is_ascii_space(s[pos])) ++pos;
                        if (pos >= n || s[pos] != ',') return false;
                        ++pos;
                        while (pos < n && is_ascii_space(s[pos])) ++pos;
                        u32 consumed = 0u;
                        if (!parse_css_number_prefix(StringSpan{s + pos, n - pos}, outVal, &consumed)) return false;
                        pos += consumed;
                        return true;
                    };
                    double a1 = 0.0, a2 = 0.0, a3 = 0.0;
                    if (readNextNumArg(a1)) d.startRelMs = static_cast<i32>(std::llround(a1));
                    if (readNextNumArg(a2)) d.endRelMs   = static_cast<i32>(std::llround(a2));
                    if (readNextNumArg(a3)) { d.flowBefore = static_cast<float>(std::clamp(a3, 0.0, 1.0)); d.hasFlowBefore = true; }
                    while (pos < n && s[pos] != ')') ++pos;
                    if (pos < n && s[pos] == ')') ++pos;
                    compileVisualPresetEffectsToSpan(itemVisualPreset, slot, d, *position);
                    builder.add(d);
                }
            };

            // STAGE 1: Compile explicit JSON "spans" (if present)
            u32 spansStart = 0u, spansEnd = 0u;
            const bool hasSpans =
                json.field(itemStart, "spans", spansStart, spansEnd) &&
                json.isArray(spansStart, spansEnd);
            if (hasSpans)
            {
                u32 cursor = spansStart + 1u;
                while (cursor < spansEnd && builder.span_count() < txt::MAX_SPANS_PER_SLOT)
                {
                    u32 rStart = 0u, rEnd = 0u;
                    if (!json.nextArrayValue(cursor, spansEnd, rStart, rEnd) || !json.isObject(rStart, rEnd))
                        break;
                    addJsonSpanObject(json, rStart, rEnd);
                }
            }

            // STAGE 2: Run JSON "onInit" (item-level or inherited from controls.json)
            {
                u32 initS = 0u, initE = 0u;
                if (json.field(itemStart, "onInit", initS, initE))
                {
                    executeJsonOnInit(json, initS, initE);
                }
                else if (ctrlTypeId != 0u && CtrlReg::get().init_json(ctrlTypeId, initS, initE))
                {
                    executeJsonOnInit(sourceJson, initS, initE);
                }
            }

            // STAGE 3: Fire C++ HK_INIT (OnInit(SpanBuilder&)) BEFORE finalizing spans!
            if (position && cn::has_hook(position->ctrl(slot), HK_INIT))
            {
                position->fire_hook(slot, HK_INIT, parentStartMs, &builder, 0u);
            }

            // STAGE 4: If neither "spans" nor OnInit added spans, create 1 implicit Span from "content"/"text"
            if (builder.span_count() == 0u)
            {
                scratchBuf[0] = '\0';
                u32 cStart = 0u, cEnd = 0u;
                if (json.field(itemStart, "content", cStart, cEnd) ||
                    json.field(itemStart, "text", cStart, cEnd))
                {
                    json.readStringValue(cStart, cEnd, scratchBuf, scratchCap);
                }
                const u32 utf8Len = static_cast<u32>(std::strlen(scratchBuf));
                txt::SpanDesc d{};
                d.text       = StringSpan{scratchBuf, utf8Len};
                d.startRelMs = 0;
                d.endRelMs   = static_cast<i32>(std::llround(parentDurationMs));
                compileVisualPresetEffectsToSpan(itemVisualPreset, slot, d, *position);

                const bool hasInheritedImplTr = (addDefaults.flags & 128u) != 0u &&
                                                addDefaults.spanTracksJsonEnd > addDefaults.spanTracksJsonStart;
                TextBlock implBlock = parentBlock;
                if (hasInheritedImplTr)
                {
                    implBlock.set_value<text_reg::X0>(0.0f);
                    implBlock.set_value<text_reg::Y0>(0.0f);
                    implBlock.set_value<text_reg::X1>(1.0f);
                    implBlock.set_value<text_reg::Y1>(1.0f);
                    implBlock.set_value<text_reg::OPACITY>(1.0f);
                    implBlock.set_value<text_reg::SCALE_X>(1.0f);
                    implBlock.set_value<text_reg::ROTATE_DEG>(0.0f);
                    implBlock.set_value<text_reg::FLOW_WEIGHT>(1.0f);
                    d.hasStyle = true;
                    d.style    = implBlock;
                }
                const u32 implLocalIdx = builder.span_count();
                const u32 implGIdx = builder.add(d);
                if (implGIdx != INVALID_U32 && hasInheritedImplTr)
                {
                    const JsonReader &kfSrcJr = ((itemPresetMask.explicitMask & 64u) != 0u) ? json : sourceJson;
                    const CurveTable &inhCurves = ((itemPresetMask.explicitMask & 64u) != 0u) ? itemCurves : rootCurves;
                    const prop::Bag emptySpanProps{};
                    compileSpanTracksObject(
                        kfSrcJr, addDefaults.spanTracksJsonStart, addDefaults.spanTracksJsonEnd,
                        inhCurves, implBlock, emptySpanProps, 0.0f, 0.0f, parentDurationMs, implLocalIdx);
                }
            }

            fa.refresh_slot_flags(slot, position->fx_arena());
            (void)itemEnd;
            return builder.span_count();
        }
    CompileResult compileProject(
        const char *source,
        u32 length,
        const CompileOptions &options)
    {
        CompileResult result{
            {-1.0, 0, 0}, PROJECT_COMPILE_INVALID_JSON, 0, 0, 0};
        ensureCompilerScratch();
        outputLength = 0;
        templateLength = 0;
        sceneNodeCount = 0;
        sceneRootCount = 0;
        sceneLeafCount = 0;
        sceneGroupContextCount = 0;
        if (!source || !length)
            return result;
        const JsonReader json(source, length);
        if (!json.isObjectDocument())
            return result;
        u32 timelineStart = 0;
        u32 timelineEnd = 0;
        if (!json.field(0, "timeline", timelineStart, timelineEnd))
        {
            result.status = PROJECT_COMPILE_MISSING_TIMELINE;
            return result;
        }
        if (!countArrayValues(
                json, timelineStart, timelineEnd, result.topLevelItemCount))
        {
            result.status = PROJECT_COMPILE_INVALID_TIMELINE;
            return result;
        }
        if (!validateProjectCurveAndTrackSyntax(json, timelineStart, timelineEnd))
        {
            result.status = PROJECT_COMPILE_INVALID_SYNTAX;
            return result;
        }
        sourceJsonPtr_ = source;
        sourceJsonLen_ = length;
        extractTemporalStyleScopes(json, timelineStart, timelineEnd);
        const double stageWidth = std::isfinite(options.stageWidth) &&
                                          options.stageWidth > 0.0
                                      ? options.stageWidth
                                      : DEFAULT_STAGE_WIDTH;
        const double stageHeight = std::isfinite(options.stageHeight) &&
                                           options.stageHeight > 0.0
                                       ? options.stageHeight
                                       : DEFAULT_STAGE_HEIGHT;
        AlignedPtr<CompileScratch> compileScratch = make_unique_aligned<CompileScratch>();
        CompileScratch &scratch = *compileScratch;
        if (!buildTemplateIndex(json, 0, result.templateCount))
        {
            result.status = PROJECT_COMPILE_TEMPLATE_CAPACITY_EXCEEDED;
            return result;
        }
        if (!expandSceneGroups(
                json, timelineStart, timelineEnd,
                stageWidth, stageHeight,
                result.sceneLeafCount, scratch))
        {
            result.status = PROJECT_COMPILE_SCENE_CAPACITY_EXCEEDED;
            return result;
        }
        result.duration = computeExpandedSceneDuration(json);
        if (result.duration.durationMs < 0.0)
        {
            result.status = PROJECT_COMPILE_INVALID_TIMELINE;
            return result;
        }
        if (!emitCompiledItems(
                json, result.duration.durationMs, result.status, scratch))
            return result;
        if (ensureOutputCapacity(outputLength + 1u))
            outputJson[outputLength] = '\0';
        result.status = PROJECT_COMPILE_OK;
        return result;
    }
    const CompNode *compiledSceneNodes() const noexcept
    {
        return sceneNodes.data();
    }
    const char *compiledItemsJson() const noexcept
    {
        return outputJson.data() ? outputJson.data() : "";
    }
    u32 compiledItemsJsonLength() const noexcept
    {
        return outputLength;
    }
    void configureCompiledAudioTracks(double projectDurationMs) const
    {
        if (!outputLength || !std::isfinite(projectDurationMs) ||
            projectDurationMs < 0.0 ||
            projectDurationMs > static_cast<double>(std::numeric_limits<i64>::max()))
            return;
        audio_tracks_reset();
        const i64 masterEnd = projectDurationMs > 0.0
                                  ? static_cast<i64>(std::llround(projectDurationMs))
                                  : static_cast<i64>(DEFAULT_DURATION_1H_MS);
        audio_track_configure<MediaType::Audio>(
            MAX_AUDIO_TRACKS - 1, 0, masterEnd, 0.0f, 1.0f, 0);
        // O(1) Existence-Driven Bypass: 0 audio/video clips -> ZERO outputJson re-parse!
        if (compiledAudioVideoCount_ == 0u) return;

        const JsonReader json(outputJson.data(), outputLength);
        CurveTable rootCurves(nullptr);
        if (sourceJsonPtr_ && sourceJsonLen_ > 0u)
        {
            const JsonReader srcJson(sourceJsonPtr_, sourceJsonLen_);
            (void)rootCurves.load(srcJson, 0u, audio_kf_arena());
        }
        MultiArray<CompiledAudioTrackSetup, MAX_COMPILED_AUDIO_CLIPS> setups;
        u32 setupCount = 0;
        const u32 slotLim = std::min<u32>(compiledItemCount_, MAX_COMPILED_AUDIO_CLIPS);
        for (u32 slot = 0u; slot < slotLim && setupCount < MAX_COMPILED_AUDIO_CLIPS; ++slot)
        {
            const CompiledSpan &cs = compiledSpans_[slot];
            if (!cs.is_audio_or_video()) continue;
            if (collectAudioTrackSetup(json, cs.start, slot, rootCurves, setups[setupCount]))
            {
                ++setupCount;
            }
        }
        for (u32 i = 0; i < setupCount; ++i)
        {
            const CompiledAudioTrackSetup &setup = setups[i];
            if (setup.type == MediaType::Audio)
            {
                audio_track_configure<MediaType::Audio>(
                    setup.slot, setup.startMs, setup.endMs,
                    setup.trimOffsetSec, setup.baseVolume, setup.keyframeCount);
            }
            else
            {
                audio_track_configure<MediaType::Video>(
                    setup.slot, setup.startMs, setup.endMs,
                    setup.trimOffsetSec, setup.baseVolume, setup.keyframeCount);
            }
            for (u32 keyframe = 0; keyframe < setup.keyframeCount; ++keyframe)
            {
                audio_track_set_vol_kf(
                    setup.slot, keyframe,
                    setup.keyframes[keyframe].offsetMs,
                    setup.keyframes[keyframe].volume,
                    setup.curves[keyframe]);
            }
        }
    }

    MerkleDiff<MAX_TIMELINE_SLOTS> slotMerkle_{};
    MultiArray<u64[], MAX_TIMELINE_SLOTS> slotTextContentHash_{};
    double lastMerkleStageW_ = 0.0;
    double lastMerkleStageH_ = 0.0;

    void resetMerkle() noexcept {
        slotMerkle_.reset_all();
        slotTextContentHash_.clear();
        lastMerkleStageW_ = 0.0;
        lastMerkleStageH_ = 0.0;
    }

    template <bool Incremental>
    PatchInfo applyTimeline_T(
        Position<DefaultSlotMask>& posRef,
        runtime::Timeline<DefaultSlotMask>& rtRef,
        EngineManager& manager,
        Render& render,
        double stageWidth,
        double stageHeight,
        runtime::RuntimeLoadStatus* outStatus
    )
    {
        PatchInfo report{};
        if (!outputLength || !std::isfinite(stageWidth) ||
            !std::isfinite(stageHeight) || stageWidth <= 0.0 || stageHeight <= 0.0)
            return report;
        const JsonReader json(outputJson.data(), outputLength);
        if (!json.isArray(0, outputLength))
            return report;
        Position<> *position = &posRef;
        char *setupInput = manager.timelineSetupInputBuffer();
        MultiArray<char, MAX_CSS_DECLARATION_TEXT> contentScratch;
        contentScratch[0] = '\0';
        const JsonReader sourceJson(sourceJsonPtr_ ? sourceJsonPtr_ : outputJson.data(), sourceJsonPtr_ ? sourceJsonLen_ : outputLength);
        u64 styleContextHash = hzobrist_mix64(
            static_cast<u64>(__builtin_bit_cast(u32, static_cast<float>(stageWidth))) ^
            (static_cast<u64>(__builtin_bit_cast(u32, static_cast<float>(stageHeight))) << 32)
        );
        {
            prop::Bag ruleScanProps;
            position->clear_style_segments();
            for (u32 s = 0; s < styleScopeCount_; ++s)
            {
                const auto &scope = styleScopes_[s];
                MultiArray<TextBlock, MEDIA_TYPE_NB> presets;
                MultiArray<Mask<u64[TextBlock::kRegBlocks]>, MEDIA_TYPE_NB> impRegMasks{};
                MultiArray<u64, MEDIA_TYPE_NB> bitMasks{};
                MultiArray<u64, MEDIA_TYPE_NB> impBitMasks{};
                u16 typesMask = scope.targetTypesBB;
                for (u32 t = 0; t < MEDIA_TYPE_NB; ++t)
                {
                    presets[t].clear();
                    presets[t].set_value<text_reg::OPACITY>(1.0f);
                    presets[t].set_value<text_reg::LINE_HEIGHT>(1.25f);
                    presets[t].set_value<text_reg::FONT_WEIGHT>(400u);
                    if (scope.byType[t].targetType != MediaType::None)
                    {
                        const u32 rStart = scope.byType[t].ruleStart;
                        const u32 rEnd = scope.byType[t].ruleEnd;
                        TextBlock &preset = presets[t];

                        scanScenePropsSinglePass<false>(sourceJson, rStart, rEnd, ruleScanProps);

                        // 1. Color / Background Color / Fill
                        if (t == static_cast<u32>(MediaType::Background)) {
                            if (ruleScanProps.has(prop::PROP_BACKGROUND_COLOR)) {
                                preset.set_preset_value<text_reg::COLOR>(parseStagedTimelineColor(manager, setupInput, ruleScanProps.cstr(prop::PROP_BACKGROUND_COLOR), RGBA_OPAQUE_BLACK));
                            } else if (ruleScanProps.has(prop::PROP_BACKGROUND)) {
                                preset.set_preset_value<text_reg::COLOR>(parseStagedTimelineColor(manager, setupInput, ruleScanProps.cstr(prop::PROP_BACKGROUND), RGBA_OPAQUE_BLACK));
                            } else if (ruleScanProps.has(prop::PROP_COLOR)) {
                                preset.set_preset_value<text_reg::COLOR>(parseStagedTimelineColor(manager, setupInput, ruleScanProps.cstr(prop::PROP_COLOR), RGBA_OPAQUE_BLACK));
                            }
                        } else {
                            if (ruleScanProps.has(prop::PROP_FILL)) {
                                preset.set_preset_value<text_reg::COLOR>(parseStagedTimelineColor(manager, setupInput, ruleScanProps.cstr(prop::PROP_FILL), RGBA_OPAQUE_WHITE));
                            } else if (ruleScanProps.has(prop::PROP_COLOR)) {
                                preset.set_preset_value<text_reg::COLOR>(parseStagedTimelineColor(manager, setupInput, ruleScanProps.cstr(prop::PROP_COLOR), RGBA_OPAQUE_WHITE));
                            }
                            if (ruleScanProps.has(prop::PROP_BACKGROUND_COLOR)) {
                                preset.set_preset_value<text_reg::BG_COLOR>(parseStagedTimelineColor(manager, setupInput, ruleScanProps.cstr(prop::PROP_BACKGROUND_COLOR), 0u));
                            } else if (ruleScanProps.has(prop::PROP_BACKGROUND)) {
                                preset.set_preset_value<text_reg::BG_COLOR>(parseStagedTimelineColor(manager, setupInput, ruleScanProps.cstr(prop::PROP_BACKGROUND), 0u));
                            }
                        }

                        // 2. Stroke / Stroke Color & Width
                        if (ruleScanProps.has(prop::PROP_STROKE_COLOR) || ruleScanProps.has(prop::PROP_STROKE)) {
                            const char *strokeTxt = ruleScanProps.has(prop::PROP_STROKE_COLOR) ? ruleScanProps.cstr(prop::PROP_STROKE_COLOR) : ruleScanProps.cstr(prop::PROP_STROKE);
                            preset.set_preset_value<text_reg::STROKE_COLOR>(parseStagedTimelineColor(manager, setupInput, strokeTxt, RGBA_OPAQUE_BLACK));
                        }
                        if (ruleScanProps.has(prop::PROP_STROKE_WIDTH)) {
                            preset.set_preset_value<text_reg::STROKE_WIDTH>(static_cast<float>(ruleScanProps.lead_num(prop::PROP_STROKE_WIDTH, 1.0)));
                        }

                        // 3. Opacity
                        if (ruleScanProps.has(prop::PROP_OPACITY)) {
                            preset.set_preset_value<text_reg::OPACITY>(static_cast<float>(ruleScanProps.lead_num(prop::PROP_OPACITY, 1.0)));
                        }

                        // 4. Typography & Visibility
                        if (ruleScanProps.has(prop::PROP_FONT_SIZE)) {
                            preset.set_preset_value<text_reg::FONT_SIZE>(static_cast<float>(ruleScanProps.scene_len(prop::PROP_FONT_SIZE, stageHeight, 32.0)));
                        }
                        if (ruleScanProps.has(prop::PROP_LETTER_SPACING)) {
                            preset.set_preset_value<text_reg::LETTER_SPACING>(static_cast<float>(ruleScanProps.lead_num(prop::PROP_LETTER_SPACING, 0.0)));
                        }
                        if (ruleScanProps.has(prop::PROP_LINE_HEIGHT)) {
                            preset.set_preset_value<text_reg::LINE_HEIGHT>(static_cast<float>(ruleScanProps.lead_num(prop::PROP_LINE_HEIGHT, 1.25)));
                        }
                        if (ruleScanProps.has(prop::PROP_FONT_WEIGHT)) {
                            preset.set_preset_value<text_reg::FONT_WEIGHT>(static_cast<u32>(ruleScanProps.lead_num(prop::PROP_FONT_WEIGHT, 400.0)));
                        }
                        if (ruleScanProps.has(prop::PROP_FONT_STYLE)) {
                            preset.set_value<text_bit::IS_ITALIC, 1>(std::strstr(ruleScanProps.cstr(prop::PROP_FONT_STYLE), "italic") != nullptr);
                            bitMasks[t] |= (1ULL << text_bit::IS_ITALIC);
                        }
                        if (ruleScanProps.has(prop::PROP_TEXT_ALIGN)) {
                            const char *ta = ruleScanProps.cstr(prop::PROP_TEXT_ALIGN);
                            preset.set_value<text_bit::TEXT_ALIGN_LO, 2>(cstr_equal(ta, "center") ? 1u : (cstr_equal(ta, "right") ? 2u : 0u));
                            bitMasks[t] |= (3ULL << text_bit::TEXT_ALIGN_LO);
                        }
                        if (ruleScanProps.has(prop::PROP_TEXT_TRANSFORM)) {
                            const char *tt = ruleScanProps.cstr(prop::PROP_TEXT_TRANSFORM);
                            preset.set_value<text_bit::TEXT_TRANSFORM_LO, 2>(cstr_equal(tt, "uppercase") ? 1u : (cstr_equal(tt, "lowercase") ? 2u : 0u));
                            bitMasks[t] |= (3ULL << text_bit::TEXT_TRANSFORM_LO);
                        }
                        if (ruleScanProps.has(prop::PROP_VISIBILITY)) {
                            const StringSpan vSpan = ruleScanProps.span(prop::PROP_VISIBILITY);
                            const bool hid = span_equals_icase_n(vSpan, "hidden", 6) || span_equals_icase_n(vSpan, "collapse", 8);
                            preset.set_value<text_bit::CSS_HIDDEN, 1>(hid);
                            bitMasks[t] |= (1ULL << text_bit::CSS_HIDDEN);
                        }
                        if (ruleScanProps.has(prop::PROP_FONT_FAMILY)) {
                            preset.set_preset_value<text_reg::FONT_HASH>(hash31_str(ruleScanProps.cstr(prop::PROP_FONT_FAMILY)));
                        }

                        // 5. Filter
                        if (ruleScanProps.has(prop::PROP_FILTER)) {
                            preset.set_preset_value<text_reg::RESOLVED_FONT_ID>(static_cast<u32>(ruleScanProps.lead_num(prop::PROP_FILTER, 0.0)));
                        }

                        u32 segImpReg = 0u;
                        mapPropMaskToRegAndBits(ruleScanProps.important, static_cast<MediaType>(t), segImpReg, impBitMasks[t]);
                        impRegMasks[t].words[0] = static_cast<u64>(segImpReg);
                    }
                }
                if ((typesMask & (1u << static_cast<u32>(MediaType::Background))) != 0)
                {
                    presets[static_cast<u32>(MediaType::Root)] = presets[static_cast<u32>(MediaType::Background)];
                    impRegMasks[static_cast<u32>(MediaType::Root)] = impRegMasks[static_cast<u32>(MediaType::Background)];
                    bitMasks[static_cast<u32>(MediaType::Root)] = bitMasks[static_cast<u32>(MediaType::Background)];
                    impBitMasks[static_cast<u32>(MediaType::Root)] = impBitMasks[static_cast<u32>(MediaType::Background)];
                    typesMask |= static_cast<u16>(1u << static_cast<u32>(MediaType::Root));
                }
                const Key segZobrist = hzobrist_mix64(static_cast<u64>(scope.startMs) ^
                                                (static_cast<u64>(scope.endMs) * SPLITMIX_MUL1) ^
                                                (static_cast<u64>(presets[static_cast<u32>(MediaType::Text)].get_value<u32, text_reg::COLOR>()) * SPLITMIX_MUL2) ^
                                                (static_cast<u64>(presets[static_cast<u32>(MediaType::Background)].get_value<u32, text_reg::COLOR>()) * 0x9e3779b97f4a7c15ULL) ^
                                                (presets[static_cast<u32>(MediaType::Text)].active.words[0]) ^
                                                bitMasks[static_cast<u32>(MediaType::Text)]);
                styleContextHash = hzobrist_mix64(styleContextHash ^ segZobrist);
                position->add_style_segment(
                    static_cast<TimePoint>(scope.startMs),
                    static_cast<TimePoint>(scope.endMs),
                    presets.data(),
                    typesMask,
                    segZobrist,
                    impRegMasks.data(),
                    bitMasks.data(),
                    impBitMasks.data());
            }
        }
        // Mix EffectRegistry generation + raw "controls" JSON content into styleContextHash so late .zip/.glsl
        // or controls.json edits force clean recompilation while pure timeline edits preserve Incremental Merkle-AST!
        const u32 fxRegGen = effect_registry::EffectRegistry::instance().generation();
        styleContextHash = hzobrist_mix64(styleContextHash ^ (static_cast<u64>(fxRegGen) * 0xD6E8FEB86659FD93ULL));
        if (sourceJsonPtr_ != nullptr && sourceJsonLen_ > 0u)
        {
            u32 ctrlS = 0u, ctrlE = 0u;
            if (sourceJson.field(0u, "controls", ctrlS, ctrlE) && ctrlE > ctrlS && ctrlE <= sourceJsonLen_)
            {
                styleContextHash = MerkleDiff<MAX_TIMELINE_SLOTS>::hash_span_64(
                    sourceJsonPtr_ + ctrlS, ctrlE - ctrlS, styleContextHash);
            }
            u32 curvesS = 0u, curvesE = 0u;
            if (sourceJson.field(0u, "curves", curvesS, curvesE) && curvesE > curvesS && curvesE <= sourceJsonLen_)
            {
                styleContextHash = MerkleDiff<MAX_TIMELINE_SLOTS>::hash_span_64(
                    sourceJsonPtr_ + curvesS, curvesE - curvesS, styleContextHash);
            }
        }
        // Mix composite div group topology & source spans into styleContextHash so any div edit
        // (opacity/effects/overflow/mix-blend-mode/transform/keyframes/z-index) triggers clean ScopeArena rebuild!
        styleContextHash = hzobrist_mix64(styleContextHash ^ (static_cast<u64>(sceneGroupContextCount) * SPLITMIX_MUL1));
        if (sourceJsonPtr_ != nullptr && sourceJsonLen_ > 0u)
        {
            for (u32 g = 0u; g < sceneGroupContextCount; ++g)
            {
                const auto &gc = sceneGroupContexts[g];
                const u64 gHash = hzobrist_mix64(
                    (static_cast<u64>(gc.isoFlags) << 32) ^
                    (static_cast<u64>(gc.parent) << 16) ^
                    static_cast<u64>(gc.localZIndex) ^
                    (static_cast<u64>(gc.blendMode) << 8) ^
                    static_cast<u64>(static_cast<u8>(gc.clipShape)));
                styleContextHash = hzobrist_mix64(styleContextHash ^ gHash);
                if (gc.sourceEnd > gc.sourceStart && gc.sourceEnd <= sourceJsonLen_)
                {
                    styleContextHash = MerkleDiff<MAX_TIMELINE_SLOTS>::hash_span_64(
                        sourceJsonPtr_ + gc.sourceStart, gc.sourceEnd - gc.sourceStart, styleContextHash);
                }
            }
        }

        const bool contextChanged = slotMerkle_.begin_diff(styleContextHash) ||
                                    (lastMerkleStageW_ != stageWidth) ||
                                    (lastMerkleStageH_ != stageHeight);
        const bool canSkipUnchanged = Incremental && !contextChanged && (slotMerkle_.prevCount > 0u);
        report.fullRebuild = canSkipUnchanged ? 0u : 1u;
        lastMerkleStageW_ = stageWidth;
        lastMerkleStageH_ = stageHeight;

        timeline::runtime::RuntimeLoadStatus fxStatus = timeline::runtime::RUNTIME_LOAD_OK;
        const bool deferFxStage = canSkipUnchanged;
        bool fxStageBegun = false;
        if (!deferFxStage)
        {
            position->steps().clear();
            position->flows().clear();
            rtRef.begin_slot_stage(
                stageWidth, stageHeight,
                static_cast<double>(position->duration()),
                &position->fx_arena());
            fxStageBegun = true;
        }
        bool anyFxSlotChanged = !canSkipUnchanged;
        prop::Bag itemProps;
        prop::Bag ruleProps;
        prop::Bag effBag;
        const StyleRuleTargetOffset *lastMatchedRule = nullptr;
        const u32 totalSpans = min(compiledItemCount_, static_cast<u32>(ROOT_SLOT_SENTINEL));
        MultiArray<u32[], 0> slotToCompiledSpan{};
        MultiArray<u32[], 0> topLevelParentSlot{};
        const u32 topLevelCap = max(totalSpans, position->get_top_level_count());
        if (totalSpans > 0u)
            slotToCompiledSpan.ensure_zeroed(totalSpans);
        if (topLevelCap > 0u)
        {
            topLevelParentSlot.ensure_capacity(topLevelCap, static_cast<u32>(ROOT_SLOT_SENTINEL));
            std::memset(topLevelParentSlot.data(), 0xFF, static_cast<usize>(topLevelCap) * sizeof(u32));
        }
        if (totalSpans > 0u)
        {
            position->ensure_slot_capacity(totalSpans);
            position->planes().ensure_capacity(totalSpans);
        }
        position->begin_batch();
        CurveTable rootCurves(nullptr);
        if (sourceJsonPtr_ != nullptr && sourceJsonLen_ > 0u)
        {
            (void)rootCurves.load(sourceJson, 0u, position->keyframe_arena_mut());
        }
        u32 slot = 0;
        for (u32 spanIdx = 0u; spanIdx < totalSpans && slot < static_cast<u32>(ROOT_SLOT_SENTINEL); ++spanIdx)
        {
            const CompiledSpan &cSpan = compiledSpans_[spanIdx];
            const u32 itemStart = cSpan.start;
            const u32 itemEnd   = cSpan.end;
            if (!json.isObject(itemStart, itemEnd))
                break;

            // PHA 2: INCREMENTAL MERKLE-AST O(1) SPAN HASH CHECK (0 nextArrayValue scan, 0 re-parse for unchanged slots!)
            const u64 spanHash = MerkleDiff<MAX_TIMELINE_SLOTS>::hash_span_64(
                outputJson.data() + itemStart, itemEnd - itemStart, styleContextHash
            );
            const bool slotChanged = slotMerkle_.update_slot(slot, spanHash);
            if (canSkipUnchanged && !slotChanged)
            {
                if (!position->slot_is_group_child(slot))
                {
                    const u32 tl = position->slot_top_level(slot);
                    if (tl < topLevelCap && topLevelParentSlot[tl] == INVALID_U32)
                        topLevelParentSlot[tl] = slot;
                }
                if (fxStageBegun) rtRef.stage_slot_reuse(slot);
                slotToCompiledSpan[slot] = spanIdx;
                ++report.skippedSlotCount;
                ++slot;
                continue;
            }
            position->ensure_slot_capacity(slot + 1u);
            position->clear_slot_surface(slot);
            position->specs().clear_slot(slot);
            position->steps().clear_slot(slot);
            position->flows().clear_slot(slot);
            if (slot >= slotTextContentHash_.capacity()) [[unlikely]] slotTextContentHash_.ensure_zeroed(slot + 1u);
            TextBlock oldTextBlk; // KHONG CO {}: populated & read exclusively under if constexpr (Incremental)
            if constexpr (Incremental)
            {
                oldTextBlk = position->slot_text_block(slot);
            }
            const u64 oldContentHash = Incremental ? slotTextContentHash_[slot] : 0ULL;
            ++report.updatedSlotCount;

            double topLevel = static_cast<double>(slot);
            json.numberField(itemStart, "_topLevelIndex", topLevel);
            double isChild = 0.0;
            json.numberField(itemStart, "_isGroupChild", isChild);
            position->set_slot_top_level(slot, static_cast<u16>(topLevel), isChild > 0.5);

            MultiArray<char, MAX_TEMPLATE_TYPE> typeName;
            if (!readStringField(
                    json, itemStart, "type", typeName.data(), static_cast<u32>(typeName.size())))
                continue;
            u16 ctrlTypeId = 0u;
            bool isEffect = false;
            const MediaType mediaType = resolveCtrlMediaType(typeName.data(), &ctrlTypeId, &isEffect);
            if (mediaType == MediaType::None && !isEffect)
                continue;
            double startMs = 0.0;
            double endMs = 0.0;
            double durationMs = 0.0;
            double zIndex = 0.0;
            if (!json.numberField(itemStart, "start", startMs) ||
                !json.numberField(itemStart, "end", endMs) ||
                !readOptionalNumber(json, itemStart, "durationMs", std::max(0.0, endMs - startMs), durationMs) ||
                !readOptionalNumber(json, itemStart, "z-index", 0.0, zIndex) ||
                startMs < 0.0 || endMs < startMs || durationMs < 0.0) { continue; }

            // Ghi nhận slot vào assignedSlotsBB của Cold Property Plane (CtrlMeta::propNodeIdx / class)
            if (const u16 pIdx = CtrlReg::get().prop_node(ctrlTypeId); pIdx > 0u)
            {
                if (TemplateNode* tNode = template_arena().get(static_cast<u32>(pIdx - 1u)))
                {
                    tNode->assignedSlotsBB.set_bit(slot);
                }
            }
            MultiArray<char, MAX_TEMPLATE_NAME> itemClass;
            if (readFirstStringField(json, itemStart, "class", "className", itemClass.data(), static_cast<u32>(itemClass.size())))
            {
                trim_cstr_inplace(itemClass.data());
                TemplateNode* tNode = template_arena().find_template(itemClass.data());
                if (tNode)
                {
                    tNode->assignedSlotsBB.set_bit(slot);
                }
                // Bind class-matched CtrlReg control (e.g. controls.json { "class": "lyric", "onAdd": ... })
                const char *cp = itemClass.data();
                while (*cp)
                {
                    while (*cp && is_ascii_space(*cp)) ++cp;
                    if (!*cp) break;
                    const char *tokStart = cp;
                    while (*cp && !is_ascii_space(*cp)) ++cp;
                    const u32 tokLen = static_cast<u32>(cp - tokStart);
                    if (tokLen > 0u)
                    {
                        const u16 clsCtrlId = CtrlReg::get().find_hash(ctrl_hash_n(tokStart, tokLen));
                        if (clsCtrlId != 0u)
                        {
                            if (const CtrlDef *cdef = CtrlReg::get().def(clsCtrlId))
                            {
                                if (ctrl_media(cdef->kind()) == mediaType || (isEffect && cdef->kind() == Kind::Fx))
                                {
                                    ctrlTypeId = clsCtrlId;
                                }
                            }
                        }
                    }
                }
            }
            const bool isText = (mediaType == MediaType::Text);
            CtrlAddDefaults itemPresetDef = (isText && ctrlTypeId != 0u) ? CtrlReg::get().add_defaults(ctrlTypeId) : CtrlAddDefaults{};
            PresetParseMask itemPresetMask{};
            const txt::VisualPreset *itemVisualPreset = nullptr;
            if (isText)
            {
                itemPresetMask = parsePresetMotionFields(json, itemStart, itemEnd, itemPresetDef, true, true, true);
                if (itemPresetDef.visualPresetId != 0u)
                {
                    itemVisualPreset = txt::visual_preset_by_id(itemPresetDef.visualPresetId);
                }
            }
            scanScenePropsSinglePass<false, prop::ORIGIN_ITEM>(json, itemStart, itemEnd, itemProps);
            const StyleRuleTargetOffset* matchedRule = findMatchingStyleRule(mediaType, startMs);
            if (matchedRule && matchedRule != lastMatchedRule)
            {
                scanScenePropsSinglePass<false, prop::ORIGIN_RULE>(sourceJson, matchedRule->ruleStart, matchedRule->ruleEnd, ruleProps);
                lastMatchedRule = matchedRule;
            }
            const prop::Bag& eff = itemProps.cascade_with(matchedRule ? &ruleProps : nullptr, effBag);
            const prop::Id colPid = eff.best_of(prop::PROP_COLOR, prop::PROP_FILL);
            const bool hasColor = (colPid != prop::INVALID_PROPERTY_ID);
            const char *colorText = hasColor ? eff.cstr(colPid) : "";
            const prop::Id stkPid = eff.best_of(prop::PROP_STROKE_COLOR, prop::PROP_STROKE);
            const bool hasStrokeColor = (stkPid != prop::INVALID_PROPERTY_ID);
            const char *strokeColorText = hasStrokeColor ? eff.cstr(stkPid) : "";

            const double defaultFontSizeForItem =
                (isText && itemVisualPreset && itemVisualPreset->fontSize > 0.0f)
                    ? static_cast<double>(itemVisualPreset->fontSize)
                    : DEFAULT_FONT_SIZE;
            double fontSize = defaultFontSizeForItem;
            if (eff.has(prop::PROP_FONT_SIZE))
                (void)resolveStageLen(eff.span(prop::PROP_FONT_SIZE), defaultFontSizeForItem, stageWidth, stageHeight, defaultFontSizeForItem, fontSize);
            const double lineHeight = eff.lead_num(prop::PROP_LINE_HEIGHT, DEFAULT_LINE_HEIGHT);
            const bool hasEffFontFamily =
                eff.has(prop::PROP_FONT_FAMILY) ||
                (isText && itemVisualPreset && itemVisualPreset->fontFamily && itemVisualPreset->fontFamily[0]);
            const char *effFontFamilyStr =
                eff.has(prop::PROP_FONT_FAMILY)
                    ? eff.cstr(prop::PROP_FONT_FAMILY)
                    : ((isText && itemVisualPreset && itemVisualPreset->fontFamily && itemVisualPreset->fontFamily[0])
                           ? itemVisualPreset->fontFamily
                           : "sans-serif");
            const bool hasOpacity = eff.has(prop::PROP_OPACITY);
            double parsedBaseOpacity = eff.lead_num(prop::PROP_OPACITY, 1.0);
            if (hasOpacity && parsedBaseOpacity > 1.0)
                parsedBaseOpacity /= 100.0;
            const float baseOpacity = static_cast<float>(std::clamp(parsedBaseOpacity, 0.0, 1.0));
            u32 tracksStart = 0u;
            u32 tracksEnd = 0u;
            u32 trackCount = 0u;
            const bool hasTracks = json.field(itemStart, "tracks", tracksStart, tracksEnd) &&
                                   json.isObject(tracksStart, tracksEnd);
            const bool hasSpatialTracks = hasTracks && checkObjectTracksHaveSpatial(json, tracksStart, tracksEnd);
            if (hasTracks)
            {
                u32 tc = jsonContainerBodyStart(json, tracksStart, tracksEnd);
                u32 pKs = 0u, pKe = 0u, aS = 0u, aE = 0u;
                while (json.nextObjectField(tc, tracksEnd, pKs, pKe, aS, aE)) ++trackCount;
            }
            struct TextMeasure
            {
                u32 lineCount = 1;
                u32 currentLine = 0;
                u32 maxLineChars = 0;
            } measure;
            const auto appendTextMeasure = [&](u32 textStart, u32 textEnd)
            {
                if (!json.readStringValue(
                        textStart, textEnd, contentScratch.data(), static_cast<u32>(contentScratch.size())))
                    return;
                for (u32 index = 0; contentScratch[index];)
                {
                    const u8 first = static_cast<u8>(contentScratch[index]);
                    if (first == '\n')
                    {
                        measure.maxLineChars = std::max(
                            measure.maxLineChars, measure.currentLine);
                        measure.currentLine = 0;
                        ++measure.lineCount;
                        ++index;
                        continue;
                    }
                    u32 byteCount = 1;
                    u32 codeUnits = 1;
                    utf8_lead_byte_info(first, byteCount, codeUnits);
                    measure.currentLine += codeUnits;
                    index += byteCount;
                }
            };
            u32 contentStart = 0;
            u32 contentEnd = 0;
            bool hasContent = false;
            bool hasKeyframeContent = false;
            u32 spanItemCount = 0u;
            bool hasJsonOnInit = false;
            bool hasJsonOnAdd  = false;
            const CtrlDef *slotCtrlDef = ctrlTypeId ? CtrlReg::get().def(ctrlTypeId) : nullptr;
            const bool hasFlowHook = slotCtrlDef &&
                ((slotCtrlDef->hooks() & (hk_bit(HK_INIT) | hk_bit(HK_ADD) | hk_bit(HK_GLYPH) | hk_bit(HK_CHILD) | hk_bit(HK_EMIT))) != 0u);
            const bool hasUnitRules = (mediaType == MediaType::Text) && has_unit_rules(json, itemStart);
            if (mediaType == MediaType::Text)
            {
                // Strict Contract Enforcement (NO silent backward-compat fallbacks!)
                u32 depS = 0u, depE = 0u;
                if (json.field(itemStart, "layoutMode", depS, depE) || json.field(itemStart, "layout-mode", depS, depE))
                {
                    std::fprintf(stderr, "[StockCut Contract Error] Deprecated 'layoutMode' on text slot %u; use 'onAdd': {'flowBefore': 0} instead.\n", slot);
                }
                if (json.field(itemStart, "inlines", depS, depE))
                {
                    std::fprintf(stderr, "[StockCut Contract Error] Deprecated 'inlines' on text slot %u; migrate to 'spans'.\n", slot);
                }
                if (json.field(itemStart, "charRanges", depS, depE))
                {
                    std::fprintf(stderr, "[StockCut Contract Error] Deprecated 'charRanges' on text slot %u; use 'spans'.\n", slot);
                }

                u32 initS = 0u, initE = 0u;
                hasJsonOnInit = json.field(itemStart, "onInit", initS, initE) ||
                                (ctrlTypeId != 0u && CtrlReg::get().init_json(ctrlTypeId, initS, initE));
                u32 addS = 0u, addE = 0u;
                hasJsonOnAdd = json.field(itemStart, "onAdd", addS, addE) ||
                               (ctrlTypeId != 0u && (CtrlReg::get().add_defaults(ctrlTypeId).flags != 0u));

                u32 spansS = 0u, spansE = 0u;
                if (json.field(itemStart, "spans", spansS, spansE) && json.isArray(spansS, spansE))
                {
                    u32 rCur = spansS + 1u;
                    while (rCur < spansE && spanItemCount < txt::MAX_SPANS_PER_SLOT)
                    {
                        u32 rs = 0u, re = 0u;
                        if (!json.nextArrayValue(rCur, spansE, rs, re) || !json.isObject(rs, re))
                            break;
                        u32 ts = 0u, te = 0u;
                        if (json.field(rs, "content", ts, te) || json.field(rs, "text", ts, te))
                        {
                            appendTextMeasure(ts, te);
                        }
                        ++spanItemCount;
                    }
                }
                else
                {
                    hasContent = json.field(itemStart, "content", contentStart, contentEnd);
                    if (!hasContent)
                        hasContent = json.field(itemStart, "text", contentStart, contentEnd);
                    if (hasContent)
                        appendTextMeasure(contentStart, contentEnd);
                    if (hasTracks)
                    {
                        u32 ctArrS = 0u, ctArrE = 0u;
                        if ((json.field(tracksStart, "content", ctArrS, ctArrE) ||
                             json.field(tracksStart, "text", ctArrS, ctArrE)) &&
                            json.isArray(ctArrS, ctArrE))
                        {
                            u32 ptCur = jsonContainerBodyStart(json, ctArrS, ctArrE);
                            u32 ptS = 0u, ptE = 0u;
                            while (json.nextArrayValue(ptCur, ctArrE, ptS, ptE))
                            {
                                u32 kvS = 0u, kvE = 0u;
                                if (json.field(ptS, "value", kvS, kvE))
                                {
                                    hasKeyframeContent = true;
                                    // Pure overwrite: take max line chars across individual steps, not sum
                                    measure.maxLineChars = std::max(measure.maxLineChars, measure.currentLine);
                                    measure.currentLine = 0;
                                    appendTextMeasure(kvS, kvE);
                                }
                            }
                        }
                    }
                }
            }
            const bool hasPresetMotion =
                isText &&
                ((itemPresetDef.inPresetId != 0u) || (itemPresetDef.loopPresetId != 0u) ||
                 (itemPresetDef.outPresetId != 0u) || ((itemPresetDef.flags & 128u) != 0u));
            const bool hasPresetVisualFx =
                isText && itemVisualPreset != nullptr &&
                itemVisualPreset->effectsJson != nullptr && itemVisualPreset->effectsJson[0] != '\0';
            const bool useTextFlow = (mediaType == MediaType::Text) &&
                                     ((spanItemCount > 0u) || hasJsonOnInit || hasJsonOnAdd ||
                                      hasFlowHook || hasUnitRules || hasPresetMotion || hasPresetVisualFx);
            measure.maxLineChars = std::max(
                measure.maxLineChars, measure.currentLine);

            // Parse CSS/Word flow rules cleanly via prop::Id (ZERO layoutMode!)
            const char *whiteSpaceText   = eff.has(prop::PROP_WHITE_SPACE)   ? eff.cstr(prop::PROP_WHITE_SPACE)   : "normal";
            const char *textOverflowText = eff.has(prop::PROP_TEXT_OVERFLOW) ? eff.cstr(prop::PROP_TEXT_OVERFLOW) : "clip";
            const double wordGapPx       = std::max(0.0, eff.lead_num(prop::PROP_WORD_GAP, 0.0));
            const bool isNoWrap          = span_equals_icase_n(StringSpan{whiteSpaceText, static_cast<u32>(std::strlen(whiteSpaceText))}, "nowrap", 6);
            const bool isEllipsis        = span_equals_icase_n(StringSpan{textOverflowText, static_cast<u32>(std::strlen(textOverflowText))}, "ellipsis", 8);
            bool isCssVisible = true;
            if (eff.has(prop::PROP_VISIBILITY)) {
                const StringSpan vSpan = eff.span(prop::PROP_VISIBILITY);
                if (span_equals_icase_n(vSpan, "hidden", 6) || span_equals_icase_n(vSpan, "collapse", 8)) {
                    isCssVisible = false;
                }
            }
            if (eff.has(prop::PROP_DISPLAY)) {
                const StringSpan dSpan = eff.span(prop::PROP_DISPLAY);
                if (span_equals_icase_n(dSpan, "none", 4)) {
                    isCssVisible = false;
                }
            }
            const bool hasWidth = eff.has(prop::PROP_WIDTH);
            const bool hasHeight = eff.has(prop::PROP_HEIGHT);
            const bool hasLeft = eff.has(prop::PROP_LEFT);
            const bool hasTop = eff.has(prop::PROP_TOP);
            const u32 geometryFlags =
                (hasWidth ? TIMELINE_GEOMETRY_HAS_WIDTH : 0u) |
                (hasHeight ? TIMELINE_GEOMETRY_HAS_HEIGHT : 0u) |
                (hasLeft ? TIMELINE_GEOMETRY_HAS_LEFT : 0u) |
                (hasTop ? TIMELINE_GEOMETRY_HAS_TOP : 0u);

            double intrinsicWidth = stageWidth;
            double intrinsicHeight = stageHeight;
            MultiArray<char, path::MAX_PATH_STRING_CAP> preParsedPathData; // KHONG CO {}
            usize preParsedPathLen = 0;
            float preParsedPathBox[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            box::BoxPad textPad{};
            bool hasTextCurve = false;
            curve_path::ArcCurve compiledTextCurve{};
            if (isText)
            {
                // Axiom A3: Resolve Text Padding + Border Width (all CSS shorthands, logical, calc/clamp)
                if (eff.has(prop::PROP_PADDING) || eff.has(prop::PROP_PADDING_TOP) ||
                    eff.has(prop::PROP_PADDING_RIGHT) || eff.has(prop::PROP_PADDING_BOTTOM) ||
                    eff.has(prop::PROP_PADDING_LEFT) || eff.has(prop::PROP_BORDER_WIDTH) ||
                    eff.has(prop::PROP_BORDER))
                {
                    double tpVal[4]{};
                    bool tpAuto[4]{}, tpSet[4]{};
                    resolveCssEdges<prop::PROP_PADDING, prop::PROP_PADDING_TOP, prop::PROP_PADDING_RIGHT,
                                    prop::PROP_PADDING_BOTTOM, prop::PROP_PADDING_LEFT, true, true>(
                        eff, stageWidth, stageHeight, stageWidth, stageHeight, tpVal, tpAuto, tpSet);
                    double tbw = eff.has(prop::PROP_BORDER_WIDTH) ? std::max(0.0, eff.lead_num(prop::PROP_BORDER_WIDTH, 0.0)) : 0.0;
                    if (eff.has(prop::PROP_BORDER) && tbw <= 0.0)
                    {
                        float bwF = 0.0f; surf::Stroke bsT = surf::Stroke::None; u32 bcU = 0u;
                        bool fW = false, fS = false, fC = false;
                        parseCssBorderDecl(eff.span(prop::PROP_BORDER), stageWidth, stageHeight, stageWidth, stageHeight, bwF, bsT, bcU, fW, fS, fC);
                        if (fW) tbw = std::max(0.0, static_cast<double>(bwF));
                    }
                    textPad.top    = static_cast<float>(tpVal[0] + tbw);
                    textPad.right  = static_cast<float>(tpVal[1] + tbw);
                    textPad.bottom = static_cast<float>(tpVal[2] + tbw);
                    textPad.left   = static_cast<float>(tpVal[3] + tbw);
                }

                // Axiom B1: Parse arbitrary curved text (`textPath` object or SVG path string)
                {
                    preParsedPathData[0] = '\0';
                    u32 tpObjS = 0u, tpObjE = 0u;
                    const bool hasTpField = json.field(itemStart, "textPath", tpObjS, tpObjE) ||
                                            json.field(itemStart, "text-path", tpObjS, tpObjE);
                    const bool isTpObj = hasTpField && json.isObject(tpObjS, tpObjE);
                    if (isTpObj)
                    {
                        (void)readFirstStringField(json, tpObjS, "d", "path", preParsedPathData.data(), static_cast<u32>(preParsedPathData.size()));
                    }
                    else if (hasTpField)
                    {
                        (void)json.readStringValue(tpObjS, tpObjE, preParsedPathData.data(), static_cast<u32>(preParsedPathData.size()));
                    }
                    else if (eff.has(prop::PROP_TEXT_PATH))
                    {
                        copy_cstr_bounded(preParsedPathData.data(), preParsedPathData.size(), eff.cstr(prop::PROP_TEXT_PATH));
                    }
                    else if (eff.has(prop::PROP_PATH_DATA))
                    {
                        copy_cstr_bounded(preParsedPathData.data(), preParsedPathData.size(), eff.cstr(prop::PROP_PATH_DATA));
                    }
                    preParsedPathLen = std::strlen(preParsedPathData.data());
                    if (preParsedPathLen > 0u)
                    {
                        float vbArr[4]{};
                        bool gotVb = false;
                        MultiArray<char, MAX_SHORT_TEXT> vbBuf{};
                        if ((isTpObj && readStringField(json, tpObjS, "viewBox", vbBuf.data(), static_cast<u32>(vbBuf.size()))) ||
                            readStringField(json, itemStart, "viewBox", vbBuf.data(), static_cast<u32>(vbBuf.size())))
                        {
                            gotVb = path::PathBounds::parse_viewbox(vbBuf.data(), std::strlen(vbBuf.data()), vbArr);
                        }
                        float startOffV = 0.0f;
                        bool startOffPct = false;
                        auto parseStartOff = [&](StringSpan s) noexcept {
                            s = trim_span(s);
                            double n = 0.0;
                            u32 c = 0u;
                            if (parse_css_number_prefix(s, n, &c))
                            {
                                const StringSpan u = trim_span(StringSpan{s.data + c, s.length - c});
                                if (!u.empty() && u.data[0] == '%') { startOffPct = true; startOffV = static_cast<float>(n * 0.01); }
                                else { startOffPct = false; startOffV = static_cast<float>(n); }
                            }
                        };
                        MultiArray<char, 64> soBuf{};
                        double soNum = 0.0;
                        if (isTpObj && json.numberField(tpObjS, "startOffset", soNum)) { startOffV = static_cast<float>(soNum); }
                        else if (isTpObj && readFirstStringField(json, tpObjS, "startOffset", "start-offset", soBuf.data(), static_cast<u32>(soBuf.size())))
                            parseStartOff(StringSpan::from_cstr(soBuf.data()));
                        else if (eff.has(prop::PROP_START_OFFSET))
                            parseStartOff(eff.span(prop::PROP_START_OFFSET));

                        auto readBoolFieldOpt = [&](u32 objS, const char* key, bool& outVal) noexcept -> bool {
                            u32 vs = 0u, ve = 0u, bLen = 0u;
                            if (!json.field(objS, key, vs, ve)) return false;
                            MultiArray<char, 16> bBuf{};
                            if (json.copySpan(vs, ve, bBuf.data(), static_cast<u32>(bBuf.size() - 1u), bLen)) {
                                bBuf[bLen] = '\0';
                                if (cstr_iequal(bBuf.data(), "true") || cstr_iequal(bBuf.data(), "1")) { outVal = true; return true; }
                                if (cstr_iequal(bBuf.data(), "false") || cstr_iequal(bBuf.data(), "0")) { outVal = false; return true; }
                            }
                            return false;
                        };

                        float sideSign = 1.0f;
                        MultiArray<char, 32> sideBuf{};
                        double sideNum = 1.0;
                        bool revBool = false;
                        if (isTpObj && readBoolFieldOpt(tpObjS, "reverse", revBool) && revBool) sideSign = -1.0f;
                        else if (isTpObj && json.numberField(tpObjS, "side", sideNum)) sideSign = (sideNum < 0.0) ? -1.0f : 1.0f;
                        else if (isTpObj && readStringField(json, tpObjS, "side", sideBuf.data(), static_cast<u32>(sideBuf.size())))
                        {
                            const StringSpan ss = trim_span(StringSpan::from_cstr(sideBuf.data()));
                            if (span_equals_icase_n(ss, "right", 5u) || span_equals_icase_n(ss, "reverse", 7u) || span_equals_icase_n(ss, "inside", 6u))
                                sideSign = -1.0f;
                        }
                        else if (eff.has(prop::PROP_PATH_SIDE))
                        {
                            const StringSpan ss = trim_span(eff.span(prop::PROP_PATH_SIDE));
                            if (span_equals_icase_n(ss, "right", 5u) || span_equals_icase_n(ss, "reverse", 7u) || span_equals_icase_n(ss, "inside", 6u) || eff.lead_num(prop::PROP_PATH_SIDE, 1.0) < 0.0)
                                sideSign = -1.0f;
                        }

                        bool forceWrap = false, hasForceWrap = false;
                        if (isTpObj && readBoolFieldOpt(tpObjS, "wrap", forceWrap)) hasForceWrap = true;

                        double baseShiftD = 0.0;
                        if (isTpObj) (void)json.numberField(tpObjS, "baselineOffset", baseShiftD);

                        float anchorFac = -1.0f;
                        auto parseAnchor = [&](StringSpan aSp) noexcept {
                            aSp = trim_span(aSp);
                            if (span_equals_icase_n(aSp, "middle", 6u) || span_equals_icase_n(aSp, "center", 6u)) anchorFac = 0.5f;
                            else if (span_equals_icase_n(aSp, "end", 3u) || span_equals_icase_n(aSp, "right", 5u)) anchorFac = 1.0f;
                            else if (span_equals_icase_n(aSp, "start", 5u) || span_equals_icase_n(aSp, "left", 4u)) anchorFac = 0.0f;
                        };
                        MultiArray<char, 32> ancBuf{};
                        if (isTpObj && readFirstStringField(json, tpObjS, "textAnchor", "text-anchor", ancBuf.data(), static_cast<u32>(ancBuf.size())))
                            parseAnchor(StringSpan::from_cstr(ancBuf.data()));
                        else if (eff.has(prop::PROP_TEXT_ANCHOR))
                            parseAnchor(eff.span(prop::PROP_TEXT_ANCHOR));

                        hasTextCurve = compiledTextCurve.compile_svg_path(
                            preParsedPathData.data(), preParsedPathLen,
                            gotVb ? vbArr : nullptr,
                            startOffV, startOffPct,
                            sideSign, forceWrap, hasForceWrap,
                            static_cast<float>(baseShiftD), anchorFac);
                    }
                }

                if (hasTextCurve)
                {
                    intrinsicWidth  = static_cast<double>(compiledTextCurve.vbW) + static_cast<double>(textPad.horiz());
                    intrinsicHeight = static_cast<double>(compiledTextCurve.vbH) + static_cast<double>(textPad.vert());
                }
                else
                {
                    if (measure.maxLineChars)
                    {
                        const double estimated = __builtin_ceil(measure.maxLineChars * (fontSize * 0.47));
                        intrinsicWidth = stockcut::min(stageWidth, stockcut::max(fontSize * 1.5, estimated));
                    }
                    else
                    {
                        intrinsicWidth = stockcut::min(stageWidth, stockcut::max(fontSize * 2.0, 200.0));
                    }
                    intrinsicHeight = stockcut::max(1.0, measure.lineCount * fontSize * lineHeight);
                    intrinsicWidth  += static_cast<double>(textPad.horiz());
                    intrinsicHeight += static_cast<double>(textPad.vert());
                }
            }
            else if (mediaType == MediaType::Path)
            {
                preParsedPathData[0] = '\0';
                if (!readFirstStringField(json, itemStart, "d", "path", preParsedPathData.data(), static_cast<u32>(preParsedPathData.size())))
                {
                    if (eff.has(prop::PROP_PATH_DATA))
                        copy_cstr_bounded(preParsedPathData.data(), preParsedPathData.size(), eff.cstr(prop::PROP_PATH_DATA));
                }
                preParsedPathLen = std::strlen(preParsedPathData.data());
                MultiArray<char, MAX_SHORT_TEXT> vbText;
                vbText[0] = '\0';
                bool gotVb = false;
                if (readStringField(json, itemStart, "viewBox", vbText.data(), static_cast<u32>(vbText.size())))
                {
                    gotVb = path::PathBounds::parse_viewbox(vbText.data(), std::strlen(vbText.data()), preParsedPathBox);
                }
                if (!gotVb)
                {
                    path::PathBounds::compute_bounds(preParsedPathData.data(), preParsedPathLen, preParsedPathBox);
                }
                const double bw = static_cast<double>(preParsedPathBox[2] - preParsedPathBox[0]);
                const double bh = static_cast<double>(preParsedPathBox[3] - preParsedPathBox[1]);
                if (bw > 0.0) intrinsicWidth = bw;
                if (bh > 0.0) intrinsicHeight = bh;
            }

            // Phase 3 Direct Binary Geometry Handoff + Zero-Copy Span Fallback (0 memcpy into setupInput!)
            double directGeomBuf[6]{};
            double *geometry = nullptr;
            const StringSpan xfSpan = eff.has(prop::PROP_TRANSFORM) ? eff.span(prop::PROP_TRANSFORM) : StringSpan{nullptr, 0u};
            if (cSpan.has_top_left_geom() && !matchedRule && xfSpan.length == 0u)
            {
                directGeomBuf[0] = cSpan.gx;
                directGeomBuf[1] = cSpan.gy;
                directGeomBuf[2] = cSpan.gw;
                directGeomBuf[3] = cSpan.gh;
                directGeomBuf[4] = 0.0;
                directGeomBuf[5] = 0.0;
                geometry = directGeomBuf;
            }
            else
            {
                const StringSpan emptySp{nullptr, 0u};
                geometry = manager.computeTimelineGeometrySpans(
                    geometryFlags, stageWidth, stageHeight,
                    intrinsicWidth, intrinsicHeight,
                    eff.has(prop::PROP_WIDTH)     ? eff.span(prop::PROP_WIDTH)     : emptySp,
                    eff.has(prop::PROP_HEIGHT)    ? eff.span(prop::PROP_HEIGHT)    : emptySp,
                    eff.has(prop::PROP_LEFT)      ? eff.span(prop::PROP_LEFT)      : emptySp,
                    eff.has(prop::PROP_TOP)       ? eff.span(prop::PROP_TOP)       : emptySp,
                    xfSpan,
                    eff.has(prop::PROP_TRANSLATE) ? eff.span(prop::PROP_TRANSLATE) : emptySp);
            }
            if (!geometry)
                continue;
            // Axiom A3: Top-level text with `box-sizing: content-box` expands explicit width/height by padding
            // ONCE (skip if expandSceneTree already expanded it into `_nativeOverrides`!).
            if (isText && textPad.any() && !(isChild > 0.5) && eff.has(prop::PROP_BOX_SIZING) &&
                span_equals_icase_n(trim_span(eff.span(prop::PROP_BOX_SIZING)), "content-box", 11u))
            {
                u32 ovS = 0u, ovE = 0u, tmpS = 0u, tmpE = 0u;
                const bool ovHasW = json.field(itemStart, "_nativeOverrides", ovS, ovE) &&
                                    json.isObject(ovS, ovE) && json.field(ovS, "width", tmpS, tmpE);
                const bool ovHasH = json.field(itemStart, "_nativeOverrides", ovS, ovE) &&
                                    json.isObject(ovS, ovE) && json.field(ovS, "height", tmpS, tmpE);
                if (hasWidth && !ovHasW)
                {
                    const double addW = static_cast<double>(textPad.horiz());
                    geometry[0] -= geometry[4] * addW;
                    geometry[2] += addW;
                }
                if (hasHeight && !ovHasH)
                {
                    const double addH = static_cast<double>(textPad.vert());
                    geometry[1] -= geometry[5] * addH;
                    geometry[3] += addH;
                }
            }
            if (mediaType == MediaType::Path && (hasWidth != hasHeight) &&
                intrinsicWidth > 0.0 && intrinsicHeight > 0.0)
            {
                const double oldW = geometry[2];
                const double oldH = geometry[3];
                const double anchorX = geometry[4];
                const double anchorY = geometry[5];
                if (hasWidth && !hasHeight)
                {
                    const double newH = oldW * (intrinsicHeight / intrinsicWidth);
                    geometry[1] += anchorY * (oldH - newH);
                    geometry[3] = newH;
                }
                else if (!hasWidth && hasHeight)
                {
                    const double newW = oldH * (intrinsicWidth / intrinsicHeight);
                    geometry[0] += anchorX * (oldW - newW);
                    geometry[2] = newW;
                }
            }
            double spin = 0.0;
            double volume = 1.0;
            double zValue = zIndex;
            json.numberField(itemStart, "spin", spin);
            if (!json.numberField(itemStart, "volume", volume) && matchedRule)
            {
                sourceJson.numberField(matchedRule->ruleStart, "volume", volume);
            }
            if (!std::isfinite(spin) || !std::isfinite(volume) ||
                zValue < static_cast<double>(std::numeric_limits<i32>::min()) ||
                zValue > static_cast<double>(std::numeric_limits<i32>::max()))
            {
                spin = 0.0;
                volume = 1.0;
                zValue = 0.0;
            }
            bool hasRotate = eff.has(prop::PROP_ROTATE);
            double rotate = eff.lead_num(prop::PROP_ROTATE, 0.0);
            if ((!hasRotate || !eff.is_important(prop::PROP_ROTATE)) && eff.has(prop::PROP_TRANSFORM))
            {
                double xfRot = rotate;
                if (extractRotateDegFromTransformCstr(eff.cstr(prop::PROP_TRANSFORM), xfRot) && !hasRotate)
                {
                    rotate = xfRot;
                    hasRotate = true;
                }
            }

            CssTransformOrigin baseOrigin;
            if (eff.has(prop::PROP_TRANSFORM_ORIGIN))
            {
                parse_css_transform_origin(eff.span(prop::PROP_TRANSFORM_ORIGIN), baseOrigin);
            }
            if (eff.has(prop::PROP_ORIGIN_X))
            {
                parse_css_transform_origin(eff.span(prop::PROP_ORIGIN_X), baseOrigin);
            }
            double baseScaleX = 1.0, baseScaleY = 1.0;
            if (eff.has(prop::PROP_SCALE))
            {
                parse_css_scale_property(eff.span(prop::PROP_SCALE), baseScaleX, baseScaleY);
            }
            if (eff.has(prop::PROP_TRANSFORM) && !eff.is_important(prop::PROP_SCALE))
            {
                parse_css_transform_scale(eff.span(prop::PROP_TRANSFORM), baseScaleX, baseScaleY);
            }
            if (eff.has(prop::PROP_SCALE_X)) baseScaleX = eff.lead_num(prop::PROP_SCALE_X, baseScaleX);
            if (eff.has(prop::PROP_SCALE_Y)) baseScaleY = eff.lead_num(prop::PROP_SCALE_Y, baseScaleY);
            double basePxX = 0.0, basePxY = 0.0;
            baseOrigin.resolve(geometry[2], geometry[3], basePxX, basePxY);
            const double stageOriginX = geometry[0] + basePxX;
            const double stageOriginY = geometry[1] + basePxY;
            const bool hasCustomOrigin = eff.has(prop::PROP_ORIGIN_X) || eff.has(prop::PROP_TRANSFORM_ORIGIN);

            if (!hasSpatialTracks && (baseScaleX != 1.0 || baseScaleY != 1.0))
            {
                geometry[0] = stageOriginX + (geometry[0] - stageOriginX) * baseScaleX;
                geometry[1] = stageOriginY + (geometry[1] - stageOriginY) * baseScaleY;
                geometry[2] *= baseScaleX;
                geometry[3] *= baseScaleY;
            }
            u32 flags = spin != 0.0 ? ITEM_FLAG_SPIN : ITEM_FLAG_NONE;
            if (hasWidth)
                flags |= ITEM_FLAG_EXPLICIT_WIDTH;
            if (hasHeight)
                flags |= ITEM_FLAG_EXPLICIT_HEIGHT;
            const bool isAudio = mediaType == MediaType::Audio;
            const bool hasDynamicText = hasKeyframeContent || useTextFlow;
            MultiArray<char, MAX_CLASS_LIST_TEXT> className;
            if (!readFirstStringField(json, itemStart, "class", "className",
                                      className.data(), static_cast<u32>(className.size())))
                className[0] = '\0';
            const bool silk = hasClassToken(className.data(), "tl-silk");
            const bool hasAnimation = eff.has(prop::PROP_ANIMATION);
            MultiArray<char, MAX_STYLE_VALUE_TEXT> animationLower;
            if (hasAnimation)
            {
                copy_cstr_bounded(animationLower.data(), animationLower.size(), eff.cstr(prop::PROP_ANIMATION));
                lower_ascii_inplace(animationLower.data());
            }
            const bool infiniteAnimation = hasAnimation &&
                                           std::strstr(animationLower.data(), "infinite") != nullptr;
            const bool bassItem = isBassItem(json, itemStart);
            const bool bassBackground =
                mediaType == MediaType::Background && bassItem;
            const u8 tier = (isAudio || isEffect)                                                         ? static_cast<u8>(MediaTier::Static)
                            : (mediaType == MediaType::Video || spin != 0.0 || silk || infiniteAnimation) ? static_cast<u8>(MediaTier::Continuous)
                            : (hasAnimation || hasTracks || hasDynamicText || bassBackground)             ? static_cast<u8>(MediaTier::Finite)
                                                                                                          : static_cast<u8>(MediaTier::Static);
            MultiArray<char, MAX_KEY_TEXT> id;
            MultiArray<char, MAX_SOURCE_PATH_TEXT> source;
            if (!readStringField(json, itemStart, "id", id.data(), static_cast<u32>(id.size())))
                id[0] = '\0';
            if (!readStringField(json, itemStart, "src", source.data(), static_cast<u32>(source.size())))
                source[0] = '\0';
            if (!source[0])
            {
                copy_cstr_bounded(source.data(), source.size(), id.data());
            }
            u32 resourceId = 0;
            if (mediaType == MediaType::Background)
            {
                const prop::Id bgPid = eff.best_of(prop::PROP_BACKGROUND_COLOR, prop::PROP_BACKGROUND);
                double isDivSurfVal = 0.0;
                const bool isDivSurf = json.numberField(itemStart, "_divSurface", isDivSurfVal) && isDivSurfVal > 0.5;
                if (bgPid != prop::INVALID_PROPERTY_ID)
                {
                    const StringSpan bgSp = trim_span(eff.span(bgPid));
                    resourceId = span_equals_icase_n(bgSp, "none", 4u)
                        ? 0u
                        : parseStagedTimelineColor(manager, setupInput, eff.cstr(bgPid), isDivSurf ? 0u : RGBA_OPAQUE_BLACK);
                }
                else
                {
                    resourceId = isDivSurf ? 0u : RGBA_OPAQUE_BLACK;
                }
            }
            else
            {
                resourceId = hash31_str(source.data());
                if (source[0])
                {
                    ResEntry* res = resource_registry().find(source.data());
                    if (res)
                    {
                        resourceId = res->resourceId;
                    }
                }
            }
            TimelineItem item; // KHONG CO {}: all 16 fields (64B, 0 padding) written unconditionally below
            item.uid = slot;
            item.type = mediaType;
            item.tier = tier;
            item.flags = static_cast<u8>(flags);
            if (mediaType == MediaType::Background && (eff.has(prop::PROP_BACKGROUND) || eff.has(prop::PROP_BACKGROUND_COLOR)))
                item.flags |= 128u;
            item.startMs = static_cast<TimePoint>(startMs);
            item.endMs = static_cast<TimePoint>(endMs);
            item.baseX = static_cast<float>(geometry[0]);
            item.baseY = static_cast<float>(geometry[1]);
            item.baseW = static_cast<float>(geometry[2]);
            item.baseH = static_cast<float>(geometry[3]);
            item.spinSpeed = static_cast<float>(spin);
            item.reserved0 = 0.0f;
            item.volume = static_cast<float>(volume);
            item.zIndex = static_cast<i32>(zValue);
            item.resourceId = resourceId;
            item.rotateDeg = static_cast<float>(rotate);
            TextBlock initBlock;
            initBlock.clear();
            initBlock.set_value(0, true);
            initBlock.set_value<text_bit::CSS_HIDDEN, 1>(!isCssVisible);
            initBlock.set_value(0, Rect<float>{
                static_cast<float>(geometry[0]),
                static_cast<float>(geometry[1]),
                static_cast<float>(geometry[0] + geometry[2]),
                static_cast<float>(geometry[1] + geometry[3])
            });
            initBlock.set_value(4, static_cast<float>(rotate));
            initBlock.set_value(5, static_cast<float>(baseScaleX));
            initBlock.set_value(6, hasOpacity ? static_cast<float>(eff.lead_num(prop::PROP_OPACITY, 1.0)) : 1.0f);
            initBlock.set_value(7, static_cast<float>(geometry[4]));
            initBlock.set_value(8, static_cast<float>(geometry[5]));
            initBlock.set_value(9, 32.0f);
            initBlock.set_value(10, 1.25f);
            initBlock.set_value(16, (mediaType == MediaType::Background) ? resourceId : RGBA_OPAQUE_WHITE);
            initBlock.set_value(17, RGBA_OPAQUE_BLACK);
            initBlock.set_value(20, 400u);
            if (mediaType == MediaType::Image || mediaType == MediaType::Video)
            {
                initBlock.set_value(9, static_cast<float>(spin));
                initBlock.set_value(10, 0.0f);
                initBlock.set_value(11, static_cast<float>(volume));
                initBlock.set_value(12, resourceId);
            }
            else if (mediaType == MediaType::Audio)
            {
                initBlock.set_value(0, static_cast<float>(volume));
                initBlock.set_value(5, resourceId);
            }
            position->put_item(slot, item, initBlock);
            position->set_slot_order_key(slot, cSpan.order_key());
            if (hasCustomOrigin)
            {
                position->set_slot_custom_origin(slot, static_cast<float>(stageOriginX), static_cast<float>(stageOriginY));
            }
            if (ctrlTypeId != 0u && ctrlTypeId != position->ctrl_type(slot))
            {
                position->set_ctrl_type(slot, ctrlTypeId);
            }
            TextBlock& bSlot = position->base_slot_block(slot);
            MultiArray<u32, 5> textStyleCodes{};
            bool hasTextStyleCodes = false;
            bool firedInitInTextFlow = false;
            if (isText || hasTracks)
            {
                char presetWeightBuf[16]{};
                const char *defaultWeightStr = "400";
                if (isText && itemVisualPreset && itemVisualPreset->fontWeight != 0u)
                {
                    std::snprintf(presetWeightBuf, sizeof(presetWeightBuf), "%u", static_cast<unsigned>(itemVisualPreset->fontWeight));
                    defaultWeightStr = presetWeightBuf;
                }
                const char *fontWeightText = eff.has(prop::PROP_FONT_WEIGHT) ? eff.cstr(prop::PROP_FONT_WEIGHT) : defaultWeightStr;
                const char *textAlignText = eff.has(prop::PROP_TEXT_ALIGN) ? eff.cstr(prop::PROP_TEXT_ALIGN) : "left";
                const char *defaultTransformStr =
                    (isText && itemVisualPreset && (itemVisualPreset->flags & txt::vp_f::UPPERCASE)) ? "uppercase" : "none";
                const char *textTransformText = eff.has(prop::PROP_TEXT_TRANSFORM) ? eff.cstr(prop::PROP_TEXT_TRANSFORM) : defaultTransformStr;
                u32 inputOffset = 0;
                const auto stageChars = [&](const char *value)
                {
                    u32 length = 0;
                    while (value[length])
                        ++length;
                    if (inputOffset + length > TIMELINE_SETUP_INPUT_CAPACITY)
                        return 0u;
                    std::memcpy(setupInput + inputOffset, value, length);
                    inputOffset += length;
                    return length;
                };
                const u32 fontLength = stageChars(effFontFamilyStr);
                const u32 weightLength = stageChars(fontWeightText);
                const u32 alignLength = stageChars(textAlignText);
                const u32 transformTextLength = stageChars(textTransformText);
                const u32 easingLength = 0u;
                u32 *normalizedTextStyle = manager.normalizeTimelineTextStyle(
                    fontLength, weightLength, alignLength,
                    transformTextLength, easingLength);
                if (!normalizedTextStyle)
                    continue;
                for (u32 index = 0; index < 5; ++index)
                    textStyleCodes[index] = normalizedTextStyle[index];
                hasTextStyleCodes = true;
                if (isText)
                {
                    const float fs = static_cast<float>(fontSize);
                    const float lh = static_cast<float>(lineHeight);
                    const double defaultLs = (itemVisualPreset != nullptr) ? static_cast<double>(itemVisualPreset->letterSpacing) : 0.0;
                    double lsVal = defaultLs;
                    if (eff.has(prop::PROP_LETTER_SPACING))
                        (void)resolveStageLen(eff.span(prop::PROP_LETTER_SPACING), fontSize, stageWidth, stageHeight, defaultLs, lsVal);
                    const float ls = static_cast<float>(lsVal);
                    float sw = static_cast<float>(eff.lead_num(prop::PROP_STROKE_WIDTH, 0.0));
                    u32 textStrokeShorthandCol = RGBA_OPAQUE_BLACK;
                    bool hasTextStrokeShorthandCol = false;
                    if (eff.has(prop::PROP_TEXT_STROKE))
                    {
                        float tsW = 0.0f; surf::Stroke tsSt = surf::Stroke::None; u32 tsC = RGBA_OPAQUE_BLACK;
                        bool fW = false, fS = false, fC = false;
                        parseCssBorderDecl(eff.span(prop::PROP_TEXT_STROKE), geometry[2], geometry[3], stageWidth, stageHeight, tsW, tsSt, tsC, fW, fS, fC);
                        if (fW && (!eff.has(prop::PROP_STROKE_WIDTH) || eff.best_of(prop::PROP_TEXT_STROKE, prop::PROP_STROKE_WIDTH) == prop::PROP_TEXT_STROKE))
                            sw = tsW;
                        if (fC && (!hasStrokeColor || eff.best_of(prop::PROP_TEXT_STROKE, stkPid) == prop::PROP_TEXT_STROKE))
                        {
                            textStrokeShorthandCol = tsC;
                            hasTextStrokeShorthandCol = true;
                        }
                    }
                    const float ax = static_cast<float>(geometry[4]);
                    const float ay = static_cast<float>(geometry[5]);
                    const u32 inheritedTextColor = RGBA_OPAQUE_WHITE;
                    const bool hasPresetColor = (!hasColor && itemVisualPreset != nullptr && itemVisualPreset->colorCss != nullptr);
                    const u32 col = hasColor
                                       ? parseStagedTimelineColor(manager, setupInput, colorText, inheritedTextColor)
                                       : (hasPresetColor
                                              ? parseStagedTimelineColor(manager, setupInput, itemVisualPreset->colorCss, inheritedTextColor)
                                              : inheritedTextColor);
                    const bool inheritCol = !eff.has(prop::PROP_COLOR) && !hasPresetColor;
                    const u32 strkCol = hasTextStrokeShorthandCol
                        ? textStrokeShorthandCol
                        : parseStagedTimelineColor(
                              manager, setupInput,
                              hasStrokeColor ? strokeColorText : "#000000", RGBA_OPAQUE_BLACK, "stroke-color");
                    const prop::Id tBgPid = eff.best_of(prop::PROP_BACKGROUND_COLOR, prop::PROP_BACKGROUND);
                    const char *presetBgText = (itemVisualPreset && itemVisualPreset->bgColorCss) ? itemVisualPreset->bgColorCss : nullptr;
                    const char *chosenTextBg = (tBgPid != prop::INVALID_PROPERTY_ID) ? eff.cstr(tBgPid) : presetBgText;
                    const u32 textBgCol = chosenTextBg
                        ? parseStagedTimelineColor(manager, setupInput, chosenTextBg, 0u, "background-color")
                        : 0u;
                    const u16 fontWeight = static_cast<u16>(textStyleCodes[0]);
                    const u8 textAlign = static_cast<u8>(textStyleCodes[1]);
                    const u8 fontCategory = static_cast<u8>(textStyleCodes[2]);
                    const u8 textTransform = static_cast<u8>(textStyleCodes[3]);
                    const u16 lineCount = static_cast<u16>(measure.lineCount);
                    MultiArray<char, MAX_STYLE_VALUE_TEXT> fontName;
                    resolveItemFontFamilyCstr(json, itemStart, effFontFamilyStr, hasEffFontFamily, fontName.data(), static_cast<u32>(fontName.size()));
                    const u32 fontHash = hash31_str(fontName.data());
                    const char *effFontStyle = eff.has(prop::PROP_FONT_STYLE) ? eff.cstr(prop::PROP_FONT_STYLE) : "";
                    bool isItalic = (effFontStyle[0] && (std::strstr(effFontStyle, "italic") != nullptr || std::strstr(effFontStyle, "oblique") != nullptr));
                    if (!isItalic && !effFontStyle[0] && itemVisualPreset && (itemVisualPreset->flags & txt::vp_f::ITALIC))
                    {
                        isItalic = true;
                    }
                    if (!isItalic && fontName[0])
                    {
                        isItalic = (std::strstr(fontName.data(), "Italic") != nullptr || std::strstr(fontName.data(), "italic") != nullptr || std::strstr(fontName.data(), "Oblique") != nullptr);
                    }
                    const u16 resolvedFontFileId = isItalic
                                                    ? font::FontMap::instance().resolveFontFileId<true>(fontName.data(), fontWeight)
                                                    : font::FontMap::instance().resolveFontFileId<false>(fontName.data(), fontWeight);
                    // text-decoration / vertical-align -> bitmask (không ảnh hưởng tra file font)
                    u8 textDeco = TextDecoration::None;
                    {
                        const char *decoStr = eff.has(prop::PROP_TEXT_DECORATION) ? eff.cstr(prop::PROP_TEXT_DECORATION) : "";
                        MultiArray<char, MAX_SHORT_TEXT> valign;
                        if (!readFirstStringField(json, itemStart, "vertical-align", "verticalAlign", valign.data(), static_cast<u32>(valign.size())))
                            valign[0] = '\0';
                        const u8 underline = static_cast<u8>(std::strstr(decoStr, "underline") != nullptr);
                        const u8 strike = static_cast<u8>(std::strstr(decoStr, "line-through") != nullptr ||
                                                          std::strstr(decoStr, "strikethrough") != nullptr);
                        const u8 sup = static_cast<u8>(std::strstr(valign.data(), "super") != nullptr);
                        textDeco = static_cast<u8>(
                            (underline * TextDecoration::Underline) |
                            (strike * TextDecoration::Strikethrough) |
                            (sup * TextDecoration::Superscript));
                    }
                    bSlot.set_value<text_reg::FONT_SIZE>(fs);
                    bSlot.set_value<text_reg::LINE_HEIGHT>(lh);
                    bSlot.set_value<text_reg::LETTER_SPACING>(ls);
                    bSlot.set_value<text_reg::STROKE_WIDTH>(sw);
                    bSlot.set_value<text_reg::ANCHOR_X>(ax);
                    bSlot.set_value<text_reg::ANCHOR_Y>(ay);
                    bSlot.set_value<text_reg::COLOR>(col);
                    bSlot.set_value<text_reg::STROKE_COLOR>(strkCol);
                    bSlot.set_value<text_reg::BG_COLOR>(textBgCol);
                    bSlot.set_value<text_reg::FONT_HASH>(fontHash);
                    bSlot.set_value<text_reg::FONT_WEIGHT>(static_cast<u32>(fontWeight));
                    bSlot.set_value<text_reg::WORD_GAP>(static_cast<float>(wordGapPx));
                    bSlot.set_value<text_reg::FLOW_WEIGHT>(1.0f);
                    bSlot.set_value<text_reg::RESOLVED_FONT_ID>(static_cast<u32>(resolvedFontFileId));
                    bSlot.set_value<text_bit::IS_ITALIC, 1>(isItalic != 0);
                    bSlot.set_value<text_bit::INHERIT_COLOR, 1>(inheritCol != 0);
                    bSlot.set_value<text_bit::TEXT_ALIGN_LO, 2>(textAlign);
                    bSlot.set_value<text_bit::FONT_CATEGORY_LO, 3>(fontCategory);
                    bSlot.set_value<text_bit::WHITE_SPACE_NOWRAP, 1>(isNoWrap);
                    bSlot.set_value<text_bit::TEXT_OVERFLOW_ELLIP, 1>(isEllipsis);
                    bSlot.set_value<text_bit::FLOW_EXPLICIT_W, 1>(hasWidth);
                    bSlot.set_value<text_bit::TEXT_TRANSFORM_LO, 2>(textTransform);
                    bSlot.set_value<text_bit::LINE_COUNT_BASE, 8>(max<u16>(1u, lineCount));
                    bSlot.set_value<text_bit::DECORATION_UNDERLINE, 3>(textDeco);

                    position->set_slot_text_pad(slot, textPad);
                    if (hasTextCurve)
                    {
                        position->curves().emplace(slot) = compiledTextCurve;
                    }
                    else
                    {
                        position->curves().clear_slot(slot);
                    }

                    // Compile Autonomous Text-Span Flow via SpanBuilder BEFORE set_slot_text_block!
                    if (useTextFlow)
                    {
                        const u8 flowFlags = static_cast<u8>(
                            (isNoWrap   ? txt::FLOW_NOWRAP     : 0u) |
                            (isEllipsis ? txt::FLOW_ELLIPSIS   : 0u) |
                            (hasWidth   ? txt::FLOW_EXPLICIT_W : 0u) |
                            (hasHeight  ? txt::FLOW_EXPLICIT_H : 0u));
                        compileTextFlow(
                            json, sourceJson, itemStart, itemEnd, slot, ctrlTypeId,
                            itemPresetDef, itemPresetMask, itemVisualPreset,
                            startMs, endMs, bSlot,
                            textAlign, flowFlags,
                            hasWidth ? static_cast<float>(geometry[2]) : 0.0f,
                            hasHeight ? static_cast<float>(geometry[3]) : 0.0f,
                            static_cast<float>(wordGapPx),
                            fontName.data(),
                            manager, position, setupInput,
                            contentScratch.data(), static_cast<u32>(contentScratch.size()));
                        if (auto *fsMut = position->flows().get_slot_mut(slot))
                        {
                            fsMut->pad = textPad;
                        }
                        firedInitInTextFlow = true;
                    }
                    position->set_slot_text_block(slot, bSlot);
                    if (useTextFlow)
                    {
                        if (position->flows().solve_flow(slot, startMs, 1.0f, bSlot, position->units(), position->specs(), position->fx_arena()))
                        {
                            if (const auto *fs = position->flows().get_slot(slot))
                            {
                                if (fs->resolvedBoxW > 0.0f && fs->resolvedBoxH > 0.0f)
                                {
                                    position->update_slot_text_bounds(slot, fs->resolvedBoxW, fs->resolvedBoxH);
                                }
                            }
                        }
                    }
                }
            }
            // MediaType::Background no longer sets textParams (handled via MediaType::Style/Role)
            if (mediaType == MediaType::Path)
            {
                const usize dLen = preParsedPathLen;
                const u32 pathDataHash = hash31_str(preParsedPathData.data());

                const prop::Id pfId = eff.best_of(prop::PROP_FILL, prop::PROP_COLOR);
                const char *pathFillText = (pfId != prop::INVALID_PROPERTY_ID) ? eff.cstr(pfId) : nullptr;
                const bool hasExplicitFill = eff.has(prop::PROP_FILL) || eff.has(prop::PROP_COLOR);

                u32 fillColor = 0u;
                bool hasFill = false;
                bool inheritFill = false;
                if (pathFillText && !cstr_equal(pathFillText, "none"))
                {
                    fillColor = parseStagedTimelineColor(manager, setupInput, pathFillText, RGBA_OPAQUE_WHITE, "fill");
                    hasFill = true;
                    inheritFill = !hasExplicitFill;
                }

                const prop::Id psId = eff.best_of(prop::PROP_STROKE, prop::PROP_STROKE_COLOR);
                const char *pathStrokeText = (psId != prop::INVALID_PROPERTY_ID) ? eff.cstr(psId) : nullptr;
                const double pathStrokeWidth = eff.lead_num(prop::PROP_STROKE_WIDTH, 1.0);
                u32 strokeColor = 0u;
                float strokeWidth = 0.0f;
                bool hasStroke = false;
                if (pathStrokeText && !cstr_equal(pathStrokeText, "none"))
                {
                    strokeColor = parseStagedTimelineColor(manager, setupInput, pathStrokeText, RGBA_OPAQUE_BLACK, "stroke");
                    strokeWidth = static_cast<float>(pathStrokeWidth);
                    hasStroke = true;
                }

                const char *fillRuleText = eff.has(prop::PROP_FILL_RULE) ? eff.cstr(prop::PROP_FILL_RULE) : "";
                const u8 fillRule = cstr_equal(fillRuleText, "evenodd")
                                       ? static_cast<u8>(path::PathFillRule::EvenOdd)
                                       : static_cast<u8>(path::PathFillRule::NonZero);

                const char *lineCapText = eff.has(prop::PROP_STROKE_LINECAP) ? eff.cstr(prop::PROP_STROKE_LINECAP) : "";
                const char *lineJoinText = eff.has(prop::PROP_STROKE_LINEJOIN) ? eff.cstr(prop::PROP_STROKE_LINEJOIN) : "";
                const u8 lineCap = cstr_equal(lineCapText, "round")   ? static_cast<u8>(path::PathLineCap::Round)
                                 : cstr_equal(lineCapText, "square")  ? static_cast<u8>(path::PathLineCap::Square)
                                                                      : static_cast<u8>(path::PathLineCap::Butt);
                const u8 lineJoin = cstr_equal(lineJoinText, "round") ? static_cast<u8>(path::PathLineJoin::Round)
                                  : cstr_equal(lineJoinText, "bevel") ? static_cast<u8>(path::PathLineJoin::Bevel)
                                                                      : static_cast<u8>(path::PathLineJoin::Miter);

                // Invariant: bSlot.reg[0..3] holds canonical Spatial AABB {x0, y0, x1, y1} (NEVER baseW/baseH!)
                bSlot.set_value(path_reg::STROKE_MITERLIMIT, 4.0f);
                bSlot.set_value(path_reg::STROKE_DASHOFFSET, 0.0f);
                bSlot.set_value(path_reg::EFFECTIVE_STROKE_W, hasStroke ? strokeWidth : 0.0f);
                bSlot.set_value(path_reg::BASE_STROKE_W, strokeWidth);
                bSlot.set_value(path_reg::BASE_FILL_COLOR, fillColor);
                bSlot.set_value(path_reg::BASE_STROKE_COLOR, strokeColor);
                bSlot.set_value(path_reg::EFFECTIVE_FILL_COL, hasFill ? fillColor : 0u);
                bSlot.set_value(path_reg::EFFECTIVE_STROKE_C, hasStroke ? strokeColor : 0u);
                bSlot.set_value(path_reg::DATA_HASH, pathDataHash);
                bSlot.set_value(path_reg::VIEWBOX_MIN_X, preParsedPathBox[0]);
                bSlot.set_value(path_reg::VIEWBOX_MIN_Y, preParsedPathBox[1]);
                bSlot.set_value(path_reg::VIEWBOX_MAX_X, preParsedPathBox[2]);
                bSlot.set_value(path_reg::VIEWBOX_MAX_Y, preParsedPathBox[3]);
                bSlot.set_value(path_reg::DATA_LEN, static_cast<u32>(dLen));

                bSlot.set_value(path_bit::VISIBLE, isCssVisible);
                bSlot.set_value(path_bit::FILL_RULE, fillRule == static_cast<u8>(path::PathFillRule::EvenOdd));
                bSlot.set_value(path_bit::LINE_CAP_LO, (lineCap & 1u) != 0);
                bSlot.set_value(path_bit::LINE_CAP_HI, (lineCap & 2u) != 0);
                bSlot.set_value(path_bit::LINE_JOIN_LO, (lineJoin & 1u) != 0);
                bSlot.set_value(path_bit::LINE_JOIN_HI, (lineJoin & 2u) != 0);
                bSlot.set_value(path_bit::HAS_FILL, hasFill);
                bSlot.set_value(path_bit::HAS_STROKE, hasStroke);
                bSlot.set_value(path_bit::INHERIT_FILL, inheritFill);
                bSlot.set_value(path_bit::INHERIT_STROKE, false);

                position->slot_block(slot) = bSlot;
                position->sync_slot_resolved_style(slot);
                position->paths().set_path(slot, preParsedPathData.data(), dLen);
            }
            prop::Bits defProps = eff.found;
            if (spin != 0.0)              defProps.set_bit(prop::PROP_SPIN_SPEED);
            if (volume != 1.0 || isAudio) defProps.set_bit(prop::PROP_VOLUME);
            if (zValue != 0.0)            defProps.set_bit(prop::PROP_Z_INDEX);
            if (hasColor)                 defProps.set_bit(prop::PROP_COLOR);
            if (hasStrokeColor)           defProps.set_bit(prop::PROP_STROKE_COLOR);
            if (isText && hasContent)     defProps.set_bit(prop::PROP_CONTENT);

            const prop::Bits& slotImpProps = eff.important;
            u32 impRegMask = 0u;
            u64 impBitMask = 0ULL;
            prop::project_masks(slotImpProps, mediaType == MediaType::Background, impRegMask, impBitMask);
            position->set_slot_important_masks(slot, slotImpProps, impRegMask, impBitMask);
            if (!hasTracks) position->set_property_masks(slot, defProps, prop::Bits{});

            Surface slotSurface = surf::make_default();
            bool hasSlotSurface = false;
            if (mediaType != MediaType::Audio && mediaType != MediaType::None) {
                populateSurfaceFromBag(eff, mediaType, geometry[2], geometry[3], stageWidth, stageHeight,
                                       manager, setupInput, nullptr, slotSurface, hasSlotSurface);
                if (eff.has(prop::PROP_MASK_IMAGE)) {
                    (void)parseCssMaskFromBag(eff, geometry[2], geometry[3], stageWidth, stageHeight,
                                              slotSurface, hasSlotSurface, position->mask_slab());
                }
            }
            const char *rawFilterText = eff.has(prop::PROP_FILTER) ? eff.cstr(prop::PROP_FILTER) : "";
            bool filterCompiledViaSpec = false;
            if (mediaType != MediaType::Audio && mediaType != MediaType::None) {
                filterCompiledViaSpec = compileCssFilterToSpec(
                    StringSpan::from_cstr(rawFilterText), slot, slot, position,
                    &slotSurface, &hasSlotSurface, slotImpProps.test_bit(prop::PROP_BOX_SHADOW),
                    manager, setupInput, geometry[2], geometry[3], stageWidth, stageHeight,
                    &eff, isText);
            }
            if (hasSlotSurface) {
                position->set_slot_surface(slot, slotSurface);
            }
            if (mediaType != MediaType::None) {
                position->planes().sync_from_bag(
                    slot, eff,
                    static_cast<float>(geometry[0]), static_cast<float>(geometry[1]),
                    static_cast<float>(geometry[2]), static_cast<float>(geometry[3]),
                    static_cast<float>(stageWidth),  static_cast<float>(stageHeight),
                    static_cast<float>(startMs),     static_cast<float>(endMs)
                );
                if (eff.has(prop::PROP_TRANSFORM)) {
                    double skX = 0.0, skY = 0.0;
                    if (parse_css_transform_skew(eff.span(prop::PROP_TRANSFORM), skX, skY)) {
                        position->planes().ensure_plane(css::Plane::Scale, slot + 1u);
                        position->planes().scale[slot].z = static_cast<float>(skX);
                        position->planes().scale[slot].w = static_cast<float>(skY);
                    }
                }
            }
            if (hasTracks)
            {
                MultiArray<char, MAX_FULL_TEXT_BYTES> baseTextBuf;
                baseTextBuf[0] = '\0';
                u32 baseTextLen = 0u;
                if (mediaType == MediaType::Text && hasContent)
                {
                    u32 cs = 0u, ce = 0u;
                    if ((json.field(itemStart, "content", cs, ce) || json.field(itemStart, "text", cs, ce)) &&
                        json.readStringValue(cs, ce, baseTextBuf.data(), static_cast<u32>(baseTextBuf.size())))
                    {
                        baseTextLen = static_cast<u32>(std::strlen(baseTextBuf.data()));
                    }
                }

                KeyframeCompileContext kfCtx{
                    json, itemStart, tracksStart, tracksEnd,
                    durationMs, slot, item, baseOpacity, baseScaleX, baseScaleY,
                    geometry, baseOrigin, stageWidth, stageHeight,
                    manager, setupInput, position,
                    (mediaType == MediaType::Text && baseTextLen > 0u) ? baseTextBuf.data() : nullptr,
                    (mediaType == MediaType::Text) ? baseTextLen : 0u,
                    (mediaType == MediaType::Text) ? contentScratch.data() : nullptr,
                    (mediaType == MediaType::Text) ? static_cast<u32>(contentScratch.size()) : 0u,
                    slotImpProps,
                    slotSurface,
                    hasSlotSurface,
                    &rootCurves
                };

                const KeyframeCompileResult kfRes = compileItemTracks(kfCtx, mediaType);
                position->set_property_masks(slot, defProps, kfRes.kfProps);
                if (mediaType == MediaType::Text && !useTextFlow)
                {
                    MultiArray<char, MAX_TEMPLATE_NAME> fontFamilyStr;
                    resolveItemFontFamilyCstr(json, itemStart, effFontFamilyStr, hasEffFontFamily, fontFamilyStr.data(), static_cast<u32>(fontFamilyStr.size()));
                    const auto &stepArena = position->steps();
                    if (stepArena.has_steps(slot))
                    {
                        u32 initLen = 0u;
                        const char *initStr = stepArena.get_step_utf8(slot, 0u, initLen);
                        render.set_slot_text_source(slot, initStr, initLen, fontFamilyStr.data());
                    }
                    else
                    {
                        render.set_slot_text_source(slot, baseTextBuf.data(), baseTextLen, fontFamilyStr.data());
                    }
                    render.ensure_slot_text_shaped(slot, 1.0f);
                }
            }
            else
            {
                const prop::Bits emptyKf{};
                position->clear_slot_tracks(slot);
                position->finalize_slot_tracks(slot, &emptyKf, 0u);
            }
            if (!hasTracks && mediaType == MediaType::Text && !useTextFlow && hasContent)
            {
                u32 cs = 0, ce = 0;
                const bool gotText = json.field(itemStart, "content", cs, ce) ||
                                     json.field(itemStart, "text", cs, ce);
                if (gotText &&
                    json.readStringValue(cs, ce, contentScratch.data(), static_cast<u32>(contentScratch.size())))
                {
                    const u32 len = static_cast<u32>(std::strlen(contentScratch.data()));
                    MultiArray<char, MAX_TEMPLATE_NAME> fontFamilyStr;
                    resolveItemFontFamilyCstr(json, itemStart, effFontFamilyStr, hasEffFontFamily, fontFamilyStr.data(), static_cast<u32>(fontFamilyStr.size()));
                    const u64 newContentHash = MerkleDiff<MAX_TIMELINE_SLOTS>::hash_span_64(
                        contentScratch.data(), len, hash31_str(fontFamilyStr.data())
                    );
                    slotTextContentHash_[slot] = newContentHash;

                    bool needsShape = true;
                    if constexpr (Incremental)
                    {
                        if (canSkipUnchanged)
                        {
                            constexpr u64 kShapeRegMask =
                                (1ULL << text_reg::FONT_SIZE) |
                                (1ULL << text_reg::LINE_HEIGHT) |
                                (1ULL << text_reg::LETTER_SPACING) |
                                (1ULL << text_reg::STROKE_WIDTH) |
                                (1ULL << text_reg::FONT_HASH) |
                                (1ULL << text_reg::FONT_WEIGHT) |
                                (1ULL << text_reg::RESOLVED_FONT_ID);
                            constexpr u64 kShapeBitMask =
                                (1ULL << text_bit::IS_ITALIC) |
                                (3ULL << text_bit::TEXT_ALIGN_LO) |
                                (3ULL << text_bit::TEXT_TRANSFORM_LO) |
                                (7ULL << text_bit::FONT_CATEGORY_LO);
                            const TextBlock& newBlk = position->slot_text_block(slot);
                            const u64 regDiff = oldTextBlk.diff_reg_mask(newBlk).words[0];
                            const u64 bitDiff = oldTextBlk.diff_bit_mask(newBlk).words[0];
                            const float oldW = oldTextBlk.get_value<text_reg::X1>() - oldTextBlk.get_value<text_reg::X0>();
                            const float newW = newBlk.get_value<text_reg::X1>() - newBlk.get_value<text_reg::X0>();
                            const bool widthChanged = abs_val(newW - oldW) > 0.5f;
                            needsShape = (newContentHash != oldContentHash) ||
                                         ((regDiff & kShapeRegMask) != 0ULL) ||
                                         ((bitDiff & kShapeBitMask) != 0ULL) ||
                                         widthChanged;
                        }
                    }
                    if (needsShape)
                    {
                        report.textShapeDirtyBB.set_bit(slot);
                        render.set_slot_text_source(slot, contentScratch.data(), len, fontFamilyStr.data());
                        render.ensure_slot_text_shaped(slot, 1.0f);
                    }
                }
            }
            u32 colorsStart = 0, colorsEnd = 0;
            if (json.field(itemStart, "colors", colorsStart, colorsEnd) && json.isArray(colorsStart, colorsEnd))
            {
                u32 colorCount = 0;
                u32 colCursor = colorsStart + 1;
                while (colCursor < colorsEnd && colorCount < MAX_BASS_COLORS)
                {
                    u32 cStart = 0, cEnd = 0;
                    if (!json.nextArrayValue(colCursor, colorsEnd, cStart, cEnd) || !json.isObject(cStart, cEnd))
                        break;
                    SceneStyleValue bgVal, txtVal;
                    findSceneStyleProperty<prop::PROP_BACKGROUND_COLOR>(json, cStart, cEnd, bgVal);
                    if (!bgVal.found)
                        findSceneStyleProperty<prop::PROP_BACKGROUND>(json, cStart, cEnd, bgVal);
                    findSceneStyleProperty<prop::PROP_COLOR>(json, cStart, cEnd, txtVal);
                    const u32 bgHex = bgVal.found
                                          ? parseStagedTimelineColor(manager, setupInput, bgVal.text.data(), RGBA_OPAQUE_BLACK)
                                          : RGBA_OPAQUE_BLACK;
                    const u32 txtHex = txtVal.found
                                           ? parseStagedTimelineColor(manager, setupInput, txtVal.text.data(), RGBA_OPAQUE_WHITE)
                                           : RGBA_OPAQUE_WHITE;
                    position->set_bass_color(slot, colorCount, bgHex, txtHex);
                    ++colorCount;
                }
                double hop = DEFAULT_BASS_HOP_SEC;
                u32 paramsStart = 0, paramsEnd = 0;
                if (json.field(itemStart, "params", paramsStart, paramsEnd))
                {
                    u32 bassStart = 0, bassEnd = 0;
                    if (json.field(paramsStart, "bass", bassStart, bassEnd))
                    {
                        json.numberField(bassStart, "hop", hop);
                    }
                }
                position->set_bass_params(slot, static_cast<float>(hop), colorCount, 1u);
            }
            else
            {
                position->set_bass_params(slot, DEFAULT_BASS_HOP_F32, 0, bassItem ? 1u : 0u);
            }
            // Tu dong lien ket texture da nap tu Render resource pool & ResReg noi bo
            if (item.resourceId != 0)
            {
                ResEntry* res = resource_registry().find_by_id(item.resourceId);
                if (res)
                {
                    resource_registry().touch(res->resourceId);
                    if (item.endMs <= item.startMs && res->durationMs > 0)
                    {
                        item.endMs = item.startMs + res->durationMs;
                        position->put_item(slot, item);
                    }
                    if (mediaType == MediaType::Video || mediaType == MediaType::Audio)
                    {
                        stream_pipeline().register_resource(res->resourceId, static_cast<u32>(mediaType), res->fileSize);
                    }
                }
                else if (mediaType == MediaType::Video || mediaType == MediaType::Audio)
                {
                    stream_pipeline().register_resource(item.resourceId, static_cast<u32>(mediaType), 0ULL);
                }
                const u32 preloadedTex = render.get_resource_texture(item.resourceId);
                if (preloadedTex != 0)
                {
                    render.set_slot_texture(slot, preloadedTex);
                }
            }
            if (fxStatus == timeline::runtime::RUNTIME_LOAD_OK)
            {
                const char *filterText = (rawFilterText && !filterCompiledViaSpec) ? rawFilterText : nullptr;
                const auto* prevFx = rtRef.item(slot);
                const bool hadFx = (prevFx != nullptr && prevFx->effect != EffectKind::None);
                const bool hasNewFx = isEffect || (filterText != nullptr && filterText[0] != '\0');
                if (hasNewFx || hadFx)
                {
                    anyFxSlotChanged = true;
                    if (!fxStageBegun)
                    {
                        rtRef.begin_slot_stage(
                            stageWidth, stageHeight,
                            static_cast<double>(position->duration()),
                            &position->fx_arena());
                        for (u32 prev = 0u; prev < slot; ++prev)
                        {
                            rtRef.stage_slot_reuse(prev);
                        }
                        fxStageBegun = true;
                    }
                }
                if (fxStageBegun)
                {
                    const double finalEndMs = (static_cast<double>(item.endMs) > endMs)
                                                  ? static_cast<double>(item.endMs)
                                                  : endMs;
                    const auto st = rtRef.stage_slot_fx(
                        slot, mediaType, startMs, finalEndMs,
                        static_cast<i32>(zValue), resourceId,
                        json, itemStart, itemEnd, filterText, isEffect,
                        cSpan.order_key(), true);
                    if (st != timeline::runtime::RUNTIME_LOAD_OK)
                        fxStatus = st;
                    else {
                        const auto* sfx = rtRef.staged_item(slot);
                        const auto* smeta = (sfx && sfx->effect == EffectKind::External)
                            ? rtRef.staged_ext_fx_meta(slot) : nullptr;
                        if (smeta && smeta->instanceSlot != INVALID_U16) {
                            auto fxList = isEffect ? position->stage_effects() : position->effects(slot);
                            fxList.attach(smeta->instanceSlot);
                        }
                    }
                }
            }
            // Control Framework wiring: attach .effects[], link VisualTree, fire HK_CREATE
            compileCtrlEffectsArray(json, itemStart, itemEnd, slot, isEffect, *position, &rootCurves);
            {
                const u32 tl = static_cast<u32>(static_cast<u16>(topLevel));
                u32 parentSlot = ROOT_SLOT_SENTINEL;
                if (isChild > 0.5)
                {
                    if (tl < topLevelCap && topLevelParentSlot[tl] != INVALID_U32)
                    {
                        parentSlot = topLevelParentSlot[tl];
                    }
                }
                else if (tl < topLevelCap && topLevelParentSlot[tl] == INVALID_U32)
                {
                    topLevelParentSlot[tl] = slot;
                }
                position->link_child(parentSlot, slot);
                if (!firedInitInTextFlow)
                {
                    position->fire_hook(slot, HK_CREATE, startMs);
                }
            }
            slotToCompiledSpan[slot] = spanIdx;
            ++slot;
        }
        slotMerkle_.finalize_count(slot);
        report.changedSlotsBB = slotMerkle_.entities;
        report.removedSlotsBB = slotMerkle_.removedMask;
        if constexpr (Incremental)
        {
            if (report.removedSlotsBB.any())
            {
                report.removedSlotsBB.for_each_active([&](u32 remSlot) {
                    position->remove_item(remSlot);
                    slotTextContentHash_[remSlot] = 0ULL;
                });
            }
        }
        position->end_batch();
        if (fxStageBegun || report.removedSlotsBB.any())
        {
            if (!fxStageBegun)
            {
                rtRef.begin_slot_stage(
                    stageWidth, stageHeight,
                    static_cast<double>(position->duration()),
                    &position->fx_arena());
                for (u32 prev = 0u; prev < slot; ++prev)
                {
                    rtRef.stage_slot_reuse(prev);
                }
            }
            const auto commitSt = rtRef.commit_staged_slots(slot, fxStatus);
            if (outStatus) *outStatus = commitSt;
        }
        // ====================================================================
        // COMPOSITE ENTITY ALGEBRA (DIV) & UNLIMITED-DEPTH SCOPE ARENA BAKE
        // Single source of truth for 3-Tier Demand-Driven Compression!
        // ====================================================================
        if (!canSkipUnchanged || report.removedSlotsBB.any() || report.updatedSlotCount > 0u)
        {
            auto &scopeArena = position->scopes();
            const u32 prevGroupCount = scopeArena.groupCount;
            scopeArena.clear();
            const double projDurMs = static_cast<double>(position->duration());
            const auto &fxReg = effect_registry::EffectRegistry::instance();
            auto &fxArena = position->fx_arena();

            for (u32 g = 0u; g < sceneGroupContextCount; ++g)
            {
                const SceneGroupContext &gc = sceneGroupContexts[g];
                timeline::GroupDesc gd{};
                gd.isoFlags       = gc.isoFlags;
                gd.localZIndex    = gc.localZIndex;
                gd.localX         = gc.localX;
                gd.localY         = gc.localY;
                gd.localW         = gc.localW;
                gd.localH         = gc.localH;
                gd.borderRadiusPx = gc.borderRadiusPx;
                gd.baseOpacity    = gc.baseOpacity;
                gd.parentGroup    = (gc.parent == INVALID_U32) ? INVALID_U16 : static_cast<u16>(gc.parent);
                gd.ownerSlot      = INVALID_U16;
                gd.topLevelIndex  = static_cast<u16>(gc.topLevelIndex);
                gd.depth          = static_cast<u16>(gc.depth);
                gd.blendMode      = gc.blendMode;
                gd.clipShape      = gc.clipShape;
                gd.extraFlags     = gc.extraFlags;
                gd.staticGroupKey = hzobrist_mix64(
                    (static_cast<Key>(g + 1u) * ZOBRIST_MUL_A) ^
                    (static_cast<Key>(gc.isoFlags) << 32) ^
                    (static_cast<Key>(gc.blendMode) << 16) ^
                    static_cast<Key>(static_cast<u8>(gc.clipShape)));

                // Compile div-attached effects: [...] and CSS filter(...) into dedicated Spec slot (totalSpans + g)
                const u32 divSpecSlot = slot + g;
                position->specs().clear_slot(divSpecSlot);
                if ((gd.isoFlags & timeline::GRP_ISO_HAS_FX) != 0u &&
                    sourceJsonPtr_ != nullptr && sourceJsonLen_ > 0u &&
                    gc.sourceEnd > gc.sourceStart && gc.sourceEnd <= sourceJsonLen_)
                {
                    compileEffectsArrayInto(
                        sourceJson, gc.sourceStart,
                        [&](u32 h) noexcept -> u16 { return fxArena.instantiate_by_hash_or_builtin(h); },
                        *position, divSpecSlot, nullptr, effect_catalog::FxArena::kInvalidSlot, 0u, nullptr, &rootCurves);
                    SceneStyleValue divFiltVal{};
                    findSceneStyleProperty<prop::PROP_FILTER>(sourceJson, gc.sourceStart, gc.sourceEnd, divFiltVal);
                    if (divFiltVal.found && divFiltVal.text[0])
                    {
                        compileCssFilterToSpec(
                            StringSpan::from_cstr(divFiltVal.text.data()),
                            divSpecSlot, INVALID_U32, position, nullptr, nullptr, false,
                            manager, setupInput, gd.localW, gd.localH, stageWidth, stageHeight);
                    }
                    const Spec *sp = position->specs().at(divSpecSlot);
                    if (sp && sp->gpuFxCount > 0u)
                    {
                        gd.ownerSlot = static_cast<u16>(divSpecSlot);
                        const auto fxSpan = position->specs().gpu_fx(*sp);
                        bool allPullFusable = !sp->has_project();
                        u16 halo = max(sp->padPx, sp->haloPx);
                        for (u32 k = 0u; k < fxSpan.size(); ++k)
                        {
                            const u64 aw = fxSpan[k].algebraWord;
                            const auto *sc = fxReg.get_schema(fxSpan[k].schemaId);
                            const bool multiPass = !sc || sc->graphId != 0u ||
                                                   ((sc->flags & effect_registry::SCHEMA_FLAG_MULTI_PASS) != 0u);
                            const bool needsSampleOrGeom =
                                (aw & (effect_algebra::ABI_SAMPLE | effect_algebra::ABI_GEOM |
                                       effect_algebra::DOM_D2_HALO | effect_algebra::AUX_HISTORY_RING)) != 0ULL;
                            const u64 abiOnly = effect_algebra::abi_bits(aw);
                            const bool pullAbiOk = (aw != 0ULL) &&
                                                   ((abiOnly & ~(effect_algebra::ABI_UV | effect_algebra::ABI_COLOR)) == 0ULL);
                            if (multiPass || needsSampleOrGeom || !pullAbiOk)
                            {
                                allPullFusable = false;
                                if (multiPass || (aw & (effect_algebra::ABI_SAMPLE | effect_algebra::DOM_D2_HALO)) != 0ULL)
                                    halo = max<u16>(halo, 96u);
                            }
                            else if ((aw & effect_algebra::ABI_UV) != 0ULL)
                            {
                                halo = max<u16>(halo, 48u);
                            }
                        }
                        gd.haloPadPx = halo;
                        if (allPullFusable)
                            gd.isoFlags |= timeline::GRP_ISO_CAN_PULL_FUSE;
                        gd.staticGroupKey = hzobrist_mix64(gd.staticGroupKey ^ sp->key);
                    }
                    else
                    {
                        gd.isoFlags &= ~timeline::GRP_ISO_HAS_FX;
                    }
                }
                else if ((gd.isoFlags & timeline::GRP_ISO_HAS_INNER_FX) != 0u)
                {
                    gd.haloPadPx = 64u;
                }

                const u16 addedGid = scopeArena.add_group(gd);

                // Compile div-level static/dynamic transform, spin, and keyframes into 32B GroupAnimTrack (SSOT: baseOpacity in GroupDesc)
                if (((gd.isoFlags & timeline::GRP_ISO_DYNAMIC_XFORM) != 0u ||
                     (gd.extraFlags & timeline::GRP_EX_HAS_STATIC_XFORM) != 0u) &&
                    sourceJsonPtr_ != nullptr && sourceJsonLen_ > 0u &&
                    gc.sourceEnd > gc.sourceStart && gc.sourceEnd <= sourceJsonLen_)
                {
                    timeline::GroupAnimTrack tr{};
                    GroupTimeWindow tw{};
                    collectGroupTimeWindow(sourceJson, g, tw);
                    double gStart = 0.0, gEnd = projDurMs;
                    if (tw.hasStart)
                    {
                        FieldSpan fs{0, 0, tw.startStart, tw.startEnd, 0};
                        resolveTimelineField(sourceJson, &fs, projDurMs, 0.0, gStart);
                    }
                    if (tw.hasEnd)
                    {
                        FieldSpan fe{0, 0, tw.endStart, tw.endEnd, 0};
                        resolveTimelineField(sourceJson, &fe, projDurMs, projDurMs, gEnd);
                    }
                    tr.startMs = static_cast<i32>(std::llround(gStart));
                    tr.endMs   = static_cast<i32>(std::llround(std::max(gStart, gEnd)));

                    double spVal = 0.0;
                    if (sourceJson.numberField(gc.sourceStart, "spin", spVal) && std::isfinite(spVal))
                        tr.spinSpeed = static_cast<float>(spVal);
                    SceneStyleValue rotV{}, sclV{}, xfV{};
                    findSceneStyleProperty<prop::PROP_ROTATE>(sourceJson, gc.sourceStart, gc.sourceEnd, rotV);
                    findSceneStyleProperty<prop::PROP_SCALE>(sourceJson, gc.sourceStart, gc.sourceEnd, sclV);
                    findSceneStyleProperty<prop::PROP_TRANSFORM>(sourceJson, gc.sourceStart, gc.sourceEnd, xfV);
                    if (rotV.found && rotV.text[0])
                        tr.baseRotDeg = static_cast<float>(std::strtod(rotV.text.data(), nullptr));
                    double bsx = 1.0, bsy = 1.0;
                    if (sclV.found && sclV.text[0])
                        parse_css_scale_property(StringSpan::from_cstr(sclV.text.data()), bsx, bsy);
                    if (xfV.found && xfV.text[0])
                    {
                        parse_css_transform_scale(StringSpan::from_cstr(xfV.text.data()), bsx, bsy);
                        double xRot = 0.0;
                        if (!rotV.found && extractRotateDegFromTransformCstr(xfV.text.data(), xRot))
                            tr.baseRotDeg = static_cast<float>(xRot);
                    }
                    tr.baseScaleX = static_cast<float>(bsx);
                    tr.baseScaleY = static_cast<float>(bsy);

                    KfArena &gKfArena = posRef.keyframe_arena_mut();
                    CurveTable divCurves(&rootCurves);
                    (void)divCurves.load(sourceJson, gc.sourceStart, gKfArena);

                    u32 dTrS = 0u, dTrE = 0u;
                    if (sourceJson.field(gc.sourceStart, "tracks", dTrS, dTrE) && sourceJson.isObject(dTrS, dTrE))
                    {
                        const double gDur = std::max(0.0, static_cast<double>(tr.endMs - tr.startMs));
                        timeline::GroupTrackBlock baseG{};
                        baseG.reg[0] = 0.0f;
                        baseG.reg[1] = 0.0f;
                        baseG.reg[2] = tr.baseRotDeg;
                        baseG.reg[3] = tr.baseScaleX;
                        baseG.reg[4] = tr.baseScaleY;
                        baseG.reg[5] = gd.baseOpacity;

                        MultiArray<ParsedTrackPointMeta, MAX_KEYFRAMES_PER_SLOT> gMetas{};
                        MultiArray<u32, MAX_KEYFRAMES_PER_SLOT> gSegCurves{};
                        MultiArray<Keyframe<timeline::GroupTrackBlock>, MAX_KEYFRAMES_PER_SLOT> gKfs{};
                        MultiArray<char, 64> gKey{};

                        u32 dCur = jsonContainerBodyStart(sourceJson, dTrS, dTrE);
                        u32 gKs = 0u, gKe = 0u, gArrS = 0u, gArrE = 0u;
                        while (sourceJson.nextObjectField(dCur, dTrE, gKs, gKe, gArrS, gArrE))
                        {
                            if (!sourceJson.readStringValue(gKs, gKe, gKey.data(), static_cast<u32>(gKey.size()))) continue;
                            if (!sourceJson.isArray(gArrS, gArrE)) continue;
                            const prop::Id pid = prop::find_prop_id(StringSpan::from_cstr(gKey.data()));
                            if (pid >= prop::STANDARD_PROP_COUNT) continue;

                            u32 ptCnt = 0u;
                            u32 ptCur = jsonContainerBodyStart(sourceJson, gArrS, gArrE);
                            u32 ptS = 0u, ptE = 0u;
                            while (ptCnt < MAX_KEYFRAMES_PER_SLOT && sourceJson.nextArrayValue(ptCur, gArrE, ptS, ptE))
                            {
                                ParsedTrackPointMeta meta{};
                                if (!parseStrictTrackPoint(sourceJson, ptS, ptE, ptCnt, gDur, false, divCurves, gKfArena, meta))
                                {
                                    ptCnt = 0u;
                                    break;
                                }
                                gMetas[ptCnt++] = meta;
                            }
                            if (ptCnt == 0u) continue;
                            sortAndResolveTrackSegments(gMetas.data(), ptCnt, gKfArena, gSegCurves.data());

                            Mask<u64[timeline::GroupTrackBlock::kRegBlocks]> gMask{};
                            MultiArray<char, 128> vStr{};
                            auto readDivStr = [&](u32 vs, u32 ve, u32 &outL) noexcept -> bool {
                                if (sourceJson.readStringValue(vs, ve, vStr.data(), static_cast<u32>(vStr.size())))
                                {
                                    outL = static_cast<u32>(std::strlen(vStr.data()));
                                    return true;
                                }
                                u32 used = 0u;
                                if (sourceJson.copySpan(vs, ve, vStr.data(), static_cast<u32>(vStr.size()), used) && used < vStr.size())
                                {
                                    vStr[used] = '\0';
                                    outL = used;
                                    return true;
                                }
                                return false;
                            };

                            for (u32 ki = 0u; ki < ptCnt; ++ki)
                            {
                                gKfs[ki].offsetMs = gMetas[ki].offsetMs;
                                gKfs[ki].curve    = gSegCurves[ki];
                                gKfs[ki].state    = baseG;
                                const u32 vs = gMetas[ki].valueStart;
                                const u32 ve = gMetas[ki].valueEnd;

                                if (pid == prop::PROP_TRANSLATE_X)
                                {
                                    double dx = 0.0;
                                    u32 vl = 0u;
                                    if (sourceJson.valueNumber(vs, ve, dx) && std::isfinite(dx)) {}
                                    else if (readDivStr(vs, ve, vl) && vl > 0u)
                                        (void)resolveStageLen(StringSpan{vStr.data(), vl}, gd.localW, stageWidth, stageHeight, 0.0, dx, stageWidth, stageHeight);
                                    gKfs[ki].state.reg[0] = static_cast<float>(dx);
                                    gMask.set_bit(0u);
                                }
                                else if (pid == prop::PROP_TRANSLATE_Y)
                                {
                                    double dy = 0.0;
                                    u32 vl = 0u;
                                    if (sourceJson.valueNumber(vs, ve, dy) && std::isfinite(dy)) {}
                                    else if (readDivStr(vs, ve, vl) && vl > 0u)
                                        (void)resolveStageLen(StringSpan{vStr.data(), vl}, gd.localH, stageWidth, stageHeight, 0.0, dy, stageWidth, stageHeight);
                                    gKfs[ki].state.reg[1] = static_cast<float>(dy);
                                    gMask.set_bit(1u);
                                }
                                else if (pid == prop::PROP_ROTATE)
                                {
                                    double deg = tr.baseRotDeg;
                                    if (parseTrackAngleDeg(sourceJson, vs, ve, deg))
                                        gKfs[ki].state.reg[2] = static_cast<float>(deg);
                                    gMask.set_bit(2u);
                                }
                                else if (pid == prop::PROP_SCALE)
                                {
                                    double sx = tr.baseScaleX, sy = tr.baseScaleY, num = 1.0;
                                    u32 vl = 0u;
                                    if (sourceJson.valueNumber(vs, ve, num) && std::isfinite(num))
                                    {
                                        sx = num; sy = num;
                                    }
                                    else if (readDivStr(vs, ve, vl) && vl > 0u)
                                    {
                                        parse_css_scale_property(StringSpan{vStr.data(), vl}, sx, sy);
                                    }
                                    gKfs[ki].state.reg[3] = static_cast<float>(sx);
                                    gKfs[ki].state.reg[4] = static_cast<float>(sy);
                                    gMask.set_bit(3u);
                                    gMask.set_bit(4u);
                                }
                                else if (pid == prop::PROP_SCALE_X)
                                {
                                    double sx = tr.baseScaleX;
                                    if (parseTrackScalarOrPercent(sourceJson, vs, ve, false, sx))
                                        gKfs[ki].state.reg[3] = static_cast<float>(sx);
                                    gMask.set_bit(3u);
                                }
                                else if (pid == prop::PROP_SCALE_Y)
                                {
                                    double sy = tr.baseScaleY;
                                    if (parseTrackScalarOrPercent(sourceJson, vs, ve, false, sy))
                                        gKfs[ki].state.reg[4] = static_cast<float>(sy);
                                    gMask.set_bit(4u);
                                }
                                else if (pid == prop::PROP_OPACITY)
                                {
                                    double op = gd.baseOpacity;
                                    if (parseTrackScalarOrPercent(sourceJson, vs, ve, true, op))
                                    {
                                        gKfs[ki].state.reg[5] = static_cast<float>(op);
                                        if (op < 0.9999)
                                            scopeArena.desc[addedGid].isoFlags |= timeline::GRP_ISO_OPACITY_LT_1;
                                    }
                                    gMask.set_bit(5u);
                                }
                            }

                            if (gMask.words[0] != 0ULL)
                            {
                                Track bakedG{};
                                bakedG.template bake_from_keyframes<timeline::GroupTrackBlock>(
                                    gKfArena, gKfs.data(), ptCnt, baseG, curve::CURVE_LINEAR, 0u, false, gMask);
                                if (bakedG.has_any_anim() || bakedG.has_dynamic_curve())
                                {
                                    const u16 nextH = scopeArena.add_group_track(bakedG, tr.trackHead);
                                    if (nextH != INVALID_U16) tr.trackHead = nextH;
                                }
                            }
                        }
                    }
                    scopeArena.set_group_anim(addedGid, tr);
                }
            }

            // Bind every compiled leaf slot -> (groupId, zRank) in ScopeArena (SSOT: CompiledSpan)
            for (u32 s = 0u; s < slot; ++s)
            {
                const CompiledSpan &cs = compiledSpans_[slotToCompiledSpan[s]];
                const u16 uGid = (cs.groupId >= 0 && static_cast<u32>(cs.groupId) < scopeArena.groupCount)
                                     ? static_cast<u16>(cs.groupId)
                                     : INVALID_U16;
                const bool isVisLeaf = !position->empty(s) &&
                                       position->item(s).type != MediaType::Audio &&
                                       position->item(s).type != MediaType::None;
                scopeArena.bind_slot(s, uGid, cs.zRank, isVisLeaf);
            }

            // Run Pure Algebraic 3-Tier Classifier with STRICT Cold-Path Tier-1 Contract (ZERO runtime guessing!)
            const auto &unitArena = position->units();
            scopeArena.classify_all_tiers([&](u32 s, timeline::LeafClassifyInfo &info) noexcept {
                if (position->empty(s))
                    return;
                const TimelineItem &it = position->item(s);
                if (it.type == MediaType::Audio || it.type == MediaType::None)
                    return;
                info.isVisual = (it.baseW > 0.0f && it.baseH > 0.0f) ? 1u : 0u;
                info.baseBox  = {it.baseX, it.baseY, it.baseX + it.baseW, it.baseY + it.baseH};
                bool pullOk = (it.type != MediaType::Text) &&
                              (unitArena.slot(s) == nullptr) &&
                              !position->has_surface(s);
                bool dynTex = (it.type == MediaType::Video || it.type == MediaType::Path);
                if (const Spec *sp = position->specs().at(s))
                {
                    if (sp->needs_backdrop() || sp->gridN > 1u || sp->has_project())
                        pullOk = false;
                    if (sp->has_shader())
                    {
                        info.hasShaderFx = 1u;
                        info.fxChainKey  = sp->key;
                        const auto fxSpan = position->specs().gpu_fx(*sp);
                        u32 sampleCount = 0u;
                        for (u32 k = 0u; k < fxSpan.size(); ++k)
                        {
                            const auto *sc = fxReg.get_schema(fxSpan[k].schemaId);
                            const u64 aw = fxSpan[k].algebraWord;
                            if (!sc || sc->graphId != 0u ||
                                (sc->flags & effect_registry::SCHEMA_FLAG_MULTI_PASS) != 0u ||
                                (aw & (effect_algebra::ABI_GEOM | effect_algebra::DOM_D2_HALO |
                                       effect_algebra::AUX_HISTORY_RING)) != 0ULL)
                            {
                                pullOk = false;
                                break;
                            }
                            if ((aw & effect_algebra::ABI_SAMPLE) != 0ULL)
                            {
                                dynTex = true;
                                if (++sampleCount > 1u) pullOk = false;
                            }
                        }
                    }
                }
                if (const auto *fxc = rtRef.item(s))
                {
                    if (fxc->effect != EffectKind::None && !fxc->is_standalone_effect())
                        pullOk = false;
                }
                info.canPull     = pullOk ? 1u : 0u;
                info.needsDynTex = dynTex ? 1u : 0u;
            });

            position->set_non_occluder_mask(scopeArena.isolatedLeafSlotsBB);
            // Atomic Opacity Resolution: prevent double-multiplying opacity for leaves inside Tier 1/2 groups!
            if (scopeArena.hasAnyIsolatedGroup != 0u)
            {
                for (u32 s = 0u; s < slot; ++s)
                {
                    if (!scopeArena.is_slot_in_isolated_group(s) || position->empty(s))
                        continue;
                    const TimelineItem &it = position->item(s);
                    if (it.type == MediaType::Audio || it.type == MediaType::None)
                        continue;
                    float tier0AncMul = 1.0f;
                    u16 curG = scopeArena.group_of(s);
                    while (curG != INVALID_U16 && curG < scopeArena.groupCount)
                    {
                        const auto &gd = scopeArena.desc[curG];
                        if (gd.tier != timeline::GroupExecTier::PassThrough)
                            break; // Stop at first isolated ancestor (it applies its own opacity atomically!)
                        tier0AncMul *= gd.baseOpacity;
                        curG = gd.parentGroup;
                    }
                    const CompiledSpan &cs = compiledSpans_[slotToCompiledSpan[s]];
                    const float atomicOp = clamp(cs.ownOpacity * tier0AncMul, 0.0f, 1.0f);
                    position->mutate_slot_reg_f32(s, 6u, atomicOp);
                }
            }

            if (scopeArena.groupCount > 0u || prevGroupCount > 0u)
            {
                rtRef.invalidate_plan_epoch();
            }
        }
        for (u32 s = 0u; s < slot; ++s)
        {
            if (cn::has_hook(position->ctrl(s), HK_READY))
            {
                position->fire_hook(s, HK_READY, 0.0);
            }
        }
        if (!canSkipUnchanged || report.removedSlotsBB.any())
        {
            // Nướng lại toàn bộ allDependentSlotsBB khi cấu trúc template/slot thay đổi
            template_arena().bake_all_templates();
            position->set_top_level_count(sceneRootCount);
            position->update_style_environment(0);
        }
        return report;
    }
    }; // struct ProjectCompiler::Impl

    ProjectCompiler::ProjectCompiler() noexcept : impl_(nullptr) {}
    ProjectCompiler::~ProjectCompiler() noexcept {
        if (impl_) {
            impl_->~Impl();
            std_aligned_free(impl_);
            impl_ = nullptr;
        }
    }
    ProjectCompiler::ProjectCompiler(ProjectCompiler&& other) noexcept : impl_(other.impl_) {
        other.impl_ = nullptr;
    }
    ProjectCompiler& ProjectCompiler::operator=(ProjectCompiler&& other) noexcept {
        if (this != &other) {
            if (impl_) { impl_->~Impl(); std_aligned_free(impl_); }
            impl_ = other.impl_;
            other.impl_ = nullptr;
        }
        return *this;
    }

    ProjectCompiler::Impl& ProjectCompiler::ensure_impl() noexcept {
        if (!impl_) [[unlikely]] {
            void* raw = std_aligned_alloc(alignof(Impl), sizeof(Impl));
            impl_ = new (raw) Impl();
        }
        return *impl_;
    }

    CompileResult ProjectCompiler::compile(const char* json, u32 length, const CompileOptions& options) {
        return ensure_impl().compileProject(json, length, options);
    }
    const CompNode* ProjectCompiler::scene_nodes() const noexcept {
        return impl_ ? impl_->compiledSceneNodes() : nullptr;
    }
    const char* ProjectCompiler::items_json() const noexcept {
        return impl_ ? impl_->compiledItemsJson() : "";
    }
    u32 ProjectCompiler::items_json_length() const noexcept {
        return impl_ ? impl_->compiledItemsJsonLength() : 0u;
    }
    void ProjectCompiler::configure_audio_tracks(double projectDurationMs) const {
        if (impl_) impl_->configureCompiledAudioTracks(projectDurationMs);
    }
    void ProjectCompiler::reset_merkle() noexcept {
        if (impl_) impl_->resetMerkle();
    }
    void ProjectCompiler::apply(
        Position<DefaultSlotMask>& pos,
        runtime::Timeline<DefaultSlotMask>& rt,
        EngineManager& mgr,
        Render& render,
        double stageWidth,
        double stageHeight,
        runtime::RuntimeLoadStatus* outStatus
    ) {
        render.bind_scene(pos, rt, mgr);
        (void)ensure_impl().applyTimeline_T<false>(pos, rt, mgr, render, stageWidth, stageHeight, outStatus);
    }
    PatchInfo ProjectCompiler::patch(
        Position<DefaultSlotMask>& pos,
        runtime::Timeline<DefaultSlotMask>& rt,
        EngineManager& mgr,
        Render& render,
        double stageWidth,
        double stageHeight,
        runtime::RuntimeLoadStatus* outStatus
    ) {
        render.bind_scene(pos, rt, mgr);
        return ensure_impl().applyTimeline_T<true>(pos, rt, mgr, render, stageWidth, stageHeight, outStatus);
    }
    TemplateArena& ProjectCompiler::templates() noexcept {
        return ensure_impl().template_arena();
    }

    ProjectCompiler& defaultCompiler() noexcept {
        static ProjectCompiler compiler{};
        return compiler;
    }

    CompileResult compileProject(const char* source, u32 length, const CompileOptions& options) {
        return defaultCompiler().compile(source, length, options);
    }
    const CompNode* compiledSceneNodes() {
        return defaultCompiler().scene_nodes();
    }
    const char* compiledItemsJson() {
        return defaultCompiler().items_json();
    }
    u32 compiledItemsJsonLength() {
        return defaultCompiler().items_json_length();
    }
    void configureCompiledAudioTracks(double projectDurationMs) {
        defaultCompiler().configure_audio_tracks(projectDurationMs);
    }
    void resetMerkle() noexcept {
        defaultCompiler().reset_merkle();
    }
    void applyTimeline(double stageWidth, double stageHeight) {
        defaultCompiler().apply(
            timeline_position(), projectRuntime(), engineManager(), default_render(),
            stageWidth, stageHeight, &projectRuntimeStatusRef());
    }
    PatchInfo patchTimeline(double stageWidth, double stageHeight) {
        return defaultCompiler().patch(
            timeline_position(), projectRuntime(), engineManager(), default_render(),
            stageWidth, stageHeight, &projectRuntimeStatusRef());
    }
} // namespace stockcut::timeline::project
