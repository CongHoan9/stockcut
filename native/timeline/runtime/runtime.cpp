// ============================================================================
// [ĐÁNH GIÁ ĐIỂM NGHẼN ĐÃ XỬ LÝ — PHA D]:
// - Đã xóa bỏ hoàn toàn Engine Timeline thứ 2 (RuntimeItem 3.9 KB, readProperties,
//   readKeyframes, bakedStatic/Start/EndFrameItems, intervalTimes_, layersAt, 3.1 MB
//   static bass arrays).
// - Nạp FxComp (128 B/slot) 1 lần trực tiếp từ compiler.cpp.
// - RenderPassPlanner đọc thẳng activeBB từ Position<> và dựng RenderPass DAG / PlanTT.
// ============================================================================
#include "runtime.h"
#include "hash.h"
#include "parse.h"
#include "calc.h"
#include "fxmath.h"
#include "effect/algebra.h"
#include "effect/registry.h"
#include "effect/arena.h"
#include "effect/fuse.h"
#include "json.h"
#include "audio/script.h"
#include "timeline/position.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace stockcut::timeline::runtime {
namespace {
using project::JsonSpan;

constexpr u8     PASS_NO_TARGET           = INVALID_U8;
constexpr double MAX_BLUR_RADIUS          = 1024.0;
constexpr double MAX_EFFECT_FADE_MS       = 30000.0;
constexpr double SRGB_LINEAR_CUTOFF       = 0.04045;
constexpr double SRGB_LINEAR_DIVISOR      = 12.92;
constexpr double SRGB_GAMMA_OFFSET        = 0.055;
constexpr double SRGB_GAMMA_DIVISOR       = 1.055;
constexpr double SRGB_GAMMA_EXPONENT      = 2.4;
constexpr float  MS_TO_SEC_F32            = 0.001f;
constexpr double MS_TO_SEC_F64            = 0.001;
constexpr double SEC_TO_MS_F64            = 1000.0;
constexpr float  NON_WHITE_SAT_MIN        = 0.05f;
constexpr float  NON_WHITE_CHANNEL_MAX    = 0.95f;
constexpr float  U16_MAX_F32              = 65535.0f;

constexpr u8  FX_FLAG_MASK_HEADER       = RUNTIME_FRAME_FLAG_ZOOM_TILT_BASS |
                                          RUNTIME_FRAME_FLAG_LINEAR_TRANS |
                                          RUNTIME_FRAME_FLAG_POST_PROCESS;
constexpr u64 FX_HASH_MASK_NONE         = 0ULL;
constexpr u64 FX_HASH_MASK_STATIC_BLOOM = 1ULL;
constexpr u64 FX_HASH_MASK_FLICKER      = 2ULL;
constexpr u64 FX_HASH_MASK_ZOOM         = 3ULL;
constexpr u64 FX_HASH_MASK_TIME_ONLY    = 4ULL;
constexpr u64 FX_HASH_MASK_FULL_4D      = 5ULL;
constexpr float FX_QUANT_BLOOM_FACTOR   = 32.0f;
constexpr float FX_QUANT_INTENSITY      = 1024.0f;
constexpr float FX_QUANT_SCALE          = 64.0f;
constexpr float FX_QUANT_TIME           = 1.0f;
constexpr float ZOOM_TILT_EPS           = 0.001f;
constexpr float DEFAULT_TRANS_DUR_SEC   = 2.0f;

// ============================================================================
// SINGLE-SOURCE DATA-DRIVEN EFFECT CONTRACT TABLE (11 x 8B = 88B)
// Replaces scattered EffectKind:: branches across bake, plan, bitboards & dynFx.
// ============================================================================
namespace fxc {
    constexpr u8 HAS_FX         = 1u << 0; // effect != None
    constexpr u8 LINEAR_TR      = 1u << 1; // Intro | Outro (LINEAR_TRANS + durSec param1)
    constexpr u8 TIME_DRIVEN    = 1u << 2; // Shake | Intro | Outro | RainDrop | External
    constexpr u8 DYN_HASH       = 1u << 3; // Flicker | Zoom | Shake | Bloom | Intro..External
    constexpr u8 ZOOM_TILT      = 1u << 4; // Zoom (ZOOM_TILT_BASS)
    constexpr u8 FUSIBLE        = 1u << 5; // Flicker | Zoom | Shake (CPU Monoid fusion)
    constexpr u8 BASS_AUDIO     = 1u << 6; // Flicker | Zoom (bass envelope audio source)
    constexpr u8 BASE_INTENSITY = 1u << 7; // Flicker (initial intensity = effectBase)
}

enum class FxRoute : u8 {
    None = 0u, Blur = 1u, Glow = 2u, Flicker = 3u,
    Zoom = 4u, Shake = 5u, Bloom = 6u, Shader = 7u
};

struct FxContract {
    FxRoute route;
    u8      flags;
    u8      nonBassMask;
    u8      bassMask;
    u8      nonBassDyn;
};
static_assert(sizeof(FxContract) == 5, "FxContract must be 5 bytes with zero dead padding");

constexpr usize FX_CONTRACT_NB = static_cast<usize>(EffectKind::EffectNb);
constexpr MultiArray<FxContract, FX_CONTRACT_NB> kFxContract = {{
    // 0: None
    { FxRoute::None, 0u,
      static_cast<u8>(FX_HASH_MASK_NONE), static_cast<u8>(FX_HASH_MASK_NONE),
      static_cast<u8>(DynFxKind::General) },
    // 1: GaussianBlur
    { FxRoute::Blur, fxc::HAS_FX,
      static_cast<u8>(FX_HASH_MASK_NONE), static_cast<u8>(FX_HASH_MASK_NONE),
      static_cast<u8>(DynFxKind::General) },
    // 2: Glow
    { FxRoute::Glow, fxc::HAS_FX,
      static_cast<u8>(FX_HASH_MASK_NONE), static_cast<u8>(FX_HASH_MASK_NONE),
      static_cast<u8>(DynFxKind::General) },
    // 3: Flicker
    { FxRoute::Flicker, fxc::HAS_FX | fxc::DYN_HASH | fxc::FUSIBLE | fxc::BASS_AUDIO | fxc::BASE_INTENSITY,
      static_cast<u8>(FX_HASH_MASK_FLICKER), static_cast<u8>(FX_HASH_MASK_FLICKER),
      static_cast<u8>(DynFxKind::FlickerPeriodic) },
    // 4: Zoom
    { FxRoute::Zoom, fxc::HAS_FX | fxc::DYN_HASH | fxc::ZOOM_TILT | fxc::FUSIBLE | fxc::BASS_AUDIO,
      static_cast<u8>(FX_HASH_MASK_ZOOM), static_cast<u8>(FX_HASH_MASK_ZOOM),
      static_cast<u8>(DynFxKind::ZoomPeriodic) },
    // 5: Shake
    { FxRoute::Shake, fxc::HAS_FX | fxc::TIME_DRIVEN | fxc::DYN_HASH | fxc::FUSIBLE,
      static_cast<u8>(FX_HASH_MASK_TIME_ONLY), static_cast<u8>(FX_HASH_MASK_FULL_4D),
      static_cast<u8>(DynFxKind::TimeOnly) },
    // 6: Bloom
    { FxRoute::Bloom, fxc::HAS_FX | fxc::DYN_HASH,
      static_cast<u8>(FX_HASH_MASK_STATIC_BLOOM), static_cast<u8>(FX_HASH_MASK_FULL_4D),
      static_cast<u8>(DynFxKind::General) },
    // 7: Intro
    { FxRoute::Shader, fxc::HAS_FX | fxc::LINEAR_TR | fxc::TIME_DRIVEN | fxc::DYN_HASH,
      static_cast<u8>(FX_HASH_MASK_TIME_ONLY), static_cast<u8>(FX_HASH_MASK_FULL_4D),
      static_cast<u8>(DynFxKind::TimeOnly) },
    // 8: Outro
    { FxRoute::Shader, fxc::HAS_FX | fxc::LINEAR_TR | fxc::TIME_DRIVEN | fxc::DYN_HASH,
      static_cast<u8>(FX_HASH_MASK_TIME_ONLY), static_cast<u8>(FX_HASH_MASK_FULL_4D),
      static_cast<u8>(DynFxKind::TimeOnly) },
    // 9: External (.zip / .glsl / .shader.glsl — Anonymous EffectCenter!)
    { FxRoute::Shader, fxc::HAS_FX | fxc::TIME_DRIVEN | fxc::DYN_HASH,
      static_cast<u8>(FX_HASH_MASK_TIME_ONLY), static_cast<u8>(FX_HASH_MASK_FULL_4D),
      static_cast<u8>(DynFxKind::TimeOnly) }
}};
static_assert(kFxContract.size() == FX_CONTRACT_NB);

[[nodiscard]] [[gnu::always_inline]] constexpr const FxContract& fx_contract(EffectKind k) noexcept {
    const u8 ord = static_cast<u8>(k);
    assert(ord < FX_CONTRACT_NB);
    return kFxContract[ord];
}

bool readProperty(
    const project::JsonReader& json, u32 objectStart, u32 objectEnd,
    const char* name, JsonSpan& result
) {
    result = {};
    if (json.field(objectStart, name, result.start, result.end)) {
        result.found = true;
        return true;
    }
    u32 nestedStart = 0;
    u32 nestedEnd = 0;
    if (json.field(objectStart, "css", nestedStart, nestedEnd) &&
        json.field(nestedStart, name, result.start, result.end)) {
        result.found = true;
        return true;
    }
    if (json.field(objectStart, "style", nestedStart, nestedEnd) &&
        json.field(nestedStart, name, result.start, result.end)) {
        result.found = true;
        return true;
    }
    u32 cursor = objectStart + 1;
    while (cursor < objectEnd) {
        u32 keyStart = 0;
        u32 keyEnd = 0;
        u32 valueStart = 0;
        u32 valueEnd = 0;
        if (!json.nextObjectField(cursor, objectEnd, keyStart, keyEnd,
                                  valueStart, valueEnd))
            break;
        MultiArray<char, 64> key;
        if (!json.readStringValue(keyStart, keyEnd, key.data(), static_cast<u32>(key.size())))
            return false;
        if (cstr_equal(key.data(), name)) {
            result = {valueStart, valueEnd, true};
            return true;
        }
    }
    return true;
}

bool readText(
    const project::JsonReader& json, const JsonSpan& value,
    char* output, u32 capacity
) {
    if (!value.found || !capacity) return false;
    return json.readStringValue(value.start, value.end, output, capacity);
}

bool readScalar(
    const project::JsonReader& json, const JsonSpan& value, double& result
) {
    if (!value.found) return false;
    if (json.valueNumber(value.start, value.end, result))
        return std::isfinite(result);
    MultiArray<char, 128> text;
    if (!readText(json, value, text.data(), static_cast<u32>(text.size()))) return false;
    char* end = nullptr;
    result = std::strtod(text.data(), &end);
    return end != text.data() && std::isfinite(result);
}

bool readEffectField(
    const project::JsonReader& json, u32 itemStart, const JsonSpan& params,
    const char* name, JsonSpan& outField
) {
    outField = {};
    if (params.found &&
        !readProperty(json, params.start, params.end, name, outField))
        return false;
    if (!outField.found)
        outField.found = json.field(itemStart, name, outField.start, outField.end);
    return true;
}

bool readEffectParameter(
    const project::JsonReader& json, u32 itemStart, const JsonSpan& params,
    const char* name, double& value
) {
    JsonSpan field{};
    if (!readEffectField(json, itemStart, params, name, field))
        return false;
    return !field.found || readScalar(json, field, value);
}

bool readEffectBassSource(
    const project::JsonReader& json, u32 itemStart, const JsonSpan& params,
    bool& outBassSource
) {
    JsonSpan source{};
    if (!readEffectField(json, itemStart, params, "source", source))
        return false;
    if (!source.found && params.found)
        source.found = json.field(params.start, "sourse", source.start, source.end);
    if (!source.found)
        source.found = json.field(itemStart, "sourse", source.start, source.end);
    if (!source.found) return true;
    MultiArray<char, 16> sourceName;
    if (!readText(json, source, sourceName.data(), static_cast<u32>(sourceName.size())))
        return false;
    outBassSource = cstr_iequal(sourceName.data(), "bass");
    return outBassSource || cstr_iequal(sourceName.data(), "cycle");
}

[[nodiscard]] inline bool isNonWhiteLinearRgb(const MultiArray<float, 3>& color) noexcept {
    const float r = color[0], g = color[1], b = color[2];
    const float maxC = std::max(r, std::max(g, b));
    const float minC = std::min(r, std::min(g, b));
    return (maxC - minC > NON_WHITE_SAT_MIN) ||
           (r < NON_WHITE_CHANNEL_MAX || g < NON_WHITE_CHANNEL_MAX || b < NON_WHITE_CHANNEL_MAX);
}

template <usize Count>
bool findFirstEffectField(
    const project::JsonReader& json, u32 itemStart, const JsonSpan& params,
    const MultiArray<const char*, Count>& names, JsonSpan& outSpan
) {
    outSpan = {};
    for (const char* const* p = names.begin(), *const* const end = names.end(); p < end; ++p) {
        if (!readEffectField(json, itemStart, params, *p, outSpan))
            return false;
        if (outSpan.found) break;
    }
    return true;
}

bool parseBlurFunction(const char* text, double& radius) {
    if (!text || cstr_equal(text, "none") || text[0] == '\0') {
        radius = 0.0;
        return true;
    }
    if (std::strncmp(text, "blur(", 5) != 0) return false;
    const char* start = text + 5;
    char* end = nullptr;
    radius = std::strtod(start, &end);
    if (end == start || !std::isfinite(radius) || radius < 0.0)
        return false;
    if (std::strncmp(end, "px", 2) == 0) end += 2;
    while (*end == ' ' || *end == '\t') ++end;
    return *end++ == ')' && *end == '\0';
}

[[nodiscard]] inline bool parseBoolSpan(
    const project::JsonReader& json, const JsonSpan& span, bool defaultVal = true
) noexcept {
    if (!span.found) return defaultVal;
    MultiArray<char, 16> buf;
    buf[0] = '\0';
    u32 len = 0;
    if (json.copySpan(span.start, span.end, buf.data(), static_cast<u32>(buf.size()), len)) {
        buf[len] = '\0';
        if (cstr_iequal(buf.data(), "true") || cstr_iequal(buf.data(), "\"true\"") || cstr_equal(buf.data(), "1")) return true;
        if (cstr_iequal(buf.data(), "false") || cstr_iequal(buf.data(), "\"false\"") || cstr_equal(buf.data(), "0")) return false;
    }
    double num = defaultVal ? 1.0 : 0.0;
    if (readScalar(json, span, num)) return (num >= 0.5);
    return defaultVal;
}

// ============================================================================
// UNIVERSAL ANONYMOUS JSON-A OPTION PARSER (0 Effect-Specific Hardcode!)
// Reads any EffectOption (Float/Int/Bool/Vec2..4/Color/Enum/Group) & "inlines"
// directly into EffectArena::regSlab + bitSlab via schema metadata alone.
// ============================================================================
inline float clampOptionVal(const effect_registry::EffectOption& opt, float v) noexcept {
    if ((opt.flags & effect_registry::opt_f::CLAMP_RANGE) != 0u) {
        return std::clamp(v, opt.minVal, opt.maxVal);
    }
    return v;
}

void applyOptionValue(
    const project::JsonReader& json,
    u32 vStart,
    u32 vEnd,
    const effect_registry::EffectOption& opt,
    u16 instSlot
) noexcept {
    if (opt.regOff == 0xFFFFu) return;
    const auto& reg = effect_registry::EffectRegistry::instance();
    auto& arena = effect_catalog::global_effect_arena();
    const auto kind = static_cast<effect_registry::ParamKind>(opt.kind);
    const JsonSpan span{ vStart, vEnd, true };
    MultiArray<char, 64> valBuf;

    if (kind == effect_registry::ParamKind::Bool) {
        const bool bVal = parseBoolSpan(json, span, false);
        arena.set_reg_f32(instSlot, opt.regOff, bVal ? 1.0f : 0.0f);
        if (opt.bitIdx < 64u) arena.set_bit(instSlot, opt.bitIdx, bVal);
        return;
    }

    if (kind == effect_registry::ParamKind::Enum) {
        valBuf[0] = '\0';
        float fVal = 0.0f;
        if (json.readStringValue(vStart, vEnd, valBuf.data(), static_cast<u32>(valBuf.size()))) {
            if (reg.resolve_enum(opt, effect_catalog::fnv1a_canon(valBuf.data()), fVal)) {
                arena.set_reg_f32(instSlot, opt.regOff, clampOptionVal(opt, fVal));
                return;
            }
        }
        double num = 0.0;
        if (readScalar(json, span, num)) {
            arena.set_reg_f32(instSlot, opt.regOff, clampOptionVal(opt, static_cast<float>(num)));
        }
        return;
    }

    if (kind == effect_registry::ParamKind::Color) {
        float rgba[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
        for (u8 c = 0u; c < opt.compCount && c < 4u; ++c) {
            rgba[c] = arena.get_reg_f32(instSlot, static_cast<u32>(opt.regOff) + c);
        }
        bool parsed = false;
        if (json.isArray(vStart, vEnd)) {
            u32 aPos = vStart + 1u, eS = 0u, eE = 0u;
            u8 comp = 0u;
            while (comp < opt.compCount && comp < 4u && json.nextArrayValue(aPos, vEnd, eS, eE)) {
                double num = 0.0;
                if (json.valueNumber(eS, eE, num) && std::isfinite(num)) {
                    rgba[comp] = clampOptionVal(opt, static_cast<float>(num));
                    parsed = true;
                }
                ++comp;
            }
        } else {
            valBuf[0] = '\0';
            if (json.readStringValue(vStart, vEnd, valBuf.data(), static_cast<u32>(valBuf.size()))) {
                const bool toLin = (opt.flags & effect_registry::opt_f::SRGB_TO_LIN) != 0u;
                const StringSpan cSpan = StringSpan::from_cstr(valBuf.data());
                const char* fName = reg.param_name(opt);
                parsed = toLin
                    ? parse_cold_json_color_f32<true>(cSpan, fName, rgba)
                    : parse_cold_json_color_f32<false>(cSpan, fName, rgba);
            }
        }
        if (parsed) {
            for (u8 c = 0u; c < opt.compCount && c < 4u; ++c) {
                arena.set_reg_f32(instSlot, static_cast<u32>(opt.regOff) + c, rgba[c]);
            }
            if ((opt.flags & effect_registry::opt_f::CUSTOM_FLAG) != 0u && opt.bitIdx < 64u) {
                const bool nonBlack = (rgba[0] > 0.002f || rgba[1] > 0.002f || rgba[2] > 0.002f);
                arena.set_bit(instSlot, opt.bitIdx, nonBlack);
            }
        }
        return;
    }

    if (json.isArray(vStart, vEnd)) {
        u32 aPos = vStart + 1u, eS = 0u, eE = 0u;
        u8 comp = 0u;
        float firstVal = 0.0f;
        while (comp < opt.compCount && json.nextArrayValue(aPos, vEnd, eS, eE)) {
            double num = 0.0;
            if (json.valueNumber(eS, eE, num) && std::isfinite(num)) {
                const float fv = clampOptionVal(opt, static_cast<float>(num));
                if (comp == 0u) firstVal = fv;
                arena.set_reg_f32(instSlot, static_cast<u32>(opt.regOff) + comp, fv);
            }
            ++comp;
        }
        // Broadcast single-element array [x] across remaining lanes (matches NodeVideo vec2 shorthand)
        if (comp == 1u && opt.compCount > 1u) {
            for (u8 c = 1u; c < opt.compCount; ++c) {
                arena.set_reg_f32(instSlot, static_cast<u32>(opt.regOff) + c, firstVal);
            }
        }
        return;
    }

    // Legacy CSS color string on Vec3/Vec4 options from standalone .glsl shaders
    if (opt.compCount >= 3u) {
        valBuf[0] = '\0';
        if (json.readStringValue(vStart, vEnd, valBuf.data(), static_cast<u32>(valBuf.size()))) {
            float rgba[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
            const bool toLin = (opt.flags & effect_registry::opt_f::SRGB_TO_LIN) != 0u;
            const StringSpan cSpan = StringSpan::from_cstr(valBuf.data());
            const char* fName = reg.param_name(opt);
            const bool ok = toLin
                ? parse_cold_json_color_f32<true>(cSpan, fName, rgba)
                : parse_cold_json_color_f32<false>(cSpan, fName, rgba);
            if (ok) {
                for (u8 c = 0u; c < opt.compCount && c < 4u; ++c) {
                    arena.set_reg_f32(instSlot, static_cast<u32>(opt.regOff) + c, rgba[c]);
                }
            }
            return;
        }
    }

    double num = 0.0;
    if (readScalar(json, span, num)) {
        float fv = static_cast<float>(num);
        if (kind == effect_registry::ParamKind::Int) {
            fv = static_cast<float>(std::lround(num));
        }
        fv = clampOptionVal(opt, fv);
        for (u8 c = 0u; c < opt.compCount; ++c) {
            arena.set_reg_f32(instSlot, static_cast<u32>(opt.regOff) + c, fv);
        }
        if ((opt.flags & effect_registry::opt_f::CUSTOM_FLAG) != 0u && opt.bitIdx < 64u) {
            arena.set_bit(instSlot, opt.bitIdx, true);
        }
        return;
    }

    // Fallback: JSON boolean true/false written to an Int/Float toggle uniform (e.g. `_enable_xxx`)
    u32 rawLen = 0u;
    if (json.copySpan(vStart, vEnd, valBuf.data(), static_cast<u32>(valBuf.size()), rawLen) &&
        rawLen < valBuf.size()) {
        valBuf[rawLen] = '\0';
        if (cstr_iequal(valBuf.data(), "true")) {
            arena.set_reg_f32(instSlot, opt.regOff, 1.0f);
            if (opt.bitIdx < 64u) arena.set_bit(instSlot, opt.bitIdx, true);
        } else if (cstr_iequal(valBuf.data(), "false")) {
            arena.set_reg_f32(instSlot, opt.regOff, 0.0f);
            if (opt.bitIdx < 64u) arena.set_bit(instSlot, opt.bitIdx, false);
        }
    }
}

void parseExternalEffectFields(
    const project::JsonReader& json,
    u32 objStart,
    u32 objEnd,
    u16 schemaId,
    u16 instSlot,
    u8 groupId = 0xFFu
) noexcept {
    if (objEnd <= objStart + 1u || schemaId == 0u || instSlot == 0xFFFFu) return;
    const auto& reg = effect_registry::EffectRegistry::instance();
    auto& arena = effect_catalog::global_effect_arena();

    u32 pos = objStart + 1u;
    u32 kStart = 0u, kEnd = 0u, vStart = 0u, vEnd = 0u;
    MultiArray<char, 64> keyBuf;

    while (json.nextObjectField(pos, objEnd, kStart, kEnd, vStart, vEnd)) {
        keyBuf[0] = '\0';
        if (!json.readStringValue(kStart, kEnd, keyBuf.data(), static_cast<u32>(keyBuf.size()))) continue;
        const u32 pHash = effect_catalog::fnv1a_canon(keyBuf.data());

        // Root flat group toggle (e.g. "_enable_static1": true)
        if (groupId == 0xFFu) {
            if (const effect_registry::EffectOption* grp = reg.find_group(schemaId, pHash)) {
                if (grp->bitIdx < 64u) {
                    const bool bv = parseBoolSpan(json, JsonSpan{ vStart, vEnd, true }, false);
                    arena.set_bit(instSlot, grp->bitIdx, bv);
                }
                continue;
            }
        }

        const effect_registry::EffectOption* opt = reg.find_option(schemaId, pHash, groupId);
        if (!opt) continue;
        applyOptionValue(json, vStart, vEnd, *opt, instSlot);
    }
}

void parseExternalInlines(
    const project::JsonReader& json,
    u32 inlinesStart,
    u32 inlinesEnd,
    u16 schemaId,
    u16 instSlot,
    bool hasParentFade,
    double& ioFade
) noexcept {
    if (!json.isArray(inlinesStart, inlinesEnd) || schemaId == 0u || instSlot == 0xFFFFu) return;
    const auto& reg = effect_registry::EffectRegistry::instance();
    auto& arena = effect_catalog::global_effect_arena();

    // Clear all Group bits first: only groups explicitly listed & enabled in "inlines" are active
    u32 optCnt = 0u;
    const effect_registry::EffectOption* opts = reg.schema_params(schemaId, optCnt);
    if (opts) {
        for (u32 i = 0u; i < optCnt; ++i) {
            if (opts[i].kind == static_cast<u8>(effect_registry::ParamKind::Group) && opts[i].bitIdx < 64u) {
                arena.set_bit(instSlot, opts[i].bitIdx, false);
            }
        }
    }

    static constexpr MultiArray<const char*, 6> kLayerNameKeys = {{
        "layer", "mode", "name", "id", "effect", "type"
    }};
    u32 pos = inlinesStart + 1u;
    u32 cStart = 0u, cEnd = 0u;
    MultiArray<char, 64> keyBuf;
    MultiArray<char, 64> nameBuf;

    while (json.nextArrayValue(pos, inlinesEnd, cStart, cEnd)) {
        if (!json.isObject(cStart, cEnd)) continue;
        const JsonSpan noParams{};
        const effect_registry::EffectOption* grpOpt = nullptr;
        bool grpEnabled = true;

        // 1. Check legacy toggle key directly inside object (e.g. {"rain-trail": false, "scale": 0.1})
        u32 fPos = cStart + 1u, kS = 0u, kE = 0u, vS = 0u, vE = 0u;
        while (json.nextObjectField(fPos, cEnd, kS, kE, vS, vE)) {
            keyBuf[0] = '\0';
            if (!json.readStringValue(kS, kE, keyBuf.data(), static_cast<u32>(keyBuf.size()))) continue;
            if (const effect_registry::EffectOption* g = reg.find_group(schemaId, effect_catalog::fnv1a_canon(keyBuf.data()))) {
                grpOpt = g;
                grpEnabled = parseBoolSpan(json, JsonSpan{ vS, vE, true }, true);
                break;
            }
        }

        // 2. Clean JSON-A format: {"layer": "static1", "enabled": true, ...}
        if (!grpOpt) {
            JsonSpan nameSpan{};
            if (findFirstEffectField(json, cStart, noParams, kLayerNameKeys, nameSpan) && nameSpan.found) {
                nameBuf[0] = '\0';
                if (readText(json, nameSpan, nameBuf.data(), static_cast<u32>(nameBuf.size()))) {
                    grpOpt = reg.find_group(schemaId, effect_catalog::fnv1a_canon(nameBuf.data()));
                }
            }
            JsonSpan enSpan{};
            if (readEffectField(json, cStart, noParams, "enabled", enSpan) && enSpan.found) {
                grpEnabled = parseBoolSpan(json, enSpan, true);
            } else if (readEffectField(json, cStart, noParams, "enable", enSpan) && enSpan.found) {
                grpEnabled = parseBoolSpan(json, enSpan, true);
            }
        }

        if (!grpOpt) continue;
        if (grpOpt->bitIdx < 64u) arena.set_bit(instSlot, grpOpt->bitIdx, grpEnabled);
        if (!grpEnabled) continue;

        if (!hasParentFade) {
            double childFade = 0.0;
            if (readEffectParameter(json, cStart, noParams, "fade", childFade) && childFade > 0.0) {
                ioFade = std::max(ioFade, childFade);
            }
        }
        parseExternalEffectFields(json, cStart, cEnd, schemaId, instSlot, grpOpt->uiOrder);
    }
}

template <bool AllocateArena = true>
bool parseSlotPostFxConfigImpl(
    const project::JsonReader& json,
    u32 itemStart,
    u32 itemEnd,
    MediaType mediaType,
    const char* filterCStr,
    FxComp& item,
    GpuFxEntry& outExtFx
) {
    (void)mediaType;
    outExtFx = {};
    if (!item.is_standalone_effect()) {
        if (!filterCStr || !filterCStr[0]) return true;
        double radius = 0.0;
        if (!parseBlurFunction(filterCStr, radius) || radius > MAX_BLUR_RADIUS)
            return false;
        if (radius > 0.0) {
            item.effect = EffectKind::GaussianBlur;
            item.effectRadius = static_cast<float>(radius);
        }
        return true;
    }

    JsonSpan effect{};
    if (!json.field(itemStart, "effect", effect.start, effect.end))
        return false;
    effect.found = true;
    MultiArray<char, 64> effectName;
    if (!readText(json, effect, effectName.data(), static_cast<u32>(effectName.size())))
        return false;
    lower_ascii_inplace(effectName.data());
    item.effect = make_effect_kind(effectName.data());
    if (item.effect == EffectKind::None)
        return false;

    JsonSpan params{};
    u32 paramsStart = 0;
    u32 paramsEnd = 0;
    if (json.field(itemStart, "params", paramsStart, paramsEnd) &&
        json.isObject(paramsStart, paramsEnd))
        params = {paramsStart, paramsEnd, true};

    const auto& def = effect_algebra::fx_default(static_cast<u8>(item.effect));
    double defaultAmount = static_cast<double>(def.amplitude);
    readEffectParameter(json, itemStart, params, "amount", defaultAmount);
    readEffectParameter(json, itemStart, params, "intensity", defaultAmount);
    item.effectIntensity = static_cast<float>(defaultAmount);

    if (item.effect == EffectKind::Bloom) {
        double intensity = static_cast<double>(def.amplitude);
        double threshold = static_cast<double>(def.phase);
        double radius    = static_cast<double>(def.radius);
        double factor    = static_cast<double>(def.base);
        double tolerance = static_cast<double>(def.tilt);
        double fade      = static_cast<double>(def.fade);
        double aa        = static_cast<double>(def.extra0);
        if (!readEffectParameter(json, itemStart, params, "intensity", intensity) ||
            !readEffectParameter(json, itemStart, params, "threshold", threshold) ||
            !readEffectParameter(json, itemStart, params, "radius", radius) ||
            !readEffectParameter(json, itemStart, params, "bloomFactor", factor) ||
            !readEffectParameter(json, itemStart, params, "tolerance", tolerance) ||
            !readEffectParameter(json, itemStart, params, "fade", fade) ||
            !readEffectParameter(json, itemStart, params, "aa", aa))
            return false;
        item.effectIntensity   = static_cast<float>(std::clamp(intensity, static_cast<double>(def.minAmp), static_cast<double>(def.maxAmp)));
        item.effectThreshold   = static_cast<float>(std::clamp(threshold, 0.0, 1.0));
        item.effectRadius      = static_cast<float>(std::clamp(radius, 0.1, 10.0));
        item.effectBloomFactor = static_cast<float>(std::clamp(factor, 0.0, 1.0));
        item.effectTolerance   = static_cast<float>(std::clamp(tolerance, 0.05, 1.0));
        item.effectFade        = static_cast<float>(std::clamp(fade, 0.0, MAX_EFFECT_FADE_MS));
        item.effectAa          = static_cast<float>(std::clamp(aa, 0.0, 1.0));

        static constexpr MultiArray<const char*, 4> kBloomColorNames = {{
            "color", "targetColor", "keyColor", "tint"
        }};
        JsonSpan color{};
        if (!findFirstEffectField(json, itemStart, params, kBloomColorNames, color))
            return false;
        if (color.found) {
            MultiArray<char, 64> colorText;
            if (!readText(json, color, colorText.data(), static_cast<u32>(colorText.size())))
                return false;
            float linearRgba[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
            if (parse_cold_json_color_f32<true>(StringSpan::from_cstr(colorText.data()), "bloom.color", linearRgba)) {
                item.effectColor[0] = linearRgba[0];
                item.effectColor[1] = linearRgba[1];
                item.effectColor[2] = linearRgba[2];
                const bool isNonWhite = isNonWhiteLinearRgb(item.effectColor);
                JsonSpan modeSpan{};
                readEffectField(json, itemStart, params, "mode", modeSpan);
                MultiArray<char, 16> modeBuf;
                modeBuf[0] = '\0';
                if (modeSpan.found) readText(json, modeSpan, modeBuf.data(), static_cast<u32>(modeBuf.size()));
                if (cstr_equal(modeBuf.data(), "color")) {
                    item.set_fx_flag(FX_FLAG_HAS_COLOR, true);
                } else if (cstr_equal(modeBuf.data(), "bright") || cstr_equal(modeBuf.data(), "luminance")) {
                    item.set_fx_flag(FX_FLAG_HAS_COLOR, false);
                } else {
                    item.set_fx_flag(FX_FLAG_HAS_COLOR, isNonWhite);
                }
            }
        }
        return true;
    }

    if (item.effect == EffectKind::Flicker) {
        bool bassSource = false;
        if (!readEffectBassSource(json, itemStart, params, bassSource))
            return false;
        item.set_fx_flag(FX_FLAG_BASS_SOURCE, bassSource);
        JsonSpan shape{};
        if (!readEffectField(json, itemStart, params, "shape", shape))
            return false;
        if (shape.found) {
            MultiArray<char, 16> shapeName;
            if (!readText(json, shape, shapeName.data(), static_cast<u32>(shapeName.size())))
                return false;
            item.set_fx_flag(FX_FLAG_SQUARE, cstr_iequal(shapeName.data(), "square"));
        }
        double speed = static_cast<double>(def.speed);
        double brightness = static_cast<double>(bassSource ? def.extra0 : def.amplitude);
        double base = static_cast<double>(def.base);
        if (!readEffectParameter(json, itemStart, params, "speed", speed))
            return false;
        static constexpr MultiArray<const char*, 2> kFlickerBrightnessNames = {{
            "brightness", "intensity"
        }};
        JsonSpan value{};
        if (!findFirstEffectField(json, itemStart, params, kFlickerBrightnessNames, value))
            return false;
        if (value.found && !readScalar(json, value, brightness)) return false;
        if (!readEffectParameter(json, itemStart, params, "base", base))
            return false;
        item.effectSpeed      = static_cast<float>(std::clamp(speed, static_cast<double>(def.minSpeed), static_cast<double>(def.maxSpeed)));
        item.effectBrightness = static_cast<float>(std::max(brightness, 0.0));
        item.effectBase       = static_cast<float>(std::clamp(base, 0.0, 4.0));
        return true;
    }

    if (item.effect == EffectKind::Zoom ||
        item.effect == EffectKind::Shake) {
        u32 keyframesStart = 0;
        u32 keyframesEnd = 0;
        if (item.effect == EffectKind::Zoom &&
            json.field(itemStart, "keyframes", keyframesStart, keyframesEnd))
            return false;
        bool bassSource = false;
        if (!readEffectBassSource(json, itemStart, params, bassSource))
            return false;
        item.set_fx_flag(FX_FLAG_BASS_SOURCE, bassSource);
        double speed     = static_cast<double>(def.speed);
        double amplitude = static_cast<double>((item.effect == EffectKind::Zoom && bassSource) ? def.extra0 : def.amplitude);
        double base      = static_cast<double>((item.effect == EffectKind::Zoom && !bassSource) ? (1.0 - amplitude) : def.base);
        double phase     = static_cast<double>(def.phase);
        double tilt      = static_cast<double>(def.tilt);
        double fade      = static_cast<double>(def.fade);
        if (!readEffectParameter(json, itemStart, params, "speed", speed) ||
            !readEffectParameter(json, itemStart, params, "amplitude", amplitude) ||
            !readEffectParameter(json, itemStart, params, "tilt", tilt))
            return false;
        if (item.effect == EffectKind::Zoom &&
            (!readEffectParameter(json, itemStart, params, "phase", phase) ||
             !readEffectParameter(json, itemStart, params, "base", base)))
            return false;
        if (item.effect == EffectKind::Shake &&
            !readEffectParameter(json, itemStart, params, "fade", fade))
            return false;
        item.effectSpeed     = static_cast<float>(std::clamp(speed, static_cast<double>(def.minSpeed), static_cast<double>(def.maxSpeed)));
        item.effectAmplitude = static_cast<float>(std::clamp(amplitude, static_cast<double>(def.minAmp), static_cast<double>(def.maxAmp)));
        item.effectBase      = static_cast<float>(item.effect == EffectKind::Zoom
            ? std::clamp(base, 0.05, 4.0) : 1.0);
        item.effectPhase     = static_cast<float>(phase);
        item.effectTilt      = static_cast<float>(item.effect == EffectKind::Zoom
            ? tilt : std::clamp(tilt, 0.0, static_cast<double>(def.maxTilt)));
        item.effectFade      = static_cast<float>(std::max(fade, 0.0));
        if (item.effect == EffectKind::Zoom) {
            JsonSpan mirror{};
            if (!readEffectField(json, itemStart, params, "mirror", mirror))
                return false;
            if (mirror.found) {
                MultiArray<char, 8> mirrorText;
                u32 mirrorLength = 0;
                if (!json.copySpan(
                        mirror.start, mirror.end, mirrorText.data(),
                        static_cast<u32>(mirrorText.size()), mirrorLength) ||
                    mirrorLength >= mirrorText.size())
                    return false;
                mirrorText[mirrorLength] = '\0';
                if (cstr_equal(mirrorText.data(), "true") ||
                    cstr_equal(mirrorText.data(), "\"true\""))
                    item.set_fx_flag(FX_FLAG_MIRROR, true);
                else if (!cstr_equal(mirrorText.data(), "false") &&
                         !cstr_equal(mirrorText.data(), "\"false\""))
                    return false;
            }
        }
        return true;
    }

    if (item.effect == EffectKind::External) {
        double fade = 0.0;
        bool hasParentFade = false;
        {
            JsonSpan fadeSpan{};
            readEffectField(json, itemStart, params, "fade", fadeSpan);
            if (!fadeSpan.found) readEffectField(json, itemStart, params, "fadeMs", fadeSpan);
            if (fadeSpan.found && readScalar(json, fadeSpan, fade)) hasParentFade = true;
        }

        const u32 canonHash = effect_catalog::fnv1a_canon(effectName.data());
        auto& reg = effect_registry::EffectRegistry::instance();
        const u16 schemaId = reg.find_by_hash(canonHash);
        const auto* sc = (schemaId != 0u) ? reg.get_schema(schemaId) : nullptr;
        const bool hasGlslCode = sc && (sc->glslFnLen > 0u || sc->graphId != 0u ||
            ((sc->flags & effect_registry::SCHEMA_FLAG_MULTI_PASS) != 0u && sc->passCount > 0u));
        if (!hasGlslCode || sc->algebraWord == 0ULL) {
            // Disk .zip / .glsl not loaded yet -> record once for JS lazy fetch; keep canonHash in GpuFxEntry for auto-rebind!
            reg.record_missing(effectName.data(), canonHash);
            outExtFx = GpuFxEntry{};
            outExtFx.effectHash = canonHash;
            outExtFx.instanceSlot = 0xFFFFu;
            item.effectFade = static_cast<float>(std::clamp(fade, 0.0, MAX_EFFECT_FADE_MS));
            item.effectIntensity = 1.0f;
            return true;
        }
        u16 instSlot = 0xFFFFu;
        u32 blockRegOff = 0u;
        u16 blockFloatCount = 0u;
        if constexpr (AllocateArena) {
            auto& arena = effect_catalog::global_effect_arena();
            instSlot = arena.instantiate_from_schema(schemaId);
            if (instSlot != 0xFFFFu) {
                parseExternalEffectFields(json, itemStart, itemEnd, schemaId, instSlot, 0xFFu);
                if (params.found) {
                    parseExternalEffectFields(json, params.start, params.end, schemaId, instSlot, 0xFFu);
                }
                // Anonymous JSON-A "inlines" group array (supports both clean {"layer":"..."} and legacy {"rain-trail":false})
                JsonSpan inlinesSpan{};
                if (readEffectField(json, itemStart, params, "inlines", inlinesSpan) &&
                    inlinesSpan.found && json.isArray(inlinesSpan.start, inlinesSpan.end)) {
                    parseExternalInlines(json, inlinesSpan.start, inlinesSpan.end, schemaId, instSlot, hasParentFade, fade);
                }
                const auto& fxItem = arena.item(instSlot);
                blockRegOff     = fxItem.roff();
                blockFloatCount = fxItem.floats();
            }
        }
        item.effectFade = static_cast<float>(std::clamp(fade, 0.0, MAX_EFFECT_FADE_MS));
        item.effectIntensity = 1.0f;
        // Single Cold-Path Admission: bake validated GpuFxEntry ONCE (ZERO float->u16 smuggling, ZERO Hot-Path lookup!)
        const u64 abi = effect_algebra::abi_bits(sc->algebraWord);
        const u8 stageOrd = (abi == effect_algebra::ABI_UV) ? 0u
                          : ((abi & effect_algebra::ABI_GEOM) ? 3u
                          : ((abi & effect_algebra::ABI_SAMPLE) ? 1u : 2u));
        outExtFx = GpuFxEntry{
            sc->algebraWord,
            canonHash,
            blockRegOff,
            schemaId,
            instSlot,
            blockFloatCount,
            stageOrd,
            0u,
            sc->sourceHash,
            static_cast<u32>(sc->tapeVec4Count) |
                (static_cast<u32>(sc->gateRegIdx) << 8u) |
                (static_cast<u32>(sc->boundedRegIdx) << 16u) |
                (static_cast<u32>(sc->flags) << 24u)
        };
        return true;
    }

    if (item.effect == EffectKind::Intro || item.effect == EffectKind::Outro) {
        double speed     = static_cast<double>(def.speed);
        double intensity = static_cast<double>(def.amplitude);
        double fade      = static_cast<double>(def.fade);
        readEffectParameter(json, itemStart, params, "speed", speed);
        readEffectParameter(json, itemStart, params, "intensity", intensity);
        readEffectParameter(json, itemStart, params, "fade", fade);
        readEffectParameter(json, itemStart, params, "fadeMs", fade);
        item.effectSpeed      = static_cast<float>(std::clamp(speed, static_cast<double>(def.minSpeed), static_cast<double>(def.maxSpeed)));
        item.effectIntensity  = static_cast<float>(std::clamp(intensity, static_cast<double>(def.minAmp), static_cast<double>(def.maxAmp)));
        item.effectFade       = static_cast<float>(std::clamp(fade, 0.0, MAX_EFFECT_FADE_MS));
        item.effectRadius     = def.radius;
        item.effectThreshold  = def.phase;
        item.effectBrightness = def.base;
        return true;
    }

    double radius = 0.0;
    JsonSpan radiusValue{};
    radiusValue.found = json.field(itemStart, "radius", radiusValue.start, radiusValue.end);
    if (!radiusValue.found)
        radiusValue.found = json.field(itemStart, "blurRadius", radiusValue.start, radiusValue.end);
    if (params.found && !radiusValue.found) {
        radiusValue.found = json.field(params.start, "radius", radiusValue.start, radiusValue.end);
        if (!radiusValue.found)
            radiusValue.found = json.field(params.start, "blurRadius", radiusValue.start, radiusValue.end);
    }
    if (!radiusValue.found || !readScalar(json, radiusValue, radius) ||
        radius <= 0.0 || radius > MAX_BLUR_RADIUS)
        return false;
    item.effectRadius = static_cast<float>(radius);

    double intensity = 1.0;
    JsonSpan intensityValue{};
    intensityValue.found = json.field(itemStart, "intensity", intensityValue.start, intensityValue.end);
    if (params.found && !intensityValue.found)
        intensityValue.found = json.field(params.start, "intensity", intensityValue.start, intensityValue.end);
    if (intensityValue.found && (!readScalar(json, intensityValue, intensity) || intensity < 0.0 || intensity > 16.0))
        return false;
    item.effectIntensity = static_cast<float>(intensity);
    return true;
}

bool parseSlotPostFxConfig(
    const project::JsonReader& json,
    u32 itemStart,
    u32 itemEnd,
    MediaType mediaType,
    const char* filterCStr,
    FxComp& item,
    GpuFxEntry& outExtFx
) {
    return parseSlotPostFxConfigImpl<true>(json, itemStart, itemEnd, mediaType, filterCStr, item, outExtFx);
}

void bakeSlotPostFxMetadata(u32 slot, FxComp& it, const GpuFxEntry& extFx) noexcept {
    const FxContract& fc = fx_contract(it.effect);
    const u8 fl = fc.flags;
    const bool bass = it.effectBassSource();
    const bool hasFx = (fl & fxc::HAS_FX) != 0u;
    const bool isLinearTrans = (fl & fxc::LINEAR_TR) != 0u;
    const bool isTimeDrivenFx = (fl & fxc::TIME_DRIVEN) != 0u;
    const bool isZoomTiltBass = hasFx && bass && ((fl & fxc::ZOOM_TILT) != 0u) &&
        (std::abs(it.effectTilt) > ZOOM_TILT_EPS);

    it.bakedFadeEnvelope = FadeEnv::bake(it.effectFade);
    it.bakedPassParam1 = isLinearTrans
        ? ((it.endMs > it.startMs) ? static_cast<float>((it.endMs - it.startMs) / SEC_TO_MS_F64) : DEFAULT_TRANS_DUR_SEC)
        : it.effectSpeed;
    it.bakedTimeHashScale = isTimeDrivenFx ? FX_QUANT_TIME : 0.0f;
    it.bakedEffectFlags = static_cast<u8>(
        (isZoomTiltBass ? RUNTIME_FRAME_FLAG_ZOOM_TILT_BASS : 0u) |
        (isLinearTrans ? RUNTIME_FRAME_FLAG_LINEAR_TRANS : 0u) |
        (hasFx ? RUNTIME_ITEM_FX_FLAG_HAS_EFFECT : 0u) |
        ((hasFx && bass) ? RUNTIME_ITEM_FX_FLAG_BASS_REACTIVE : 0u));

    const u64 slotMult = HASH_GOLDEN_64 ^ (static_cast<u64>(slot + 1u) * ZOBRIST_MUL_A);
    const u64 bloomBias = (it.effect == EffectKind::Bloom)
        ? static_cast<u64>(static_cast<u32>(hzobrist_quantize_midtread(it.effectBloomFactor, FX_QUANT_BLOOM_FACTOR)))
        : 0ULL;
    u32 fxRadBits = 0u, fxSpdBits = 0u, fxBrtBits = 0u;
    std::memcpy(&fxRadBits, &it.effectRadius, sizeof(u32));
    std::memcpy(&fxSpdBits, &it.effectSpeed, sizeof(u32));
    std::memcpy(&fxBrtBits, &it.effectBrightness, sizeof(u32));
    const u64 fxParamMix =
        (static_cast<u64>(fxRadBits) * 0x9E3779B185EBCA87ULL) ^
        (static_cast<u64>(fxSpdBits) * 0xC2B2AE3D27D4EB4FULL) ^
        (static_cast<u64>(fxBrtBits) * 0x165667B19E3779F9ULL);
    u64 extParamMix = 0ULL;
    if (it.effect == EffectKind::External) {
        extParamMix =
            (static_cast<u64>(extFx.effectHash) << 32) ^
            (static_cast<u64>(extFx.schemaId) << 16) ^
            static_cast<u64>(extFx.instanceSlot) ^
            (static_cast<u64>(effect_registry::EffectRegistry::instance().generation()) * 0xBF58476D1CE4E5B9ULL);
        if (extFx.instanceSlot != 0xFFFFu) {
            const auto& arena = effect_catalog::global_effect_arena();
            extParamMix ^= hzobrist_mix64(arena.get_bits(extFx.instanceSlot) ^ 0x517CC1B727220A95ULL);
            const u32 nF = extFx.blockFloatCount;
            if (nF > 0u && extFx.blockRegOff + nF <= arena.regSlab.capacity()) {
                const float* rp = arena.regSlab.data() + extFx.blockRegOff;
                for (u32 fi = 0u; fi < nF; ++fi) {
                    u32 w = 0u;
                    std::memcpy(&w, &rp[fi], sizeof(u32));
                    extParamMix ^= hzobrist_mix64(static_cast<u64>(w) + (static_cast<u64>(fi + 1u) * 0x9E3779B97F4A7C15ULL));
                }
            }
        }
    }
    const u64 rawSeed = slotMult ^ bloomBias ^ fxParamMix ^ extParamMix ^ (static_cast<u64>(it.effect) * ZOBRIST_MUL_C);
    const u64 qIntConst   = static_cast<u64>(static_cast<u16>(hzobrist_quantize_midtread(it.effectIntensity, FX_QUANT_INTENSITY)));
    const u64 qScaleConst = static_cast<u64>(static_cast<u16>(hzobrist_quantize_midtread(1.0f, FX_QUANT_SCALE)));
    const u64 qRotConst   = static_cast<u64>(hzobrist_pack_rot16(0.0f));
    const u64 qTimeConst  = static_cast<u64>(static_cast<u16>(hzobrist_quantize_midtread(0.0f, FX_QUANT_TIME)));
    const u8 hMask = bass ? fc.bassMask : fc.nonBassMask;
    it.bakedEffectHashMask = static_cast<u64>(hMask);
    switch (hMask) {
        case FX_HASH_MASK_NONE:
            it.bakedEffectHashSeed = 0ULL;
            break;
        case FX_HASH_MASK_STATIC_BLOOM: {
            const u64 fxPackConst = qIntConst | (qScaleConst << 16) | (qRotConst << 32) | (qTimeConst << 48);
            it.bakedEffectHashSeed = hzobrist_mix64(fxPackConst ^ rawSeed);
            break;
        }
        case FX_HASH_MASK_FLICKER:
            it.bakedEffectHashSeed = rawSeed ^ ((qScaleConst << 16) | (qRotConst << 32) | (qTimeConst << 48));
            break;
        case FX_HASH_MASK_ZOOM:
            it.bakedEffectHashSeed = rawSeed ^ (qIntConst | (qTimeConst << 48));
            break;
        case FX_HASH_MASK_TIME_ONLY:
            it.bakedEffectHashSeed = rawSeed ^ (qIntConst | (qScaleConst << 16) | (qRotConst << 32));
            break;
        default:
            it.bakedEffectHashSeed = rawSeed;
            break;
    }
}

// appendPass is now in runtime.h as inline template


template <typename Mask = DefaultSlotMask>
bool buildGaussianKernel(
    Frame<Mask>& frame, u32 slot, double radius, u32& kernelIndex
) {
    if (frame.kernelCount == RUNTIME_TIMELINE_CAPACITY) return false;
    const double sigma = std::max(radius * 0.5, 0.25);
    const u32 tapCount = std::min(
        RUNTIME_BLUR_TAP_CAPACITY,
        std::max<u32>(1, static_cast<u32>(std::ceil(sigma * 3.0))));
    kernelIndex = frame.kernelCount++;
    BlurKernel& kernel = frame.kernels[kernelIndex];
    kernel.levelCount = 0u;
    kernel.kernelFlags = 0u;
    kernel.tapCount = static_cast<u8>(tapCount);
    double totalWeight = 1.0;
    for (u32 tap = 1; tap <= tapCount; ++tap) {
        const double normalized = static_cast<double>(tap) / sigma;
        const double weight = std::exp(-0.5 * normalized * normalized);
        kernel.weights[tap] = static_cast<float>(weight);
        totalWeight += 2.0 * weight;
    }
    kernel.weights[0] = static_cast<float>(1.0 / totalWeight);
    for (u32 tap = 1; tap <= tapCount; ++tap)
        kernel.weights[tap] = static_cast<float>(
            static_cast<double>(kernel.weights[tap]) / totalWeight);
    (void)slot;
    return true;
}

template <RuntimePassKind CompositeKind, typename Mask = Mask<u64[1]>>
bool appendBlurPasses(
    Frame<Mask>& frame, const FxComp& meta, const FrameItem& item,
    u32 sourceTarget, u32 width, u32 height, double stageWidth, double stageHeight
) {
    const double radius = static_cast<double>(meta.effectRadius) *
        std::max(width / stageWidth, height / stageHeight);
    if (!std::isfinite(radius) || radius <= 0.0 || radius > MAX_BLUR_RADIUS)
        return false;
    u32 currentTarget = sourceTarget;
    u32 currentWidth = width;
    u32 currentHeight = height;
    u32 levels = 0;
    double effectiveRadius = radius;
    while ((effectiveRadius > 6.0 || levels == 0) &&
           levels < RUNTIME_MAX_DOWNSAMPLE_LEVELS &&
           (currentWidth > 1 || currentHeight > 1)) {
        const u32 nextWidth = currentWidth > 1 ? (currentWidth + 1) >> 1 : 1;
        const u32 nextHeight = currentHeight > 1 ? (currentHeight + 1) >> 1 : 1;
        if (nextWidth == currentWidth && nextHeight == currentHeight)
            break;
        const u32 target = 2 + levels;
        frame.targets[target] = {nextWidth, nextHeight};
        if (!appendPass<RuntimePassKind::Downsample>(
                frame, item.slot, currentTarget, target, nextWidth, nextHeight,
                static_cast<float>(effectiveRadius)))
            return false;
        currentTarget = target;
        currentWidth = nextWidth;
        currentHeight = nextHeight;
        effectiveRadius *= 0.5;
        ++levels;
    }
    if (currentWidth == 1 && currentHeight == 1)
        effectiveRadius = 1.0;
    const u32 scratchLevel = levels ? levels - 1 : 0;
    const u32 horizontalTarget =
        RUNTIME_BLUR_SCRATCH_TARGET_FIRST + scratchLevel * 2;
    const u32 verticalTarget = horizontalTarget + 1;
    u32 kernelIndex = 0;
    if (!buildGaussianKernel(frame, item.slot, effectiveRadius, kernelIndex))
        return false;
    frame.kernels[kernelIndex].levelCount = static_cast<u8>(levels);
    frame.targets[horizontalTarget] = {currentWidth, currentHeight};
    frame.targets[verticalTarget] = {currentWidth, currentHeight};
    if (!appendPass<RuntimePassKind::GaussianHorizontal>(
            frame, item.slot, currentTarget, horizontalTarget,
            currentWidth, currentHeight,
            static_cast<float>(effectiveRadius), 1.0f, kernelIndex) ||
        !appendPass<RuntimePassKind::GaussianVertical>(
            frame, item.slot, horizontalTarget, verticalTarget,
            currentWidth, currentHeight,
            static_cast<float>(effectiveRadius), 1.0f, kernelIndex))
        return false;
    return appendPass<CompositeKind>(
        frame, item.slot, verticalTarget,
        0, width, height, static_cast<float>(radius),
        item.effectIntensity);
}

template <typename Mask = Mask<u64[1]>>
bool appendBloomOp(
    Frame<Mask>& frame, const FxComp& meta, const FrameItem& item,
    u32 sourceTarget, u32 width, u32 height, double stageHeight
) {
    if (frame.bloomOpCount >= RUNTIME_MAX_BLOOM_OPS) return false;
    const u32 opIdx = frame.bloomOpCount;
    frame.ensure_bloom_op_capacity(opIdx + 1u);
    BloomOp& op = frame.bloomOps[opIdx];
    op = {};
    const u32 levelCount = init_bloom_op_weights(op, width, height, meta.effectRadius, stageHeight);
    op.intensity   = item.effectIntensity;
    op.bloomFactor = meta.effectBloomFactor;
    op.threshold   = meta.effectThreshold;
    op.tolerance   = meta.effectTolerance;
    op.aa          = meta.effectAa;
    op.colorR      = meta.effectColor[0];
    op.colorG      = meta.effectColor[1];
    op.colorB      = meta.effectColor[2];
    op.fadeEnv     = meta.bakedFadeEnvelope.evaluate_f64(
        frame.timeMs - meta.startMs, meta.endMs - frame.timeMs, meta.effectFade);
    frame.bloomOpCount = static_cast<u16>(opIdx + 1u);
    return appendPass<RuntimePassKind::BloomPyramid>(
        frame, item.slot, sourceTarget, 0u, width, height, 0.0f, 1.0f,
        pack_bloom_pass_meta(opIdx, levelCount, meta.effectHasColor()));
}

template <typename Mask = DefaultSlotMask, typename AppendStageFxFn, typename MakeShaderFxCallFn>
bool append_standalone_fx_passes_impl(
    Frame<Mask>& frame,
    const FxComp& meta,
    const FrameItem& item,
    double stageWidth,
    double stageHeight,
    u32 width,
    u32 height,
    AppendStageFxFn&& appendStageFx,
    MakeShaderFxCallFn&& makeShaderFxCall
) noexcept {
    const FxRoute route = fx_contract(meta.effect).route;
    switch (route) {
        case FxRoute::None:
            return false;
        case FxRoute::Flicker: {
            effect::FxCall inv{};
            inv.algebraWord = effect_algebra::kKernelAlgebraWords[effect_algebra::KERNEL_ORD_AFFINE_COL];
            inv.effectHash  = effect_catalog::fnv1a_lower("brightness");
            inv.slot        = item.slot;
            inv.p0          = item.effectIntensity;
            return appendStageFx(inv);
        }
        case FxRoute::Zoom: {
            ZoomVal result;
            if (meta.effectBassSource()) {
                result.scale = item.effectScale;
                result.rotateDeg = item.effectRotation;
            } else if (meta.effectMirror()) {
                zoom_evaluate_periodic_inline<true>(
                    meta.effectSpeed, meta.effectAmplitude,
                    meta.effectPhase, meta.effectTilt, item.elapsedMsF, result);
            } else {
                zoom_evaluate_periodic_inline<false>(
                    meta.effectSpeed, meta.effectAmplitude,
                    meta.effectPhase, meta.effectTilt, item.elapsedMsF, result);
            }
            effect::FxCall inv{};
            inv.algebraWord = effect_algebra::kKernelAlgebraWords[effect_algebra::KERNEL_ORD_AFFINE_2D];
            inv.effectHash  = effect_catalog::fnv1a_lower("zoom");
            inv.slot        = item.slot;
            inv.p0          = result.scale;
            inv.p1          = result.rotateDeg;
            inv.p2          = meta.effectMirror() ? 1.0f : 0.0f;
            inv.flags       = static_cast<u16>(1u | (meta.effectMirror() ? 2u : 0u));
            return appendStageFx(inv);
        }
        case FxRoute::Shake: {
            ShakeVal result;
            if (meta.effectFade > OPACITY_EPSILON) {
                shake_evaluate<true>(
                    meta.effectSpeed, meta.effectAmplitude,
                    meta.effectTilt, meta.effectFade, item.elapsedMsF,
                    meta.endMs - meta.startMs,
                    static_cast<float>(width), static_cast<float>(height),
                    result);
            } else {
                shake_evaluate<false>(
                    meta.effectSpeed, meta.effectAmplitude,
                    meta.effectTilt, 0.0f, item.elapsedMsF,
                    meta.endMs - meta.startMs,
                    static_cast<float>(width), static_cast<float>(height),
                    result);
            }
            effect::FxCall inv{};
            inv.algebraWord = effect_algebra::kKernelAlgebraWords[effect_algebra::KERNEL_ORD_AFFINE_2D];
            inv.effectHash  = effect_catalog::fnv1a_lower("shake");
            inv.slot        = item.slot;
            inv.p0          = result.scaleBoost;
            inv.p1          = result.rotDeg;
            inv.extra0      = result.dx;
            inv.extra1      = result.dy;
            return appendStageFx(inv);
        }
        case FxRoute::Bloom:
            return appendBloomOp(frame, meta, item, 0u, width, height, stageHeight);
        case FxRoute::Shader:
            return appendStageFx(makeShaderFxCall(meta, item));
        case FxRoute::Glow:
        case FxRoute::Blur:
            return (route == FxRoute::Glow)
                ? appendBlurPasses<RuntimePassKind::CompositeGlow>(
                    frame, meta, item, 0, width, height, stageWidth, stageHeight)
                : appendBlurPasses<RuntimePassKind::CompositeSceneBlur>(
                    frame, meta, item, 0, width, height, stageWidth, stageHeight);
    }
    return false;
}

template <typename Mask = DefaultSlotMask>
bool buildRenderPlan(
    Frame<Mask>& frame,
    const FxComp* metaItems,
    u32 metaCap,
    const GpuFxEntry* extFxMeta,
    u32 extFxCap,
    double stageWidth, double stageHeight,
    u32 width, u32 height
) {
    assert(width > 0u && height > 0u && stageWidth > 0.0 && stageHeight > 0.0);
    frame.targets[0] = {width, height};
    frame.targets[1] = {width, height};
    for (RenderTarget* t = frame.targets.data() + 2, *const tEnd = frame.targets.data() + RUNTIME_RENDER_TARGET_COUNT; t < tEnd; ++t)
        *t = {0, 0};
    if (!appendPass<RuntimePassKind::ClearScene>(
            frame, 0, PASS_NO_TARGET, 0, width, height))
        return false;

    const auto& scopes = timeline::project_scope_arena();
    const bool hasIsolatedGroups = (scopes.hasAnyIsolatedGroup != 0u);

    if (frame.activeEffectCount == 0 && !hasIsolatedGroups) {
        for (const FrameItem* itemPtr = frame.items.data(), *const itemEnd = itemPtr + frame.itemCount; itemPtr < itemEnd; ++itemPtr) {
            if (!appendPass<RuntimePassKind::DrawLayer>(frame, itemPtr->slot, PASS_NO_TARGET, 0, width, height))
                return false;
        }
        return true;
    }

    auto appendStageFx = [&](const effect::FxCall& call) noexcept -> bool {
        if (call.algebraWord == 0ULL) return true; // Unloaded external shader -> cleanly bypassed
        const u32 fxIdx = frame.stageFxCount;
        frame.ensure_stage_fx_capacity(fxIdx + 1u);
        frame.stageFxCalls[fxIdx] = call;
        frame.stageFxCount = static_cast<u16>(fxIdx + 1u);
        frame.stageAuxMask |= effect_algebra::aux_bits(call.algebraWord);
        if (frame.passCount > 0u) {
            RenderPass& prev = frame.passes[frame.passCount - 1u];
            if (prev.kind == RuntimePassKind::FuseFxChain &&
                prev.inputTarget == 0u &&
                prev.width == width && prev.height == height &&
                prev.kernelIndex < effect::FUSION_MAX_INPUT_EFFECTS &&
                prev.slot + prev.kernelIndex == fxIdx) {
                ++prev.kernelIndex;
                return true;
            }
        }
        return appendPass<RuntimePassKind::FuseFxChain>(
            frame, fxIdx, 0u, 0u, width, height, 0.0f, 1.0f, 1u);
    };

    auto makeShaderFxCall = [&](const FxComp& meta, const FrameItem& item) noexcept -> effect::FxCall {
        effect::FxCall inv{};
        inv.slot = item.slot;
        const float elapsedSec = static_cast<float>(static_cast<double>(item.elapsedMsF) * MS_TO_SEC_F64);
        const float fadeFactor = meta.bakedFadeEnvelope.evaluate_f64(
            frame.timeMs - meta.startMs, meta.endMs - frame.timeMs, meta.effectFade);
        if (meta.effect == EffectKind::External) {
            if (extFxMeta && item.slot < extFxCap) {
                const GpuFxEntry& ext = extFxMeta[item.slot];
                if (ext.schemaId != 0u) {
                    inv.algebraWord     = ext.algebraWord;
                    inv.effectHash      = ext.effectHash;
                    inv.schemaId        = ext.schemaId;
                    inv.instanceSlot    = ext.instanceSlot;
                    inv.blockRegOff     = ext.blockRegOff;
                    inv.blockFloatCount = ext.blockFloatCount;
                    inv.timeSec         = elapsedSec;
                    inv.env             = fadeFactor;
                }
            }
        } else {
            const u8 ord = static_cast<u8>(meta.effect);
            inv.algebraWord = effect_algebra::fx_word(ord);
            inv.effectHash  = static_cast<u32>(ord) * 2654435761u;
            inv.timeSec     = elapsedSec;
            inv.env         = fadeFactor;
            inv.p0          = item.effectIntensity;
            inv.p1          = meta.bakedPassParam1;
            inv.p2          = meta.effectBrightness;
            inv.p3          = meta.effectRadius;
        }
        return inv;
    };

    static Stack<u16> s_openGroups{};
    static Stack<u16> s_toOpen{};
    s_openGroups.clear();
    s_toOpen.clear();

    const FrameItem* const itemEnd = frame.items.data() + frame.itemCount;
    for (const FrameItem* itemPtr = frame.items.data(); itemPtr < itemEnd; ++itemPtr) {
        const FrameItem& item = *itemPtr;
        assert(item.slot < metaCap);
        const FxComp& meta = metaItems[item.slot];

        if (hasIsolatedGroups) {
            // 1. Close any open Tier-2 groups that no longer contain the current Z-ordered item (O(1) bitboard test!)
            while (!s_openGroups.empty()) {
                const u16 topG = s_openGroups.top();
                if (scopes.is_slot_in_group(item.slot, topG)) break;
                (void)s_openGroups.pop();
                if (!appendPass<RuntimePassKind::EndGroup>(frame, topG, 0u, 0u, width, height))
                    return false;
            }
            // 2. Open any entered isolated ancestor groups (outermost -> innermost, unlimited depth!)
            const u16 leafGroup = scopes.group_of(item.slot);
            if (leafGroup != INVALID_U16) {
                assert(leafGroup < scopes.groupCount);
                s_toOpen.clear();
                u16 g = leafGroup;
                const u16 curTop = s_openGroups.empty() ? INVALID_U16 : s_openGroups.top();
                while (g != INVALID_U16 && g != curTop) {
                    assert(g < scopes.groupCount);
                    if (scopes.desc[g].tier != timeline::GroupExecTier::PassThrough) {
                        s_toOpen.push(g);
                    }
                    g = scopes.desc[g].parentGroup;
                }
                bool consumedByPullGroup = false;
                while (!s_toOpen.empty()) {
                    const u16 og = s_toOpen.pop();
                    const timeline::GroupDesc& gd = scopes.desc[og];
                    if (gd.tier == timeline::GroupExecTier::PullFused) {
                        if (!appendPass<RuntimePassKind::PullGroup>(frame, og, 0u, 0u, width, height))
                            return false;
                        // Skip all remaining active items inside this PullFused group (O(1) bitboard test!)
                        while (itemPtr + 1 < itemEnd && scopes.is_slot_in_group((itemPtr + 1)->slot, og)) {
                            ++itemPtr;
                        }
                        consumedByPullGroup = true;
                        break;
                    } else if (gd.tier == timeline::GroupExecTier::IsolatedRt) {
                        if (!appendPass<RuntimePassKind::BeginGroup>(frame, og, 0u, 0u, width, height))
                            return false;
                        s_openGroups.push(og);
                    }
                }
                if (consumedByPullGroup) continue;
            }
        }

        const FxRoute route = fx_contract(meta.effect).route;
        if (meta.is_standalone_effect()) {
            if (!append_standalone_fx_passes_impl(
                    frame, meta, item, stageWidth, stageHeight, width, height,
                    appendStageFx, makeShaderFxCall))
                return false;
            continue;
        }
        switch (route) {
            case FxRoute::None:
            case FxRoute::Flicker:
            case FxRoute::Zoom:
            case FxRoute::Shake:
                if (!appendPass<RuntimePassKind::DrawLayer>(
                        frame, item.slot, PASS_NO_TARGET, 0, width, height))
                    return false;
                break;
            case FxRoute::Bloom:
                if (!appendPass<RuntimePassKind::DrawLayer>(
                        frame, item.slot, PASS_NO_TARGET, 0, width, height) ||
                    !appendBloomOp(
                        frame, meta, item, 0u, width, height, stageHeight))
                    return false;
                break;
            case FxRoute::Shader:
                if (!appendPass<RuntimePassKind::DrawLayer>(
                        frame, item.slot, PASS_NO_TARGET, 0, width, height) ||
                    !appendStageFx(makeShaderFxCall(meta, item)))
                    return false;
                break;
            case FxRoute::Glow:
                if (!appendPass<RuntimePassKind::DrawLayer>(
                        frame, item.slot, PASS_NO_TARGET, 0, width, height) ||
                    !appendPass<RuntimePassKind::DrawLayer>(
                        frame, item.slot, PASS_NO_TARGET, 1, width, height) ||
                    !appendBlurPasses<RuntimePassKind::CompositeGlow>(
                        frame, meta, item, 1, width, height, stageWidth, stageHeight))
                    return false;
                break;
            case FxRoute::Blur:
                if (!appendPass<RuntimePassKind::DrawLayer>(
                        frame, item.slot, PASS_NO_TARGET, 1, width, height) ||
                    !appendBlurPasses<RuntimePassKind::CompositeBlur>(
                        frame, meta, item, 1, width, height, stageWidth, stageHeight))
                    return false;
                break;
        }
    }
    while (!s_openGroups.empty()) {
        const u16 topG = s_openGroups.pop();
        if (!appendPass<RuntimePassKind::EndGroup>(frame, topG, 0u, 0u, width, height))
            return false;
    }
    return true;
}

constexpr u32 PLAN_TT_SETS = 128;
constexpr u32 PLAN_TT_WAYS = 2;
constexpr u32 PLAN_TT_TOTAL = PLAN_TT_SETS * PLAN_TT_WAYS;
constexpr u32 PLAN_TT_MAX_PASSES = 64;
constexpr u32 PLAN_TT_MAX_KERNELS = 8;
constexpr u32 PLAN_TT_MAX_DYN_FX = 64;
constexpr u32 PLAN_TT_MAX_ITEMS = 64;
constexpr u32 PLAN_TT_ARENA_BYTES = 256u * 1024u; // 256 KB contiguous L2-resident payload pool (vs 2.3 MB!)

struct alignas(64) PlanTTPayloadArena {
    u32 epoch = 0u;
    u32 used  = 0u;
    AlignedPtr<u8[]> buf{}; // Lazy 256KB contiguous L2-resident payload pool (0B BSS when idle!)

    inline u32 alloc(u32 curEpoch, u32 bytes) noexcept {
        if (!buf) [[unlikely]] {
            buf = make_unique_aligned_uninit<u8[]>(PLAN_TT_ARENA_BYTES);
            if (!buf) return INVALID_U32;
        }
        if (epoch != curEpoch) {
            epoch = curEpoch;
            used  = 0u;
        }
        const u32 aligned = (used + 63u) & ~63u; // 64B cacheline alignment for FxCall / BloomOp / SIMD
        if (aligned + bytes > PLAN_TT_ARENA_BYTES) return INVALID_U32;
        used = aligned + bytes;
        return aligned;
    }
    [[nodiscard]] [[gnu::always_inline]] inline u8* ptr(u32 off) noexcept { return buf.get() + off; }
    [[nodiscard]] [[gnu::always_inline]] inline const u8* ptr(u32 off) const noexcept { return buf.get() + off; }
};

inline PlanTTPayloadArena& plan_tt_arena() noexcept {
    alignas(64) static PlanTTPayloadArena s_arena{};
    return s_arena;
}

template <typename Mask>
struct alignas(64) PlanTTEntry {
    using SlotIdx = std::conditional_t<Mask::kIsDynamic, u16, SlotIdxOf<Mask::BITS>>;
    u32 epoch = INVALID_U32;
    u32 width = 0;
    u32 height = 0;
    u32 passCount = 0;
    u32 kernelCount = 0;
    u32 uniformPassCount = 0;
    u32 dynFxJobCount = 0;
    u32 regimeId = INVALID_U32;
    u32 posEpoch = 0;
    u32 payloadOff = INVALID_U32;
    PassKindBitmask passKindMask;
    u16 itemCount = 0;
    u16 activeEffectCount = 0;
    u16 stageFxCount = 0;
    u16 bloomOpCount = 0;
    u16 offBloomOps = 0;
    u16 offBaseItems = 0;
    u16 offDynFx = 0;
    u16 offUniform = 0;
    u16 offItemStartMs = 0;
    u16 offPasses = 0;
    u16 offKernels = 0;
    u16 offTargets = 0;
    u16 offActiveSlots = 0;
    u8 hasPostProcessing = 0;
    u8 hasZoomTiltBass = 0;
    u8 hasBassReactiveItem = 0;
    u8 allZeroStartMs = 0;
    RuntimeGen runtimeGen = RuntimeGen::PURE_STATIC;
    MultiArray<u16, 4> dynBucketCounts;
    MultiArray<u16, 5> uniBucketCounts;
    u64 staticFxZobrist = 0ULL;
    u64 stageAuxMask = 0ULL;
    double momentStartMs = 1.0;
    double momentEndMs = -1.0;
    Mask activeMask;
    Mask activeFusibleEffectsBB;
    MultiArray<u64, MEDIA_TYPE_NB> byTypeSummary;

    [[nodiscard]] [[gnu::always_inline]] inline const effect::FxCall* stage_fx_ptr(const u8* p) const noexcept { return reinterpret_cast<const effect::FxCall*>(p); }
    [[nodiscard]] [[gnu::always_inline]] inline const BloomOp*        bloom_ops_ptr(const u8* p) const noexcept { return reinterpret_cast<const BloomOp*>(p + offBloomOps); }
    [[nodiscard]] [[gnu::always_inline]] inline const FrameItem*      base_items(const u8* p)    const noexcept { return reinterpret_cast<const FrameItem*>(p + offBaseItems); }
    [[nodiscard]] [[gnu::always_inline]] inline const DynFxJob*       dyn_fx_jobs(const u8* p)   const noexcept { return reinterpret_cast<const DynFxJob*>(p + offDynFx); }
    [[nodiscard]] [[gnu::always_inline]] inline const UniformJob*     uniform_passes(const u8* p)const noexcept { return reinterpret_cast<const UniformJob*>(p + offUniform); }
    [[nodiscard]] [[gnu::always_inline]] inline const double*         item_start_ms(const u8* p) const noexcept { return reinterpret_cast<const double*>(p + offItemStartMs); }
    [[nodiscard]] [[gnu::always_inline]] inline const RenderPass*     passes_ptr(const u8* p)    const noexcept { return reinterpret_cast<const RenderPass*>(p + offPasses); }
    [[nodiscard]] [[gnu::always_inline]] inline const BlurKernel*     kernels_ptr(const u8* p)   const noexcept { return reinterpret_cast<const BlurKernel*>(p + offKernels); }
    [[nodiscard]] [[gnu::always_inline]] inline const RenderTarget*   targets_ptr(const u8* p)   const noexcept { return reinterpret_cast<const RenderTarget*>(p + offTargets); }
    [[nodiscard]] [[gnu::always_inline]] inline const SlotIdx*        active_slots(const u8* p)  const noexcept { return reinterpret_cast<const SlotIdx*>(p + offActiveSlots); }
};

template <typename Mask>
inline MultiArray<PlanTTEntry<Mask>, PLAN_TT_TOTAL>& plan_tt_table() noexcept {
    static AlignedPtr<MultiArray<PlanTTEntry<Mask>, PLAN_TT_TOTAL>> s_table;
    if (!s_table) [[unlikely]] s_table = make_unique_aligned<MultiArray<PlanTTEntry<Mask>, PLAN_TT_TOTAL>>();
    return *s_table;
}

template <typename Mask>
[[nodiscard]] [[gnu::always_inline]] inline u64 hash_slot_mask(const Mask& m) noexcept {
    u64 h = m.fixed_word(0);
    if constexpr (Mask::kFixedWords > 1u) {
        u64 hi = 0ULL;
        for (u32 b = 1u; b < Mask::kFixedWords; ++b) {
            hi |= m.fixed_word(b);
        }
        if (hi != 0ULL) [[unlikely]] {
            for (u32 b = 1u; b < Mask::kFixedWords; ++b) {
                const u64 w = m.fixed_word(b);
                if (w != 0ULL) {
                    h = hzobrist_mix64(h ^ (w + static_cast<u64>(b) * HASH_GOLDEN_64));
                }
            }
        }
    }
    if (m.has_tail()) [[unlikely]] {
        const u32 wc = m.word_count();
        for (u32 b = Mask::kFixedWords; b < wc; ++b) {
            const u64 w = m.word(b);
            if (w != 0ULL) {
                h = hzobrist_mix64(h ^ (w + static_cast<u64>(b) * HASH_GOLDEN_64));
            }
        }
    }
    return h;
}

static const void* s_lastGlobalOutputPtr = nullptr;
static u32 s_lastGlobalToken = 0;
static u32 s_planVictimToggle = 0;

inline void copyPlanBuffers(
    RenderPass* dstPasses,
    RenderTarget* dstTargets,
    BlurKernel* dstKernels,
    effect::FxCall* dstStageFx,
    BloomOp* dstBloomOps,
    const RenderPass* srcPasses,
    const RenderTarget* srcTargets,
    const BlurKernel* srcKernels,
    const effect::FxCall* srcStageFx,
    const BloomOp* srcBloomOps,
    u32 passCount,
    u32 kernelCount,
    u32 stageFxCount,
    u32 bloomOpCount,
    u32 width,
    u32 height,
    bool hasPostProcessing,
    bool sameOutputObj,
    u8& lastTargetsFull
) noexcept {
    std::memcpy(dstPasses, srcPasses, passCount * sizeof(RenderPass));
    dstPasses[passCount].kind = RuntimePassKind::Sentinel;
    if (hasPostProcessing) {
        std::memcpy(dstTargets, srcTargets, RUNTIME_RENDER_TARGET_COUNT * sizeof(RenderTarget));
        lastTargetsFull = 1u;
    } else {
        dstTargets[0] = {width, height};
        dstTargets[1] = {width, height};
        if (__builtin_expect(lastTargetsFull != 0u || !sameOutputObj, 0)) {
            std::memset(dstTargets + 2, 0, (RUNTIME_RENDER_TARGET_COUNT - 2u) * sizeof(RenderTarget));
            lastTargetsFull = 0u;
        }
    }
    if (kernelCount > 0u) {
        std::memcpy(dstKernels, srcKernels, kernelCount * sizeof(BlurKernel));
    }
    if (stageFxCount > 0u) {
        std::memcpy(dstStageFx, srcStageFx, stageFxCount * sizeof(effect::FxCall));
    }
    if (bloomOpCount > 0u) {
        std::memcpy(dstBloomOps, srcBloomOps, bloomOpCount * sizeof(BloomOp));
    }
}

// Stockfish By-Type Grouped Uniform Dispatch — SINGLE canonical math path (Play == Seek 100%, patches FxCall/BloomOp directly!)
// Bucket layout: [0]=Flicker | [1]=Zoom | [2]=Shake | [3]=Shader/External | [4]=BloomPyramid
template <typename Mask = DefaultSlotMask>
inline void dispatchUniformJobs(
    const UniformJob* jobs,
    const MultiArray<u16, 5>& counts,
    Frame<Mask>& output,
    const FxComp* items
) noexcept {
    const double timeMs = output.timeMs;
    effect::FxCall* __restrict const fxCalls = output.stageFxCalls.data();
    BloomOp* __restrict const bloomOps = output.bloomOps.data();
    const FrameItem* __restrict const frameItems = output.items.data();
    const UniformJob* job = jobs;

    // 0. Flicker -> FxCall::p0
    if (const u32 n = counts[0]; n > 0u) {
        const UniformJob* const end = job + n;
        do {
            const float v = frameItems[job->itemIdx].effectIntensity;
            const UniformJob* const rEnd = job + job->sameRunLen;
            do {
                fxCalls[job->passIdx].p0 = v;
            } while (++job < rEnd);
        } while (job < end);
    }

    // 1. Zoom -> FxCall::{p0=scale, p1=rotDeg}
    if (const u32 n = counts[1]; n > 0u) {
        const UniformJob* const end = job + n;
        do {
            const FrameItem& item = frameItems[job->itemIdx];
            const float sc = item.effectScale;
            const float rt = item.effectRotation;
            const UniformJob* const rEnd = job + job->sameRunLen;
            do {
                effect::FxCall& c = fxCalls[job->passIdx];
                c.p0 = sc;
                c.p1 = rt;
            } while (++job < rEnd);
        } while (job < end);
    }

    // 2. Shake -> FxCall::{p0=scaleBoost, p1=rotDeg, extra0=dx, extra1=dy}
    if (const u32 n = counts[2]; n > 0u) {
        const UniformJob* const end = job + n;
        do {
            const FxComp& meta = items[job->slot];
            const float elapsedF = static_cast<float>(timeMs - meta.startMs);
            ShakeVal cachedShake;
            if ((job->flags & UNIFORM_JOB_FLAG_HAS_FADE) != 0u) {
                shake_evaluate_preboost_inline<true>(
                    meta.effectSpeed, meta.effectAmplitude, meta.effectTilt, meta.effectFade,
                    elapsedF, meta.endMs - meta.startMs, job->preParam0, cachedShake);
            } else {
                shake_evaluate_preboost_inline<false>(
                    meta.effectSpeed, meta.effectAmplitude, meta.effectTilt, 0.0f,
                    elapsedF, meta.endMs - meta.startMs, job->preParam0, cachedShake);
            }
            const UniformJob* const rEnd = job + job->sameRunLen;
            do {
                effect::FxCall& c = fxCalls[job->passIdx];
                c.p0     = cachedShake.scaleBoost;
                c.p1     = cachedShake.rotDeg;
                c.extra0 = cachedShake.dx;
                c.extra1 = cachedShake.dy;
            } while (++job < rEnd);
        } while (job < end);
    }

    // 3. Shader / External -> FxCall::{timeSec, env} (algebraWord/schemaId/blockRegOff/p0..p3 already pre-baked!)
    if (const u32 n = counts[3]; n > 0u) {
        const UniformJob* const end = job + n;
        do {
            const FxComp& meta = items[job->slot];
            const double localMs = timeMs - meta.startMs;
            const float cachedSec = static_cast<float>(localMs * MS_TO_SEC_F64);
            float cachedFade = 1.0f;
            if ((job->flags & UNIFORM_JOB_FLAG_HAS_FADE) != 0u) {
                cachedFade = meta.bakedFadeEnvelope.evaluate_f64(
                    localMs, meta.endMs - timeMs, meta.effectFade);
            }
            const UniformJob* const rEnd = job + job->sameRunLen;
            do {
                effect::FxCall& c = fxCalls[job->passIdx];
                c.timeSec = cachedSec;
                c.env     = cachedFade;
            } while (++job < rEnd);
        } while (job < end);
    }

    // 4. BloomPyramid -> BloomOp::fadeEnv (100% identical formula across Build / PlanTT / Same-Frame!)
    if (const u32 n = counts[4]; n > 0u) {
        const UniformJob* const end = job + n;
        do {
            const FxComp& meta = items[job->slot];
            const float cachedOut = meta.bakedFadeEnvelope.evaluate_f64(
                timeMs - meta.startMs, meta.endMs - timeMs, meta.effectFade);
            const UniformJob* const rEnd = job + job->sameRunLen;
            do {
                bloomOps[job->passIdx].fadeEnv = cachedOut;
            } while (++job < rEnd);
        } while (job < end);
    }
}

struct DynFxFrameMemo {
    const FxComp* lastFlicker = nullptr;
    const FxComp* lastZoom = nullptr;
    float flickerIntensity = 0.0f;
    u64 flickerQInt = 0ULL;
    float zoomScale = 1.0f;
    float zoomRot = 0.0f;
    u64 zoomQPack = 0ULL;
    float lastTimeOnlyElapsedF = -1.0f;
    u64 lastQTimeShifted = 0ULL;
};

inline u64 evaluate_dynamic_fx_item(
    const FxComp &item,
    FrameItem &active,
    double timeMs,
    float elapsedF,
    const AudioMap &script,
    bool hasScript,
    const BassMeta &bm,
    const float *bassLevels,
    const u16 *bassHits,
    DynFxFrameMemo &memo
) noexcept {
    assert(item.bakedEffectFlags != 0u);

    if (!item.effectBassSource()) {
        if (item.effect == EffectKind::Flicker) {
            if (memo.lastFlicker &&
                memo.lastFlicker->startMs == item.startMs &&
                memo.lastFlicker->effectSpeed == item.effectSpeed &&
                memo.lastFlicker->effectBrightness == item.effectBrightness &&
                memo.lastFlicker->effectBase == item.effectBase &&
                memo.lastFlicker->effectSquare() == item.effectSquare())
            {
                active.effectIntensity = memo.flickerIntensity;
                if (item.bakedEffectHashMask == FX_HASH_MASK_FLICKER) {
                    return hzobrist_mix64(memo.flickerQInt ^ item.bakedEffectHashSeed);
                }
            } else {
                active.effectIntensity = item.effectSquare()
                    ? flicker_evaluate_periodic_inline<true>(item.effectSpeed, item.effectBrightness, item.effectBase, timeMs - item.startMs)
                    : flicker_evaluate_periodic_inline<false>(item.effectSpeed, item.effectBrightness, item.effectBase, timeMs - item.startMs);
                memo.lastFlicker = &item;
                memo.flickerIntensity = active.effectIntensity;
                if (item.bakedEffectHashMask == FX_HASH_MASK_FLICKER) {
                    const u64 qInt = static_cast<u64>(static_cast<u16>(hzobrist_quantize_midtread(active.effectIntensity, FX_QUANT_INTENSITY)));
                    memo.flickerQInt = qInt;
                    return hzobrist_mix64(qInt ^ item.bakedEffectHashSeed);
                }
            }
        } else if (item.effect == EffectKind::Zoom) {
            if (memo.lastZoom &&
                memo.lastZoom->startMs == item.startMs &&
                memo.lastZoom->effectSpeed == item.effectSpeed &&
                memo.lastZoom->effectAmplitude == item.effectAmplitude &&
                memo.lastZoom->effectPhase == item.effectPhase &&
                memo.lastZoom->effectTilt == item.effectTilt &&
                memo.lastZoom->effectMirror() == item.effectMirror())
            {
                active.effectScale = memo.zoomScale;
                active.effectRotation = memo.zoomRot;
                if (item.bakedEffectHashMask == FX_HASH_MASK_ZOOM) {
                    return hzobrist_mix64(memo.zoomQPack ^ item.bakedEffectHashSeed);
                }
            } else {
                ZoomVal zRes; // KHONG CO {}
                if (item.effectMirror()) {
                    zoom_evaluate_periodic_inline<true>(
                        item.effectSpeed, item.effectAmplitude, item.effectPhase, item.effectTilt, elapsedF, zRes);
                } else {
                    zoom_evaluate_periodic_inline<false>(
                        item.effectSpeed, item.effectAmplitude, item.effectPhase, item.effectTilt, elapsedF, zRes);
                }
                active.effectScale = zRes.scale;
                active.effectRotation = zRes.rotateDeg;
                memo.lastZoom = &item;
                memo.zoomScale = zRes.scale;
                memo.zoomRot = zRes.rotateDeg;
                if (item.bakedEffectHashMask == FX_HASH_MASK_ZOOM) {
                    const u64 qScale = static_cast<u64>(static_cast<u16>(hzobrist_quantize_midtread(active.effectScale, FX_QUANT_SCALE)));
                    const u64 qRot   = static_cast<u64>(hzobrist_pack_rot16(active.effectRotation));
                    const u64 qPack  = (qScale << 16) | (qRot << 32);
                    memo.zoomQPack = qPack;
                    return hzobrist_mix64(qPack ^ item.bakedEffectHashSeed);
                }
            }
        }
    } else {
        float level = 0.0f;
        u32 hit = 0;
        if (hasScript) {
            level = script.sample_level(timeMs);
            hit = script.sample_hit_index(timeMs);
        } else if (bm.count && bassLevels && bassHits) {
            const double hopMs = SEC_TO_MS_F64 * bm.hop;
            const double maxBassMs = static_cast<double>(bm.count) * hopMs;
            const double effTimeMs = (maxBassMs > 0.0 && timeMs >= maxBassMs) ? std::fmod(timeMs, maxBassMs) : timeMs;
            const double samplePosition = effTimeMs / hopMs;
            const u32 posInt = static_cast<u32>(samplePosition);
            const u32 bounded = posInt % bm.count;
            const u32 nextSample = (bounded + 1) - bm.count * static_cast<u32>(bounded + 1 >= bm.count);
            const float fraction = static_cast<float>(samplePosition - static_cast<double>(posInt));
            const float first = bassLevels[bm.offset + bounded];
            const float second = bassLevels[bm.offset + nextSample];
            level = first + (second - first) * fraction;
            const u32 loopCount = (maxBassMs > 0.0) ? static_cast<u32>(timeMs / maxBassMs) : 0;
            hit = loopCount * bassHits[bm.offset + bm.count - 1] + bassHits[bm.offset + bounded];
        }
        if (item.effect == EffectKind::Flicker) {
            active.effectIntensity = std::max(0.0f, item.effectBase + item.effectBrightness * level);
        } else if (item.effect == EffectKind::Zoom) {
            active.effectScale = item.effectBase + std::max(0.0f, 1.0f + item.effectAmplitude - item.effectBase) * level;
            active.effectRotation = item.effectTilt * level * AudioMap::rotation_sign(hit);
        }
    }

    switch (item.bakedEffectHashMask) {
        case FX_HASH_MASK_NONE:
            return 0ULL;
        case FX_HASH_MASK_STATIC_BLOOM:
            return item.bakedEffectHashSeed;
        case FX_HASH_MASK_TIME_ONLY: {
            if (elapsedF != memo.lastTimeOnlyElapsedF) {
                memo.lastTimeOnlyElapsedF = elapsedF;
                const u32 qTime32 = static_cast<u32>(hzobrist_quantize_midtread(elapsedF, FX_QUANT_TIME));
                memo.lastQTimeShifted =
                    (static_cast<u64>(qTime32 & INVALID_U16) << 48) ^
                    (static_cast<u64>(qTime32 >> 16) * ZOBRIST_MUL_D);
            }
            return hzobrist_mix64(memo.lastQTimeShifted ^ item.bakedEffectHashSeed);
        }
        case FX_HASH_MASK_FLICKER: {
            const u64 qInt = static_cast<u64>(static_cast<u16>(hzobrist_quantize_midtread(active.effectIntensity, FX_QUANT_INTENSITY)));
            return hzobrist_mix64(qInt ^ item.bakedEffectHashSeed);
        }
        case FX_HASH_MASK_ZOOM: {
            const u64 qScale = static_cast<u64>(static_cast<u16>(hzobrist_quantize_midtread(active.effectScale, FX_QUANT_SCALE)));
            const u64 qRot   = static_cast<u64>(hzobrist_pack_rot16(active.effectRotation));
            return hzobrist_mix64(((qScale << 16) | (qRot << 32)) ^ item.bakedEffectHashSeed);
        }
        default: {
            const u64 qInt   = static_cast<u64>(static_cast<u16>(hzobrist_quantize_midtread(active.effectIntensity, FX_QUANT_INTENSITY)));
            const u64 qScale = static_cast<u64>(static_cast<u16>(hzobrist_quantize_midtread(active.effectScale, FX_QUANT_SCALE)));
            const u64 qRot   = static_cast<u64>(hzobrist_pack_rot16(active.effectRotation));
            const u32 qTime32 = static_cast<u32>(hzobrist_quantize_midtread(elapsedF * item.bakedTimeHashScale, FX_QUANT_TIME));
            const u64 qTime  = static_cast<u64>(qTime32 & INVALID_U16);
            const u64 fxPack = qInt | (qScale << 16) | (qRot << 32) | (qTime << 48) ^
                               (static_cast<u64>(qTime32 >> 16) * ZOBRIST_MUL_D);
            return hzobrist_mix64(fxPack ^ item.bakedEffectHashSeed);
        }
    }
}
} // namespace

template <typename Mask>
void Timeline<Mask>::begin_slot_stage(double stageWidth, double stageHeight, double durationMs) noexcept {
    stagedStageW_ = stageWidth;
    stagedStageH_ = stageHeight;
    stagedDurationMs_ = durationMs;
    stagedHasExtFx_ = 0u;
    if constexpr (std::is_same_v<Mask, DefaultSlotMask>) {
        effect_catalog::global_effect_arena().clear();
        effect_registry::EffectRegistry::instance().clear_missing();
    }
}

template <typename Mask>
RuntimeLoadStatus Timeline<Mask>::stage_slot_fx(
    u32 slot, MediaType type, double startMs, double endMs, i32 zIndex, u32 resourceId,
    const project::JsonReader& json, u32 itemStart, u32 itemEnd,
    const char* filterCStr,
    bool isStandaloneEffect,
    i32 orderKey,
    bool hasOrderKey
) noexcept {
    if constexpr (!Mask::kIsDynamic) {
        if (slot >= Mask::BITS) return RUNTIME_LOAD_RECORD_CAPACITY_EXCEEDED;
    } else {
        if (slot >= static_cast<u32>(ROOT_SLOT_SENTINEL)) return RUNTIME_LOAD_RECORD_CAPACITY_EXCEEDED;
        ensure_slot_capacity(slot + 1u);
    }
    FxComp& it = stagedItems_[slot];
    it = {};
    it.startMs = startMs;
    it.endMs = endMs;
    it.resourceId = resourceId;
    it.type = static_cast<u32>(type);
    it.zIndex = zIndex;
    it.active = 1u;
    it.set_fx_flag(FX_FLAG_STANDALONE_EFFECT, isStandaloneEffect);
    stagedOrderKeys_[slot] = hasOrderKey ? orderKey : zIndex;

    GpuFxEntry extFx{};
    if (!parseSlotPostFxConfig(json, itemStart, itemEnd, type, filterCStr, it, extFx)) {
        it = {};
        return RUNTIME_LOAD_UNSUPPORTED_FEATURE;
    }
    if (it.effect == EffectKind::External) [[unlikely]] {
        ensure_staged_ext_fx_capacity(slot + 1u);
        stagedExtFxMeta_[slot] = extFx;
        stagedHasExtFx_ = 1u;
    }
    bakeSlotPostFxMetadata(slot, it, extFx);
    return RUNTIME_LOAD_OK;
}

template <typename Mask>
RuntimeLoadStatus Timeline<Mask>::commit_staged_slots(
    u32 count, RuntimeLoadStatus pendingError
) noexcept {
    if (pendingError != RUNTIME_LOAD_OK) {
        return pendingError;
    }
    if constexpr (!Mask::kIsDynamic) {
        if (count > Mask::BITS) count = static_cast<u32>(Mask::BITS);
    } else {
        if (count > static_cast<u32>(ROOT_SLOT_SENTINEL)) count = static_cast<u32>(ROOT_SLOT_SENTINEL);
        ensure_slot_capacity(count > 0u ? count : static_cast<u32>(Mask::BITS));
    }

    byTypeBB_.clear();
    fusibleSlotsBB_.clear();
    postFxSlotsBB_.clear();
    dynamicFxSlotsBB_.clear();
    extFxSlotsBB_.clear();
    bassUsed_ = 0;

    if (stagedHasExtFx_ != 0u) [[unlikely]] {
        ensure_ext_fx_capacity(count > 0u ? count : 1u);
    }

    for (u32 slot = 0; slot < count; ++slot) {
        items_[slot] = stagedItems_[slot];
        slotOrderKeys_[slot] = stagedOrderKeys_[slot];
        if (stagedHasExtFx_ != 0u && items_[slot].effect == EffectKind::External) [[unlikely]] {
            extFxMeta_[slot] = stagedExtFxMeta_[slot];
            extFxSlotsBB_.set_bit(slot);
        }
        bassMeta_[slot].count = 0u;
        bassMeta_[slot].offset = 0u;
        bassMeta_[slot].hop = 0.0;
        zOrderedSlots_[slot] = static_cast<SlotIdx>(slot);
        const FxComp& it = items_[slot];
        if (!it.is_standalone_effect()) {
            const MediaType mType = make_media_type(it.type);
            byTypeBB_[static_cast<usize>(mType)].set_bit(slot);
        }
        const u8 fcFlags = fx_contract(it.effect).flags;
        if (fcFlags & fxc::HAS_FX) {
            postFxSlotsBB_.set_bit(slot);
        }
        if (fcFlags & fxc::FUSIBLE) {
            fusibleSlotsBB_.set_bit(slot);
        }
        if (it.bakedEffectFlags != 0u &&
            ((fcFlags & fxc::BASS_AUDIO) ||
             it.effectBassSource() ||
             (it.bakedEffectHashMask != FX_HASH_MASK_NONE &&
              it.bakedEffectHashMask != FX_HASH_MASK_STATIC_BLOOM))) {
            dynamicFxSlotsBB_.set_bit(slot);
        }
    }
    const u32 capSlots = slot_capacity();
    for (u32 slot = count; slot < capSlots; ++slot) {
        items_[slot].effect = EffectKind::None;
        items_[slot].bakedEffectFlags = 0u;
        items_[slot].bakedEffectHashMask = FX_HASH_MASK_NONE;
        bassMeta_[slot].count = 0u;
    }

    // Sắp xếp zOrderedSlots theo slotOrderKeys_ tăng dần (hòa giữ slot nhỏ trước) & nướng nghịch đảo slotToZRank_ tại Cold Path
    for (u32 i = 1; i < count; ++i) {
        const SlotIdx curSlot = zOrderedSlots_[i];
        const i32 curZ = slotOrderKeys_[curSlot];
        u32 j = i;
        while (j > 0 && slotOrderKeys_[zOrderedSlots_[j - 1]] > curZ) {
            zOrderedSlots_[j] = zOrderedSlots_[j - 1];
            --j;
        }
        zOrderedSlots_[j] = curSlot;
    }
    for (u32 i = 0; i < count; ++i) {
        slotToZRank_[zOrderedSlots_[i]] = static_cast<SlotIdx>(i);
    }

    itemCount_ = count;
    durationMs_ = stagedDurationMs_;
    currentTimeMs_ = 0.0;
    // Bất biến Edit-Time: stageWidth_ > 0 && stageHeight_ > 0 LUÔN đúng!
    stageWidth_  = (std::isfinite(stagedStageW_) && stagedStageW_ > 0.0) ? stagedStageW_ : DEFAULT_STAGE_WIDTH;
    stageHeight_ = (std::isfinite(stagedStageH_) && stagedStageH_ > 0.0) ? stagedStageH_ : DEFAULT_STAGE_HEIGHT;
    lastStructKey_ = 0;
    cachedPassCount_ = 0;
    cachedKernelCount_ = 0;
    cachedStageFxCount_ = 0;
    cachedBloomOpCount_ = 0;
    cachedStageAuxMask_ = 0ULL;
    cachedPassKindMask_.clear();
    cachedHasPostProcessing_ = 0;
    lastOutputToken_ = 0;
    activePlanTTIdx_ = INVALID_U32;
    activeUniformJobs_ = nullptr;
    activeDynFxJobs_ = nullptr;
    activeItemStartMs_ = nullptr;
    dynFxJobCount_ = 0u;
    dynBucketCounts_.fill(0u);
    uniBucketCounts_.fill(0u);
    regimeMapEpoch_ = 0u;
    lastTargetsFull_ = 1u;
    cachedItemCount_ = 0;
    lastEvalEpoch_ = 0;
    cachedMomentEligible_ = 0u;
    cachedStaticFxZobrist_ = 0ULL;
    cachedActiveDynFxBB_.clear();
    momentStartMs_ = 1.0;
    momentEndMs_ = -1.0;
    lastRenderedTimeMs_ = -1.0;
    lastExtRegGen_ = effect_registry::EffectRegistry::instance().generation();
    planEpoch_ = nextPlanEpoch();

    publish_effect_regime_table();
    return RUNTIME_LOAD_OK;
}

template <typename Mask>
void Timeline<Mask>::publish_effect_regime_table() const noexcept {
    // Pha 1 Live Edit-Layer Composite Effect RegimeTable (Sweep-Line + Radix-64 Group)
    if constexpr (std::is_same_v<Mask, DefaultSlotMask>) {
        auto& regRcu = effect::regime_rcu();
        auto& tbl = regRcu.staging();
        tbl.reset();
        const u32 w = static_cast<u32>(stageWidth_ > 0.0 ? stageWidth_ : 1920.0);
        const u32 h = static_cast<u32>(stageHeight_ > 0.0 ? stageHeight_ : 1080.0);
        const u32 count = itemCount_;
        for (u32 z = 0u; z < count; ++z) {
            const u32 slot = zOrderedSlots_[z];
            const FxComp& it = items_[slot];
            if (it.effect == EffectKind::None || it.endMs <= it.startMs) continue;
            effect::FxSpan sp{};
            sp.startMs = static_cast<TimePoint>(it.startMs);
            sp.endMs   = static_cast<TimePoint>(it.endMs);
            sp.slot    = slot;
            sp.zRank   = z;
            sp.baseCall.slot = slot;
            sp.baseCall.env  = 1.0f;
            if (it.effect == EffectKind::Zoom) {
                sp.baseCall.algebraWord = effect_algebra::kKernelAlgebraWords[effect_algebra::KERNEL_ORD_AFFINE_2D];
                sp.baseCall.effectHash  = effect_catalog::fnv1a_lower("zoom");
                sp.baseCall.p0 = max(0.05f, 1.0f + it.effectAmplitude);
                sp.baseCall.p1 = it.effectTilt;
                sp.baseCall.p2 = 1.0f;
                sp.baseCall.flags = 3u;
            } else if (it.effect == EffectKind::Shake) {
                sp.baseCall.algebraWord = effect_algebra::kKernelAlgebraWords[effect_algebra::KERNEL_ORD_AFFINE_2D];
                sp.baseCall.effectHash  = effect_catalog::fnv1a_lower("shake");
                sp.baseCall.p0 = 1.0f;
                sp.baseCall.p1 = it.effectTilt;
                sp.baseCall.extra0 = it.effectAmplitude;
                sp.baseCall.extra1 = it.effectAmplitude;
                sp.baseCall.flags = 0u;
            } else if (it.effect == EffectKind::Flicker) {
                sp.baseCall.algebraWord = effect_algebra::kKernelAlgebraWords[effect_algebra::KERNEL_ORD_AFFINE_COL];
                sp.baseCall.effectHash  = effect_catalog::fnv1a_lower("flicker");
                sp.baseCall.p0 = max(0.01f, it.effectBase + it.effectAmplitude);
            } else if (it.effect == EffectKind::External) {
                if (extFxSlotsBB_.test_bit(slot) && slot < extFxMeta_.capacity()) {
                    const GpuFxEntry& ext = extFxMeta_[slot];
                    if (ext.schemaId != 0u) {
                        sp.baseCall.algebraWord     = ext.algebraWord;
                        sp.baseCall.effectHash      = ext.effectHash;
                        sp.baseCall.schemaId        = ext.schemaId;
                        sp.baseCall.instanceSlot    = ext.instanceSlot;
                        sp.baseCall.blockRegOff     = ext.blockRegOff;
                        sp.baseCall.blockFloatCount = ext.blockFloatCount;
                    }
                }
            } else {
                const u8 ord = static_cast<u8>(it.effect);
                sp.baseCall.algebraWord = effect_algebra::fx_word(ord);
                sp.baseCall.effectHash  = static_cast<u32>(ord) * 2654435761u;
                sp.baseCall.p0 = it.effectIntensity;
                sp.baseCall.p1 = it.effectSpeed;
                sp.baseCall.p2 = it.effectRadius;
                sp.baseCall.p3 = it.effectBase;
            }
            if (sp.baseCall.algebraWord != 0ULL) {
                tbl.add_span(z, sp);
            }
        }
        tbl.rebuild_sweep(w, h);
        regRcu.publish();
    }
}

template <typename Mask>
[[gnu::noinline]] void Timeline<Mask>::rebind_external_fx_meta() const noexcept {
    auto& reg = effect_registry::EffectRegistry::instance();
    lastExtRegGen_ = reg.generation();
    if (!extFxSlotsBB_.any() || !extFxMeta_.data()) return;

    auto& arena = effect_catalog::global_effect_arena();
    const u32 cap = extFxMeta_.capacity();
    bool anyChanged = false;
    // Pure Set-Theoretic Bitboard iteration: touches ONLY External FX slots via ctz (0 AoS scan!)
    extFxSlotsBB_.for_each_active([&](u32 slot) noexcept {
        if (slot >= cap) return;
        FxComp& it = items_[slot];
        GpuFxEntry& ext = extFxMeta_[slot];
        if (ext.effectHash == 0u) return;
        const u16 sid = reg.find_by_hash(ext.effectHash);
        const auto* sc = (sid != 0u) ? reg.get_schema(sid) : nullptr;
        const bool hasGlslCode = sc && (sc->glslFnLen > 0u || sc->graphId != 0u ||
            ((sc->flags & effect_registry::SCHEMA_FLAG_MULTI_PASS) != 0u && sc->passCount > 0u));
        if (!hasGlslCode || sc->algebraWord == 0ULL) return;
        if (ext.schemaId == sid && ext.sourceHash == sc->sourceHash && ext.algebraWord == sc->algebraWord) return;

        u16 instSlot = ext.instanceSlot;
        if (instSlot == 0xFFFFu || ext.schemaId != sid) {
            instSlot = arena.instantiate_from_schema(sid);
        }
        u32 blockRegOff = 0u;
        u16 blockFloatCount = 0u;
        if (instSlot != 0xFFFFu) {
            const auto& fxItem = arena.item(instSlot);
            blockRegOff     = fxItem.roff();
            blockFloatCount = fxItem.floats();
        }
        const u64 abi = effect_algebra::abi_bits(sc->algebraWord);
        const u8 stageOrd = (abi == effect_algebra::ABI_UV) ? 0u
                          : ((abi & effect_algebra::ABI_GEOM) ? 3u
                          : ((abi & effect_algebra::ABI_SAMPLE) ? 1u : 2u));
        ext = GpuFxEntry{
            sc->algebraWord,
            ext.effectHash,
            blockRegOff,
            sid,
            instSlot,
            blockFloatCount,
            stageOrd,
            0u,
            sc->sourceHash,
            static_cast<u32>(sc->tapeVec4Count) |
                (static_cast<u32>(sc->gateRegIdx) << 8u) |
                (static_cast<u32>(sc->boundedRegIdx) << 16u) |
                (static_cast<u32>(sc->flags) << 24u)
        };
        bakeSlotPostFxMetadata(slot, it, ext);
        anyChanged = true;
    });
    if (anyChanged) {
        planEpoch_ = nextPlanEpoch();
        lastEvalEpoch_ = 0u;
        lastOutputToken_ = 0u;
        regimeMapEpoch_ = 0u;
        activePlanTTIdx_ = INVALID_U32;
        momentStartMs_ = 1.0;
        momentEndMs_ = -1.0;
        publish_effect_regime_table();
    }
}

template <typename Mask>
bool Timeline<Mask>::setBassEnvelopeChunk(
    u32 slot, double hop, u32 totalCount, u32 offset,
    u32 count, const float* interleaved
) {
    if (slot >= itemCount_ || !interleaved ||
        !std::isfinite(hop) || hop <= 0.0 ||
        totalCount == 0 ||
        offset > totalCount || count > totalCount - offset)
        return false;
    const FxComp& item = items_[slot];
    BassMeta& meta = bassMeta_[slot];
    if (!item.effectBassSource() || !(fx_contract(item.effect).flags & fxc::BASS_AUDIO))
        return false;
    if (meta.count == 0) {
        const u32 needed = bassUsed_ + totalCount;
        if (needed > bassCap_) {
            u32 newCap = (bassCap_ == 0u) ? 4096u : bassCap_;
            while (newCap < needed) newCap *= 2u;
            AlignedPtr<float[]> nextLvl = make_unique_aligned_uninit<float[]>(newCap);
            AlignedPtr<u16[]> nextHit = make_unique_aligned_uninit<u16[]>(newCap);
            if (!nextLvl || !nextHit) return false;
            if (bassUsed_ > 0u && bassLevels_ && bassHits_) {
                std::memcpy(nextLvl.get(), bassLevels_.get(), static_cast<usize>(bassUsed_) * sizeof(float));
                std::memcpy(nextHit.get(), bassHits_.get(), static_cast<usize>(bassUsed_) * sizeof(u16));
            }
            bassLevels_ = std::move(nextLvl);
            bassHits_ = std::move(nextHit);
            bassCap_ = newCap;
        }
        meta.offset = bassUsed_;
        meta.count = totalCount;
        meta.hop = hop;
        bassUsed_ += totalCount;
    } else if (meta.count != totalCount || meta.hop != hop) {
        return false;
    }
    for (u32 index = 0; index < count; ++index) {
        const float level = interleaved[index * 2];
        const float hit = interleaved[index * 2 + 1];
        if (!std::isfinite(level) || !std::isfinite(hit)) return false;
        const u32 sample = meta.offset + offset + index;
        bassLevels_[sample] = std::clamp(level, 0.0f, 1.0f);
        bassHits_[sample] = static_cast<u16>(std::clamp(hit, 0.0f, U16_MAX_F32));
    }
    return true;
}

template <typename Mask>
bool Timeline<Mask>::evaluate_from_position(
    const Position<Mask>* pos, double timeMs, Frame<Mask>& output
) const {
    if (!std::isfinite(timeMs) || timeMs < 0.0)
        return false;
    output.resetHeader(timeMs);
    if (itemCount_ == 0) return true;
    output.ensure_slot_capacity(slot_capacity());

    const bool usePosMask = (pos != nullptr) && (pos->time() == static_cast<TimePoint>(timeMs));
    if (usePosMask && pos->active_items().empty()) {
        return true;
    }

    const AudioMap &script = *stockcut::get_active_music_script();
    const bool hasScript = (script.totalSamples > 0u);
    DynFxFrameMemo fxMemo;

    const auto emitSlot = [&](u32 slot) noexcept {
        const FxComp &item = items_[slot];
        const u32 outIdx = output.itemCount++;
        output.slotMap[slot] = static_cast<SlotIdx>(outIdx);
        output.activeMask.set_bit(slot);
        FrameItem &active = output.items[outIdx];
        const float elapsedF = static_cast<float>(timeMs - item.startMs);

        active.effectIntensity = (item.effect == EffectKind::Flicker) ? item.effectBase : item.effectIntensity;
        active.effectScale = 1.0f;
        active.effectRotation = 0.0f;
        active.effectShiftX = 0.0f;
        active.effectShiftY = 0.0f;
        active.elapsedMsF = elapsedF;
        active.slot = slot;
        active.zIndex = item.zIndex;

        if (item.bakedEffectFlags == 0u) return;

        output.effectDynamicZobrist ^= evaluate_dynamic_fx_item(
            item, active, timeMs, elapsedF, script, hasScript,
            bassMeta_[slot], bassLevels_.get(), bassHits_.get(), fxMemo);

        output.activeEffectCount += static_cast<u16>((item.bakedEffectFlags & RUNTIME_ITEM_FX_FLAG_HAS_EFFECT) != 0u);
        output.hasZoomTiltBass |= static_cast<u8>(item.bakedEffectFlags & FX_FLAG_MASK_HEADER);
        output.hasBassReactiveItem |= static_cast<u8>((item.bakedEffectFlags & RUNTIME_ITEM_FX_FLAG_BASS_REACTIVE) != 0u);
    };

    if (usePosMask) {
        // Zero-copy reference + sparse-aware O(active) Z-rank bitboard traversal
        const Mask& posActiveMask = pos->active_items();
        const u32 activeCnt = posActiveMask.popcount();
        if ((activeCnt << 2u) < itemCount_) {
            Mask activeRankMask;
            posActiveMask.for_each_active([&](u32 s) noexcept {
                assert(s < itemCount_);
                activeRankMask.set_bit(slotToZRank_[s]);
            });
            activeRankMask.for_each_active([&](u32 rank) noexcept {
                emitSlot(zOrderedSlots_[rank]);
            });
        } else {
            for (u32 rank = 0; rank < itemCount_; ++rank) {
                const u32 slot = zOrderedSlots_[rank];
                if (posActiveMask.test_bit(slot)) emitSlot(slot);
            }
        }
    } else {
        for (u32 rank = 0; rank < itemCount_; ++rank) {
            const u32 slot = zOrderedSlots_[rank];
            const FxComp &item = items_[slot];
            if (timeMs >= item.startMs && timeMs < item.endMs) emitSlot(slot);
        }
    }

    output.activeFusibleEffectsBB = output.activeMask & fusibleSlotsBB_;
    for (usize t = 0; t < MEDIA_TYPE_NB; ++t) {
        const Mask& tBB = byTypeBB_[t];
        const u64 summary = tBB.any() ? (output.activeMask & tBB).summary() : 0ULL;
        output.byTypeMap.set_direct(static_cast<MediaType>(t), summary);
    }
    return true;
}

template <typename Mask>
bool Timeline<Mask>::evaluate(double timeMs, Frame<Mask>& output) const {
    return evaluate_from_position(nullptr, timeMs, output);
}

template <typename Mask>
template <bool NeedFrameItems>
u64 Timeline<Mask>::execute_dyn_fx_jobs(
    const DynFxJob* jobs, const MultiArray<u16, 4>& counts, u8 allZeroStartMs,
    u64 staticFxZobrist, double timeMs, Frame<Mask>& output
) const noexcept {
    assert(jobs != nullptr);
    u64 dynZ = staticFxZobrist;
    FrameItem* const outItems = output.items.data();
    const FxComp* const items = items_.data();
    const DynFxJob* job = jobs;

    // 0. FlickerPeriodic (0 switch, 0 call_indirect, counted sameRunLen 4-way scalar ILP unroll -> 0 flag checks!)
    if (const u32 n = counts[0]; n > 0u) {
        const DynFxJob* const end = job + n;
        while (job < end) {
            if constexpr (NeedFrameItems) { assert(job->itemIdx == output.slotMap[job->slot]); }
            const u32 run = job->sameRunLen;
            const FxComp& item = items[job->slot];
            const float cachedInt = ((job->flags & DYN_FX_FLAG_VARIANT) != 0u)
                ? flicker_evaluate_periodic_inline<true>(
                    item.effectSpeed, item.effectBrightness, item.effectBase, timeMs - item.startMs)
                : flicker_evaluate_periodic_inline<false>(
                    item.effectSpeed, item.effectBrightness, item.effectBase, timeMs - item.startMs);
            const u64 cachedQInt = static_cast<u64>(static_cast<u16>(
                hzobrist_quantize_midtread(cachedInt, FX_QUANT_INTENSITY)));
            const DynFxJob* const rEnd = job + run;
            u64 z0 = 0ULL, z1 = 0ULL, z2 = 0ULL, z3 = 0ULL;
            for (; job + 4 <= rEnd; job += 4) {
                outItems[job[0].itemIdx].effectIntensity = cachedInt;
                outItems[job[1].itemIdx].effectIntensity = cachedInt;
                outItems[job[2].itemIdx].effectIntensity = cachedInt;
                outItems[job[3].itemIdx].effectIntensity = cachedInt;
                z0 ^= hzobrist_mix64(cachedQInt ^ job[0].hashSeed);
                z1 ^= hzobrist_mix64(cachedQInt ^ job[1].hashSeed);
                z2 ^= hzobrist_mix64(cachedQInt ^ job[2].hashSeed);
                z3 ^= hzobrist_mix64(cachedQInt ^ job[3].hashSeed);
            }
            dynZ ^= (z0 ^ z1) ^ (z2 ^ z3);
            for (; job < rEnd; ++job) {
                outItems[job->itemIdx].effectIntensity = cachedInt;
                dynZ ^= hzobrist_mix64(cachedQInt ^ job->hashSeed);
            }
        }
    }

    // 1. ZoomPeriodic (0 switch, 0 call_indirect, counted sameRunLen 4-way scalar ILP unroll -> 0 flag checks!)
    if (const u32 n = counts[1]; n > 0u) {
        const DynFxJob* const end = job + n;
        while (job < end) {
            if constexpr (NeedFrameItems) { assert(job->itemIdx == output.slotMap[job->slot]); }
            const u32 run = job->sameRunLen;
            const FxComp& item = items[job->slot];
            const float zElapsed = static_cast<float>(timeMs - item.startMs);
            ZoomVal zRes;
            if ((job->flags & DYN_FX_FLAG_VARIANT) != 0u) {
                zoom_evaluate_periodic_inline<true>(
                    item.effectSpeed, item.effectAmplitude, item.effectPhase, item.effectTilt,
                    zElapsed, zRes);
            } else {
                zoom_evaluate_periodic_inline<false>(
                    item.effectSpeed, item.effectAmplitude, item.effectPhase, item.effectTilt,
                    zElapsed, zRes);
            }
            const float cachedScale = zRes.scale;
            const float cachedRot = zRes.rotateDeg;
            const u64 qScale = static_cast<u64>(static_cast<u16>(
                hzobrist_quantize_midtread(cachedScale, FX_QUANT_SCALE)));
            const u64 qRot = static_cast<u64>(hzobrist_pack_rot16(cachedRot));
            const u64 cachedQPack = (qScale << 16) | (qRot << 32);
            const DynFxJob* const rEnd = job + run;
            u64 z0 = 0ULL, z1 = 0ULL, z2 = 0ULL, z3 = 0ULL;
            for (; job + 4 <= rEnd; job += 4) {
                outItems[job[0].itemIdx].effectScale = cachedScale;
                outItems[job[0].itemIdx].effectRotation = cachedRot;
                outItems[job[1].itemIdx].effectScale = cachedScale;
                outItems[job[1].itemIdx].effectRotation = cachedRot;
                outItems[job[2].itemIdx].effectScale = cachedScale;
                outItems[job[2].itemIdx].effectRotation = cachedRot;
                outItems[job[3].itemIdx].effectScale = cachedScale;
                outItems[job[3].itemIdx].effectRotation = cachedRot;
                z0 ^= hzobrist_mix64(cachedQPack ^ job[0].hashSeed);
                z1 ^= hzobrist_mix64(cachedQPack ^ job[1].hashSeed);
                z2 ^= hzobrist_mix64(cachedQPack ^ job[2].hashSeed);
                z3 ^= hzobrist_mix64(cachedQPack ^ job[3].hashSeed);
            }
            dynZ ^= (z0 ^ z1) ^ (z2 ^ z3);
            for (; job < rEnd; ++job) {
                FrameItem& active = outItems[job->itemIdx];
                active.effectScale = cachedScale;
                active.effectRotation = cachedRot;
                dynZ ^= hzobrist_mix64(cachedQPack ^ job->hashSeed);
            }
        }
    }

    // 2. TimeOnly (0 FxComp load! When allZeroStartMs != 0: 0 FrameItem load + 4-way scalar ILP unroll!)
    if (const u32 n = counts[2]; n > 0u) {
        const DynFxJob* const end = job + n;
        if (allZeroStartMs != 0u) {
            const u32 qTime32 = static_cast<u32>(
                hzobrist_quantize_midtread(static_cast<float>(timeMs), FX_QUANT_TIME));
            const u64 qTimeShifted =
                (static_cast<u64>(qTime32 & INVALID_U16) << 48) ^
                (static_cast<u64>(qTime32 >> 16) * ZOBRIST_MUL_D);
            u64 z0 = 0ULL, z1 = 0ULL, z2 = 0ULL, z3 = 0ULL;
            for (; job + 4 <= end; job += 4) {
                z0 ^= hzobrist_mix64(qTimeShifted ^ job[0].hashSeed);
                z1 ^= hzobrist_mix64(qTimeShifted ^ job[1].hashSeed);
                z2 ^= hzobrist_mix64(qTimeShifted ^ job[2].hashSeed);
                z3 ^= hzobrist_mix64(qTimeShifted ^ job[3].hashSeed);
            }
            dynZ ^= (z0 ^ z1) ^ (z2 ^ z3);
            for (; job < end; ++job) {
                dynZ ^= hzobrist_mix64(qTimeShifted ^ job->hashSeed);
            }
        } else {
            while (job < end) {
                const u32 run = job->sameRunLen;
                const float elF = static_cast<float>(timeMs - items[job->slot].startMs);
                const u32 qTime32 = static_cast<u32>(
                    hzobrist_quantize_midtread(elF, FX_QUANT_TIME));
                const u64 qTimeShifted =
                    (static_cast<u64>(qTime32 & INVALID_U16) << 48) ^
                    (static_cast<u64>(qTime32 >> 16) * ZOBRIST_MUL_D);
                const DynFxJob* const rEnd = job + run;
                u64 z0 = 0ULL, z1 = 0ULL, z2 = 0ULL, z3 = 0ULL;
                for (; job + 4 <= rEnd; job += 4) {
                    z0 ^= hzobrist_mix64(qTimeShifted ^ job[0].hashSeed);
                    z1 ^= hzobrist_mix64(qTimeShifted ^ job[1].hashSeed);
                    z2 ^= hzobrist_mix64(qTimeShifted ^ job[2].hashSeed);
                    z3 ^= hzobrist_mix64(qTimeShifted ^ job[3].hashSeed);
                }
                dynZ ^= (z0 ^ z1) ^ (z2 ^ z3);
                for (; job < rEnd; ++job) {
                    dynZ ^= hzobrist_mix64(qTimeShifted ^ job->hashSeed);
                }
            }
        }
    }

    // 3. General (Bass-reactive / multi-field)
    if (const u32 n = counts[3]; n > 0u) {
        const AudioMap& script = *stockcut::get_active_music_script();
        const bool hasScript = (script.totalSamples > 0u);
        DynFxFrameMemo fxMemo;
        for (const DynFxJob* const end = job + n; job < end; ++job) {
            const FxComp& item = items[job->slot];
            FrameItem& active = outItems[job->itemIdx];
            active.effectIntensity = (item.effect == EffectKind::Flicker) ? item.effectBase : item.effectIntensity;
            active.effectScale = 1.0f;
            active.effectRotation = 0.0f;
            const float elF = static_cast<float>(timeMs - item.startMs);
            dynZ ^= evaluate_dynamic_fx_item(
                item, active, timeMs, elF, script, hasScript,
                bassMeta_[job->slot], bassLevels_.get(), bassHits_.get(), fxMemo);
        }
    }
    return dynZ;
}

// Stockfish template<RuntimeGen, NeedFrameItems> Interleaved Same-Frame Step:
// When NeedFrameItems == false (WebGL renderer hot path), SKIPS the entire N-item elapsedMsF loop!
template <typename Mask>
template <RuntimeGen Gen, bool NeedFrameItems>
void Timeline<Mask>::step_same_frame_T(
    double timeMs, u32 width, u32 height, Frame<Mask>& output
) const noexcept {
    (void)width;
    (void)height;
    output.timeMs = timeMs;
    if constexpr (NeedFrameItems) {
        const u32 itemCnt = cachedItemCount_;
        if (itemCnt > 0u) {
            FrameItem* __restrict const outItems = output.items.data();
            if (allZeroStartMs_ != 0u) {
                const float commonElapsedF = static_cast<float>(timeMs);
                u32 k = 0;
                for (; k + 8u <= itemCnt; k += 8u) {
                    outItems[k + 0u].elapsedMsF = commonElapsedF;
                    outItems[k + 1u].elapsedMsF = commonElapsedF;
                    outItems[k + 2u].elapsedMsF = commonElapsedF;
                    outItems[k + 3u].elapsedMsF = commonElapsedF;
                    outItems[k + 4u].elapsedMsF = commonElapsedF;
                    outItems[k + 5u].elapsedMsF = commonElapsedF;
                    outItems[k + 6u].elapsedMsF = commonElapsedF;
                    outItems[k + 7u].elapsedMsF = commonElapsedF;
                }
                for (; k < itemCnt; ++k) {
                    outItems[k].elapsedMsF = commonElapsedF;
                }
            } else {
                const double* const startMsArr = activeItemStartMs_ ? activeItemStartMs_ : cachedItemStartMs_.data();
                u32 k = 0;
#if defined(__wasm_simd128__)
                const v128_t vTime = wasm_f64x2_splat(timeMs);
                for (; k + 4u <= itemCnt; k += 4u) {
                    const v128_t f0 = wasm_f32x4_demote_f64x2_zero(wasm_f64x2_sub(vTime, wasm_v128_load(startMsArr + k)));
                    const v128_t f1 = wasm_f32x4_demote_f64x2_zero(wasm_f64x2_sub(vTime, wasm_v128_load(startMsArr + k + 2u)));
                    outItems[k + 0u].elapsedMsF = wasm_f32x4_extract_lane(f0, 0);
                    outItems[k + 1u].elapsedMsF = wasm_f32x4_extract_lane(f0, 1);
                    outItems[k + 2u].elapsedMsF = wasm_f32x4_extract_lane(f1, 0);
                    outItems[k + 3u].elapsedMsF = wasm_f32x4_extract_lane(f1, 1);
                }
#endif
                for (; k < itemCnt; ++k) {
                    outItems[k].elapsedMsF = static_cast<float>(timeMs - startMsArr[k]);
                }
            }
        }
    }

    if constexpr (Gen == RuntimeGen::DYN_FX_ONLY || Gen == RuntimeGen::FULL_DYNAMIC_FX) {
        output.effectDynamicZobrist = execute_dyn_fx_jobs<NeedFrameItems>(
            activeDynFxJobs_, dynBucketCounts_, allZeroStartMs_, cachedStaticFxZobrist_, timeMs, output);
    } else {
        output.effectDynamicZobrist = cachedStaticFxZobrist_;
    }

    if constexpr (Gen == RuntimeGen::UNIFORM_JOBS_ONLY || Gen == RuntimeGen::FULL_DYNAMIC_FX) {
        assert(activeUniformJobs_ != nullptr);
        dispatchUniformJobs(activeUniformJobs_, uniBucketCounts_, output, items_.data());
    }

    lastRenderedTimeMs_ = timeMs;
}

template <typename Mask>
template <bool FromPosition, bool NeedFrameItems>
bool Timeline<Mask>::renderFromMaskAndSource(
    const Position<Mask>* pos, double timeMs, u32 width, u32 height, Frame<Mask>& output
) const {
    if (__builtin_expect(
            extFxSlotsBB_.any() &&
            effect_registry::EffectRegistry::instance().generation() != lastExtRegGen_, 0)) {
        rebind_external_fx_meta();
    }
    if constexpr (!FromPosition) {
        if (__builtin_expect(width == 0 || height == 0, 0)) {
            return evaluate_from_position(nullptr, timeMs, output);
        }
    } else {
        assert(pos != nullptr && width > 0u && height > 0u && std::isfinite(timeMs) && timeMs >= 0.0);
    }

    bool sameOutputFrame = false;
    if constexpr (FromPosition) {
        if (__builtin_expect(
                lastEvalEpoch_ == planEpoch_ &&
                (!NeedFrameItems || lastFilledFrameItems_ != 0u) &&
                static_cast<const void*>(&output) == s_lastGlobalOutputPtr &&
                lastOutputToken_ != 0u && lastOutputToken_ == s_lastGlobalToken &&
                width == lastW_ && height == lastH_ &&
                output.passCount == cachedPassCount_ &&
                output.itemCount == cachedItemCount_ &&
                output.timeMs == lastRenderedTimeMs_ &&
                pos->time() == static_cast<TimePoint>(timeMs), 1))
        {
            sameOutputFrame =
                (pos->regime_token() == lastPosRegimeToken_) ||
                (pos->active_items() == lastActiveMask_);
        }
    }

    if (__builtin_expect(sameOutputFrame, 1)) {
        if constexpr (FromPosition) lastPosRegimeToken_ = pos->regime_token();
        switch (cachedRuntimeGen_) {
            case RuntimeGen::PURE_STATIC:
                step_same_frame_T<RuntimeGen::PURE_STATIC, NeedFrameItems>(timeMs, width, height, output);
                return true;
            case RuntimeGen::DYN_FX_ONLY:
                step_same_frame_T<RuntimeGen::DYN_FX_ONLY, NeedFrameItems>(timeMs, width, height, output);
                return true;
            case RuntimeGen::UNIFORM_JOBS_ONLY:
                step_same_frame_T<RuntimeGen::UNIFORM_JOBS_ONLY, NeedFrameItems>(timeMs, width, height, output);
                return true;
            case RuntimeGen::FULL_DYNAMIC_FX:
                step_same_frame_T<RuntimeGen::FULL_DYNAMIC_FX, NeedFrameItems>(timeMs, width, height, output);
                return true;
        }
        assert(false && "Invalid RuntimeGen");
        return true;
    }

    auto& planTT = plan_tt_table<Mask>();
    auto& planArena = plan_tt_arena();

    const auto updateMomentHorizon = [&]() noexcept {
        cachedItemCount_ = output.itemCount;
        lastRenderedTimeMs_ = timeMs;
        if (uniformPassCount_ == 0u && dynFxJobCount_ == 0u) {
            double lo = 0.0;
            double hi = 1e15;
            output.activeMask.for_each_active([&](u32 slot) {
                assert(slot < itemCount_);
                const FxComp& it = items_[slot];
                if (static_cast<double>(it.startMs) > lo) lo = static_cast<double>(it.startMs);
                if (static_cast<double>(it.endMs) < hi) hi = static_cast<double>(it.endMs);
            });
            (Mask::below(itemCount_) - output.activeMask).for_each_active([&](u32 slot) {
                const FxComp& it = items_[slot];
                if (static_cast<double>(it.endMs) <= timeMs && static_cast<double>(it.endMs) > lo) {
                    lo = static_cast<double>(it.endMs);
                }
                if (static_cast<double>(it.startMs) > timeMs && static_cast<double>(it.startMs) < hi) {
                    hi = static_cast<double>(it.startMs);
                }
            });
            momentStartMs_ = (lo < hi) ? lo : 1.0;
            momentEndMs_   = (lo < hi) ? hi : -1.0;
        } else {
            momentStartMs_ = 1.0;
            momentEndMs_   = -1.0;
        }
    };

    const auto bindRegimeToPlanTT = [&](u32 rId, u32 posEpoch, u32 ttIdx) noexcept {
        if (rId >= REGIME_MAP_CAP) return;
        if (regimeMapEpoch_ != planEpoch_ ||
            regimeMapPosEpoch_ != posEpoch ||
            regimeMapW_ != width ||
            regimeMapH_ != height)
        {
            regimeToPlanTT_.fill(INVALID_U16);
            regimeMapEpoch_    = planEpoch_;
            regimeMapPosEpoch_ = posEpoch;
            regimeMapW_        = width;
            regimeMapH_        = height;
        }
        regimeToPlanTT_[rId] = static_cast<u16>(ttIdx);
    };

    const auto restorePlanTTWay = [&](u32 ttIdx, PlanTTEntry<Mask>& way, const Mask& posActive, u64 posRegimeToken) noexcept {
        assert(way.payloadOff != INVALID_U32);
        const u8* const pBase = planArena.ptr(way.payloadOff);
        const bool sameOutputObj =
            (static_cast<const void*>(&output) == s_lastGlobalOutputPtr &&
             lastOutputToken_ != 0u && lastOutputToken_ == s_lastGlobalToken);
        if (!sameOutputObj) [[unlikely]] {
            output.ensure_slot_capacity(slot_capacity());
        }
        output.ensure_pass_capacity(way.passCount + 1u);
        if (way.stageFxCount > 0u) output.ensure_stage_fx_capacity(way.stageFxCount);
        if (way.bloomOpCount > 0u) output.ensure_bloom_op_capacity(way.bloomOpCount);
        output.timeMs = timeMs;
        output.itemCount = way.itemCount;
        output.activeEffectCount = way.activeEffectCount;
        output.stageFxCount = way.stageFxCount;
        output.bloomOpCount = way.bloomOpCount;
        output.stageAuxMask = way.stageAuxMask;
        output.hasZoomTiltBass = way.hasZoomTiltBass | way.hasPostProcessing;
        output.hasBassReactiveItem = way.hasBassReactiveItem;
        output.activeMask = posActive;
        output.activeFusibleEffectsBB = way.activeFusibleEffectsBB;
        output.passCount = way.passCount;
        output.kernelCount = way.kernelCount;
        output.passKindMask = way.passKindMask;
        for (usize t = 0; t < MEDIA_TYPE_NB; ++t) {
            output.byTypeMap.set_direct(static_cast<MediaType>(t), way.byTypeSummary[t]);
        }
        // Zero-FxComp restore from compact contiguous arena slice (SKIP FrameItem[]/slotMap[] when !NeedFrameItems!)
        const u32 itemCnt = way.itemCount;
        if constexpr (NeedFrameItems) {
            if (itemCnt > 0u) {
                FrameItem* const outItems = output.items.data();
                std::memcpy(outItems, way.base_items(pBase), static_cast<usize>(itemCnt) * sizeof(FrameItem));
                const auto* const slotsArr = way.active_slots(pBase);
                if (way.allZeroStartMs != 0u) {
                    const float commonElapsedF = static_cast<float>(timeMs);
                    for (u32 k = 0; k < itemCnt; ++k) {
                        output.slotMap[slotsArr[k]] = static_cast<SlotIdx>(k);
                        outItems[k].elapsedMsF = commonElapsedF;
                    }
                } else {
                    const double* const startMsArr = way.item_start_ms(pBase);
                    u32 k = 0;
#if defined(__wasm_simd128__)
                    const v128_t vTime = wasm_f64x2_splat(timeMs);
                    for (; k + 4u <= itemCnt; k += 4u) {
                        output.slotMap[slotsArr[k + 0u]] = static_cast<SlotIdx>(k + 0u);
                        output.slotMap[slotsArr[k + 1u]] = static_cast<SlotIdx>(k + 1u);
                        output.slotMap[slotsArr[k + 2u]] = static_cast<SlotIdx>(k + 2u);
                        output.slotMap[slotsArr[k + 3u]] = static_cast<SlotIdx>(k + 3u);
                        const v128_t f0 = wasm_f32x4_demote_f64x2_zero(wasm_f64x2_sub(vTime, wasm_v128_load(startMsArr + k)));
                        const v128_t f1 = wasm_f32x4_demote_f64x2_zero(wasm_f64x2_sub(vTime, wasm_v128_load(startMsArr + k + 2u)));
                        outItems[k + 0u].elapsedMsF = wasm_f32x4_extract_lane(f0, 0);
                        outItems[k + 1u].elapsedMsF = wasm_f32x4_extract_lane(f0, 1);
                        outItems[k + 2u].elapsedMsF = wasm_f32x4_extract_lane(f1, 0);
                        outItems[k + 3u].elapsedMsF = wasm_f32x4_extract_lane(f1, 1);
                    }
#endif
                    for (; k < itemCnt; ++k) {
                        output.slotMap[slotsArr[k]] = static_cast<SlotIdx>(k);
                        outItems[k].elapsedMsF = static_cast<float>(timeMs - startMsArr[k]);
                    }
                }
            }
        }
        const DynFxJob* const wayDynFx = way.dyn_fx_jobs(pBase);
        const UniformJob* const wayUniJobs = way.uniform_passes(pBase);
        output.effectDynamicZobrist = (way.dynFxJobCount > 0u)
            ? execute_dyn_fx_jobs<NeedFrameItems>(
                wayDynFx, way.dynBucketCounts, way.allZeroStartMs,
                way.staticFxZobrist, timeMs, output)
            : way.staticFxZobrist;
        copyPlanBuffers(
            output.passes.data(), output.targets.data(), output.kernels.data(),
            output.stageFxCalls.data(), output.bloomOps.data(),
            way.passes_ptr(pBase), way.targets_ptr(pBase), way.kernels_ptr(pBase),
            way.stage_fx_ptr(pBase), way.bloom_ops_ptr(pBase),
            way.passCount, way.kernelCount, way.stageFxCount, way.bloomOpCount,
            width, height, way.hasPostProcessing != 0u, sameOutputObj, lastTargetsFull_);
        if (way.uniformPassCount > 0u) {
            dispatchUniformJobs(wayUniJobs, way.uniBucketCounts, output, items_.data());
        }
        lastActiveMask_ = posActive;
        lastPosRegimeToken_ = posRegimeToken;
        lastW_ = width;
        lastH_ = height;
        cachedPassCount_ = way.passCount;
        cachedKernelCount_ = way.kernelCount;
        cachedStageFxCount_ = way.stageFxCount;
        cachedBloomOpCount_ = way.bloomOpCount;
        cachedStageAuxMask_ = way.stageAuxMask;
        cachedPassKindMask_ = way.passKindMask;
        cachedHasPostProcessing_ = way.hasPostProcessing;
        uniformPassCount_ = way.uniformPassCount;
        dynFxJobCount_ = way.dynFxJobCount;
        dynBucketCounts_ = way.dynBucketCounts;
        uniBucketCounts_ = way.uniBucketCounts;
        cachedRuntimeGen_ = way.runtimeGen;
        activePlanTTIdx_ = ttIdx;
        activeUniformJobs_ = wayUniJobs;
        activeDynFxJobs_ = wayDynFx;
        activeItemStartMs_ = (way.allZeroStartMs != 0u) ? nullptr : way.item_start_ms(pBase);
        cachedItemCount_ = itemCnt;
        lastRenderedTimeMs_ = timeMs;
        lastEvalEpoch_ = planEpoch_;
        lastFilledFrameItems_ = NeedFrameItems ? 1u : 0u;
        cachedStaticFxZobrist_ = way.staticFxZobrist;
        allZeroStartMs_ = way.allZeroStartMs;
        cachedMomentEligible_ = (way.runtimeGen == RuntimeGen::PURE_STATIC) ? 1u : 0u;
        lastOutputToken_ = ++s_lastGlobalToken;
        s_lastGlobalOutputPtr = static_cast<const void*>(&output);
        if (cachedMomentEligible_ != 0u) {
            if (timeMs >= way.momentStartMs && timeMs < way.momentEndMs) {
                momentStartMs_ = way.momentStartMs;
                momentEndMs_ = way.momentEndMs;
            } else {
                updateMomentHorizon();
                way.momentStartMs = momentStartMs_;
                way.momentEndMs = momentEndMs_;
            }
        } else {
            momentStartMs_ = 1.0;
            momentEndMs_ = -1.0;
        }
    };

    const float widthF = static_cast<float>(width);
    const float heightF = static_cast<float>(height);

    if constexpr (FromPosition) {
        if (__builtin_expect(pos->time() == static_cast<TimePoint>(timeMs), 1)) {
            const u32 rId = pos->current_regime_id();
            const u32 posEpoch = pos->configuration_epoch();
            // O(1) Direct-Indexed regimeId -> PlanTT hit (0 hash, 0 2-way probe, 0 Mask cmp!)
            if (__builtin_expect(
                    regimeMapEpoch_ == planEpoch_ &&
                    regimeMapPosEpoch_ == posEpoch &&
                    regimeMapW_ == width &&
                    regimeMapH_ == height &&
                    rId < REGIME_MAP_CAP, 1))
            {
                const u16 mappedIdx = regimeToPlanTT_[rId];
                if (__builtin_expect(mappedIdx != INVALID_U16, 1)) {
                    auto& way = planTT[mappedIdx];
                    if (__builtin_expect(
                            way.epoch == planEpoch_ &&
                            way.posEpoch == posEpoch &&
                            way.width == width &&
                            way.height == height &&
                            (way.regimeId == rId || way.activeMask == pos->active_items()), 1))
                    {
                        restorePlanTTWay(mappedIdx, way, pos->active_items(), pos->regime_token());
                        return true;
                    }
                }
            }

            const Mask& posActive = pos->active_items();
            const u64 activeHash = pos->current_regime().activeHash;
            const u64 planHash = hzobrist_mix64(
                activeHash ^
                (static_cast<u64>(width) << 32) ^
                static_cast<u64>(height) ^
                (static_cast<u64>(planEpoch_) * HASH_GOLDEN_64));
            const u32 setBase = (static_cast<u32>(planHash ^ (planHash >> 32)) & (PLAN_TT_SETS - 1)) * PLAN_TT_WAYS;
            for (u32 w = 0; w < PLAN_TT_WAYS; ++w) {
                const u32 ttIdx = setBase + w;
                auto& way = planTT[ttIdx];
                if (way.epoch == planEpoch_ &&
                    way.activeMask == posActive &&
                    way.width == width &&
                    way.height == height)
                {
                    if (way.regimeId == INVALID_U32) {
                        way.regimeId = rId;
                        way.posEpoch = posEpoch;
                    }
                    bindRegimeToPlanTT(rId, posEpoch, ttIdx);
                    restorePlanTTWay(ttIdx, way, posActive, pos->regime_token());
                    return true;
                }
            }
        }
    }

    if constexpr (FromPosition) {
        if (!evaluate_from_position(pos, timeMs, output)) return false;
    } else {
        if (!evaluate_from_position(nullptr, timeMs, output)) return false;
    }

    const auto clusterJobs = [](auto* base, u32 count, u8 sameFlag, auto&& eq) noexcept {
        constexpr u32 kMaxRun = (sizeof(base[0].sameRunLen) == 1u) ? 255u : 65535u;
        for (u32 i = 0; i < count; ) {
            u32 groupEnd = i + 1u;
            for (u32 k = groupEnd; k < count && (groupEnd - i) < kMaxRun; ++k) {
                if (eq(base[i], base[k])) {
                    if (k != groupEnd) std::swap(base[groupEnd], base[k]);
                    base[groupEnd].flags |= sameFlag;
                    ++groupEnd;
                }
            }
            base[i].sameRunLen = static_cast<decltype(base[i].sameRunLen)>(groupEnd - i);
            i = groupEnd;
        }
    };

    const auto populateEvalCache = [&]() noexcept {
        cachedItemCount_ = output.itemCount;
        lastRenderedTimeMs_ = timeMs;
        lastEvalEpoch_ = planEpoch_;
        cachedActiveDynFxBB_ = output.activeMask & dynamicFxSlotsBB_;
        bool allZero = true;
        for (u32 k = 0; k < output.itemCount; ++k) {
            const double sMs = items_[output.items[k].slot].startMs;
            cachedItemStartMs_[k] = sMs;
            if (sMs != 0.0) allZero = false;
        }
        allZeroStartMs_ = allZero ? 1u : 0u;
        activeItemStartMs_ = cachedItemStartMs_.data();

        // Stockfish By-Type Grouped DynFxJob builder (2-pass zero-alloc counting sort + SAME_AS_PREV clustering)
        dynBucketCounts_.fill(0u);
        const u32 maxFxJobs = slot_capacity();
        u32 totalDyn = 0u;
        const auto classifyDynSlot = [&](u32 slot, u8& outFlags) noexcept -> DynFxKind {
            const FxComp& it = items_[slot];
            outFlags = 0u;
            if (!it.effectBassSource()) {
                const FxContract& fc = fx_contract(it.effect);
                if (it.bakedEffectHashMask == fc.nonBassMask &&
                    fc.nonBassDyn != static_cast<u8>(DynFxKind::General)) {
                    if (fc.route == FxRoute::Flicker)    outFlags = it.effectSquare() ? DYN_FX_FLAG_VARIANT : 0u;
                    else if (fc.route == FxRoute::Zoom)  outFlags = it.effectMirror() ? DYN_FX_FLAG_VARIANT : 0u;
                    return static_cast<DynFxKind>(fc.nonBassDyn);
                }
            }
            return DynFxKind::General;
        };

        cachedActiveDynFxBB_.for_each_active([&](u32 slot) noexcept {
            if (totalDyn >= maxFxJobs) return;
            u8 dummyFlags = 0u;
            const u32 b = static_cast<u32>(classifyDynSlot(slot, dummyFlags));
            ++dynBucketCounts_[b];
            ++totalDyn;
        });

        MultiArray<u32, 4> dOff;
        dOff[0] = 0u;
        dOff[1] = dynBucketCounts_[0];
        dOff[2] = dOff[1] + dynBucketCounts_[1];
        dOff[3] = dOff[2] + dynBucketCounts_[2];

        u32 writtenDyn = 0u;
        cachedActiveDynFxBB_.for_each_active([&](u32 slot) noexcept {
            if (writtenDyn >= totalDyn) return;
            u8 flags = 0u;
            const DynFxKind kind = classifyDynSlot(slot, flags);
            const u32 b = static_cast<u32>(kind);
            dynFxJobs_[dOff[b]++] = {
                items_[slot].bakedEffectHashSeed,
                static_cast<u16>(output.slotMap[slot]),
                static_cast<u16>(slot),
                kind,
                flags,
                1u
            };
            ++writtenDyn;
        });

        // Cluster identical-param jobs inside each typed bucket -> DYN_FX_FLAG_SAME_AS_PREV (0 FxComp load!)
        const u32 b0Off = 0u;
        const u32 b1Off = dynBucketCounts_[0];
        const u32 b2Off = b1Off + dynBucketCounts_[1];
        if (dynBucketCounts_[0] > 1u) {
            clusterJobs(dynFxJobs_.data() + b0Off, dynBucketCounts_[0], DYN_FX_FLAG_SAME_AS_PREV,
                [&](const DynFxJob& a, const DynFxJob& b) noexcept {
                    const FxComp& ma = items_[a.slot];
                    const FxComp& mb = items_[b.slot];
                    return ma.startMs == mb.startMs &&
                           ma.effectSpeed == mb.effectSpeed &&
                           ma.effectBrightness == mb.effectBrightness &&
                           ma.effectBase == mb.effectBase &&
                           (a.flags & DYN_FX_FLAG_VARIANT) == (b.flags & DYN_FX_FLAG_VARIANT);
                });
        }
        if (dynBucketCounts_[1] > 1u) {
            clusterJobs(dynFxJobs_.data() + b1Off, dynBucketCounts_[1], DYN_FX_FLAG_SAME_AS_PREV,
                [&](const DynFxJob& a, const DynFxJob& b) noexcept {
                    const FxComp& ma = items_[a.slot];
                    const FxComp& mb = items_[b.slot];
                    return ma.startMs == mb.startMs &&
                           ma.effectSpeed == mb.effectSpeed &&
                           ma.effectAmplitude == mb.effectAmplitude &&
                           ma.effectPhase == mb.effectPhase &&
                           ma.effectTilt == mb.effectTilt &&
                           (a.flags & DYN_FX_FLAG_VARIANT) == (b.flags & DYN_FX_FLAG_VARIANT);
                });
        }
        if (!allZero && dynBucketCounts_[2] > 1u) {
            clusterJobs(dynFxJobs_.data() + b2Off, dynBucketCounts_[2], DYN_FX_FLAG_SAME_AS_PREV,
                [&](const DynFxJob& a, const DynFxJob& b) noexcept {
                    return items_[a.slot].startMs == items_[b.slot].startMs;
                });
        }

        dynFxJobCount_ = totalDyn;
        activeDynFxJobs_ = dynFxJobs_.data();
        cachedRuntimeGen_ = static_cast<RuntimeGen>(
            (dynFxJobCount_ > 0u ? 1u : 0u) | (uniformPassCount_ > 0u ? 2u : 0u));

        u64 staticZ = 0ULL;
        const Mask staticCand = output.activeMask - cachedActiveDynFxBB_;
        staticCand.for_each_active([&](u32 s) noexcept {
            const FxComp& it = items_[s];
            if (it.bakedEffectFlags != 0u && it.bakedEffectHashMask == FX_HASH_MASK_STATIC_BLOOM) {
                staticZ ^= it.bakedEffectHashSeed;
            }
        });
        cachedStaticFxZobrist_ = staticZ;
        cachedMomentEligible_ = (cachedRuntimeGen_ == RuntimeGen::PURE_STATIC) ? 1u : 0u;
    };

    if (lastEvalEpoch_ == planEpoch_ && output.activeMask == lastActiveMask_ && width == lastW_ && height == lastH_) {
        output.passCount = cachedPassCount_;
        output.kernelCount = cachedKernelCount_;
        output.stageFxCount = cachedStageFxCount_;
        output.bloomOpCount = cachedBloomOpCount_;
        output.stageAuxMask = cachedStageAuxMask_;
        output.passKindMask = cachedPassKindMask_;
        output.hasZoomTiltBass |= cachedHasPostProcessing_;
        if constexpr (FromPosition) lastPosRegimeToken_ = pos->regime_token();
        if (!(static_cast<const void*>(&output) == s_lastGlobalOutputPtr && lastOutputToken_ != 0 && lastOutputToken_ == s_lastGlobalToken)) {
            output.ensure_pass_capacity(cachedPassCount_ + 1u);
            if (cachedStageFxCount_ > 0u) output.ensure_stage_fx_capacity(cachedStageFxCount_);
            if (cachedBloomOpCount_ > 0u) output.ensure_bloom_op_capacity(cachedBloomOpCount_);
            if (activePlanTTIdx_ < PLAN_TT_TOTAL) {
                const auto& way = planTT[activePlanTTIdx_];
                const u8* const pBase = planArena.ptr(way.payloadOff);
                copyPlanBuffers(
                    output.passes.data(), output.targets.data(), output.kernels.data(),
                    output.stageFxCalls.data(), output.bloomOps.data(),
                    way.passes_ptr(pBase), way.targets_ptr(pBase), way.kernels_ptr(pBase),
                    way.stage_fx_ptr(pBase), way.bloom_ops_ptr(pBase),
                    cachedPassCount_, cachedKernelCount_, cachedStageFxCount_, cachedBloomOpCount_,
                    width, height, cachedHasPostProcessing_ != 0u, false, lastTargetsFull_);
            } else {
                copyPlanBuffers(
                    output.passes.data(), output.targets.data(), output.kernels.data(),
                    output.stageFxCalls.data(), output.bloomOps.data(),
                    cachedPasses_.data(), cachedTargets_.data(), cachedKernels_.data(),
                    cachedStageFxCalls_.data(), cachedBloomOps_.data(),
                    cachedPassCount_, cachedKernelCount_, cachedStageFxCount_, cachedBloomOpCount_,
                    width, height, cachedHasPostProcessing_ != 0u, false, lastTargetsFull_);
            }
            lastOutputToken_ = ++s_lastGlobalToken;
            s_lastGlobalOutputPtr = static_cast<const void*>(&output);
        } else if (cachedPassCount_ > 0u) {
            // evaluate_from_position() -> resetHeader() unconditionally clobbered passes[0].kind = Sentinel
            output.passes[0].kind = (activePlanTTIdx_ < PLAN_TT_TOTAL)
                ? planTT[activePlanTTIdx_].passes_ptr(planArena.ptr(planTT[activePlanTTIdx_].payloadOff))[0].kind
                : cachedPasses_[0].kind;
        }
        if (uniformPassCount_ > 0) {
            assert(activeUniformJobs_ != nullptr);
            dispatchUniformJobs(activeUniformJobs_, uniBucketCounts_, output, items_.data());
        }
        populateEvalCache();
        if (cachedMomentEligible_ != 0u) {
            if (!(momentStartMs_ < momentEndMs_)) updateMomentHorizon();
        } else {
            momentStartMs_ = 1.0;
            momentEndMs_ = -1.0;
        }
        return true;
    }

    const u64 activeHash = hash_slot_mask(output.activeMask);
    const u64 planHash = hzobrist_mix64(
        activeHash ^
        (static_cast<u64>(width) << 32) ^
        static_cast<u64>(height) ^
        (static_cast<u64>(planEpoch_) * HASH_GOLDEN_64));
    const u32 setBase = (static_cast<u32>(planHash ^ (planHash >> 32)) & (PLAN_TT_SETS - 1)) * PLAN_TT_WAYS;
    for (u32 w = 0; w < PLAN_TT_WAYS; ++w) {
        const u32 ttIdx = setBase + w;
        auto& way = planTT[ttIdx];
        if (way.epoch == planEpoch_ &&
            way.activeMask == output.activeMask &&
            way.width == width &&
            way.height == height)
        {
            const u8* const pBase = planArena.ptr(way.payloadOff);
            const bool sameOutputObj =
                (static_cast<const void*>(&output) == s_lastGlobalOutputPtr &&
                 lastOutputToken_ != 0u && lastOutputToken_ == s_lastGlobalToken);
            lastActiveMask_ = output.activeMask;
            lastW_ = width;
            lastH_ = height;
            cachedPassCount_ = way.passCount;
            cachedKernelCount_ = way.kernelCount;
            cachedStageFxCount_ = way.stageFxCount;
            cachedBloomOpCount_ = way.bloomOpCount;
            cachedStageAuxMask_ = way.stageAuxMask;
            cachedPassKindMask_ = way.passKindMask;
            cachedHasPostProcessing_ = way.hasPostProcessing;
            uniformPassCount_ = way.uniformPassCount;
            uniBucketCounts_ = way.uniBucketCounts;
            activePlanTTIdx_ = ttIdx;
            const UniformJob* const wayUniJobs = way.uniform_passes(pBase);
            activeUniformJobs_ = wayUniJobs;
            output.passCount = way.passCount;
            output.kernelCount = way.kernelCount;
            output.stageFxCount = way.stageFxCount;
            output.bloomOpCount = way.bloomOpCount;
            output.stageAuxMask = way.stageAuxMask;
            output.passKindMask = way.passKindMask;
            output.hasZoomTiltBass |= way.hasPostProcessing;
            output.ensure_pass_capacity(way.passCount + 1u);
            if (way.stageFxCount > 0u) output.ensure_stage_fx_capacity(way.stageFxCount);
            if (way.bloomOpCount > 0u) output.ensure_bloom_op_capacity(way.bloomOpCount);
            copyPlanBuffers(
                output.passes.data(), output.targets.data(), output.kernels.data(),
                output.stageFxCalls.data(), output.bloomOps.data(),
                way.passes_ptr(pBase), way.targets_ptr(pBase), way.kernels_ptr(pBase),
                way.stage_fx_ptr(pBase), way.bloom_ops_ptr(pBase),
                way.passCount, way.kernelCount, way.stageFxCount, way.bloomOpCount,
                width, height, way.hasPostProcessing != 0u, sameOutputObj, lastTargetsFull_);
            if (way.uniformPassCount > 0) {
                dispatchUniformJobs(wayUniJobs, way.uniBucketCounts, output, items_.data());
            }
            lastOutputToken_ = ++s_lastGlobalToken;
            s_lastGlobalOutputPtr = static_cast<const void*>(&output);
            populateEvalCache();
            if (cachedMomentEligible_ != 0u) {
                if (timeMs >= way.momentStartMs && timeMs < way.momentEndMs) {
                    momentStartMs_ = way.momentStartMs;
                    momentEndMs_ = way.momentEndMs;
                } else {
                    updateMomentHorizon();
                    way.momentStartMs = momentStartMs_;
                    way.momentEndMs = momentEndMs_;
                }
            } else {
                momentStartMs_ = 1.0;
                momentEndMs_ = -1.0;
            }
            return true;
        }
    }

    const u8 evalZoomTiltBass = output.hasZoomTiltBass;
    if (!buildRenderPlan(output, items_.data(), slot_capacity(), extFxMeta_.data(), extFxMeta_.capacity(), stageWidth_, stageHeight_, width, height))
        return false;

    cachedPassCount_ = 0;
    uniformPassCount_ = 0;
    uniBucketCounts_.fill(0u);
    if (output.stageFxCount > 0u || output.bloomOpCount > 0u) {
        const auto fxRouteBucket = [&](EffectKind k) noexcept -> u32 {
            switch (fx_contract(k).route) {
                case FxRoute::Flicker: return 0u;
                case FxRoute::Zoom:    return 1u;
                case FxRoute::Shake:   return 2u;
                case FxRoute::Shader:  return 3u;
                default:               return 5u;
            }
        };
        const u32 maxUniformJobs = slot_capacity();
        u32 totalUni = 0u;
        for (u32 fi = 0u; fi < output.stageFxCount && totalUni < maxUniformJobs; ++fi) {
            const u32 b = fxRouteBucket(items_[output.stageFxCalls[fi].slot].effect);
            if (b < 4u) {
                ++uniBucketCounts_[b];
                ++totalUni;
            }
        }
        if (output.bloomOpCount > 0u) {
            for (u32 p = 0u; p < output.passCount && totalUni < maxUniformJobs; ++p) {
                const RenderPass& pass = output.passes[p];
                if (pass.kind == RuntimePassKind::BloomPyramid && items_[pass.slot].effectFade > 0.0f) {
                    ++uniBucketCounts_[4];
                    ++totalUni;
                }
            }
        }
        MultiArray<u32, 5> uOff;
        uOff[0] = 0u;
        uOff[1] = uniBucketCounts_[0];
        uOff[2] = uOff[1] + uniBucketCounts_[1];
        uOff[3] = uOff[2] + uniBucketCounts_[2];
        uOff[4] = uOff[3] + uniBucketCounts_[3];

        u32 writtenUni = 0u;
        for (u32 fi = 0u; fi < output.stageFxCount && writtenUni < totalUni; ++fi) {
            const u32 slot = output.stageFxCalls[fi].slot;
            const FxComp& it = items_[slot];
            const u32 b = fxRouteBucket(it.effect);
            if (b < 4u) {
                const u8 jFlags = (b == 2u)
                    ? ((it.effectFade > OPACITY_EPSILON) ? UNIFORM_JOB_FLAG_HAS_FADE : 0u)
                    : ((it.effectFade > 0.0f) ? UNIFORM_JOB_FLAG_HAS_FADE : 0u);
                float pre0 = 0.0f;
                float pre1 = 0.0f;
                if (b == 2u) {
                    pre0 = shake_scale_boost_inline(it.effectAmplitude, it.effectTilt, widthF, heightF);
                } else if (b == 3u) {
                    pre0 = it.bakedPassParam1;
                    pre1 = it.effectIntensity;
                }
                uniformPasses_[uOff[b]++] = {
                    static_cast<u16>(fi),
                    static_cast<u16>(output.slotMap[slot]),
                    static_cast<u16>(slot),
                    1u,
                    jFlags,
                    pre0,
                    pre1
                };
                ++writtenUni;
            }
        }
        if (output.bloomOpCount > 0u) {
            for (u32 p = 0u; p < output.passCount && writtenUni < totalUni; ++p) {
                const RenderPass& pass = output.passes[p];
                if (pass.kind == RuntimePassKind::BloomPyramid && items_[pass.slot].effectFade > 0.0f) {
                    const u32 slot = pass.slot;
                    uniformPasses_[uOff[4]++] = {
                        static_cast<u16>(bloom_pass_op_idx(pass.kernelIndex)),
                        static_cast<u16>(output.slotMap[slot]),
                        static_cast<u16>(slot),
                        1u,
                        UNIFORM_JOB_FLAG_HAS_FADE,
                        0.0f,
                        0.0f
                    };
                    ++writtenUni;
                }
            }
        }
        uniformPassCount_ = totalUni;

        // Cluster identical-param UniformJobs across ALL 5 buckets -> counted sameRunLen (0 FrameItem miss & 0 branch!)
        const u32 u1Off = uniBucketCounts_[0];
        const u32 u2Off = u1Off + uniBucketCounts_[1];
        const u32 u3Off = u2Off + uniBucketCounts_[2];
        const u32 u4Off = u3Off + uniBucketCounts_[3];
        if (uniBucketCounts_[0] > 1u) {
            clusterJobs(uniformPasses_.data(), uniBucketCounts_[0], UNIFORM_JOB_FLAG_SAME_AS_PREV,
                [&](const UniformJob& a, const UniformJob& b) noexcept {
                    const FxComp& ma = items_[a.slot];
                    const FxComp& mb = items_[b.slot];
                    return !ma.effectBassSource() && !mb.effectBassSource() &&
                           ma.effect == mb.effect &&
                           ma.startMs == mb.startMs &&
                           ma.effectSpeed == mb.effectSpeed &&
                           ma.effectBrightness == mb.effectBrightness &&
                           ma.effectBase == mb.effectBase &&
                           ma.effectIntensity == mb.effectIntensity &&
                           ma.effectSquare() == mb.effectSquare();
                });
        }
        if (uniBucketCounts_[1] > 1u) {
            clusterJobs(uniformPasses_.data() + u1Off, uniBucketCounts_[1], UNIFORM_JOB_FLAG_SAME_AS_PREV,
                [&](const UniformJob& a, const UniformJob& b) noexcept {
                    const FxComp& ma = items_[a.slot];
                    const FxComp& mb = items_[b.slot];
                    return !ma.effectBassSource() && !mb.effectBassSource() &&
                           ma.effect == mb.effect &&
                           ma.startMs == mb.startMs &&
                           ma.effectSpeed == mb.effectSpeed &&
                           ma.effectAmplitude == mb.effectAmplitude &&
                           ma.effectPhase == mb.effectPhase &&
                           ma.effectTilt == mb.effectTilt &&
                           ma.effectMirror() == mb.effectMirror();
                });
        }
        if (uniBucketCounts_[2] > 1u) {
            clusterJobs(uniformPasses_.data() + u2Off, uniBucketCounts_[2], UNIFORM_JOB_FLAG_SAME_AS_PREV,
                [&](const UniformJob& a, const UniformJob& b) noexcept {
                    const FxComp& ma = items_[a.slot];
                    const FxComp& mb = items_[b.slot];
                    return ma.startMs == mb.startMs &&
                           ma.endMs == mb.endMs &&
                           ma.effectSpeed == mb.effectSpeed &&
                           ma.effectAmplitude == mb.effectAmplitude &&
                           ma.effectTilt == mb.effectTilt &&
                           ma.effectFade == mb.effectFade &&
                           (a.flags & UNIFORM_JOB_FLAG_HAS_FADE) == (b.flags & UNIFORM_JOB_FLAG_HAS_FADE);
                });
        }
        if (uniBucketCounts_[3] > 1u) {
            clusterJobs(uniformPasses_.data() + u3Off, uniBucketCounts_[3], UNIFORM_JOB_FLAG_SAME_AS_PREV,
                [&](const UniformJob& a, const UniformJob& b) noexcept {
                    const FxComp& ma = items_[a.slot];
                    const FxComp& mb = items_[b.slot];
                    return ma.startMs == mb.startMs &&
                           ma.endMs == mb.endMs &&
                           ma.effectFade == mb.effectFade &&
                           ma.bakedPassParam1 == mb.bakedPassParam1 &&
                           ma.effectIntensity == mb.effectIntensity;
                });
        }
        if (uniBucketCounts_[4] > 1u) {
            clusterJobs(uniformPasses_.data() + u4Off, uniBucketCounts_[4], UNIFORM_JOB_FLAG_SAME_AS_PREV,
                [&](const UniformJob& a, const UniformJob& b) noexcept {
                    const FxComp& ma = items_[a.slot];
                    const FxComp& mb = items_[b.slot];
                    return ma.startMs == mb.startMs &&
                           ma.endMs == mb.endMs &&
                           ma.effectFade == mb.effectFade;
                });
        }
    }
    lastActiveMask_ = output.activeMask;
    if constexpr (FromPosition) lastPosRegimeToken_ = pos->regime_token();
    else lastPosRegimeToken_ = 0ULL;
    lastW_ = width;
    lastH_ = height;
    cachedPassCount_ = output.passCount;
    cachedKernelCount_ = output.kernelCount;
    cachedStageFxCount_ = output.stageFxCount;
    cachedBloomOpCount_ = output.bloomOpCount;
    cachedStageAuxMask_ = output.stageAuxMask;
    cachedPassKindMask_ = output.passKindMask;
    cachedHasPostProcessing_ = static_cast<u8>(output.hasZoomTiltBass & RUNTIME_FRAME_FLAG_POST_PROCESS);
    lastTargetsFull_ = cachedHasPostProcessing_;
    lastOutputToken_ = ++s_lastGlobalToken;
    s_lastGlobalOutputPtr = static_cast<const void*>(&output);
    populateEvalCache();
    momentStartMs_ = 1.0;
    momentEndMs_ = -1.0;
    if (cachedMomentEligible_ != 0u) updateMomentHorizon();

    bool storedInPlanTT = false;
    if (output.passCount <= PLAN_TT_MAX_PASSES &&
        output.kernelCount <= PLAN_TT_MAX_KERNELS &&
        output.itemCount <= PLAN_TT_MAX_ITEMS &&
        output.stageFxCount <= effect::FUSION_MAX_INPUT_EFFECTS &&
        output.bloomOpCount <= RUNTIME_MAX_BLOOM_OPS &&
        output.activeMask.depth() <= Mask::BLOCK_COUNT &&
        uniformPassCount_ <= PLAN_TT_MAX_PASSES &&
        dynFxJobCount_ <= PLAN_TT_MAX_DYN_FX)
    {
        // Strictly descending alignment packing: 64B(FxCall) -> 64B(BloomOp) -> 32B(FrameItem) -> 16B(Jobs) -> 8B(double/Pass/Kernel/Target) -> 2B(SlotIdx)
        const u32 offBloomOps    = output.stageFxCount * sizeof(effect::FxCall);
        const u32 offBaseItems   = offBloomOps + output.bloomOpCount * sizeof(BloomOp);
        const u32 offDynFx       = offBaseItems + output.itemCount * sizeof(FrameItem);
        const u32 offUniform     = offDynFx + dynFxJobCount_ * sizeof(DynFxJob);
        const u32 offItemStartMs = offUniform + uniformPassCount_ * sizeof(UniformJob);
        const u32 startMsBytes   = (allZeroStartMs_ != 0u) ? 0u : (output.itemCount * sizeof(double));
        const u32 offPasses      = (offItemStartMs + startMsBytes + 7u) & ~7u;
        const u32 offKernels     = offPasses + output.passCount * sizeof(RenderPass);
        const u32 offTargets     = offKernels + output.kernelCount * sizeof(BlurKernel);
        const u32 targetBytes    = (cachedHasPostProcessing_ != 0u) ? (RUNTIME_RENDER_TARGET_COUNT * sizeof(RenderTarget)) : 0u;
        const u32 offActiveSlots = offTargets + targetBytes;
        const u32 totalBytes     = offActiveSlots + output.itemCount * sizeof(SlotIdx);
        const u32 payloadOff     = planArena.alloc(planEpoch_, totalBytes);

        if (payloadOff != INVALID_U32) {
            u32 chosenIdx = setBase;
            if (planTT[setBase].epoch == planEpoch_) {
                chosenIdx = (planTT[setBase + 1].epoch != planEpoch_)
                    ? (setBase + 1)
                    : (setBase + ((++s_planVictimToggle) & 1u));
            }
            auto& way = planTT[chosenIdx];
            u8* const pBase = planArena.ptr(payloadOff);
            way.epoch = planEpoch_;
            way.width = width;
            way.height = height;
            way.passCount = output.passCount;
            way.kernelCount = output.kernelCount;
            way.stageFxCount = output.stageFxCount;
            way.bloomOpCount = output.bloomOpCount;
            way.stageAuxMask = output.stageAuxMask;
            way.uniformPassCount = uniformPassCount_;
            way.dynFxJobCount = dynFxJobCount_;
            way.payloadOff = payloadOff;
            way.offBloomOps    = static_cast<u16>(offBloomOps);
            way.offBaseItems   = static_cast<u16>(offBaseItems);
            way.offDynFx       = static_cast<u16>(offDynFx);
            way.offUniform     = static_cast<u16>(offUniform);
            way.offItemStartMs = static_cast<u16>(offItemStartMs);
            way.offPasses      = static_cast<u16>(offPasses);
            way.offKernels     = static_cast<u16>(offKernels);
            way.offTargets     = static_cast<u16>(offTargets);
            way.offActiveSlots = static_cast<u16>(offActiveSlots);
            if constexpr (FromPosition) {
                if (pos->time() == static_cast<TimePoint>(timeMs)) {
                    way.regimeId = pos->current_regime_id();
                    way.posEpoch = pos->configuration_epoch();
                    bindRegimeToPlanTT(way.regimeId, way.posEpoch, chosenIdx);
                } else {
                    way.regimeId = INVALID_U32;
                    way.posEpoch = 0u;
                }
            } else {
                way.regimeId = INVALID_U32;
                way.posEpoch = 0u;
            }
            way.activeMask = output.activeMask;
            way.passKindMask = output.passKindMask;
            way.itemCount = output.itemCount;
            way.activeEffectCount = output.activeEffectCount;
            way.hasPostProcessing = cachedHasPostProcessing_;
            way.hasZoomTiltBass = evalZoomTiltBass;
            way.hasBassReactiveItem = output.hasBassReactiveItem;
            way.allZeroStartMs = allZeroStartMs_;
            way.runtimeGen = cachedRuntimeGen_;
            way.dynBucketCounts = dynBucketCounts_;
            way.uniBucketCounts = uniBucketCounts_;
            way.activeFusibleEffectsBB = output.activeFusibleEffectsBB;
            way.staticFxZobrist = cachedStaticFxZobrist_;
            way.momentStartMs = momentStartMs_;
            way.momentEndMs = momentEndMs_;

            if (output.stageFxCount > 0u) {
                std::memcpy(pBase, output.stageFxCalls.data(), output.stageFxCount * sizeof(effect::FxCall));
            }
            if (output.bloomOpCount > 0u) {
                std::memcpy(pBase + offBloomOps, output.bloomOps.data(), output.bloomOpCount * sizeof(BloomOp));
            }
            FrameItem* const dstBaseItems = reinterpret_cast<FrameItem*>(pBase + offBaseItems);
            double* const dstStartMs = reinterpret_cast<double*>(pBase + offItemStartMs);
            SlotIdx* const dstSlots = reinterpret_cast<SlotIdx*>(pBase + offActiveSlots);
            for (u32 k = 0; k < output.itemCount; ++k) {
                const u32 slot = output.items[k].slot;
                const FxComp& it = items_[slot];
                dstSlots[k] = static_cast<SlotIdx>(slot);
                if (allZeroStartMs_ == 0u) dstStartMs[k] = it.startMs;
                FrameItem& base = dstBaseItems[k];
                base.effectIntensity = (it.effect == EffectKind::Flicker) ? it.effectBase : it.effectIntensity;
                base.effectScale     = 1.0f;
                base.effectRotation  = 0.0f;
                base.effectShiftX    = 0.0f;
                base.effectShiftY    = 0.0f;
                base.elapsedMsF      = 0.0f;
                base.slot            = slot;
                base.zIndex          = it.zIndex;
            }
            for (usize t = 0; t < MEDIA_TYPE_NB; ++t) {
                way.byTypeSummary[t] = output.byTypeMap.get(static_cast<MediaType>(t));
            }
            if (dynFxJobCount_ > 0u) {
                std::memcpy(pBase + offDynFx, dynFxJobs_.data(), dynFxJobCount_ * sizeof(DynFxJob));
            }
            if (uniformPassCount_ > 0u) {
                std::memcpy(pBase + offUniform, uniformPasses_.data(), uniformPassCount_ * sizeof(UniformJob));
            }
            if (output.passCount > 0u) {
                std::memcpy(pBase + offPasses, output.passes.data(), output.passCount * sizeof(RenderPass));
            }
            if (output.kernelCount > 0u) {
                std::memcpy(pBase + offKernels, output.kernels.data(), output.kernelCount * sizeof(BlurKernel));
            }
            if (targetBytes > 0u) {
                std::memcpy(pBase + offTargets, output.targets.data(), targetBytes);
            }
            activePlanTTIdx_ = chosenIdx;
            activeUniformJobs_ = way.uniform_passes(pBase);
            activeDynFxJobs_ = way.dyn_fx_jobs(pBase);
            activeItemStartMs_ = (allZeroStartMs_ != 0u) ? nullptr : way.item_start_ms(pBase);
            storedInPlanTT = true;
        }
    }
    if (!storedInPlanTT) {
        activePlanTTIdx_ = INVALID_U32;
        activeUniformJobs_ = uniformPasses_.data();
        activeDynFxJobs_ = dynFxJobs_.data();
        activeItemStartMs_ = cachedItemStartMs_.data();
        if constexpr (Mask::kIsDynamic) {
            if (output.passCount + 1u > cachedPasses_.capacity()) [[unlikely]] {
                cachedPasses_.ensure_zeroed(output.passCount + 1u);
            }
            if (output.stageFxCount > cachedStageFxCalls_.capacity()) [[unlikely]] {
                cachedStageFxCalls_.ensure_zeroed(max<u32>(output.stageFxCount, 16u));
            }
            if (output.bloomOpCount > cachedBloomOps_.capacity()) [[unlikely]] {
                cachedBloomOps_.ensure_zeroed(max<u32>(output.bloomOpCount, 4u));
            }
        }
        u8 dummyTargetsFull = 1u;
        copyPlanBuffers(
            cachedPasses_.data(), cachedTargets_.data(), cachedKernels_.data(),
            cachedStageFxCalls_.data(), cachedBloomOps_.data(),
            output.passes.data(), output.targets.data(), output.kernels.data(),
            output.stageFxCalls.data(), output.bloomOps.data(),
            output.passCount, output.kernelCount, output.stageFxCount, output.bloomOpCount,
            width, height, true, false, dummyTargetsFull);
    }
    lastFilledFrameItems_ = 1u;
    return true;
}

template <typename Mask>
bool Timeline<Mask>::renderFromPosition(
    const Position<Mask>& pos, double timeMs, u32 width, u32 height, Frame<Mask>& output
) const {
    return renderFromMaskAndSource<true, true>(&pos, timeMs, width, height, output);
}

template <typename Mask>
bool Timeline<Mask>::renderEffectsOnly(
    const Position<Mask>& pos, double timeMs, u32 width, u32 height, Frame<Mask>& output
) const {
    return renderFromMaskAndSource<true, false>(&pos, timeMs, width, height, output);
}

template <typename Mask>
bool Timeline<Mask>::renderAt(
    double timeMs, u32 width, u32 height, Frame<Mask>& output
) const {
    return renderFromMaskAndSource<false, true>(nullptr, timeMs, width, height, output);
}

bool build_standalone_effect_frame(
    const char* effectId,
    double nowMs,
    double durMs,
    u32 width,
    u32 height,
    float bassLevelOverride,
    i32 bassHitOverride,
    Frame<DefaultSlotMask>& outFrame,
    MultiArray<float, 4>& outBgRgba,
    bool& outIsBackground
) noexcept {
    outIsBackground = false;
    outBgRgba[0] = 0.0f; outBgRgba[1] = 0.0f; outBgRgba[2] = 0.0f; outBgRgba[3] = 1.0f;
    if (!effectId || !effectId[0] || width == 0u || height == 0u) return false;

    const double safeNowMs = (nowMs >= 0.0) ? nowMs : 0.0;
    const double safeDurMs = (durMs > 1.0) ? durMs : 1000.0;
    constexpr double kPreviewCycleMs = 1000.0;
    const double wrapped = std::fmod(safeNowMs, kPreviewCycleMs);
    const double uCyc = wrapped / kPreviewCycleMs;
    const float cosPulse = 0.5f - 0.5f * fast_cos(static_cast<float>(TWO_PI_F64 * uCyc));
    const float bass = (bassLevelOverride >= 0.0f) ? bassLevelOverride : (cosPulse * cosPulse);
    const u32 hitIdx = (bassHitOverride >= 0)
        ? static_cast<u32>(bassHitOverride)
        : static_cast<u32>(safeNowMs / 500.0);

    outFrame.resetHeader(safeNowMs);
    outFrame.targets[0] = { width, height };
    outFrame.targets[1] = { width, height };
    for (RenderTarget* t = outFrame.targets.data() + 2, *const tEnd = outFrame.targets.data() + RUNTIME_RENDER_TARGET_COUNT; t < tEnd; ++t) {
        *t = { 0u, 0u };
    }

    u32 defsLen = 0u;
    const char* defsJson = effect_algebra::fx_defaults_json(&defsLen);
    MultiArray<char, 192> fallbackBuf{};
    const char* jsonSrc = defsJson;
    u32 jsonLen = defsLen;
    u32 itemS = 0u, itemE = 0u;

    project::JsonReader defsReader(defsJson, defsLen);
    const bool defsValid = (defsJson != nullptr && defsLen >= 2u && defsReader.isObjectDocument());
    bool foundItem = defsValid && defsReader.field(0u, effectId, itemS, itemE);
    if (!foundItem && defsValid) {
        const auto& reg = effect_registry::EffectRegistry::instance();
        const u16 sid = reg.find_by_hash(effect_catalog::fnv1a_canon(effectId));
        const char* canonName = (sid != 0u) ? reg.schema_name(sid) : nullptr;
        if (canonName && canonName[0]) {
            foundItem = defsReader.field(0u, canonName, itemS, itemE);
        }
    }

    project::JsonReader fallbackReader(nullptr, 0u);
    const project::JsonReader* jrPtr = &defsReader;
    if (!foundItem) {
        const int n = std::snprintf(
            fallbackBuf.data(), fallbackBuf.size(),
            "{\"type\":\"effect\",\"effect\":\"%s\"}", effectId);
        if (n <= 0 || static_cast<usize>(n) >= fallbackBuf.size()) return false;
        jsonSrc = fallbackBuf.data();
        jsonLen = static_cast<u32>(n);
        fallbackReader = project::JsonReader(jsonSrc, jsonLen);
        if (!fallbackReader.isObjectDocument()) return false;
        itemS = 0u;
        itemE = jsonLen;
        jrPtr = &fallbackReader;
    }
    const project::JsonReader& jr = *jrPtr;

    u32 typeS = 0u, typeE = 0u;
    if (jr.field(itemS, "type", typeS, typeE)) {
        MultiArray<char, 32> typeBuf{};
        if (jr.readStringValue(typeS, typeE, typeBuf.data(), static_cast<u32>(typeBuf.size())) &&
            cstr_iequal(typeBuf.data(), "background")) {
            u32 colsS = 0u, colsE = 0u;
            if (jr.field(itemS, "colors", colsS, colsE) && jr.isArray(colsS, colsE)) {
                u32 count = 0u;
                {
                    u32 p = colsS + 1u, vs = 0u, ve = 0u;
                    while (jr.nextArrayValue(p, colsE, vs, ve)) ++count;
                }
                if (count > 0u) {
                    const u32 targetIdx = hitIdx % count;
                    u32 p = colsS + 1u, vs = 0u, ve = 0u, idx = 0u;
                    while (jr.nextArrayValue(p, colsE, vs, ve)) {
                        if (idx == targetIdx) {
                            u32 cs = 0u, ce = 0u;
                            if (!jr.field(vs, "background-color", cs, ce)) {
                                jr.field(vs, "color", cs, ce);
                            }
                            if (cs < ce) {
                                MultiArray<char, 64> colBuf{};
                                if (jr.readStringValue(cs, ce, colBuf.data(), static_cast<u32>(colBuf.size()))) {
                                    (void)parse_cold_json_color_f32<false>(
                                        StringSpan::from_cstr(colBuf.data()), "bg.color", outBgRgba.data());
                                }
                            }
                            break;
                        }
                        ++idx;
                    }
                }
            }
            outIsBackground = true;
            return true;
        }
    }

    FxComp meta{};
    GpuFxEntry extFx{};
    meta.startMs = 0.0;
    meta.endMs   = safeDurMs;
    meta.active  = 1u;
    meta.zIndex  = 0;
    meta.set_fx_flag(FX_FLAG_STANDALONE_EFFECT, true);
    if (!parseSlotPostFxConfigImpl<false>(jr, itemS, itemE, MediaType::Video, nullptr, meta, extFx)) {
        return false;
    }
    if (meta.effect == EffectKind::External && extFx.schemaId == 0u) {
        return false;
    }
    bakeSlotPostFxMetadata(0u, meta, extFx);

    FrameItem active{};
    active.effectIntensity = (meta.effect == EffectKind::Flicker) ? meta.effectBase : meta.effectIntensity;
    active.effectScale     = 1.0f;
    active.effectRotation  = 0.0f;
    active.effectShiftX    = 0.0f;
    active.effectShiftY    = 0.0f;
    active.elapsedMsF      = static_cast<float>(safeNowMs);
    active.slot            = 0u;
    active.zIndex          = 0;

    if (meta.effectBassSource()) {
        if (meta.effect == EffectKind::Flicker) {
            active.effectIntensity = std::max(0.0f, meta.effectBase + meta.effectBrightness * bass);
        } else if (meta.effect == EffectKind::Zoom) {
            active.effectScale = meta.effectBase + std::max(0.0f, 1.0f + meta.effectAmplitude - meta.effectBase) * bass;
            active.effectRotation = meta.effectTilt * bass * AudioMap::rotation_sign(hitIdx);
        }
    } else if (meta.bakedEffectFlags != 0u) {
        DynFxFrameMemo memo{};
        static const AudioMap kEmptyAudioMap{};
        (void)evaluate_dynamic_fx_item(
            meta, active, safeNowMs, active.elapsedMsF,
            kEmptyAudioMap, false, BassMeta{}, nullptr, nullptr, memo);
    }

    outFrame.items[0] = active;
    outFrame.slotMap[0] = 0u;
    outFrame.activeMask.set_bit(0u);
    outFrame.itemCount = 1u;
    outFrame.activeEffectCount = 1u;
    outFrame.hasZoomTiltBass = static_cast<u8>(meta.bakedEffectFlags & FX_FLAG_MASK_HEADER);
    outFrame.hasBassReactiveItem = static_cast<u8>(meta.effectBassSource() ? RUNTIME_ITEM_FX_FLAG_BASS_REACTIVE : 0u);

    auto appendStageFx = [&](const effect::FxCall& call) noexcept -> bool {
        if (call.algebraWord == 0ULL) return false;
        const u32 fxIdx = outFrame.stageFxCount;
        outFrame.ensure_stage_fx_capacity(fxIdx + 1u);
        outFrame.stageFxCalls[fxIdx] = call;
        outFrame.stageFxCount = static_cast<u16>(fxIdx + 1u);
        outFrame.stageAuxMask |= effect_algebra::aux_bits(call.algebraWord);
        return appendPass<RuntimePassKind::FuseFxChain>(
            outFrame, fxIdx, 0u, 0u, width, height, 0.0f, 1.0f, 1u);
    };
    auto makeShaderFxCall = [&](const FxComp& m, const FrameItem& it) noexcept -> effect::FxCall {
        effect::FxCall inv{};
        inv.slot = it.slot;
        const float elapsedSec = static_cast<float>(static_cast<double>(it.elapsedMsF) * MS_TO_SEC_F64);
        const float fadeFactor = m.bakedFadeEnvelope.evaluate_f64(
            safeNowMs - m.startMs, m.endMs - safeNowMs, m.effectFade);
        if (m.effect == EffectKind::External) {
            inv.algebraWord     = extFx.algebraWord;
            inv.effectHash      = extFx.effectHash;
            inv.schemaId        = extFx.schemaId;
            inv.instanceSlot    = 0xFFFFu;
            inv.blockRegOff     = 0u;
            inv.blockFloatCount = 0u;
            inv.timeSec         = elapsedSec;
            inv.env             = fadeFactor;
            inv.extra0          = bass;
            inv.alpha           = 1.0f;
        } else {
            const u8 ord = static_cast<u8>(m.effect);
            inv.algebraWord = effect_algebra::fx_word(ord);
            inv.effectHash  = static_cast<u32>(ord) * 2654435761u;
            inv.timeSec     = elapsedSec;
            inv.env         = fadeFactor;
            inv.p0          = it.effectIntensity;
            inv.p1          = m.bakedPassParam1;
            inv.p2          = m.effectBrightness;
            inv.p3          = m.effectRadius;
        }
        return inv;
    };

    const double previewW = static_cast<double>(width);
    const double previewH = static_cast<double>(height);
    if (!append_standalone_fx_passes_impl(
            outFrame, meta, active, previewW, previewH, width, height,
            appendStageFx, makeShaderFxCall)) {
        return false;
    }
    return true;
}

template class Timeline<DefaultSlotMask>;
template struct Frame<DefaultSlotMask>;
} // namespace stockcut::timeline::runtime
