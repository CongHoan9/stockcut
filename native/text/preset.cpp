// ============================================================================
// native/text/preset.cpp
// SSOT 2-AXIS COMPOSABLE TEXT PRESET REGISTRY & 3-PHASE COLD-PATH VM FUSER
// ============================================================================
#include "preset.h"
#include "../core/hash.h"
#include "../core/vm.h"
#include "../effect/registry.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace stockcut {
namespace txt {
namespace {

// ============================================================================
// 1. AXIS 1: VISUAL STYLE PRESETS (100% Real Bundled Fonts + Real GPU Shaders)
// ============================================================================
// Every fontFamily matches Asset/font/fonts.json exactly; every effectsJson
// compiles through the standard C++ EffectRegistry / VM shader pipeline.
// Shared parameterized GPU VM shaders (Zobrist64-deduplicated: only 2 GLSL programs for ALL presets!):
//   - Glow Halo: p0..p2 = RGB glow tint, p3 = intensity, p4 = inner ring radius (px)
//   - Chromatic Split: p0..p1 = pixel shift (dx, dy), p2..p4 = right-fringe RGB
#define SC_GLOW_SHADER_LOGIC \
    "let g=0.0; for (i=0; i<12; i+=1) { let ang=i*0.5236; let d1=vec2(cos(ang),sin(ang))*(vec2(p4,p4)/max(res,vec2(1.0))); g+=tex(uv+d1).a*0.65+tex(uv+d1*2.1).a*0.35; } g=clamp(g/7.2,0.0,1.0); let ga=clamp(g*p3,0.0,1.0); col.rgb=col.rgb+vec3(p0,p1,p2)*ga*(1.0-col.a*0.65); col.a=max(col.a,ga*0.92);"
#define SC_SPLIT_SHADER_LOGIC \
    "let sh=vec2(p0,p1)/max(res,vec2(1.0)); let cR=tex(uv-sh); let cB=tex(uv+sh); col.rgb=col.rgb+vec3(p2,p3,p4)*cR.a*(1.0-col.a)+vec3(0.15,0.88,1.0)*cB.a*(1.0-col.a); col.a=max(col.a,max(cR.a,cB.a));"

static constexpr VisualPreset kVisualPresets[] = {
    {
        1u, "perfecto", "PERFECTO", "trending",
        "Antonio", 700u, vp_f::UPPERCASE, 2.0f, 150.0f,
        "#ffffff", StringSpan{},
        "[{\"p\":[6.0,2.0,1.0,0.22,0.34],\"logic\":\"" SC_SPLIT_SHADER_LOGIC "\"}]",
        "#ff4757"
    },
    {
        2u, "super", "SUPER", "trending",
        "Oswald", 700u, vp_f::UPPERCASE, 3.0f, 150.0f,
        "#ffd32a", StringSpan{},
        "[{\"p\":[1.0,0.38,0.12,1.15,8.0],\"logic\":\"" SC_GLOW_SHADER_LOGIC "\"}]",
        "#ffd32a"
    },
    {
        3u, "vibes", "VIBES", "trending",
        "NVN-Motherland-Signature", 400u, vp_f::NONE, 1.0f, 160.0f,
        "#ff4d6d", StringSpan{},
        "[{\"p\":[1.0,0.16,0.38,1.05,7.0],\"logic\":\"" SC_GLOW_SHADER_LOGIC "\"}]",
        "#ff4d6d"
    },
    {
        4u, "cinema", "CINEMA", "trending",
        "SVN-Astronout", 400u, vp_f::UPPERCASE, 10.0f, 130.0f,
        "#00e5ff", StringSpan{},
        "[{\"p\":[0.0,0.82,1.0,1.15,9.0],\"logic\":\"" SC_GLOW_SHADER_LOGIC "\"}]",
        "#00e5ff"
    },
    {
        5u, "glow", "GLOW", "neon",
        "Region", 400u, vp_f::UPPERCASE, 4.0f, 160.0f,
        "#ff6b6b", StringSpan{},
        "[{\"p\":[1.0,0.22,0.38,1.35,11.0],\"logic\":\"" SC_GLOW_SHADER_LOGIC "\"}]",
        "#ff6b6b"
    },
    {
        6u, "golden", "GOLDEN", "editorial",
        "SVN-Authoritative", 400u, vp_f::UPPERCASE, 4.0f, 145.0f,
        "#ffb830", StringSpan{},
        "[{\"p\":[1.0,0.62,0.08,0.95,7.5],\"logic\":\"" SC_GLOW_SHADER_LOGIC "\"}]",
        "#ffb830"
    },
    {
        7u, "neon-ice", "NEON ICE", "neon",
        "Oswald", 600u, vp_f::UPPERCASE, 6.0f, 140.0f,
        "#e8fbff", StringSpan{},
        "[{\"p\":[0.22,0.74,0.97,1.30,10.0],\"logic\":\"" SC_GLOW_SHADER_LOGIC "\"}]",
        "#38bdf8"
    },
    {
        8u, "cyber-pink", "CYBER PINK", "neon",
        "Antonio", 700u, vp_f::UPPERCASE, 3.0f, 150.0f,
        "#ff85d0", StringSpan{},
        "[{\"p\":[1.0,0.08,0.58,1.35,10.5],\"logic\":\"" SC_GLOW_SHADER_LOGIC "\"}]",
        "#ff0080"
    },
    {
        9u, "arcade", "ARCADE", "trending",
        "Minecraft", 700u, vp_f::UPPERCASE, 3.0f, 120.0f,
        "#7dff6b", "rgba(10, 14, 18, 0.72)",
        "[{\"p\":[0.24,0.92,0.38,0.95,6.0],\"logic\":\"" SC_GLOW_SHADER_LOGIC "\"}]",
        "#7dff6b"
    },
    {
        10u, "editorial", "EDITORIAL", "editorial",
        "Roboto Condensed", 700u, vp_f::ITALIC, 1.5f, 136.0f,
        "#f5f5fa", "rgba(20, 20, 28, 0.65)",
        nullptr,
        "#c4c4d4"
    },
    {
        11u, "lyric-clean", "LYRIC CLEAN", "editorial",
        "Roboto Condensed", 400u, vp_f::NONE, 0.5f, 140.0f,
        "#ffffff", StringSpan{},
        nullptr,
        "#ffffff"
    },
    {
        12u, "retro-split", "RETRO SPLIT", "neon",
        "Region", 400u, vp_f::UPPERCASE, 3.0f, 155.0f,
        "#fff3b0", StringSpan{},
        "[{\"p\":[7.0,3.0,1.0,0.55,0.08],\"logic\":\"" SC_SPLIT_SHADER_LOGIC "\"}]",
        "#f59e0b"
    }
};
#undef SC_GLOW_SHADER_LOGIC
#undef SC_SPLIT_SHADER_LOGIC

// ============================================================================
// 2. AXIS 2: CAPCUT 3-PHASE MOTION PRESETS (IN / LOOP / OUT)
//    Algebraically composable: all phases accumulate via += / *= on VM outputs!
//    Placeholder $D expands to the active phase duration (ms for span, sec for unit).
// ============================================================================
static constexpr MotionPreset kMotionPresets[] = {
    // --- IN (Entrance) ---
    {
        1u, MotionPhase::In, "fade-in", "FADE IN", 500u, 0.0f, 0u, 0u, mp_f::NONE,
        "let pIn = clamp(tMs / $D, 0, 1); alpha *= easeOutQuad(pIn);",
        nullptr
    },
    {
        2u, MotionPhase::In, "slide-up", "SLIDE UP", 450u, 0.0f, 0u, 0u, mp_f::NONE,
        "let pIn = clamp(tMs / $D, 0, 1); dy += (1 - easeOutCubic(pIn)) * 52; alpha *= easeOutQuad(pIn);",
        nullptr
    },
    {
        3u, MotionPhase::In, "slide-down", "SLIDE DOWN", 450u, 0.0f, 0u, 0u, mp_f::NONE,
        "let pIn = clamp(tMs / $D, 0, 1); dy -= (1 - easeOutCubic(pIn)) * 52; alpha *= easeOutQuad(pIn);",
        nullptr
    },
    {
        4u, MotionPhase::In, "slide-left", "SLIDE LEFT", 450u, 0.0f, 0u, 0u, mp_f::NONE,
        "let pIn = clamp(tMs / $D, 0, 1); dx += (1 - easeOutCubic(pIn)) * 72; alpha *= easeOutQuad(pIn);",
        nullptr
    },
    {
        5u, MotionPhase::In, "slide-right", "SLIDE RIGHT", 450u, 0.0f, 0u, 0u, mp_f::NONE,
        "let pIn = clamp(tMs / $D, 0, 1); dx -= (1 - easeOutCubic(pIn)) * 72; alpha *= easeOutQuad(pIn);",
        nullptr
    },
    {
        6u, MotionPhase::In, "pop-in", "POP IN", 420u, 0.0f, 0u, 0u, mp_f::NONE,
        "let pIn = clamp(tMs / $D, 0, 1); let sIn = mix(0.25, 1, easeOutBack(pIn)); sx *= sIn; sy *= sIn; alpha *= clamp(pIn * 2.5, 0, 1);",
        nullptr
    },
    {
        7u, MotionPhase::In, "zoom-in", "ZOOM IN", 450u, 0.0f, 0u, 0u, mp_f::NONE,
        "let pIn = clamp(tMs / $D, 0, 1); let sIn = mix(1.75, 1, easeOutExpo(pIn)); sx *= sIn; sy *= sIn; alpha *= easeOutQuad(pIn);",
        nullptr
    },
    {
        8u, MotionPhase::In, "elastic-drop", "ELASTIC DROP", 650u, 0.0f, 0u, 0u, mp_f::NONE,
        "let pIn = clamp(tMs / $D, 0, 1); dy -= (1 - bounce(pIn)) * 88; alpha *= clamp(pIn * 3, 0, 1);",
        nullptr
    },
    {
        9u, MotionPhase::In, "flow-expand", "FLOW EXPAND", 480u, 0.0f, 0u, 0u, mp_f::FLOW_BEFORE,
        "let pIn = clamp(tMs / $D, 0, 1); flow = easeOutCubic(pIn); alpha *= easeOutQuad(pIn);",
        nullptr
    },
    {
        10u, MotionPhase::In, "spin-in", "SPIN IN", 480u, 0.0f, 0u, 0u, mp_f::NONE,
        "let pIn = clamp(tMs / $D, 0, 1); let eIn = easeOutBack(pIn); rot += (1 - eIn) * -0.42; let sIn = mix(0.4, 1, eIn); sx *= sIn; sy *= sIn; alpha *= clamp(pIn * 2.2, 0, 1);",
        nullptr
    },
    {
        11u, MotionPhase::In, "typewriter", "TYPEWRITER", 400u, 0.0f, 2u, 38u, mp_f::HAS_UNITS,
        nullptr,
        "alpha *= step(0, dt);"
    },
    {
        12u, MotionPhase::In, "wave-in", "WAVE IN", 380u, 0.0f, 2u, 42u, mp_f::HAS_UNITS,
        nullptr,
        "let pU = clamp(dt / $D, 0, 1); dy += (1 - easeOutBack(pU)) * 38; alpha *= clamp(pU * 2.2, 0, 1);"
    },

    // --- LOOP (Continuous / Intrinsic) ---
    {
        13u, MotionPhase::Loop, "float", "FLOAT", 0u, 1.0f, 0u, 0u, mp_f::NONE,
        "dy += sin(t * 3.2 + idx * 0.7) * 10;",
        nullptr
    },
    {
        14u, MotionPhase::Loop, "pulse", "PULSE", 0u, 1.0f, 0u, 0u, mp_f::NONE,
        "let sLp = 1 + sin(t * 5.0 + idx * 0.4) * 0.08; sx *= sLp; sy *= sLp;",
        nullptr
    },
    {
        15u, MotionPhase::Loop, "sway", "SWAY", 0u, 1.0f, 0u, 0u, mp_f::NONE,
        "rot += sin(t * 2.6 + idx * 0.5) * 0.07;",
        nullptr
    },
    {
        16u, MotionPhase::Loop, "jitter", "JITTER", 0u, 1.0f, 0u, 0u, mp_f::NONE,
        "let jt = floor(now * 18); dx += (hash11(jt + seed * 97) - 0.5) * 9; dy += (hash11(jt + seed * 131 + 7) - 0.5) * 9;",
        nullptr
    },
    {
        17u, MotionPhase::Loop, "neon-flicker", "NEON FLICKER", 0u, 1.0f, 0u, 0u, mp_f::NONE,
        "let nf = hash11(floor(now * 24) + seed * 43); alpha *= 0.72 + 0.28 * step(0.18, nf);",
        nullptr
    },
    {
        18u, MotionPhase::Loop, "bass-bounce", "BASS BOUNCE", 0u, 1.0f, 0u, 0u, mp_f::NONE,
        "let sBs = 1 + bass * 0.24; sx *= sBs; sy *= sBs;",
        nullptr
    },
    {
        19u, MotionPhase::Loop, "wave", "CHAR WAVE", 0u, 1.0f, 2u, 0u, mp_f::HAS_UNITS,
        nullptr,
        "dy += sin(now * 5.2 + i * 0.55) * 14;"
    },

    // --- OUT (Exit — driven by remMs = max(0, durMs - tMs)) ---
    {
        20u, MotionPhase::Out, "fade-out", "FADE OUT", 400u, 1.0f, 0u, 0u, mp_f::NONE,
        "let pOut = clamp(remMs / $D, 0, 1); alpha *= pOut * pOut;",
        nullptr
    },
    {
        21u, MotionPhase::Out, "slide-out-down", "SLIDE OUT DOWN", 400u, 1.0f, 0u, 0u, mp_f::NONE,
        "let pOut = clamp(remMs / $D, 0, 1); let qOut = 1 - pOut; dy += qOut * qOut * 56; alpha *= pOut * pOut;",
        nullptr
    },
    {
        22u, MotionPhase::Out, "slide-out-up", "SLIDE OUT UP", 400u, 1.0f, 0u, 0u, mp_f::NONE,
        "let pOut = clamp(remMs / $D, 0, 1); let qOut = 1 - pOut; dy -= qOut * qOut * 56; alpha *= pOut * pOut;",
        nullptr
    },
    {
        23u, MotionPhase::Out, "zoom-out", "ZOOM OUT", 400u, 1.0f, 0u, 0u, mp_f::NONE,
        "let pOut = clamp(remMs / $D, 0, 1); let eOut = pOut * pOut; let sOut = mix(0.35, 1, eOut); sx *= sOut; sy *= sOut; alpha *= eOut;",
        nullptr
    },
    {
        24u, MotionPhase::Out, "pop-out", "POP OUT", 380u, 1.0f, 0u, 0u, mp_f::NONE,
        "let pOut = clamp(remMs / $D, 0, 1); let eOut = pOut * pOut; let sOut = mix(1.45, 1, eOut); sx *= sOut; sy *= sOut; alpha *= eOut;",
        nullptr
    },
    {
        25u, MotionPhase::Out, "spin-out", "SPIN OUT", 420u, 1.0f, 0u, 0u, mp_f::NONE,
        "let pOut = clamp(remMs / $D, 0, 1); let eOut = pOut * pOut; rot += (1 - eOut) * 0.38; let sOut = mix(0.4, 1, eOut); sx *= sOut; sy *= sOut; alpha *= eOut;",
        nullptr
    }
};

constexpr u32 kVisualCount = static_cast<u32>(sizeof(kVisualPresets) / sizeof(kVisualPresets[0]));
constexpr u32 kMotionCount = static_cast<u32>(sizeof(kMotionPresets) / sizeof(kMotionPresets[0]));

// Append fmt into buf[pos..cap), substituting "$D" with durVal
inline void append_substituted(char* buf, u32 cap, u32& pos, const char* fmt, float durVal) noexcept {
    if (!fmt || !fmt[0] || pos + 2u >= cap) return;
    if (pos > 0u && buf[pos - 1u] != ' ') buf[pos++] = ' ';
    char numBuf[32]{};
    const int nLen = std::snprintf(numBuf, sizeof(numBuf), "%.3f", durVal > 0.001f ? durVal : 0.001f);
    for (const char* p = fmt; *p && pos + 2u < cap; ++p) {
        if (p[0] == '$' && p[1] == 'D') {
            for (int k = 0; k < nLen && pos + 2u < cap; ++k) buf[pos++] = numBuf[k];
            ++p;
        } else {
            buf[pos++] = *p;
        }
    }
    buf[pos] = '\0';
}

inline void append_raw_str(char* buf, u32 cap, u32& pos, const char* s) noexcept {
    if (!s || !s[0] || pos + 2u >= cap) return;
    if (pos > 0u && buf[pos - 1u] != ' ') buf[pos++] = ' ';
    for (const char* p = s; *p && pos + 2u < cap; ++p) buf[pos++] = *p;
    buf[pos] = '\0';
}

inline void append_json_escaped(char* buf, u32 cap, u32& pos, const char* s) noexcept {
    if (pos + 2u >= cap) return;
    buf[pos++] = '"';
    if (s) {
        for (const char* p = s; *p && pos + 3u < cap; ++p) {
            if (*p == '"' || *p == '\\') buf[pos++] = '\\';
            buf[pos++] = *p;
        }
    }
    if (pos + 1u < cap) buf[pos++] = '"';
    buf[pos] = '\0';
}

inline void append_json_lit(char* buf, u32 cap, u32& pos, const char* s) noexcept {
    if (!s) return;
    while (*s && pos + 1u < cap) buf[pos++] = *s++;
    buf[pos] = '\0';
}

} // namespace

Span<const VisualPreset> all_visual_presets() noexcept {
    return Span<const VisualPreset>(kVisualPresets, kVisualCount);
}

Span<const MotionPreset> all_motion_presets() noexcept {
    return Span<const MotionPreset>(kMotionPresets, kMotionCount);
}

const VisualPreset* visual_preset_by_id(u8 id) noexcept {
    if (id == 0u || id > kVisualCount) return nullptr;
    return &kVisualPresets[id - 1u];
}

const MotionPreset* motion_preset_by_id(u8 id) noexcept {
    if (id == 0u || id > kMotionCount) return nullptr;
    return &kMotionPresets[id - 1u];
}

consteval MultiArray<u64, 32> build_visual_preset_lut() noexcept {
    MultiArray<u64, 32> tbl{};
    for (u32 i = 0u; i < kVisualCount; ++i) {
        const StringSpan s = StringSpan::from_cstr(kVisualPresets[i].key);
        const u32 h = fnv1a_32_norm_n(s.data, s.length);
        u32 idx = (h ^ (h >> 16)) & 31u;
        while (tbl[idx] != 0ULL) idx = (idx + 1u) & 31u;
        tbl[idx] = (static_cast<u64>(h) << 32) | (1ULL << 24) | static_cast<u64>(i);
    }
    return tbl;
}

consteval MultiArray<u64, 64> build_motion_preset_lut() noexcept {
    MultiArray<u64, 64> tbl{};
    for (u32 i = 0u; i < kMotionCount; ++i) {
        const StringSpan s = StringSpan::from_cstr(kMotionPresets[i].key);
        const u32 h = fnv1a_32_norm_n(s.data, s.length);
        u32 idx = (h ^ (h >> 16)) & 63u;
        while (tbl[idx] != 0ULL) idx = (idx + 1u) & 63u;
        tbl[idx] = (static_cast<u64>(h) << 32) | (1ULL << 24) | static_cast<u64>(i);
    }
    return tbl;
}

inline constexpr MultiArray<u64, 32> kVisualPresetLut = build_visual_preset_lut();
inline constexpr MultiArray<u64, 64> kMotionPresetLut = build_motion_preset_lut();

const VisualPreset* find_visual_preset(StringSpan key) noexcept {
    const StringSpan t = trim_span(key);
    if (t.empty()) return nullptr;
    const u8 idx = probe_hash_lut<32>(kVisualPresetLut, fnv1a_32_norm_n(t.data, t.length), 0xFFu);
    return (idx < kVisualCount) ? &kVisualPresets[idx] : nullptr;
}

const MotionPreset* find_motion_preset(StringSpan key) noexcept {
    const StringSpan t = trim_span(key);
    if (t.empty()) return nullptr;
    const u8 idx = probe_hash_lut<64>(kMotionPresetLut, fnv1a_32_norm_n(t.data, t.length), 0xFFu);
    return (idx < kMotionCount) ? &kMotionPresets[idx] : nullptr;
}

const MotionPreset* find_motion_preset_for_phase(StringSpan key, MotionPhase phase) noexcept {
    const MotionPreset* mp = find_motion_preset(key);
    return (mp && mp->phase == phase) ? mp : nullptr;
}

bool is_preset_none_token(StringSpan key) noexcept {
    const StringSpan t = trim_span(key);
    if (t.empty()) return true;
    const u32 h = fnv1a_32_norm_n(t.data, t.length);
    return h == fnv1a_32_norm("none") || h == fnv1a_32_norm("off") || h == fnv1a_32_norm("null");
}

bool compose_motion_into_defaults(
    CtrlAddDefaults& ioDef,
    const char* customSpanLogic,
    const char* customUnitLogic
) noexcept {
    const MotionPreset* pIn   = motion_preset_by_id(ioDef.inPresetId);
    const MotionPreset* pLoop = motion_preset_by_id(ioDef.loopPresetId);
    const MotionPreset* pOut  = motion_preset_by_id(ioDef.outPresetId);

    const bool hasCustomSpan = (customSpanLogic && customSpanLogic[0]);
    const bool hasCustomUnit = (customUnitLogic && customUnitLogic[0]);
    if (!pIn && !pLoop && !pOut && !hasCustomSpan && !hasCustomUnit) return false;

    auto& engine = vm::VM::get();
    char spanExpr[2048]{};
    u32  spanPos = 0u;
    char unitExpr[2048]{};
    u32  unitPos = 0u;

    bool anySet = false;

    if (pIn) {
        const float durMs = static_cast<float>(ioDef.inDurMs > 0u ? ioDef.inDurMs : pIn->defaultDurMs);
        if (pIn->spanLogicFmt) append_substituted(spanExpr, sizeof(spanExpr), spanPos, pIn->spanLogicFmt, durMs);
        if (pIn->unitLogicFmt) append_substituted(unitExpr, sizeof(unitExpr), unitPos, pIn->unitLogicFmt, durMs * 0.001f);
        if ((pIn->flags & mp_f::FLOW_BEFORE) != 0u && !(ioDef.flags & 1u)) {
            ioDef.flowBefore = pIn->flowBefore;
            ioDef.flags |= 1u;
            anySet = true;
        }
        if ((pIn->flags & mp_f::HAS_UNITS) != 0u) {
            if (pIn->splitMode != 0u && ioDef.splitMode == 0u) ioDef.splitMode = pIn->splitMode;
            if (pIn->staggerMs != 0u && ioDef.staggerMs == 0u) ioDef.staggerMs = pIn->staggerMs;
            ioDef.flags |= 8u;
            anySet = true;
        }
    }
    if (pLoop) {
        if (pLoop->spanLogicFmt) append_substituted(spanExpr, sizeof(spanExpr), spanPos, pLoop->spanLogicFmt, 1000.0f);
        if (pLoop->unitLogicFmt) append_substituted(unitExpr, sizeof(unitExpr), unitPos, pLoop->unitLogicFmt, 1.0f);
        if ((pLoop->flags & mp_f::HAS_UNITS) != 0u) {
            if (pLoop->splitMode != 0u && ioDef.splitMode == 0u) ioDef.splitMode = pLoop->splitMode;
            if (pLoop->staggerMs != 0u && ioDef.staggerMs == 0u) ioDef.staggerMs = pLoop->staggerMs;
            ioDef.flags |= 8u;
            anySet = true;
        }
    }
    if (pOut) {
        const float durMs = static_cast<float>(ioDef.outDurMs > 0u ? ioDef.outDurMs : pOut->defaultDurMs);
        if (pOut->spanLogicFmt) append_substituted(spanExpr, sizeof(spanExpr), spanPos, pOut->spanLogicFmt, durMs);
        if (pOut->unitLogicFmt) append_substituted(unitExpr, sizeof(unitExpr), unitPos, pOut->unitLogicFmt, durMs * 0.001f);
    }

    if (hasCustomSpan) append_raw_str(spanExpr, sizeof(spanExpr), spanPos, customSpanLogic);
    if (hasCustomUnit) append_raw_str(unitExpr, sizeof(unitExpr), unitPos, customUnitLogic);

    if (spanPos > 0u) {
        const u16 tid = engine.compile(spanExpr, spanPos, static_cast<u8>(HK_ADD));
        if (const vm::Tape* tp = engine.at(tid)) {
            ioDef.spanTape = tid;
            ioDef.flags |= 4u;
            if (!(ioDef.flags & 1u) && (tp->flags & vm::tf::FLOW)) {
                ioDef.flowBefore = 0.0f;
                ioDef.flags |= 1u;
            }
            anySet = true;
        } else {
            JsonColorDiag::instance().report_error(
                "TextPreset VM Error", "motion",
                StringSpan{ vm::VM::diag_name(engine.last_diag().errCode),
                            static_cast<u32>(std::strlen(vm::VM::diag_name(engine.last_diag().errCode))) }
            );
        }
    }
    if (unitPos > 0u) {
        const u16 utid = engine.compile(unitExpr, unitPos, static_cast<u8>(HK_UNIT));
        if (engine.at(utid)) {
            ioDef.unitTape = utid;
            if (ioDef.splitMode == 0u) ioDef.splitMode = 2u; // default Char split for unit motion
            ioDef.flags |= 8u;
            anySet = true;
        } else {
            JsonColorDiag::instance().report_error(
                "TextPreset UnitVM Error", "unitMotion",
                StringSpan{ vm::VM::diag_name(engine.last_diag().errCode),
                            static_cast<u32>(std::strlen(vm::VM::diag_name(engine.last_diag().errCode))) }
            );
        }
    }
    return anySet;
}

const char* preset_catalog_json(u32& outLen) noexcept {
    struct PresetCatalogCache {
        char buf[16384]{};
        u32  len = 0u;
    };
    static PresetCatalogCache cache{};
    if (cache.len != 0u) {
        outLen = cache.len;
        return cache.buf;
    }
    u32 p = 0u;
    constexpr u32 cap = static_cast<u32>(sizeof(cache.buf));
    append_json_lit(cache.buf, cap, p, "{\"visuals\":[");
    for (u32 i = 0u; i < kVisualCount; ++i) {
        const VisualPreset& vp = kVisualPresets[i];
        if (i > 0u) append_json_lit(cache.buf, cap, p, ",");
        append_json_lit(cache.buf, cap, p, "{\"id\":");
        append_json_escaped(cache.buf, cap, p, vp.key);
        append_json_lit(cache.buf, cap, p, ",\"label\":");
        append_json_escaped(cache.buf, cap, p, vp.label);
        append_json_lit(cache.buf, cap, p, ",\"category\":");
        append_json_escaped(cache.buf, cap, p, vp.category);
        append_json_lit(cache.buf, cap, p, ",\"fontFamily\":");
        append_json_escaped(cache.buf, cap, p, vp.fontFamily.data);
        char num[128]{};
        std::snprintf(num, sizeof(num), ",\"fontWeight\":%u,\"italic\":%s,\"uppercase\":%s,\"letterSpacing\":%.1f,\"fontSize\":%.0f",
                      static_cast<unsigned>(vp.fontWeight),
                      (vp.flags & vp_f::ITALIC) ? "true" : "false",
                      (vp.flags & vp_f::UPPERCASE) ? "true" : "false",
                      vp.letterSpacing, vp.fontSize);
        append_json_lit(cache.buf, cap, p, num);
        append_json_lit(cache.buf, cap, p, ",\"color\":");
        append_json_escaped(cache.buf, cap, p, vp.colorCss.data);
        if (!vp.bgColorCss.empty()) {
            append_json_lit(cache.buf, cap, p, ",\"bg\":");
            append_json_escaped(cache.buf, cap, p, vp.bgColorCss.data);
        }
        append_json_lit(cache.buf, cap, p, ",\"accent\":");
        append_json_escaped(cache.buf, cap, p, vp.accentCss);
        append_json_lit(cache.buf, cap, p, ",\"hasFx\":");
        append_json_lit(cache.buf, cap, p, (vp.effectsJson && vp.effectsJson[0]) ? "true}" : "false}");
    }
    append_json_lit(cache.buf, cap, p, "],\"motions\":[");
    for (u32 i = 0u; i < kMotionCount; ++i) {
        const MotionPreset& mp = kMotionPresets[i];
        if (i > 0u) append_json_lit(cache.buf, cap, p, ",");
        const char* phStr = (mp.phase == MotionPhase::In) ? "in"
                          : ((mp.phase == MotionPhase::Loop) ? "loop" : "out");
        append_json_lit(cache.buf, cap, p, "{\"id\":");
        append_json_escaped(cache.buf, cap, p, mp.key);
        append_json_lit(cache.buf, cap, p, ",\"label\":");
        append_json_escaped(cache.buf, cap, p, mp.label);
        append_json_lit(cache.buf, cap, p, ",\"phase\":");
        append_json_escaped(cache.buf, cap, p, phStr);
        char num[64]{};
        std::snprintf(num, sizeof(num), ",\"defaultDurMs\":%u,\"unit\":%s}",
                      static_cast<unsigned>(mp.defaultDurMs),
                      (mp.flags & mp_f::HAS_UNITS) ? "true" : "false");
        append_json_lit(cache.buf, cap, p, num);
    }
    append_json_lit(cache.buf, cap, p, "]}");
    cache.len = p;
    outLen = cache.len;
    return cache.buf;
}

// ============================================================================
// 4. REAL C++ PREVIEW EVALUATORS (0 JS/CSS SIMULATION!)
// ============================================================================
namespace {

struct alignas(64) MotionPreviewBank {
    MultiArray<float, PREVIEW_MOTION_MAX, PREVIEW_UNITS_MAX, PREVIEW_FLOATS_PER_UNIT> out{};
    MultiArray<u16, PREVIEW_MOTION_MAX> spanTapes{};
    MultiArray<u64, PREVIEW_MOTION_MAX> spanKeys{};
    MultiArray<u16, PREVIEW_MOTION_MAX> unitTapes{};
    MultiArray<u64, PREVIEW_MOTION_MAX> unitKeys{};

    void ensure_preset_compiled(u32 idx) noexcept {
        if (idx >= kMotionCount) return;
        const MotionPreset& mp = kMotionPresets[idx];
        auto& engine = vm::VM::get();

        if (mp.spanLogicFmt && mp.spanLogicFmt[0]) {
            const u16 curTid = spanTapes[idx];
            const vm::Tape* curTp = (curTid != 0u) ? engine.at(curTid) : nullptr;
            if (!curTp || curTp->key != spanKeys[idx]) {
                char expr[512]{};
                u32 pos = 0u;
                const float durMs = (mp.defaultDurMs > 0u) ? static_cast<float>(mp.defaultDurMs) : 1000.0f;
                append_substituted(expr, sizeof(expr), pos, mp.spanLogicFmt, durMs);
                const u16 tid = engine.compile(expr, pos, static_cast<u8>(HK_ADD));
                const vm::Tape* tp = engine.at(tid);
                spanTapes[idx] = tp ? tid : 0u;
                spanKeys[idx]  = tp ? tp->key : 0ULL;
            }
        } else {
            spanTapes[idx] = 0u;
            spanKeys[idx]  = 0ULL;
        }

        if (mp.unitLogicFmt && mp.unitLogicFmt[0]) {
            const u16 curUtid = unitTapes[idx];
            const vm::Tape* curUtp = (curUtid != 0u) ? engine.at(curUtid) : nullptr;
            if (!curUtp || curUtp->key != unitKeys[idx]) {
                char uexpr[512]{};
                u32 upos = 0u;
                const float durSec = (mp.defaultDurMs > 0u) ? (static_cast<float>(mp.defaultDurMs) * 0.001f) : 1.0f;
                append_substituted(uexpr, sizeof(uexpr), upos, mp.unitLogicFmt, durSec);
                const u16 utid = engine.compile(uexpr, upos, static_cast<u8>(HK_UNIT));
                const vm::Tape* utp = engine.at(utid);
                unitTapes[idx] = utp ? utid : 0u;
                unitKeys[idx]  = utp ? utp->key : 0ULL;
            }
        } else {
            unitTapes[idx] = 0u;
            unitKeys[idx]  = 0ULL;
        }
    }

    const float* evaluate_all(float nowMs) noexcept {
        constexpr float kCardPosScale = 0.24f;
        const float safeNowMs = (nowMs > 0.0f) ? nowMs : 0.0f;
        const float nowSec    = safeNowMs * 0.001f;
        const float beatPhase = std::fmod(nowSec * 1.4f, 1.0f);
        const float bassLevel = std::exp(-beatPhase * 5.0f);
        auto& engine = vm::VM::get();

        for (u32 idx = 0u; idx < kMotionCount && idx < PREVIEW_MOTION_MAX; ++idx) {
            ensure_preset_compiled(idx);
            const MotionPreset& mp = kMotionPresets[idx];
            const float phaseDurMs = (mp.defaultDurMs > 0u) ? static_cast<float>(mp.defaultDurMs) : 1000.0f;

            float tMs = safeNowMs;
            float durMs = 2000.0f;
            float remMs = 2000.0f;
            if (mp.phase == MotionPhase::In) {
                const float cycleMs = phaseDurMs + 850.0f;
                tMs   = std::fmod(safeNowMs, cycleMs);
                durMs = phaseDurMs;
                remMs = (durMs > tMs) ? (durMs - tMs) : 0.0f;
            } else if (mp.phase == MotionPhase::Out) {
                const float holdMs = 550.0f;
                durMs = holdMs + phaseDurMs;
                tMs   = std::fmod(safeNowMs, durMs);
                remMs = (durMs > tMs) ? (durMs - tMs) : 0.0f;
            }

            const float tSec   = tMs * 0.001f;
            const float durSec = (durMs > 1.0f) ? (durMs * 0.001f) : 0.001f;
            const float remSec = remMs * 0.001f;
            const float uNorm  = clamp(tSec / durSec, 0.0f, 1.0f);

            float baseDx = 0.0f, baseDy = 0.0f, baseSx = 1.0f, baseSy = 1.0f, baseRot = 0.0f, baseAlpha = 1.0f;

            if (spanTapes[idx] != 0u) {
                if (const vm::Tape* tp = engine.at(spanTapes[idx])) {
                    vm::Env env{};
                    env.in[vm::IN_T]      = tSec;
                    env.in[vm::IN_T_MS]   = tMs;
                    env.in[vm::IN_DT]     = tSec;
                    env.in[vm::IN_DUR]    = durSec;
                    env.in[vm::IN_DUR_MS] = durMs;
                    env.in[vm::IN_REM]    = remSec;
                    env.in[vm::IN_REM_MS] = remMs;
                    env.in[vm::IN_UDUR]   = phaseDurMs * 0.001f;
                    env.in[vm::IN_U]      = uNorm;
                    env.in[vm::IN_NOW]    = nowSec;
                    env.in[vm::IN_BASS]   = bassLevel;
                    env.in[vm::IN_IDX]    = 0.0f;
                    env.in[vm::IN_CNT]    = 1.0f;
                    env.in[vm::IN_NORM]   = 0.0f;
                    env.in[vm::IN_START]  = 0.0f;
                    env.in[vm::IN_SEED]   = 0.37f;
                    if (engine.exec(spanTapes[idx], env)) {
                        const u32 om = tp->outMask;
                        if (om & (1u << vm::OUT_DX))    baseDx += env.out[vm::OUT_DX] * kCardPosScale;
                        if (om & (1u << vm::OUT_DY))    baseDy += env.out[vm::OUT_DY] * kCardPosScale;
                        if (om & (1u << vm::OUT_SX))    baseSx *= env.out[vm::OUT_SX];
                        if (om & (1u << vm::OUT_SY))    baseSy *= env.out[vm::OUT_SY];
                        if (om & (1u << vm::OUT_ROT))   baseRot += env.out[vm::OUT_ROT];
                        if (om & (1u << vm::OUT_ALPHA)) baseAlpha *= clamp(env.out[vm::OUT_ALPHA], 0.0f, 1.0f);
                        if (tp->flags & vm::tf::FLOW) {
                            const float fw = clamp(env.out[vm::OUT_FLOW], 0.0f, 1.0f);
                            baseSx *= (0.30f + 0.70f * fw);
                        }
                    }
                }
            }

            const bool hasUnits = ((mp.flags & mp_f::HAS_UNITS) != 0u) && (unitTapes[idx] != 0u);
            for (u32 u = 0u; u < PREVIEW_UNITS_MAX; ++u) {
                float dx = baseDx, dy = baseDy, sx = baseSx, sy = baseSy, rot = baseRot, alpha = baseAlpha;
                if (hasUnits) {
                    if (const vm::Tape* utp = engine.at(unitTapes[idx])) {
                        const float startSec = static_cast<float>(u) * static_cast<float>(mp.staggerMs) * 0.001f;
                        const float dtSec    = tSec - startSec;
                        vm::Env uEnv{};
                        uEnv.in[vm::IN_T]      = tSec;
                        uEnv.in[vm::IN_T_MS]   = tMs;
                        uEnv.in[vm::IN_DT]     = dtSec;
                        uEnv.in[vm::IN_DUR]    = durSec;
                        uEnv.in[vm::IN_DUR_MS] = durMs;
                        uEnv.in[vm::IN_REM]    = remSec;
                        uEnv.in[vm::IN_REM_MS] = remMs;
                        uEnv.in[vm::IN_UDUR]   = phaseDurMs * 0.001f;
                        uEnv.in[vm::IN_U]      = uNorm;
                        uEnv.in[vm::IN_NOW]    = nowSec;
                        uEnv.in[vm::IN_BASS]   = bassLevel;
                        uEnv.in[vm::IN_IDX]    = static_cast<float>(u);
                        uEnv.in[vm::IN_CNT]    = static_cast<float>(PREVIEW_UNITS_MAX);
                        uEnv.in[vm::IN_NORM]   = static_cast<float>(u) / static_cast<float>(PREVIEW_UNITS_MAX - 1u);
                        uEnv.in[vm::IN_START]  = startSec;
                        uEnv.in[vm::IN_SEED]   = 0.37f;
                        if (engine.exec(unitTapes[idx], uEnv)) {
                            const u32 uom = utp->outMask;
                            if (uom & (1u << vm::OUT_DX))    dx += uEnv.out[vm::OUT_DX] * kCardPosScale;
                            if (uom & (1u << vm::OUT_DY))    dy += uEnv.out[vm::OUT_DY] * kCardPosScale;
                            if (uom & (1u << vm::OUT_SX))    sx *= uEnv.out[vm::OUT_SX];
                            if (uom & (1u << vm::OUT_SY))    sy *= uEnv.out[vm::OUT_SY];
                            if (uom & (1u << vm::OUT_ROT))   rot += uEnv.out[vm::OUT_ROT];
                            if (uom & (1u << vm::OUT_ALPHA)) alpha *= clamp(uEnv.out[vm::OUT_ALPHA], 0.0f, 1.0f);
                        }
                    }
                }
                out[idx][u][0] = dx;
                out[idx][u][1] = dy;
                out[idx][u][2] = sx;
                out[idx][u][3] = sy;
                out[idx][u][4] = rot;
                out[idx][u][5] = alpha;
            }
        }
        return &out[0][0][0];
    }
};

constexpr u32 PREVIEW_VIS_MAX = 16u;
constexpr u32 PREVIEW_GLSL_CAP = 8192u;
constexpr u32 PREVIEW_TAPE_FLOATS = 32u; // 8 vec4 slots

struct alignas(64) VisualPreviewBank {
    MultiArray<char, PREVIEW_VIS_MAX, PREVIEW_GLSL_CAP> glslBuf{};
    MultiArray<u32, PREVIEW_VIS_MAX>                    glslLen{};
    MultiArray<u16, PREVIEW_VIS_MAX>                    schemaIds{};
    MultiArray<float, PREVIEW_VIS_MAX, PREVIEW_TAPE_FLOATS> tapes{};

    static bool extract_first_fx(const char* json, float* outP, u32& outPCount, char* outLogic, u32 logicCap, u32& outLogicLen) noexcept {
        outPCount = 0u;
        outLogicLen = 0u;
        if (!json || !json[0]) return false;

        if (const char* pKey = std::strstr(json, "\"p\"")) {
            const char* lb = std::strchr(pKey, '[');
            const char* rb = lb ? std::strchr(lb, ']') : nullptr;
            if (lb && rb) {
                const char* cur = lb + 1;
                while (cur < rb && outPCount < 16u) {
                    while (cur < rb && (*cur == ' ' || *cur == ',' || *cur == '\t')) ++cur;
                    if (cur >= rb) break;
                    char* next = nullptr;
                    const float val = std::strtof(cur, &next);
                    if (next == cur) break;
                    outP[outPCount++] = val;
                    cur = next;
                }
            }
        }

        if (const char* lKey = std::strstr(json, "\"logic\"")) {
            const char* colon = std::strchr(lKey + 7, ':');
            const char* q0 = colon ? std::strchr(colon, '"') : nullptr;
            if (q0) {
                const char* cur = q0 + 1;
                while (*cur && *cur != '"' && outLogicLen + 2u < logicCap) {
                    if (*cur == '\\' && cur[1]) ++cur;
                    outLogic[outLogicLen++] = *cur++;
                }
                outLogic[outLogicLen] = '\0';
            }
        }
        return outLogicLen > 0u;
    }

    void ensure_compiled(u32 idx) noexcept {
        if (idx >= kVisualCount || idx >= PREVIEW_VIS_MAX) return;
        const VisualPreset& vp = kVisualPresets[idx];
        if (!vp.effectsJson || !vp.effectsJson[0]) {
            glslLen[idx] = 0u;
            schemaIds[idx] = 0u;
            return;
        }
        auto& reg = effect_registry::EffectRegistry::instance();
        const u16 prevSid = schemaIds[idx];
        if (prevSid != 0u && reg.get_schema(prevSid) != nullptr && glslLen[idx] > 0u) {
            return;
        }

        float pVals[16]{};
        u32 pCount = 0u;
        char logic[2048]{};
        u32 logicLen = 0u;
        if (!extract_first_fx(vp.effectsJson, pVals, pCount, logic, sizeof(logic), logicLen)) {
            glslLen[idx] = 0u;
            return;
        }

        const u16 tid = vm::VM::get().compile(logic, logicLen, static_cast<u8>(HK_ADD));
        const vm::Tape* tp = vm::VM::get().at(tid);
        const u16 sid = tp ? tp->schema : 0u;
        const char* fn = (sid != 0u) ? reg.schema_glsl_fn(sid) : nullptr;
        if (sid == 0u || !fn) {
            glslLen[idx] = 0u;
            return;
        }

        schemaIds[idx] = sid;
        for (u32 k = 0u; k < PREVIEW_TAPE_FLOATS; ++k) tapes[idx][k] = 0.0f;
        tapes[idx][0] = 0.5f;   // _cur_time
        tapes[idx][1] = 0.0f;   // env
        tapes[idx][2] = 360.0f; // virtual preview width
        tapes[idx][3] = 360.0f; // virtual preview height

        u32 optCnt = 0u;
        if (const auto* opts = reg.schema_params(sid, optCnt)) {
            for (u32 i = 0u; i < optCnt; ++i) {
                const auto& opt = opts[i];
                const char* pname = reg.param_name(opt);
                if (!pname || opt.regOff == 0xFFFFu) continue;
                int pIdx = -1;
                if (pname[0] == 'p' && pname[1] == '_' && pname[2] >= '0' && pname[2] <= '9') {
                    pIdx = std::atoi(pname + 2);
                } else if (pname[0] == 'p' && pname[1] >= '0' && pname[1] <= '9') {
                    pIdx = std::atoi(pname + 1);
                }
                if (pIdx >= 0 && static_cast<u32>(pIdx) < pCount && (4u + opt.regOff) < PREVIEW_TAPE_FLOATS) {
                    tapes[idx][4u + opt.regOff] = pVals[pIdx];
                }
            }
        }

        char* dst = &glslBuf[idx][0];
        u32 pos = 0u;
        append_json_lit(dst, PREVIEW_GLSL_CAP, pos,
            "#version 300 es\n"
            "precision highp float;\n"
            "uniform sampler2D u_srcTex;\n"
            "uniform sampler2D u_noiseAtlas;\n"
            "uniform vec2 u_res;\n"
            "uniform vec4 u_tape[8];\n"
            "in vec2 v_uv;\n"
            "out vec4 fragColor;\n"
            "float fx_sat(float x) { return clamp(x, 0.0, 1.0); }\n"
            "vec2 fx_sat(vec2 x) { return clamp(x, 0.0, 1.0); }\n"
            "vec3 fx_sat(vec3 x) { return clamp(x, 0.0, 1.0); }\n"
            "vec4 fx_sat(vec4 x) { return clamp(x, 0.0, 1.0); }\n");
        append_json_lit(dst, PREVIEW_GLSL_CAP, pos, fn);
        char tail[160]{};
        std::snprintf(tail, sizeof(tail),
            "\nvoid main() {\n    fragColor = fx_ext_%u(u_srcTex, v_uv, 0);\n}\n",
            static_cast<unsigned>(sid));
        append_json_lit(dst, PREVIEW_GLSL_CAP, pos, tail);
        glslLen[idx] = pos;
    }
};

inline MotionPreviewBank& motion_preview_bank() noexcept {
    static MotionPreviewBank bank{};
    return bank;
}

inline VisualPreviewBank& visual_preview_bank() noexcept {
    static VisualPreviewBank bank{};
    return bank;
}

} // namespace

const float* eval_motion_previews(float nowMs) noexcept {
    return motion_preview_bank().evaluate_all(nowMs);
}

const char* visual_preview_glsl(u32 visualIdx, u32& outLen) noexcept {
    outLen = 0u;
    if (visualIdx >= kVisualCount || visualIdx >= PREVIEW_VIS_MAX) return "";
    auto& bank = visual_preview_bank();
    bank.ensure_compiled(visualIdx);
    outLen = bank.glslLen[visualIdx];
    return (outLen > 0u) ? &bank.glslBuf[visualIdx][0] : "";
}

const float* visual_preview_tape(u32 visualIdx) noexcept {
    if (visualIdx >= kVisualCount || visualIdx >= PREVIEW_VIS_MAX) return nullptr;
    auto& bank = visual_preview_bank();
    bank.ensure_compiled(visualIdx);
    return &bank.tapes[visualIdx][0];
}

} // namespace txt
} // namespace stockcut
