// ============================================================================
// native/text/preset.h
// SSOT 2-AXIS COMPOSABLE TEXT PRESET REGISTRY (VISUAL TEMPLATES + MOTION IN/LOOP/OUT)
// ----------------------------------------------------------------------------
// Stockfish Data-Structure-Centric Design:
//   - Axis 1 (VisualPreset): Typography + Color + Real Bundled Font + GPU FX JSON.
//   - Axis 2 (MotionPreset): 3 CapCut Phases (In / Loop / Out), compiled ONCE at
//     Cold Path into 1 deduplicated vm::Tape (spanTape + optional unitTape).
//   - Zero Hot-Path Overhead: SpanMeta stays 64B (1 L1 cacheline), 0 preset lookups
//     at 60 FPS, 0 JS preset duplication (Tab TEXT reads catalog JSON directly from C++).
// ============================================================================
#pragma once

#include <cstdint>
#include "../core/types.h"
#include "../core/ds.h"
#include "../core/ctrl.h"
#include "../core/parse.h"

namespace stockcut {
namespace txt {

enum class MotionPhase : u8 {
    In   = 0u,
    Loop = 1u,
    Out  = 2u,
    Nb   = 3u
};

namespace vp_f {
    constexpr u8 NONE      = 0u;
    constexpr u8 ITALIC    = 1u << 0;
    constexpr u8 UPPERCASE = 1u << 1;
}

namespace mp_f {
    constexpr u8 NONE        = 0u;
    constexpr u8 FLOW_BEFORE = 1u << 0; // Explicitly sets flowBefore (e.g. flow-expand)
    constexpr u8 HAS_UNITS   = 1u << 1; // Drives sub-units via unitTape + splitMode/stagger
}

struct VisualPreset {
    u8          id;             // 1..N (0 = none)
    const char* key;            // Canonical slug ("perfecto", "super", ...)
    const char* label;          // Uppercase display title
    const char* category;       // "trending" | "neon" | "editorial"
    const char* fontFamily;     // Bundled font family in Asset/font/fonts.json
    u16         fontWeight;     // 100..900
    u8          flags;          // vp_f::*
    float       letterSpacing;  // px
    float       fontSize;       // Default insertion font-size (px)
    const char* colorCss;       // CSS4 color string
    const char* bgColorCss;     // Optional CSS4 background color (nullptr = transparent)
    const char* effectsJson;    // Optional JSON array compiled via compileEffectsArrayInto
    const char* accentCss;      // Accent hex for Tab TEXT card preview
};

struct MotionPreset {
    u8          id;             // 1..M (0 = none)
    MotionPhase phase;          // In | Loop | Out
    const char* key;            // Canonical slug ("fade-in", "slide-up", "float", "fade-out", ...)
    const char* label;          // Uppercase display title
    u16         defaultDurMs;   // Default phase duration (ms; 0 for Loop)
    float       flowBefore;     // Used when (flags & mp_f::FLOW_BEFORE) != 0
    u8          splitMode;      // 0=WholeSpan, 1=Word, 2=Char
    u16         staggerMs;      // Per-unit stagger (ms)
    u8          flags;          // mp_f::*
    const char* spanLogicFmt;   // VM expression template ($D -> duration ms)
    const char* unitLogicFmt;   // Optional unit-level VM expression template ($D -> duration sec)
};

// Pure read-only table views (0 heap allocation)
[[nodiscard]] Span<const VisualPreset> all_visual_presets() noexcept;
[[nodiscard]] Span<const MotionPreset> all_motion_presets() noexcept;

[[nodiscard]] const VisualPreset* find_visual_preset(StringSpan key) noexcept;
[[nodiscard]] const VisualPreset* visual_preset_by_id(u8 id) noexcept;

[[nodiscard]] const MotionPreset* find_motion_preset(StringSpan key) noexcept;
[[nodiscard]] const MotionPreset* find_motion_preset_for_phase(StringSpan key, MotionPhase phase) noexcept;
[[nodiscard]] const MotionPreset* motion_preset_by_id(u8 id) noexcept;

// Explicit "none" / "off" / "" check for phase override clearing
[[nodiscard]] bool is_preset_none_token(StringSpan key) noexcept;

// Cold-Path 3-Phase Fusion Compiler:
// Composes (inId + loopId + outId + optional customSpanLogic/customUnitLogic) into ONE
// Zobrist64-deduplicated vm::Tape for SpanMeta::spanTape (and optional SpanMeta::unitTape).
// Returns true if any motion tape / flow / split setting was emitted.
bool compose_motion_into_defaults(
    CtrlAddDefaults& ioDef,
    const char* customSpanLogic = nullptr,
    const char* customUnitLogic = nullptr
) noexcept;

// Zero-copy static JSON catalog exported to JS Tab TEXT UI (single source of truth!)
[[nodiscard]] const char* preset_catalog_json(u32& outLen) noexcept;

// Real C++ VM evaluator for ALL 25 MotionPresets (0 JS/CSS animation simulation!):
// Output slab layout: [presetIdx][unitIdx (0..3)][6 floats: dx, dy, sx, sy, rotRad, alpha]
constexpr u32 PREVIEW_MOTION_MAX      = 32u;
constexpr u32 PREVIEW_UNITS_MAX       = 4u;
constexpr u32 PREVIEW_FLOATS_PER_UNIT = 6u;
constexpr u32 PREVIEW_MOTION_STRIDE   = PREVIEW_UNITS_MAX * PREVIEW_FLOATS_PER_UNIT; // 24 floats

[[nodiscard]] const float* eval_motion_previews(float nowMs) noexcept;

// Real C++-transpiled WebGL2 GLSL ES 3.00 fragment shader & std140 u_tape[8] for VisualPreset cards
[[nodiscard]] const char* visual_preview_glsl(u32 visualIdx, u32& outLen) noexcept;
[[nodiscard]] const float* visual_preview_tape(u32 visualIdx) noexcept;

} // namespace txt
} // namespace stockcut
