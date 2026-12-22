// ============================================================================
// native/core/arch.h
// Stockfish-Style Compile-Time Target Architecture Traits (0 Structs / Law Q8)
// ----------------------------------------------------------------------------
// Exactly one of STOCKCUT_ARCH_DESKTOP or STOCKCUT_ARCH_MOBILE is selected at
// compile time via native/build_native.py --arch desktop|mobile|all.
// Zero runtime `if (isMobile)` branching in hot paths: unused branches are
// dead-code eliminated by the C++20 compiler (`if constexpr` + `#if`).
// ============================================================================
#pragma once

#include "types.h"
#include "ds.h"

#if !defined(STOCKCUT_ARCH_DESKTOP) && !defined(STOCKCUT_ARCH_MOBILE)
#define STOCKCUT_ARCH_DESKTOP 1
#endif
#if defined(STOCKCUT_ARCH_DESKTOP) && defined(STOCKCUT_ARCH_MOBILE)
#error "Exactly one of STOCKCUT_ARCH_DESKTOP or STOCKCUT_ARCH_MOBILE must be defined"
#endif

namespace stockcut::arch {

#if defined(STOCKCUT_ARCH_MOBILE)
inline constexpr bool kIsMobile              = true;
inline constexpr bool kIsDesktop             = false;
inline constexpr u32  kArchId                = 1u; // 0 = Desktop, 1 = Mobile
inline constexpr u32  kL2TileDim             = 512u;  // ~1.8 MB ping-pong fits Adreno/Mali/Apple GMEM
inline constexpr u32  kTexArrayMaxDim        = 2048u; // Prevents 85 MB 4096^2 RGBA8 slices on LPDDR
inline constexpr MultiArray<u32, 4> kTexArrayTierDim   = {{ 256u, 512u, 1024u, 2048u }};
inline constexpr MultiArray<i32, 4> kTexArrayMipLevels = {{ 5, 6, 6, 6 }};
inline constexpr u32  kMaxGlyphPx            = 128u;
inline constexpr u32  kMaxPathRasterDim      = 1024u;
inline constexpr u32  kRegimeAtlasDim        = 512u;
inline constexpr u32  kRegimeAtlasPageDim    = 1024u; // 2x2 512^2 tiles on 1 GL_TEXTURE_2D page
inline constexpr u32  kRegimeAtlasPages      = 2u;
inline constexpr bool kAggressiveTbdrDiscard = true;
inline constexpr bool kEnableGpuLmr          = true;
inline constexpr bool kEnableTemporalReproj  = true;
inline constexpr bool kPreferCompressedArray = true;
#else
inline constexpr bool kIsMobile              = false;
inline constexpr bool kIsDesktop             = true;
inline constexpr u32  kArchId                = 0u; // 0 = Desktop, 1 = Mobile
inline constexpr u32  kL2TileDim             = 1024u; // ~7.4 MB ping-pong fits Desktop L2 cache
inline constexpr u32  kTexArrayMaxDim        = 4096u;
inline constexpr MultiArray<u32, 4> kTexArrayTierDim   = {{ 512u, 1024u, 2048u, 4096u }};
inline constexpr MultiArray<i32, 4> kTexArrayMipLevels = {{ 10, 11, 12, 13 }};
inline constexpr u32  kMaxGlyphPx            = 384u;  // Exact match with renderer.cpp kMaxAtlasGlyphPx
inline constexpr u32  kMaxPathRasterDim      = 2048u;
inline constexpr u32  kRegimeAtlasDim        = 1024u;
inline constexpr u32  kRegimeAtlasPageDim    = 2048u; // 2x2 1024^2 tiles on 1 GL_TEXTURE_2D page
inline constexpr u32  kRegimeAtlasPages      = 2u;
inline constexpr bool kAggressiveTbdrDiscard = false;
inline constexpr bool kEnableGpuLmr          = false; // Dead-code eliminated -> 0B, Bit-Exact MAE=0
inline constexpr bool kEnableTemporalReproj  = false;
inline constexpr bool kPreferCompressedArray = false;
#endif

// L2 tile ping-pong budget derived directly from kL2TileDim (2 targets * 4 B/px)
inline constexpr u64 kL2TileBudgetBytes =
    static_cast<u64>(kL2TileDim - 64u) * static_cast<u64>(kL2TileDim - 64u) * 2ULL * 4ULL;

// 1-shot Hardware Capability Bitmask (populated once at boot via _wasm_render_set_hw_caps)
inline constexpr u32 HW_CAP_ASTC       = 1u << 0; // WEBGL_compressed_texture_astc
inline constexpr u32 HW_CAP_ETC2       = 1u << 1; // WEBGL_compressed_texture_etc (optional in WebGL2)
inline constexpr u32 HW_CAP_BPTC_BC7   = 1u << 2; // EXT_texture_compression_bptc
inline constexpr u32 HW_CAP_S3TC       = 1u << 3; // WEBGL_compressed_texture_s3tc
inline constexpr u32 HW_CAP_TIMER_Q    = 1u << 4; // EXT_disjoint_timer_query_webgl2
inline constexpr u32 HW_CAP_PAR_SHADER = 1u << 5; // KHR_parallel_shader_compile
inline constexpr u32 HW_CAP_CB_FLOAT   = 1u << 6; // EXT_color_buffer_float (R11F_G11F_B10F renderable)

static_assert(kIsDesktop != kIsMobile, "Target architecture must be strictly Desktop or Mobile");
static_assert(kTexArrayTierDim[3] == kTexArrayMaxDim, "Top texture-array tier must equal kTexArrayMaxDim");
static_assert(kRegimeAtlasPageDim == kRegimeAtlasDim * 2u, "Regime atlas page must hold 2x2 tiles cleanly");

} // namespace stockcut::arch
