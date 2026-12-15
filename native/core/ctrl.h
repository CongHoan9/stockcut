// ============================================================================
// native/core/ctrl.h
// CORE CONTROL FRAMEWORK — ABSOLUTE ANONYMITY (Block<N, B> + CRTP + CtrlReg)
// ----------------------------------------------------------------------------
// Re-architects native/property/item.h in-place:
// 1. Minimal Enums ONLY for template/classification: Kind (u8) & Hook (u8).
//    Zero property/flag/dep enums — all attributes are raw bit/reg addresses
//    documented in BIT_AND_REGISTER_DICTIONARY.txt (Sections 2.6 & 2.7).
// 2. Pure Data Structs: EVERY Control (Panel, Bg, Video, Image, Path, Text,
//    Lyric, Audio, Fx) and CtrlNode IS a Block<N, B> (0 OOP member bloat!).
//    - CtrlNode = Block<4, 1> (32B): tree + typeId + .effects[] head + hook/dep bits
//    - Fx       = Ctrl<Fx, Block<4, 1>> (32B): algebraWord + slab slice + hookId + nextFx
// 3. CtrlReg: Load-Once Control Type & Hook Registry (WPF baseId inheritance,
//    flattened hook table, zero virtual, zero allocation).
// ============================================================================
#pragma once

#include <concepts>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include "types.h"
#include "memory.h"
#include "ds.h"
#include "hash.h"
#include "../geom/rect.h"
#include "../property/block.h"

namespace stockcut {

// ============================================================================
// 1. MINIMAL TEMPLATE / CLASSIFICATION ENUMS ONLY (Kind & Hook)
// ============================================================================
enum class Kind : u8 {
    None  = 0u,
    Panel = 1u,
    Bg    = 2u,
    Video = 3u,
    Image = 4u,
    Path  = 5u,
    Text  = 6u,
    Audio = 7u,
    Fx    = 8u,
    Nb    = 9u
};

enum Hook : u8 {
    HK_CREATE    = 0u,  // [COLD] OnInit / OnCreate
    HK_ADD       = 1u,  // [COLD] OnAdd(Unit& / Child&)
    HK_READY     = 2u,  // [COLD] OnTreeReady
    HK_LAYOUT    = 3u,  // [WARM/HOT] OnGeom (TimeMap / Trim / GlyphLayout)
    HK_ENTER     = 4u,  // [HOT]  OnEnter
    HK_EXIT      = 5u,  // [HOT]  OnExit
    HK_EVAL      = 6u,  // [HOT]  OnEval
    HK_CHILD     = 7u,  // [HOT]  OnEvaluateChild
    HK_GLYPH     = 8u,  // [HOT]  OnEvalUnit / OnEvaluateGlyph
    HK_FX_UPD    = 9u,  // [HOT]  OnEffectUpdate
    HK_FX_ALG    = 10u, // [HOT]  OnEffectAlgebra
    HK_RENDER    = 11u, // [HOT]  OnRender(Spec&)
    HK_EMIT      = 12u, // [COLD/WARM] OnEmit(UnitSink&) — item -> Units[]
    HK_SAMPLE    = 13u, // [HOT/GPU]   OnSample(uv/vtx) / OnComposite(Panel)
    HK_NB        = 14u,
    // Canonical short aliases (0 extra enum ordinals)
    HK_INIT      = HK_CREATE,
    HK_GEOM      = HK_LAYOUT,
    HK_UNIT      = HK_GLYPH,
    HK_COMPOSITE = HK_SAMPLE
};

[[nodiscard]] constexpr u32 hk_bit(Hook h) noexcept {
    return 1u << static_cast<u32>(h);
}

// Stockfish numeric ordinal arithmetic: MediaType[1..6] == Kind[2..7] - 1 (0 switch, 0 jump table!)
static_assert(static_cast<u32>(MediaType::Background) + 1u == static_cast<u32>(Kind::Bg) &&
              static_cast<u32>(MediaType::Video)      + 1u == static_cast<u32>(Kind::Video) &&
              static_cast<u32>(MediaType::Image)      + 1u == static_cast<u32>(Kind::Image) &&
              static_cast<u32>(MediaType::Path)       + 1u == static_cast<u32>(Kind::Path) &&
              static_cast<u32>(MediaType::Text)       + 1u == static_cast<u32>(Kind::Text) &&
              static_cast<u32>(MediaType::Audio)      + 1u == static_cast<u32>(Kind::Audio),
              "MediaType[1..6] must map bijectively to Kind[2..7] via +1");

[[nodiscard]] constexpr Kind ctrl_kind(MediaType m) noexcept {
    const u32 idx = static_cast<u32>(m);
    return ((idx - 1u) < 6u) ? static_cast<Kind>(idx + 1u) : Kind::None;
}

[[nodiscard]] constexpr MediaType ctrl_media(Kind k) noexcept {
    const u32 idx = static_cast<u32>(k);
    return ((idx - 2u) < 6u) ? static_cast<MediaType>(idx - 1u) : MediaType::None;
}

[[nodiscard]] constexpr const char* ctrl_kind_name(Kind k) noexcept {
    constexpr MultiArray<const char*, static_cast<usize>(Kind::Nb)> kNames = {{
        "", "div", "background", "video", "image", "path", "text", "audio", "effect"
    }};
    const u32 idx = static_cast<u32>(k);
    return (idx < static_cast<u32>(Kind::Nb)) ? kNames[idx] : "";
}

[[nodiscard]] constexpr u32 ctrl_hash_n(const char* s, u32 len) noexcept {
    return fnv1a_32_norm_n(s, len);
}

[[nodiscard]] constexpr u32 ctrl_hash(const char* s) noexcept {
    return fnv1a_32_norm(s);
}

// Single-source O(1) Hook lookup table (0 switch, 0 new structs!)
consteval MultiArray<u64, 64> build_hook_lut() noexcept {
    constexpr MultiArray<u64, 24> kEntries = {{
        (static_cast<u64>(ctrl_hash("onInit"))          << 32) | static_cast<u64>(HK_INIT),
        (static_cast<u64>(ctrl_hash("onCreate"))        << 32) | static_cast<u64>(HK_INIT),
        (static_cast<u64>(ctrl_hash("onAdd"))           << 32) | static_cast<u64>(HK_ADD),
        (static_cast<u64>(ctrl_hash("onAddNext"))       << 32) | static_cast<u64>(HK_ADD),
        (static_cast<u64>(ctrl_hash("onReady"))         << 32) | static_cast<u64>(HK_READY),
        (static_cast<u64>(ctrl_hash("onTreeReady"))     << 32) | static_cast<u64>(HK_READY),
        (static_cast<u64>(ctrl_hash("onGeom"))          << 32) | static_cast<u64>(HK_GEOM),
        (static_cast<u64>(ctrl_hash("onLayout"))        << 32) | static_cast<u64>(HK_GEOM),
        (static_cast<u64>(ctrl_hash("onEnter"))         << 32) | static_cast<u64>(HK_ENTER),
        (static_cast<u64>(ctrl_hash("onExit"))          << 32) | static_cast<u64>(HK_EXIT),
        (static_cast<u64>(ctrl_hash("onEval"))          << 32) | static_cast<u64>(HK_EVAL),
        (static_cast<u64>(ctrl_hash("onEvaluate"))      << 32) | static_cast<u64>(HK_EVAL),
        (static_cast<u64>(ctrl_hash("onChild"))         << 32) | static_cast<u64>(HK_CHILD),
        (static_cast<u64>(ctrl_hash("onEvalUnit"))      << 32) | static_cast<u64>(HK_UNIT),
        (static_cast<u64>(ctrl_hash("onUnit"))          << 32) | static_cast<u64>(HK_UNIT),
        (static_cast<u64>(ctrl_hash("onGlyph"))         << 32) | static_cast<u64>(HK_UNIT),
        (static_cast<u64>(ctrl_hash("onFxUpdate"))      << 32) | static_cast<u64>(HK_FX_UPD),
        (static_cast<u64>(ctrl_hash("onEffectUpdate"))  << 32) | static_cast<u64>(HK_FX_UPD),
        (static_cast<u64>(ctrl_hash("onFxAlgebra"))     << 32) | static_cast<u64>(HK_FX_ALG),
        (static_cast<u64>(ctrl_hash("onEffectAlgebra")) << 32) | static_cast<u64>(HK_FX_ALG),
        (static_cast<u64>(ctrl_hash("onRender"))        << 32) | static_cast<u64>(HK_RENDER),
        (static_cast<u64>(ctrl_hash("onEmit"))          << 32) | static_cast<u64>(HK_EMIT),
        (static_cast<u64>(ctrl_hash("onSample"))        << 32) | static_cast<u64>(HK_SAMPLE),
        (static_cast<u64>(ctrl_hash("onComposite"))     << 32) | static_cast<u64>(HK_SAMPLE)
    }};
    MultiArray<u64, 64> tbl{};
    for (usize i = 0u; i < 24u; ++i) {
        const u32 h = static_cast<u32>(kEntries[i] >> 32);
        u32 idx = (h ^ (h >> 16)) & 63u;
        while (tbl[idx] != 0ULL) idx = (idx + 1u) & 63u;
        tbl[idx] = kEntries[i] | 0x100ULL;
    }
    return tbl;
}
inline constexpr MultiArray<u64, 64> kHookLut = build_hook_lut();

[[nodiscard]] constexpr Hook parse_hook(const char* s) noexcept {
    if (!s || !s[0]) return HK_NB;
    const u32 h = ctrl_hash(s);
    u32 idx = (h ^ (h >> 16)) & 63u;
    for (;;) {
        const u64 e = kHookLut[idx];
        if (e == 0ULL) return HK_NB;
        if (static_cast<u32>(e >> 32) == h) return static_cast<Hook>(e & 0xFFu);
        idx = (idx + 1u) & 63u;
    }
}
static_assert(parse_hook("onInit") == HK_INIT && parse_hook("onGlyph") == HK_UNIT &&
              parse_hook("onComposite") == HK_SAMPLE, "kHookLut compile-time verification");

// ============================================================================
// 2. ANONYMOUS BIT & REGISTER ADDRESS TABLES (ZERO PROPERTY ENUMS!)
//    Physical layout documented in BIT_AND_REGISTER_DICTIONARY.txt (2.6 & 2.7)
// ============================================================================

// 2.1. CtrlNode = Block<4, 1> (32B) raw addresses
namespace cn_b {
    constexpr usize HOOKS     = 0u;  // 16 bits [0..15]  : active Hook bitmask (HK_CREATE..HK_SAMPLE)
    constexpr usize DEPS      = 16u; // 6 bits  [16..21] : dep bits (0:time, 1:audio, 2:owner, 3:glyph/unit, 4:fx, 5:state)
    constexpr usize DEP_TIME  = 16u; // 1 bit
    constexpr usize DEP_AUDIO = 17u; // 1 bit
    constexpr usize DEP_OWNER = 18u; // 1 bit
    constexpr usize DEP_GLYPH = 19u; // 1 bit
    constexpr usize DEP_FX    = 20u; // 1 bit
    constexpr usize DEP_STATE = 21u; // 1 bit
    constexpr usize KIND      = 22u; // 4 bits  [22..25] : Kind (0..8)
    constexpr usize FX_CNT    = 26u; // 8 bits  [26..33] : .effects[] count
    constexpr usize ENABLED   = 34u; // 1 bit
    constexpr usize ACTIVE    = 37u; // 1 bit
    constexpr usize PANEL     = 38u; // 1 bit
    constexpr usize HAS_UNITS = 39u; // 1 bit : item has emitted Units in unit::Arena
    constexpr usize HAS_SPEC  = 40u; // 1 bit : item has custom Spec in Specs
    constexpr usize STATE_OFF = 48u; // 16 bits [48..63] : CtrlReg state slab offset (0xFFFF = none)
}

namespace cn_r {
    constexpr usize TREE0 = 0u; // u32: lo16 = parent,    hi16 = firstChild
    constexpr usize TREE1 = 1u; // u32: lo16 = lastChild, hi16 = nextSib
    constexpr usize LINK  = 2u; // u32: lo16 = typeId,    hi16 = fxHead
    constexpr usize UID   = 3u; // u32: uid
}

// Raw 6-bit dependency mask helpers (bit 0..5 -> shifts into cn_b::DEPS)
constexpr u32 DEP_NONE  = 0u;
constexpr u32 DEP_TIME  = 1u << 0;
constexpr u32 DEP_AUDIO = 1u << 1;
constexpr u32 DEP_OWNER = 1u << 2;
constexpr u32 DEP_GLYPH = 1u << 3;
constexpr u32 DEP_FX    = 1u << 4;
constexpr u32 DEP_STATE = 1u << 5;

// 2.2. Fx = Ctrl<Fx, Block<4, 1>> (32B) raw addresses
//      bits.words[0]   = 64-bit algebraWord
//      active.words[0] = packed header (schemaId:16 | floatCnt:8 | bitWords:8 | targetSlot:16 | flags:16)
namespace fx_h {
    constexpr u32 SCHEMA_SH = 0u;  // 16 bits
    constexpr u32 FLOATS_SH = 16u; // 8 bits
    constexpr u32 BWORDS_SH = 24u; // 8 bits
    constexpr u32 TARGET_SH = 32u; // 16 bits
    constexpr u32 FLAGS_SH  = 48u; // 16 bits
    constexpr u16 F_ACTIVE  = 1u << 0;
    constexpr u16 F_DIRTY   = 1u << 1;
    constexpr u16 F_MPASS   = 1u << 2;
}

namespace fx_r {
    constexpr usize HASH = 0u; // u32: canonical effectHash
    constexpr usize ROFF = 1u; // u32: float offset in EffectArena::regSlab
    constexpr usize BOFF = 2u; // u32: u64 offset in EffectArena::bitSlab
    constexpr usize LINK = 3u; // u32: lo16 = hookId, hi16 = nextFx
}

// Raw u16 pair pack/unpack inside 32-bit Block register (0 branches)
[[nodiscard]] constexpr u32 pack_u16(u16 lo, u16 hi) noexcept {
    return static_cast<u32>(lo) | (static_cast<u32>(hi) << 16);
}
[[nodiscard]] constexpr u16 lo_u16(u32 v) noexcept { return static_cast<u16>(v & 0xFFFFu); }
[[nodiscard]] constexpr u16 hi_u16(u32 v) noexcept { return static_cast<u16>((v >> 16) & 0xFFFFu); }

// ============================================================================
// 3. RAW LIFECYCLE DATA PACKET (HookCtx — PURE DATA, NO METHODS)
//    bits: bit 0 = cancel
// ============================================================================
struct alignas(64) HookCtx {
    void*       pos;   // Position<>*
    void*       fx;    // EffectArena*
    void*       specs; // Specs* (per-Position GPU spec store, 0 global!)
    const void* audio; // const AudioMap* (per-Position audio script, 0 global!)
    void*       blk;   // active Block*
    void*       arg;   // stage payload*
    double      t;     // global nowMs
    double      lt;    // local ms
    float       bass;  // audio envelope
    u32         slot;  // ctrl slot
    u32         sub;   // sub index
    u32         bits;  // anonymous context/return bits (bit 0 = cancel)
};
static_assert(std::is_standard_layout_v<HookCtx>);

using HookFn  = void (*)(HookCtx& ctx) noexcept;
using BcRunFn = void (*)(u16 bcId, HookCtx& ctx) noexcept;

// ============================================================================
// 4. CRTP EMPTY-BASE CONTROL HIERARCHY OVER PURE Block<N, B> (0B OVERHEAD)
// ============================================================================
template <typename D, typename S>
struct alignas(alignof(S)) Ctrl : public S {
    using Storage = S;

    [[nodiscard]] [[gnu::always_inline]] inline D& self() noexcept {
        return static_cast<D&>(*this);
    }
    [[nodiscard]] [[gnu::always_inline]] inline const D& self() const noexcept {
        return static_cast<const D&>(*this);
    }
};

template <typename D, typename B>
struct alignas(alignof(B)) VisCtrl : public Ctrl<D, B> {
    using BlockType = B;
    static constexpr bool kSpatial = true;
    static constexpr bool kAudio   = false;
    static constexpr bool kFx      = false;

    [[nodiscard]] [[gnu::always_inline]] inline Rect<float> box() const noexcept {
        const Vec4f r = this->template get_value<Vec4f, 0u>();
        return { r.x, r.y, r.z, r.w };
    }
    [[gnu::always_inline]] inline void set_box(const Rect<float>& r) noexcept {
        this->template set_value<0u>(Vec4f{ r.x0, r.y0, r.x1, r.y1 });
    }
};

template <typename D>
struct alignas(16) MediaCtrl : public VisCtrl<D, Block<16, 1>> {
    static constexpr bool kMedia     = true;
    static constexpr bool kContainer = false;
    static constexpr Mask<u64[1]> kLerpMask  = Mask<u64[1]>(0x0000FFFFULL);
    static constexpr Mask<u64[1]> kColorMask = Mask<u64[1]>(0ULL);
    static constexpr Mask<u64[1]> kStepMask  = Mask<u64[1]>(0ULL);
};

// ============================================================================
// 5. CONCRETE CONTROLS — EVERY ONE IS A PURE Block<N, B>
// ============================================================================
struct alignas(16) Panel : public VisCtrl<Panel, Block<16, 1>> {
    static constexpr Kind      kKind       = Kind::Panel;
    static constexpr MediaType mediaType   = MediaType::None;
    static constexpr bool      kMedia      = false;
    static constexpr bool      kContainer  = true;
    static constexpr bool      kContinuous = false;
    static constexpr bool      kHasAudio   = false;
    static constexpr bool      kOpaque     = false;
    static constexpr Mask<u64[1]> kLerpMask  = Mask<u64[1]>(0x0000FFFFULL);
    static constexpr Mask<u64[1]> kColorMask = Mask<u64[1]>(0ULL);
    static constexpr Mask<u64[1]> kStepMask  = Mask<u64[1]>(0ULL);
};

struct alignas(16) Bg : public VisCtrl<Bg, Block<16, 1>> {
    static constexpr Kind      kKind       = Kind::Bg;
    static constexpr MediaType mediaType   = MediaType::Background;
    static constexpr bool      kMedia      = false;
    static constexpr bool      kContainer  = false;
    static constexpr bool      kContinuous = false;
    static constexpr bool      kHasAudio   = false;
    static constexpr bool      kOpaque     = true;
    static constexpr Mask<u64[1]> kLerpMask  = Mask<u64[1]>(0x0000FFFFULL);
    static constexpr Mask<u64[1]> kColorMask = Mask<u64[1]>(0ULL);
    static constexpr Mask<u64[1]> kStepMask  = Mask<u64[1]>(0ULL);
};

struct alignas(16) Video : public MediaCtrl<Video> {
    static constexpr Kind      kKind       = Kind::Video;
    static constexpr MediaType mediaType   = MediaType::Video;
    static constexpr bool      kContinuous = true;
    static constexpr bool      kHasAudio   = true;
    static constexpr bool      kOpaque     = true;
};

struct alignas(16) Image : public MediaCtrl<Image> {
    static constexpr Kind      kKind       = Kind::Image;
    static constexpr MediaType mediaType   = MediaType::Image;
    static constexpr bool      kContinuous = false;
    static constexpr bool      kHasAudio   = false;
    static constexpr bool      kOpaque     = true;
};

struct alignas(16) Path : public VisCtrl<Path, Block<24, 1>> {
    static constexpr Kind      kKind       = Kind::Path;
    static constexpr MediaType mediaType   = MediaType::Path;
    static constexpr bool      kMedia      = false;
    static constexpr bool      kContainer  = false;
    static constexpr bool      kContinuous = false;
    static constexpr bool      kHasAudio   = false;
    static constexpr bool      kOpaque     = false;
    static constexpr Mask<u64[1]> kLerpMask  = Mask<u64[1]>(0x00783FFFULL);
    static constexpr Mask<u64[1]> kColorMask = Mask<u64[1]>(0x0003C000ULL);
    static constexpr Mask<u64[1]> kStepMask  = Mask<u64[1]>(0x00840000ULL);
};

struct alignas(16) Text : public VisCtrl<Text, Block<24, 1>> {
    static constexpr Kind      kKind       = Kind::Text;
    static constexpr MediaType mediaType   = MediaType::Text;
    static constexpr bool      kMedia      = false;
    static constexpr bool      kContainer  = true;
    static constexpr bool      kContinuous = false;
    static constexpr bool      kHasAudio   = false;
    static constexpr bool      kOpaque     = false;
    static constexpr Mask<u64[1]> kLerpMask  = Mask<u64[1]>(0x0060FFFFULL);
    static constexpr Mask<u64[1]> kColorMask = Mask<u64[1]>(0x00070000ULL);
    static constexpr Mask<u64[1]> kStepMask  = Mask<u64[1]>(0x00980000ULL);
};

struct alignas(16) Audio : public Ctrl<Audio, Block<16, 1>> {
    using BlockType = Block<16, 1>;
    static constexpr Kind      kKind       = Kind::Audio;
    static constexpr MediaType mediaType   = MediaType::Audio;
    static constexpr bool      kSpatial    = false;
    static constexpr bool      kMedia      = false;
    static constexpr bool      kContainer  = false;
    static constexpr bool      kAudio      = true;
    static constexpr bool      kFx         = false;
    static constexpr bool      kContinuous = true;
    static constexpr bool      kHasAudio   = true;
    static constexpr bool      kOpaque     = false;
    static constexpr Mask<u64[1]> kLerpMask  = Mask<u64[1]>(0x0000FFFFULL);
    static constexpr Mask<u64[1]> kColorMask = Mask<u64[1]>(0ULL);
    static constexpr Mask<u64[1]> kStepMask  = Mask<u64[1]>(0ULL);
};

// ============================================================================
// 6. Fx : Ctrl<Fx, Block<4, 1>> (EXACT 32B PURE ANONYMOUS BLOCK — 0 OOP FIELDS!)
// ============================================================================
struct alignas(32) Fx : public Ctrl<Fx, Block<4, 1>> {
    static constexpr Kind kKind       = Kind::Fx;
    static constexpr bool kSpatial    = false;
    static constexpr bool kMedia      = false;
    static constexpr bool kContainer  = false;
    static constexpr bool kAudio      = false;
    static constexpr bool kFx         = true;
    static constexpr bool kContinuous = false;
    static constexpr bool kHasAudio   = false;
    static constexpr bool kOpaque     = false;

    [[gnu::always_inline]] inline void reset() noexcept {
        set_bit_word<0u>(0ULL);
        set_active_word<0u>(static_cast<u64>(INVALID_U16) << fx_h::TARGET_SH);
        set_value<fx_r::HASH>(0u);
        set_value<fx_r::ROFF>(0u);
        set_value<fx_r::BOFF>(0u);
        set_value<fx_r::LINK>(pack_u16(0u, INVALID_U16));
    }

    // Raw anonymous accessors over Block<4, 1> (0 bytes overhead)
    [[nodiscard]] [[gnu::always_inline]] inline u64 algebra() const noexcept { return get_bit_word<0u>(); }
    [[nodiscard]] [[gnu::always_inline]] inline u16 schema()  const noexcept { return static_cast<u16>(get_active_word<0u>() & 0xFFFFULL); }
    [[nodiscard]] [[gnu::always_inline]] inline u8  floats()  const noexcept { return static_cast<u8>((get_active_word<0u>() >> fx_h::FLOATS_SH) & 0xFFULL); }
    [[nodiscard]] [[gnu::always_inline]] inline u8  bwords()  const noexcept { return static_cast<u8>((get_active_word<0u>() >> fx_h::BWORDS_SH) & 0xFFULL); }
    [[nodiscard]] [[gnu::always_inline]] inline u16 target()  const noexcept { return static_cast<u16>((get_active_word<0u>() >> fx_h::TARGET_SH) & 0xFFFFULL); }
    [[nodiscard]] [[gnu::always_inline]] inline u16 flags()   const noexcept { return static_cast<u16>((get_active_word<0u>() >> fx_h::FLAGS_SH) & 0xFFFFULL); }
    [[nodiscard]] [[gnu::always_inline]] inline u32 hash()    const noexcept { return get_value<u32, fx_r::HASH>(); }
    [[nodiscard]] [[gnu::always_inline]] inline u32 roff()    const noexcept { return get_value<u32, fx_r::ROFF>(); }
    [[nodiscard]] [[gnu::always_inline]] inline u32 boff()    const noexcept { return get_value<u32, fx_r::BOFF>(); }
    [[nodiscard]] [[gnu::always_inline]] inline u16 hook_id() const noexcept { return lo_u16(get_value<u32, fx_r::LINK>()); }
    [[nodiscard]] [[gnu::always_inline]] inline u16 next_fx() const noexcept { return hi_u16(get_value<u32, fx_r::LINK>()); }
    [[nodiscard]] [[gnu::always_inline]] inline bool on()     const noexcept { return (flags() & fx_h::F_ACTIVE) != 0u; }

    [[gnu::always_inline]] inline void set_hdr(u16 sid, u8 fc, u8 bw, u16 tgt, u16 fl) noexcept {
        set_active_word<0u>(static_cast<u64>(sid) |
                            (static_cast<u64>(fc)  << fx_h::FLOATS_SH) |
                            (static_cast<u64>(bw)  << fx_h::BWORDS_SH) |
                            (static_cast<u64>(tgt) << fx_h::TARGET_SH) |
                            (static_cast<u64>(fl)  << fx_h::FLAGS_SH));
    }
    [[gnu::always_inline]] inline void set_target(u16 tgt) noexcept {
        set_active_word<0u>((get_active_word<0u>() & ~(0xFFFFULL << fx_h::TARGET_SH)) |
                            (static_cast<u64>(tgt) << fx_h::TARGET_SH));
    }
    [[gnu::always_inline]] inline void set_flags(u16 fl) noexcept {
        set_active_word<0u>((get_active_word<0u>() & ~(0xFFFFULL << fx_h::FLAGS_SH)) |
                            (static_cast<u64>(fl) << fx_h::FLAGS_SH));
    }
    [[gnu::always_inline]] inline void or_flags(u16 fl) noexcept {
        set_active_word<0u>(get_active_word<0u>() | (static_cast<u64>(fl) << fx_h::FLAGS_SH));
    }
    [[gnu::always_inline]] inline void set_link(u16 hkId, u16 nxt) noexcept {
        set_value<fx_r::LINK>(pack_u16(hkId, nxt));
    }

    [[gnu::always_inline]] inline void init_defaults_memcpy(
        u64* __restrict bitSlab,
        float* __restrict regSlab,
        const float* __restrict schemaDefaultRegs
    ) const noexcept {
        const u32 bo = boff();
        const u32 bw = static_cast<u32>(bwords());
        for (u32 b = 0u; b < bw; ++b) bitSlab[bo + b] = 0ULL;
        const u32 fc = static_cast<u32>(floats());
        if (fc > 0u && schemaDefaultRegs) {
            std::memcpy(regSlab + roff(), schemaDefaultRegs, static_cast<usize>(fc) * sizeof(float));
        }
    }

    // 4-channel u_tape[o] header contract: (timeSec, wetMix, bass, itemAlpha)
    [[nodiscard]] [[gnu::always_inline]] inline u16 pack_to_tape(
        const float* __restrict regSlab,
        float timeSec,
        float wetMix,
        float bass,
        float itemAlpha,
        float* __restrict outTapeFloats,
        u32 maxOutVec4s
    ) const noexcept {
        const u32 fc = static_cast<u32>(floats());
        const u32 totalVec4s = 1u + ((fc + 3u) >> 2);
        if (totalVec4s > maxOutVec4s) return 0u;
        outTapeFloats[0] = timeSec;
        outTapeFloats[1] = wetMix;
        outTapeFloats[2] = bass;
        outTapeFloats[3] = itemAlpha;
        if (fc > 0u) {
            std::memcpy(outTapeFloats + 4u, regSlab + roff(), static_cast<usize>(fc) * sizeof(float));
        }
        return static_cast<u16>(totalVec4s);
    }
};

// ============================================================================
// 7. CONCEPT CtrlLike, SINGLE-SOURCE CtrlOf<MediaType> & visit_ctrl
// ============================================================================
template <typename T>
concept CtrlLike = requires {
    typename T::Storage;
    { T::kKind }       -> std::convertible_to<Kind>;
    { T::kSpatial }    -> std::convertible_to<bool>;
    { T::kMedia }      -> std::convertible_to<bool>;
    { T::kAudio }      -> std::convertible_to<bool>;
    { T::kFx }         -> std::convertible_to<bool>;
    { T::kContinuous } -> std::convertible_to<bool>;
};

static_assert(CtrlLike<Panel> && sizeof(Panel) == 80  && std::is_standard_layout_v<Panel> && std::is_trivially_copyable_v<Panel>);
static_assert(CtrlLike<Bg>    && sizeof(Bg)    == 80  && std::is_standard_layout_v<Bg>    && std::is_trivially_copyable_v<Bg>);
static_assert(CtrlLike<Video> && sizeof(Video) == 80  && std::is_standard_layout_v<Video> && std::is_trivially_copyable_v<Video>);
static_assert(CtrlLike<Image> && sizeof(Image) == 80  && std::is_standard_layout_v<Image> && std::is_trivially_copyable_v<Image>);
static_assert(CtrlLike<Path>  && sizeof(Path)  == 112 && std::is_standard_layout_v<Path>  && std::is_trivially_copyable_v<Path>);
static_assert(CtrlLike<Text>  && sizeof(Text)  == 112 && std::is_standard_layout_v<Text>  && std::is_trivially_copyable_v<Text>);
static_assert(CtrlLike<Audio> && sizeof(Audio) == 80  && std::is_standard_layout_v<Audio> && std::is_trivially_copyable_v<Audio>);
static_assert(CtrlLike<Fx>    && sizeof(Fx)    == 32  && std::is_standard_layout_v<Fx>    && std::is_trivially_copyable_v<Fx>);

template <MediaType M> struct CtrlOf { using type = Panel; };
template <> struct CtrlOf<MediaType::Background> { using type = Bg; };
template <> struct CtrlOf<MediaType::Video>      { using type = Video; };
template <> struct CtrlOf<MediaType::Image>      { using type = Image; };
template <> struct CtrlOf<MediaType::Path>       { using type = Path; };
template <> struct CtrlOf<MediaType::Text>       { using type = Text; };
template <> struct CtrlOf<MediaType::Audio>      { using type = Audio; };

template <Kind K> struct CtrlOfKind { using type = Panel; };
template <> struct CtrlOfKind<Kind::Bg>    { using type = Bg; };
template <> struct CtrlOfKind<Kind::Video> { using type = Video; };
template <> struct CtrlOfKind<Kind::Image> { using type = Image; };
template <> struct CtrlOfKind<Kind::Path>  { using type = Path; };
template <> struct CtrlOfKind<Kind::Text>  { using type = Text; };
template <> struct CtrlOfKind<Kind::Audio> { using type = Audio; };
template <> struct CtrlOfKind<Kind::Fx>    { using type = Fx; };

template <u32 Idx = static_cast<u32>(Kind::Panel), typename Fn>
[[gnu::always_inline]] inline decltype(auto) visit_ctrl(Kind k, Fn&& fn) noexcept {
    if constexpr (Idx >= static_cast<u32>(Kind::Nb)) {
        return fn(Panel{});
    } else {
        if (static_cast<u32>(k) == Idx) {
            return fn(typename CtrlOfKind<static_cast<Kind>(Idx)>::type{});
        }
        return visit_ctrl<Idx + 1u>(k, static_cast<Fn&&>(fn));
    }
}

// ============================================================================
// 8. CtrlNode = PURE ANONYMOUS Block<4, 1> (32B, 0 NAMED OOP FIELDS!)
//    All reads/writes go straight through Block::get_value / Block::set_value.
// ============================================================================
using CtrlNode = Block<4, 1>;
static_assert(sizeof(CtrlNode) == 32 && std::is_standard_layout_v<CtrlNode> && std::is_trivially_copyable_v<CtrlNode>);

namespace cn {
    [[gnu::always_inline]] inline void init(CtrlNode& n) noexcept {
        n.set_bit_word<0u>((1ULL << cn_b::ENABLED) | (static_cast<u64>(INVALID_U16) << cn_b::STATE_OFF));
        n.set_active_word<0u>(0ULL);
        n.set_value<cn_r::TREE0>(pack_u16(INVALID_U16, INVALID_U16));
        n.set_value<cn_r::TREE1>(pack_u16(INVALID_U16, INVALID_U16));
        n.set_value<cn_r::LINK>(pack_u16(0u, INVALID_U16));
        n.set_value<cn_r::UID>(0u);
    }

    [[nodiscard]] [[gnu::always_inline]] inline u16  parent(const CtrlNode& n) noexcept   { return lo_u16(n.get_value<u32, cn_r::TREE0>()); }
    [[nodiscard]] [[gnu::always_inline]] inline u16  first(const CtrlNode& n) noexcept    { return hi_u16(n.get_value<u32, cn_r::TREE0>()); }
    [[nodiscard]] [[gnu::always_inline]] inline u16  last(const CtrlNode& n) noexcept     { return lo_u16(n.get_value<u32, cn_r::TREE1>()); }
    [[nodiscard]] [[gnu::always_inline]] inline u16  next(const CtrlNode& n) noexcept     { return hi_u16(n.get_value<u32, cn_r::TREE1>()); }
    [[nodiscard]] [[gnu::always_inline]] inline u16  type_id(const CtrlNode& n) noexcept  { return lo_u16(n.get_value<u32, cn_r::LINK>()); }
    [[nodiscard]] [[gnu::always_inline]] inline u16  fx_head(const CtrlNode& n) noexcept  { return hi_u16(n.get_value<u32, cn_r::LINK>()); }
    [[nodiscard]] [[gnu::always_inline]] inline u32  uid(const CtrlNode& n) noexcept      { return n.get_value<u32, cn_r::UID>(); }
    [[nodiscard]] [[gnu::always_inline]] inline u32  hooks(const CtrlNode& n) noexcept    { return n.get_value<u32, cn_b::HOOKS, 16>(); }
    [[nodiscard]] [[gnu::always_inline]] inline u32  deps(const CtrlNode& n) noexcept     { return n.get_value<u32, cn_b::DEPS, 6>(); }
    [[nodiscard]] [[gnu::always_inline]] inline Kind kind(const CtrlNode& n) noexcept     { return static_cast<Kind>(n.get_value<u8, cn_b::KIND, 4>()); }
    [[nodiscard]] [[gnu::always_inline]] inline u8   fx_cnt(const CtrlNode& n) noexcept   { return n.get_value<u8, cn_b::FX_CNT, 8>(); }
    [[nodiscard]] [[gnu::always_inline]] inline u16  state_off(const CtrlNode& n) noexcept{ return n.get_value<u16, cn_b::STATE_OFF, 16>(); }
    [[nodiscard]] [[gnu::always_inline]] inline bool has_hook(const CtrlNode& n, Hook h) noexcept { return (hooks(n) & hk_bit(h)) != 0u; }
    [[nodiscard]] [[gnu::always_inline]] inline bool has_dep(const CtrlNode& n, u32 d) noexcept   { return (deps(n) & d) != 0u; }
    [[nodiscard]] [[gnu::always_inline]] inline bool has_units(const CtrlNode& n) noexcept        { return n.get_value<bool, cn_b::HAS_UNITS, 1>(); }
    [[nodiscard]] [[gnu::always_inline]] inline bool has_spec(const CtrlNode& n) noexcept         { return n.get_value<bool, cn_b::HAS_SPEC, 1>(); }

    [[gnu::always_inline]] inline void set_parent(CtrlNode& n, u16 v) noexcept    { n.set_value<cn_r::TREE0>(pack_u16(v, first(n))); }
    [[gnu::always_inline]] inline void set_first(CtrlNode& n, u16 v) noexcept     { n.set_value<cn_r::TREE0>(pack_u16(parent(n), v)); }
    [[gnu::always_inline]] inline void set_last(CtrlNode& n, u16 v) noexcept      { n.set_value<cn_r::TREE1>(pack_u16(v, next(n))); }
    [[gnu::always_inline]] inline void set_next(CtrlNode& n, u16 v) noexcept      { n.set_value<cn_r::TREE1>(pack_u16(last(n), v)); }
    [[gnu::always_inline]] inline void set_type_id(CtrlNode& n, u16 v) noexcept   { n.set_value<cn_r::LINK>(pack_u16(v, fx_head(n))); }
    [[gnu::always_inline]] inline void set_fx_head(CtrlNode& n, u16 v) noexcept   { n.set_value<cn_r::LINK>(pack_u16(type_id(n), v)); }
    [[gnu::always_inline]] inline void set_uid(CtrlNode& n, u32 v) noexcept       { n.set_value<cn_r::UID>(v); }
    [[gnu::always_inline]] inline void set_hooks(CtrlNode& n, u32 m) noexcept     { n.set_value<cn_b::HOOKS, 16>(m); }
    [[gnu::always_inline]] inline void set_deps(CtrlNode& n, u32 d) noexcept      { n.set_value<cn_b::DEPS, 6>(d); }
    [[gnu::always_inline]] inline void set_kind(CtrlNode& n, Kind k) noexcept     { n.set_value<cn_b::KIND, 4>(static_cast<u8>(k)); }
    [[gnu::always_inline]] inline void set_fx_cnt(CtrlNode& n, u8 c) noexcept     { n.set_value<cn_b::FX_CNT, 8>(c); }
    [[gnu::always_inline]] inline void set_state_off(CtrlNode& n, u16 o) noexcept { n.set_value<cn_b::STATE_OFF, 16>(o); }
    [[gnu::always_inline]] inline void set_units(CtrlNode& n, bool v) noexcept    { n.set_value<cn_b::HAS_UNITS, 1>(v); }
    [[gnu::always_inline]] inline void set_spec(CtrlNode& n, bool v) noexcept     { n.set_value<cn_b::HAS_SPEC, 1>(v); }
} // namespace cn

// ============================================================================
// 9. LOAD-ONCE CONTROL REGISTRY (16-HOOK FLATTENED OVERRIDE CHAINS + WPF baseId)
//    Supports Replace / Before / After / Detach flattened at Cold Path (0 virtual).
// ============================================================================
constexpr u32 MAX_CTRL_DEFS    = 256u;  // typeId 1..255
constexpr u32 MAX_CTRL_ALIASES = 128u;
constexpr u32 MAX_CTRL_STATES  = 4096u; // lazy float slab (e.g. 512 * 8 floats)
constexpr u32 MAX_HOOK_CHAIN   = 4u;    // Up to 4 flattened stages per hook (Before/After)

namespace cd_m {
    constexpr u8 F_BUILTIN = 1u << 0;
    constexpr u8 F_INST    = 1u << 1;
    constexpr u8 F_JSON    = 1u << 2; // Defined by JSON "controls" (cleared by reset_json())
}

// Hot Runtime Dispatch Descriptor (0 Cold fields & 0 dead padding bytes; Cacheline 0 holds hot mask + chainLen!)
struct alignas(64) CtrlDef {
    u16 hookMask;                             //  0.. 1 : Flattened active hook bitmask (0 -> 0ns hot skip!)
    u16 idVal;                                //  2.. 3 : 1..N
    u16 baseVal;                              //  4.. 5 : Parent typeId (0 = root)
    u8  depMask;                              //  6     : Flattened 6-bit dependency mask
    u8  kindVal;                              //  7     : Kind (0..8)
    u8  flagVal;                              //  8     : cd_m::F_*
    MultiArray<u8, HK_NB>                     chainLen; //  9..22 : Flattened active stage count per hook (0..4)
    u8  totalStages;                          // 23     : Sum of chainLen[] baked once (zero-gap align for bcChain!)
    MultiArray<u16, HK_NB, MAX_HOOK_CHAIN>    bcChain;  // 24..135 (112B, 2B aligned, ends at 136 % 8 == 0!)
    MultiArray<HookFn, HK_NB, MAX_HOOK_CHAIN> fnChain;  // 136..   (8B aligned on both wasm32 & x64, ZERO gaps!)

    [[nodiscard]] constexpr u32  hooks()    const noexcept { return static_cast<u32>(hookMask); }
    [[nodiscard]] constexpr u32  deps()     const noexcept { return static_cast<u32>(depMask); }
    [[nodiscard]] constexpr Kind kind()     const noexcept { return static_cast<Kind>(kindVal); }
    [[nodiscard]] constexpr u8   flags()    const noexcept { return flagVal; }
    [[nodiscard]] constexpr u16  id()       const noexcept { return idVal; }
    [[nodiscard]] constexpr u16  base()     const noexcept { return baseVal; }
    [[nodiscard]] constexpr bool builtin()  const noexcept { return (flagVal & cd_m::F_BUILTIN) != 0u; }
    [[nodiscard]] constexpr bool inst()     const noexcept { return (flagVal & cd_m::F_INST) != 0u; }
    [[nodiscard]] constexpr bool from_json() const noexcept { return (flagVal & cd_m::F_JSON) != 0u; }
};
static_assert(offsetof(CtrlDef, bcChain) == 24u && offsetof(CtrlDef, fnChain) == 136u,
              "CtrlDef must have zero internal padding gaps");

// Cold Authoring Defaults for Text Span OnAdd & 2-Axis TextPreset (0B in Hot CtrlDef!)
struct CtrlAddDefaults {
    float flowBefore          = 1.0f;
    float flowDefault         = 1.0f;
    u32   spanTracksJsonStart = 0u; // Source JSON byte offset of control's declarative "spanTracks":{...}
    u32   spanTracksJsonEnd   = 0u; // Source JSON byte end offset (0 = none)
    u16   spanTape        = 0u; // Compiled vm::Tape for per-span autonomous entrance/loop/exit
    u16   unitTape        = 0u; // Compiled vm::Tape for sub-units (word/char) inside each span
    u16   staggerMs       = 0u;
    u16   inDurMs         = 0u; // Optional override duration for "in" motion preset (0 = preset default)
    u16   outDurMs        = 0u; // Optional override duration for "out" motion preset (0 = preset default)
    u8    splitMode       = 0u; // 0=WholeSpan, 1=Word, 2=Char(Grapheme)
    u8    visualPresetId  = 0u; // Axis 1: built-in VisualPreset ID (0 = none)
    u8    inPresetId      = 0u; // Axis 2: built-in MotionPhase::In ID (0 = none)
    u8    loopPresetId    = 0u; // Axis 2: built-in MotionPhase::Loop ID (0 = none)
    u8    outPresetId     = 0u; // Axis 2: built-in MotionPhase::Out ID (0 = none)
    u8    flags           = 0u; // b0=flowBefore, b1=flowDefault, b2=spanTape, b3=split/unit, b4=in, b5=loop, b6=out, b7=spanKf
};
static_assert(sizeof(CtrlAddDefaults) == 32u && std::is_standard_layout_v<CtrlAddDefaults>);

// Cold Authoring Metadata (isolated from 60 FPS hot L1 — touched ONLY during reg/find/hook/bake!)
// Tightly packed largest-alignment-first with ZERO explicit pad bytes!
struct alignas(32) CtrlMeta {
    MultiArray<HookFn, HK_NB> ownFn;
    u32 ops;            // 2 bits x 14 hooks (0=Replace, 1=Before, 2=After, 3=Detach)
    u32 hash;           // Canonical FNV-1a name hash
    u32 defaultFxStart; // Source JSON byte offset of default "effects":[...] (0 = none)
    u32 defaultFxEnd;   // Source JSON byte end offset (0 = none)
    u32 initJsonStart;  // Source JSON byte offset of "onInit" (string DSL or array of spans; 0 = none)
    u32 initJsonEnd;    // Source JSON byte end offset (0 = none)
    CtrlAddDefaults addDef; // Cold-path default Span OnAdd policy (inherited in bake())
    MultiArray<u16, HK_NB>    ownBc;
    u16 ownMask;        // Own declared hook bits (including Detach)
    u16 detachMask;     // Explicitly detached hooks on this type
    u16 propNodeIdx;    // Cold TemplateArena slot index (0 = none/root sentinel)
    u8  ownDepMask;     // Own 6-bit dependency mask
    MultiArray<char, 25>      name;

    [[nodiscard]] constexpr u8 op_of(u32 h) const noexcept { return static_cast<u8>((ops >> (h * 2u)) & 3u); }
    constexpr void set_op(u32 h, u8 op) noexcept {
        const u32 sh = h * 2u;
        ops = (ops & ~(3u << sh)) | ((static_cast<u32>(op) & 3u) << sh);
    }
};

struct CtrlAlias {
    u32 hash;
    u32 id;
};
static_assert(sizeof(CtrlAlias) == 8u && std::is_standard_layout_v<CtrlAlias>);

class CtrlReg {
public:
    enum class Op : u8 { Replace = 0u, Before = 1u, After = 2u, Detach = 3u };

    [[nodiscard]] static constexpr Op parse_op(const char* s) noexcept {
        if (!s || !s[0]) return Op::Replace;
        const u32 h = ctrl_hash(s);
        return (h == ctrl_hash("before")) ? Op::Before
             : (h == ctrl_hash("after"))  ? Op::After
             : (h == ctrl_hash("detach")) ? Op::Detach
                                          : Op::Replace;
    }

    static CtrlReg& get() noexcept;
    static CtrlReg& live() noexcept;
    static CtrlReg* set_active_override(CtrlReg* reg) noexcept;

    void clone_base_from(const CtrlReg& src) noexcept;
    void swap_with(CtrlReg& o) noexcept;

    void clear_all() noexcept;
    void reset_user() noexcept;
    void reset_json() noexcept;
    void reset_state() noexcept;

    [[nodiscard]] u16 builtin(Kind k) const noexcept;

    u16  reg(const char* name, const char* baseName) noexcept;
    u16  reg_from(const char* name, u16 baseId) noexcept;
    u16  reg_json(const char* name, u16 baseId) noexcept;
    void set_base(u16 id, u16 baseId) noexcept;
    void set_prop_node(u16 id, u16 nodeIdx) noexcept;
    [[nodiscard]] u16 prop_node(u16 id) const noexcept;
    void set_default_fx(u16 id, u32 start, u32 end) noexcept;
    [[nodiscard]] bool default_fx(u16 id, u32& outStart, u32& outEnd) const noexcept;
    void set_init_json(u16 id, u32 start, u32 end) noexcept;
    [[nodiscard]] bool init_json(u16 id, u32& outStart, u32& outEnd) const noexcept;
    void set_add_defaults(u16 id, const CtrlAddDefaults& def) noexcept;
    [[nodiscard]] CtrlAddDefaults add_defaults(u16 id) const noexcept;
    void alias(u16 id, const char* aliasName) noexcept;
    u16  clone(u16 baseId) noexcept;

    bool hook(u16 id, Hook hk, HookFn fn, u32 dep = DEP_NONE) noexcept;
    bool hook(u16 id, Hook hk, Op op, HookFn fn, u32 dep = DEP_NONE) noexcept;
    bool set_bc(u16 id, Hook hk, u16 bcId, u32 dep = DEP_NONE) noexcept;
    bool set_bc(u16 id, Hook hk, Op op, u16 bcId, u32 dep = DEP_NONE) noexcept;
    bool detach(u16 id, Hook hk) noexcept;

    void set_bc_runner(BcRunFn runner) noexcept { bcRun_ = runner; }
    void bake() noexcept;

    [[nodiscard]] u16 find_hash(u32 h) const noexcept;
    [[nodiscard]] u16 find(const char* name) const noexcept { return find_hash(ctrl_hash(name)); }
    [[nodiscard]] const CtrlDef* def(u16 id) const noexcept;
    [[nodiscard]] u32 count() const noexcept { return count_; }
    [[nodiscard]] u32 builtin_count() const noexcept { return builtinCount_; }
    [[nodiscard]] u32 gen() const noexcept { return gen_; }

    // Compile-time templated dispatch (0 overhead check) & runtime Hook dispatch
    template <Hook H>
    [[gnu::always_inline]] inline void call(u16 id, HookCtx& ctx) const noexcept {
        call(id, H, ctx);
    }
    void call(u16 id, Hook hk, HookCtx& ctx) const noexcept;
    void call_base(u16 id, Hook hk, HookCtx& ctx) const noexcept;

    u16 alloc_state(u16 floats = 8u) noexcept;
    [[nodiscard]] float* state(u16 off) noexcept;
    [[nodiscard]] const float* state(u16 off) const noexcept;

private:
    void ensure_init() noexcept;
    void ensure_def_cap(u32 needed) noexcept;
    u16  add_builtin(const char* name, Kind k, u16 baseId = 0u) noexcept;

    // Hot/Cold split dynamic slabs (states_ = 0B unless alloc_state() called!)
    MultiArray<CtrlDef[], 64>   defs_;
    MultiArray<CtrlMeta[], 64>  metas_;
    MultiArray<CtrlAlias[], 64> aliases_;
    MultiArray<float[], 64>     states_;
    MultiArray<u16, static_cast<usize>(Kind::Nb)> builtinIds_;
    BcRunFn bcRun_    = nullptr;
    u32 count_        = 0u;
    u32 builtinCount_ = 0u;
    u32 aliasCount_   = 0u;
    u32 stateUsed_    = 0u;
    u32 gen_          = 1u;
    bool inited_      = false;
    bool dirtyBake_   = false;
};

} // namespace stockcut
