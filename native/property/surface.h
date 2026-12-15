// ============================================================================
// native/property/surface.h
// UNIVERSAL CSS SURFACE BLOCK (Surface = Block<20, 1>, 96B) & FLAT MASK SLAB
// ----------------------------------------------------------------------------
// Zero-duplication SSOT across all visual node types:
// - Surface::reg[0..17] : corners, border, box-shadow, object-fit/pos, clip
// - Surface::reg[18]    : u32 Mask handle into Position::maskSlab_ (0 = none)
// - surf::Layer (64B)   : 1 L1 cacheline, precomputed dirX/dirY (0 trig in HP),
//                         zero legacySingle hack, SSOT urlOff into Slab::urls
// - surf::Slab          : Lazy flat contiguous arena (0B heap until masked)
// ============================================================================
#pragma once

#include "block.h"
#include "media.h"
#include <cmath>
#include <cstring>

namespace stockcut {

using Surface = Block<20, 1>;
static_assert(sizeof(Surface) == 96 && alignof(Surface) == 16 &&
              std::is_standard_layout_v<Surface> && std::is_trivially_copyable_v<Surface>);

namespace surf {

enum class Fit : u8 {
    Fill      = 0u,
    Contain   = 1u,
    Cover     = 2u,
    None      = 3u,
    ScaleDown = 4u
};

enum class Stroke : u8 {
    None   = 0u,
    Solid  = 1u,
    Dashed = 2u,
    Dotted = 3u
};

enum class Clip : u8 {
    None    = 0u,
    Circle  = 1u,
    Ellipse = 2u,
    Inset   = 3u
};

enum class Kind : u8 {
    None    = 0u,
    Linear  = 1u,
    Radial  = 2u,
    Conic   = 3u,
    Texture = 4u
};

enum class Shape : u8 {
    Ellipse = 0u,
    Circle  = 1u
};

enum class Extent : u8 {
    FarthestCorner = 0u,
    ClosestSide    = 1u,
    ClosestCorner  = 2u,
    FarthestSide   = 3u,
    Explicit       = 4u
};

enum class Mode : u8 {
    MatchSource = 0u,
    Alpha       = 1u,
    Luminance   = 2u
};

enum class Repeat : u8 {
    Repeat   = 0u,
    NoRepeat = 1u,
    RepeatX  = 2u,
    RepeatY  = 3u
};

enum class Size : u8 {
    Auto     = 0u,
    Explicit = 1u,
    Contain  = 2u,
    Cover    = 3u
};

namespace reg {
    constexpr usize RADIUS_TL     = 0;  // Top-left corner radius (px)
    constexpr usize RADIUS_TR     = 1;  // Top-right corner radius (px)
    constexpr usize RADIUS_BR     = 2;  // Bottom-right corner radius (px)
    constexpr usize RADIUS_BL     = 3;  // Bottom-left corner radius (px)
    constexpr usize BORDER_WIDTH  = 4;  // Stroke width (px)
    constexpr usize SHADOW_BLUR   = 5;  // Box shadow blur radius (px)
    constexpr usize SHADOW_OFF_X  = 6;  // Box shadow offset X (px)
    constexpr usize SHADOW_OFF_Y  = 7;  // Box shadow offset Y (px)
    constexpr usize SHADOW_SPREAD = 8;  // Box shadow spread radius (px)
    constexpr usize OBJ_POS_X     = 9;  // object-position X ratio [0..1] (default 0.5)
    constexpr usize OBJ_POS_Y     = 10; // object-position Y ratio [0..1] (default 0.5)
    constexpr usize BORDER_COLOR  = 11; // u32 packed 0xAABBGGRR
    constexpr usize SHADOW_COLOR  = 12; // u32 packed 0xAABBGGRR
    constexpr usize CLIP_P0       = 13; // circle: cxNorm | ellipse: rxPx(<0 auto) | inset: topPx
    constexpr usize CLIP_P1       = 14; // circle: cyNorm | ellipse: ryPx(<0 auto) | inset: rightPx
    constexpr usize CLIP_P2       = 15; // circle: rPx(<0 auto) | ellipse: cxNorm | inset: bottomPx
    constexpr usize CLIP_P3       = 16; // ellipse: cyNorm | inset: leftPx
    constexpr usize CLIP_P4       = 17; // inset: cornerRadiusPx
    constexpr usize MASK_HANDLE   = 18; // u32 packed ((layerOff + 1) << 8) | layerCount (0 = none)
} // namespace reg

namespace bit {
    constexpr usize FIT_LO      = 0;  // 3 bits (0..2): Fit
    constexpr usize STROKE_LO   = 3;  // 2 bits (3..4): Stroke
    constexpr usize SHADOW_IN   = 5;  // 1 bit  (5)
    constexpr usize CLIP_LO     = 6;  // 2 bits (6..7): Clip
    constexpr usize HAS_RADIUS  = 8;  // 1 bit  (8)
    constexpr usize HAS_BORDER  = 9;  // 1 bit  (9)
    constexpr usize HAS_SHADOW  = 10; // 1 bit  (10)
    constexpr usize HAS_CLIP    = 11; // 1 bit  (11)
    constexpr usize HAS_MASK    = 12; // 1 bit  (12): CSS mask-image / -webkit-mask-image
    constexpr u64 kSdfEdgeBits  = (1ULL << HAS_RADIUS) | (1ULL << HAS_BORDER) | (1ULL << HAS_SHADOW) |
                                  (1ULL << HAS_CLIP) | (1ULL << HAS_MASK);
} // namespace bit

// Lerp regs: 0..10 & 13..17 (0x0003E7FF); Color regs: 11..12 (0x00001800); reg[18] MASK_HANDLE never animated
using TrackCodec = Codec<Surface, MediaType::Background, 0x0003E7FFULL, 0x00001800ULL>;
static_assert(sizeof(TrackCodec) == 96 && std::is_trivially_copyable_v<TrackCodec>);

[[nodiscard]] inline Surface make_default() noexcept {
    Surface s{};
    s.clear();
    s.template set_value<reg::OBJ_POS_X>(0.5f);
    s.template set_value<reg::OBJ_POS_Y>(0.5f);
    return s;
}

[[nodiscard]] inline Key hash(const Surface& s) noexcept {
    Key h = s.template get_bit_word<0u>() * SPLITMIX_MUL1;
    for (usize i = 0; i < Surface::kFloatCount; ++i) {
        const u32 bits = s.template get_value<u32, 4>(i);
        if (bits != 0u) {
            h = (h ^ (static_cast<u64>(bits) + (i * HASH_GOLDEN_64))) * SPLITMIX_MUL2;
        }
    }
    return h ^ (h >> 31);
}

[[nodiscard]] [[gnu::always_inline]] inline bool has_alpha_cut(const Surface& sf) noexcept {
    const u8 fit = sf.template get_value<u8, bit::FIT_LO, 3>();
    return sf.template get_value<bool, bit::HAS_RADIUS, 1>() ||
           sf.template get_value<bool, bit::HAS_BORDER, 1>() ||
           sf.template get_value<bool, bit::HAS_SHADOW, 1>() ||
           sf.template get_value<bool, bit::HAS_CLIP, 1>() ||
           sf.template get_value<bool, bit::HAS_MASK, 1>() ||
           (fit == static_cast<u8>(Fit::Contain)) ||
           (fit == static_cast<u8>(Fit::None)) ||
           (fit == static_cast<u8>(Fit::ScaleDown));
}

[[nodiscard]] [[gnu::always_inline]] inline bool is_circle(const Surface* sf, float bw, float bh) noexcept {
    if (!sf || !sf->template get_value<bool, bit::HAS_RADIUS, 1>()) return false;
    if (bw <= 0.0f || bh <= 0.0f || std::fabs(bw - bh) > 1.0f) return false;
    const float thr = 0.495f * ((bw < bh) ? bw : bh);
    return sf->template get_value<float, reg::RADIUS_TL>() >= thr &&
           sf->template get_value<float, reg::RADIUS_TR>() >= thr &&
           sf->template get_value<float, reg::RADIUS_BR>() >= thr &&
           sf->template get_value<float, reg::RADIUS_BL>() >= thr;
}

inline constexpr u32 kMaxLayers = 4u;
inline constexpr u32 kMaxStops  = 32u;

struct Stop {
    float pos   = 0.0f; // Normalized [0..1] if isPx==0, else CSS px along gradient axis
    float alpha = 1.0f; // Resolved opacity [0..1] (or luma*a for luminance mode)
    u8    isPx  = 0u;
    u8    pad[3]{};
};
static_assert(sizeof(Stop) == 12 && std::is_trivially_copyable_v<Stop>);

// Compact 64-byte (exact 1 L1 Cacheline) CSS Mask Layer descriptor:
// Precomputes (dirX, dirY) at parse time -> ZERO sin/cos in 60 FPS hot path!
namespace lf {
    constexpr u32 KIND_SHIFT     = 0u;  // 3b
    constexpr u32 REP_BIT        = 1u << 3;
    constexpr u32 SHAPE_BIT      = 1u << 4;
    constexpr u32 EXTENT_SHIFT   = 5u;  // 3b
    constexpr u32 MODE_SHIFT     = 8u;  // 2b
    constexpr u32 REPEAT_SHIFT   = 10u; // 2b
    constexpr u32 SIZE_SHIFT     = 12u; // 2b
    constexpr u32 DIR_KW_BIT     = 1u << 14;
    constexpr u32 POS_X_PCT_BIT  = 1u << 15;
    constexpr u32 POS_Y_PCT_BIT  = 1u << 16;
    constexpr u32 RX_PCT_BIT     = 1u << 17;
    constexpr u32 RY_PCT_BIT     = 1u << 18;
    constexpr u32 SIZE_W_PCT_BIT = 1u << 19;
    constexpr u32 SIZE_H_PCT_BIT = 1u << 20;
    constexpr u32 MPOS_X_PCT_BIT = 1u << 21;
    constexpr u32 MPOS_Y_PCT_BIT = 1u << 22;
    constexpr u32 DEFAULT_FLAGS  = POS_X_PCT_BIT | POS_Y_PCT_BIT |
                                   SIZE_W_PCT_BIT | SIZE_H_PCT_BIT |
                                   MPOS_X_PCT_BIT | MPOS_Y_PCT_BIT;
} // namespace lf

struct alignas(64) Layer {
    u32   flags      = lf::DEFAULT_FLAGS; //  0.. 3
    u16   stopBegin  = 0u;                //  4.. 5
    u8    stopCount  = 0u;                //  6
    u8    kwDir      = 0x21u;             //  7 : lo4=(dx+1) in 0..2, hi4=(dy+1) in 0..2 (default 0,+1)
    u32   resourceId = 0u;                //  8..11
    float angleRad   = 3.14159265359f;    // 12..15 : Conic 'from' angle
    float dirX       = 0.0f;              // 16..19 : Precomputed sin(angleRad) (0 trig in hot path)
    float dirY       = 1.0f;              // 20..23 : Precomputed -cos(angleRad)
    float cxVal      = 0.5f;              // 24..27
    float cyVal      = 0.5f;              // 28..31
    float rxVal      = 0.0f;              // 32..35
    float ryVal      = 0.0f;              // 36..39
    float maskPosX   = 0.0f;              // 40..43
    float maskPosY   = 0.0f;              // 44..47
    float maskSizeW  = 1.0f;              // 48..51
    float maskSizeH  = 1.0f;              // 52..55
    u32   urlOff     = INVALID_U32;       // 56..59 : Offset into Slab::urls (for Texture url(...))
    u32   hash32     = 0u;                // 60..63 : Precomputed layer content hash

    [[nodiscard]] constexpr Kind   kind()      const noexcept { return static_cast<Kind>((flags >> lf::KIND_SHIFT) & 7u); }
    [[nodiscard]] constexpr bool   repeating() const noexcept { return (flags & lf::REP_BIT) != 0u; }
    [[nodiscard]] constexpr Shape  shape()     const noexcept { return static_cast<Shape>((flags & lf::SHAPE_BIT) ? 1u : 0u); }
    [[nodiscard]] constexpr Extent extent()    const noexcept { return static_cast<Extent>((flags >> lf::EXTENT_SHIFT) & 7u); }
    [[nodiscard]] constexpr Mode   mode()      const noexcept { return static_cast<Mode>((flags >> lf::MODE_SHIFT) & 3u); }
    [[nodiscard]] constexpr Repeat repeat()    const noexcept { return static_cast<Repeat>((flags >> lf::REPEAT_SHIFT) & 3u); }
    [[nodiscard]] constexpr Size   size_kind() const noexcept { return static_cast<Size>((flags >> lf::SIZE_SHIFT) & 3u); }
    [[nodiscard]] constexpr bool   has_dir_kw() const noexcept { return (flags & lf::DIR_KW_BIT) != 0u; }
    [[nodiscard]] constexpr i8     kw_dx()     const noexcept { return static_cast<i8>(static_cast<i32>(kwDir & 0xFu) - 1); }
    [[nodiscard]] constexpr i8     kw_dy()     const noexcept { return static_cast<i8>(static_cast<i32>((kwDir >> 4) & 0xFu) - 1); }

    inline void set_kind(Kind k)       noexcept { flags = (flags & ~(7u << lf::KIND_SHIFT)) | ((static_cast<u32>(k) & 7u) << lf::KIND_SHIFT); }
    inline void set_repeating(bool v)  noexcept { flags = v ? (flags | lf::REP_BIT) : (flags & ~lf::REP_BIT); }
    inline void set_shape(Shape s)     noexcept { flags = (s == Shape::Circle) ? (flags | lf::SHAPE_BIT) : (flags & ~lf::SHAPE_BIT); }
    inline void set_extent(Extent e)   noexcept { flags = (flags & ~(7u << lf::EXTENT_SHIFT)) | ((static_cast<u32>(e) & 7u) << lf::EXTENT_SHIFT); }
    inline void set_mode(Mode m)       noexcept { flags = (flags & ~(3u << lf::MODE_SHIFT)) | ((static_cast<u32>(m) & 3u) << lf::MODE_SHIFT); }
    inline void set_repeat(Repeat r)   noexcept { flags = (flags & ~(3u << lf::REPEAT_SHIFT)) | ((static_cast<u32>(r) & 3u) << lf::REPEAT_SHIFT); }
    inline void set_size_kind(Size s)  noexcept { flags = (flags & ~(3u << lf::SIZE_SHIFT)) | ((static_cast<u32>(s) & 3u) << lf::SIZE_SHIFT); }
    inline void set_kw_dir(i8 dx, i8 dy) noexcept {
        flags |= lf::DIR_KW_BIT;
        kwDir = static_cast<u8>((static_cast<u32>(dx + 1) & 0xFu) | ((static_cast<u32>(dy + 1) & 0xFu) << 4));
    }
    inline void set_angle_rad(float rad) noexcept {
        flags &= ~lf::DIR_KW_BIT;
        angleRad = rad;
        dirX = std::sin(rad);
        dirY = -std::cos(rad);
    }
    inline void set_flag(u32 bitMask, bool v) noexcept {
        flags = v ? (flags | bitMask) : (flags & ~bitMask);
    }
};
static_assert(sizeof(Layer) == 64 && alignof(Layer) == 64 &&
              std::is_standard_layout_v<Layer> && std::is_trivially_copyable_v<Layer>);

[[nodiscard]] constexpr u32 pack_handle(u32 layerOff, u32 layerCnt) noexcept {
    return (layerCnt == 0u) ? 0u : (((layerOff + 1u) << 8) | (layerCnt & 0xFFu));
}
[[nodiscard]] constexpr u32 handle_offset(u32 handle) noexcept {
    return (handle >> 8) - 1u;
}
[[nodiscard]] constexpr u32 handle_count(u32 handle) noexcept {
    return handle & 0xFFu;
}

// Flat Contiguous Mask Slab (0 B heap until at least 1 masked node exists; 88 B per 1-layer 2-stop mask)
struct Slab {
    MultiArray<Layer[], 0> layers{};
    MultiArray<Stop[], 0>  stops{};
    MultiArray<char[], 0>  urls{};
    MultiArray<u32[], 0>   urlOffs{};
    MultiArray<u32[], 0>   urlResIds{};
    u32 layerCount = 0u;
    u32 stopCount  = 0u;
    u32 urlBytes   = 0u;
    u32 urlCount   = 0u;

    inline void clear() noexcept {
        layerCount = 0u;
        stopCount  = 0u;
        urlBytes   = 0u;
        urlCount   = 0u;
    }

    [[nodiscard]] inline u32 push(
        const Layer* inLayers,
        u32 inLayerCnt,
        const Stop* inStops,
        u32 inStopCnt,
        const char* const* inUrls = nullptr,
        const u32* inUrlLens = nullptr
    ) noexcept {
        if (!inLayers || inLayerCnt == 0u) return 0u;
        const u32 lCnt = (inLayerCnt > kMaxLayers) ? kMaxLayers : inLayerCnt;
        const u32 sCnt = (inStops && inStopCnt > 0u) ? inStopCnt : 0u;

        const u32 lBase = layerCount;
        const u32 sBase = stopCount;
        if (lBase + lCnt > layers.capacity()) layers.ensure_capacity(lBase + lCnt + 8u);
        if (sCnt > 0u && sBase + sCnt > stops.capacity()) stops.ensure_capacity(sBase + sCnt + 16u);

        for (u32 i = 0u; i < sCnt; ++i) stops[sBase + i] = inStops[i];
        stopCount = sBase + sCnt;

        for (u32 i = 0u; i < lCnt; ++i) {
            Layer l = inLayers[i];
            if (l.stopCount > 0u) {
                l.stopBegin = static_cast<u16>(sBase + static_cast<u32>(l.stopBegin));
            }
            if (l.kind() == Kind::Texture && inUrls && inUrlLens && inUrls[i] && inUrlLens[i] > 0u) {
                const u32 uLen = inUrlLens[i];
                const u32 uOff = urlBytes;
                if (uOff + uLen + 1u > urls.capacity()) urls.ensure_capacity(uOff + uLen + 65u);
                std::memcpy(urls.data() + uOff, inUrls[i], uLen);
                urls[uOff + uLen] = '\0';
                urlBytes = uOff + uLen + 1u;
                l.urlOff = uOff;

                bool dup = false;
                for (u32 u = 0u; u < urlCount; ++u) {
                    if (urlResIds[u] == l.resourceId) { dup = true; break; }
                }
                if (!dup) {
                    if (urlCount + 1u > urlOffs.capacity()) {
                        urlOffs.ensure_capacity(urlCount + 8u);
                        urlResIds.ensure_capacity(urlCount + 8u);
                    }
                    urlOffs[urlCount]   = uOff;
                    urlResIds[urlCount] = l.resourceId;
                    ++urlCount;
                }
            }
            // Precompute deterministic content hash for O(1) Zobrist hashing
            u64 h = (static_cast<u64>(l.flags) * SPLITMIX_MUL1) ^
                    (static_cast<u64>(l.resourceId) * SPLITMIX_MUL2) ^
                    (static_cast<u64>(l.kwDir) << 17);
            const float flds[11] = { l.angleRad, l.dirX, l.dirY, l.cxVal, l.cyVal,
                                     l.rxVal, l.ryVal, l.maskPosX, l.maskPosY, l.maskSizeW, l.maskSizeH };
            for (u32 k = 0u; k < 11u; ++k) {
                const u32 fb = std::bit_cast<u32>(flds[k]);
                if (fb != 0u) h = (h ^ (static_cast<u64>(fb) + k * HASH_GOLDEN_64)) * SPLITMIX_MUL2;
            }
            for (u32 si = 0u; si < l.stopCount; ++si) {
                const Stop& st = stops[static_cast<u32>(l.stopBegin) + si];
                h = (h ^ (static_cast<u64>(std::bit_cast<u32>(st.pos)) |
                          (static_cast<u64>(std::bit_cast<u32>(st.alpha)) << 32) |
                          (static_cast<u64>(st.isPx) << 2))) * SPLITMIX_MUL2;
            }
            l.hash32 = static_cast<u32>(h ^ (h >> 32));
            layers[lBase + i] = l;
        }
        layerCount = lBase + lCnt;
        return pack_handle(lBase, lCnt);
    }

    [[nodiscard]] [[gnu::always_inline]] inline bool valid_handle(u32 handle) const noexcept {
        if (handle == 0u) return false;
        const u32 off = handle_offset(handle);
        const u32 cnt = handle_count(handle);
        return cnt > 0u && (off + cnt) <= layerCount;
    }

    [[nodiscard]] [[gnu::always_inline]] inline const Layer* layers_for(u32 handle, u32& outCount) const noexcept {
        if (!valid_handle(handle)) { outCount = 0u; return nullptr; }
        outCount = handle_count(handle);
        return layers.data() + handle_offset(handle);
    }

    [[nodiscard]] inline Key hash_handle(u32 handle) const noexcept {
        u32 cnt = 0u;
        const Layer* ls = layers_for(handle, cnt);
        if (!ls) return 0ULL;
        Key h = static_cast<u64>(cnt) * SPLITMIX_MUL1;
        for (u32 i = 0u; i < cnt; ++i) {
            h = (h ^ (static_cast<u64>(ls[i].hash32) + i * HASH_GOLDEN_64)) * SPLITMIX_MUL2;
        }
        return h ^ (h >> 31);
    }

    [[nodiscard]] inline const char* url_at(u32 idx) const noexcept {
        return (idx < urlCount) ? (urls.data() + urlOffs[idx]) : nullptr;
    }
    [[nodiscard]] inline u32 url_res_id_at(u32 idx) const noexcept {
        return (idx < urlCount) ? urlResIds[idx] : 0u;
    }

    // Resolves a CSS Mask Layer for live box (bw x bh) into shader-ready vectors (0 sin/cos in hot path!)
    inline void resolve_layer_gpu(
        const Layer& l,
        float bw,
        float bh,
        float texNatW,
        float texNatH,
        float outDesc0[4],
        float outBox[4],
        float outGeom[4],
        float outStopsXY[kMaxStops * 2u],
        u32& ioStopCursor
    ) const noexcept {
        float mw = bw, mh = bh;
        const float refW = (texNatW > 0.0f) ? texNatW : bw;
        const float refH = (texNatH > 0.0f) ? texNatH : bh;
        const Size sKind = l.size_kind();
        if (sKind == Size::Contain && refW > 0.0f && refH > 0.0f) {
            const float sc = (bw / refW < bh / refH) ? (bw / refW) : (bh / refH);
            mw = refW * sc;
            mh = refH * sc;
        } else if (sKind == Size::Cover && refW > 0.0f && refH > 0.0f) {
            const float sc = (bw / refW > bh / refH) ? (bw / refW) : (bh / refH);
            mw = refW * sc;
            mh = refH * sc;
        } else if (sKind == Size::Explicit) {
            const bool autoW = (l.maskSizeW <= 0.0f);
            const bool autoH = (l.maskSizeH <= 0.0f);
            mw = autoW ? bw : ((l.flags & lf::SIZE_W_PCT_BIT) ? (l.maskSizeW * bw) : l.maskSizeW);
            mh = autoH ? bh : ((l.flags & lf::SIZE_H_PCT_BIT) ? (l.maskSizeH * bh) : l.maskSizeH);
            if (autoW && !autoH && refH > 0.0f) mw = mh * (refW / refH);
            if (autoH && !autoW && refW > 0.0f) mh = mw * (refH / refW);
        }
        if (mw < 1e-4f) mw = 1e-4f;
        if (mh < 1e-4f) mh = 1e-4f;
        const float mx = (l.flags & lf::MPOS_X_PCT_BIT) ? ((bw - mw) * l.maskPosX) : l.maskPosX;
        const float my = (l.flags & lf::MPOS_Y_PCT_BIT) ? ((bh - mh) * l.maskPosY) : l.maskPosY;
        outBox[0] = mx;
        outBox[1] = my;
        outBox[2] = mw;
        outBox[3] = mh;

        const Kind kind = l.kind();
        const u32 packedKind = (static_cast<u32>(kind) & 7u) |
                               ((l.repeating() ? 1u : 0u) << 3) |
                               ((static_cast<u32>(l.repeat()) & 3u) << 4) |
                               ((static_cast<u32>(l.mode()) & 3u) << 6) |
                               ((sKind != Size::Auto ? 1u : 0u) << 8);

        float normLenPx = (mw > mh) ? mw : mh;
        if (kind == Kind::Linear) {
            float dx = l.dirX, dy = l.dirY;
            if (l.has_dir_kw()) {
                const i8 kdx = l.kw_dx();
                const i8 kdy = l.kw_dy();
                if (kdx == 0 || kdy == 0) {
                    dx = static_cast<float>(kdx);
                    dy = static_cast<float>(kdy);
                } else {
                    const float vx = static_cast<float>(kdx) * mh;
                    const float vy = static_cast<float>(kdy) * mw;
                    const float vn = std::sqrt(vx * vx + vy * vy);
                    dx = (vn > 1e-5f) ? (vx / vn) : 0.70710678f;
                    dy = (vn > 1e-5f) ? (vy / vn) : 0.70710678f;
                }
            }
            const float halfLen = 0.5f * (std::fabs(dx) * mw + std::fabs(dy) * mh);
            const float gradLen = (halfLen * 2.0f > 1e-4f) ? (halfLen * 2.0f) : 1e-4f;
            outGeom[0] = 0.5f * mw - dx * halfLen;
            outGeom[1] = 0.5f * mh - dy * halfLen;
            outGeom[2] = dx / gradLen;
            outGeom[3] = dy / gradLen;
            normLenPx  = gradLen;
        } else if (kind == Kind::Radial) {
            const float cx = (l.flags & lf::POS_X_PCT_BIT) ? (l.cxVal * mw) : l.cxVal;
            const float cy = (l.flags & lf::POS_Y_PCT_BIT) ? (l.cyVal * mh) : l.cyVal;
            const float dL = std::fabs(cx), dR = std::fabs(mw - cx);
            const float dT = std::fabs(cy), dB = std::fabs(mh - cy);
            const float minX = (dL < dR) ? dL : dR, maxX = (dL > dR) ? dL : dR;
            const float minY = (dT < dB) ? dT : dB, maxY = (dT > dB) ? dT : dB;
            float rx = 0.5f * mw, ry = 0.5f * mh;
            const Extent ext = l.extent();
            const u32 extOrd = static_cast<u32>(ext);
            const bool isCircle = (l.shape() == Shape::Circle);
            if (ext == Extent::Explicit) {
                rx = (l.flags & lf::RX_PCT_BIT) ? (l.rxVal * mw) : l.rxVal;
                ry = isCircle ? rx : ((l.flags & lf::RY_PCT_BIT) ? (l.ryVal * mh) : l.ryVal);
            } else {
                // Stockfish bit-algebra on Extent ordinal (zero-init 0 = CSS default FarthestCorner):
                //   FarthestCorner(00) -> far=1, cor=1 | ClosestSide(01)   -> far=0, cor=0
                //   ClosestCorner (10) -> far=0, cor=1 | FarthestSide(11)  -> far=1, cor=0
                static_assert(static_cast<u32>(Extent::FarthestCorner) == 0u &&
                              static_cast<u32>(Extent::ClosestSide)    == 1u &&
                              static_cast<u32>(Extent::ClosestCorner)  == 2u &&
                              static_cast<u32>(Extent::FarthestSide)   == 3u,
                              "Extent bit layout invariant");
                const float dXPair[2] = { minX, maxX };
                const float dYPair[2] = { minY, maxY };
                const u32 corBit = (extOrd & 1u) ^ 1u;
                const u32 farBit = ((extOrd ^ (extOrd >> 1u)) & 1u) ^ 1u;
                const float ex = dXPair[farBit];
                const float ey = dYPair[farBit];
                if (isCircle) {
                    const float sideR[2] = { (ex < ey) ? ex : ey, (ex > ey) ? ex : ey };
                    const float r = corBit ? std::sqrt(ex * ex + ey * ey) : sideR[farBit];
                    rx = r; ry = r;
                } else {
                    static constexpr float kEllipScale[2] = { 1.0f, 1.41421356237f };
                    const float sc = kEllipScale[corBit];
                    rx = ex * sc;
                    ry = ey * sc;
                }
            }
            if (rx < 1e-4f) rx = 1e-4f;
            if (ry < 1e-4f) ry = 1e-4f;
            outGeom[0] = cx;
            outGeom[1] = cy;
            outGeom[2] = 1.0f / rx;
            outGeom[3] = 1.0f / ry;
            normLenPx  = rx;
        } else if (kind == Kind::Conic) {
            outGeom[0] = (l.flags & lf::POS_X_PCT_BIT) ? (l.cxVal * mw) : l.cxVal;
            outGeom[1] = (l.flags & lf::POS_Y_PCT_BIT) ? (l.cyVal * mh) : l.cyVal;
            outGeom[2] = l.angleRad;
            outGeom[3] = 0.0f;
            normLenPx  = 1.0f;
        } else {
            outGeom[0] = 0.0f;
            outGeom[1] = 0.0f;
            outGeom[2] = 1.0f / mw;
            outGeom[3] = 1.0f / mh;
        }

        const u32 outBeg = ioStopCursor;
        u32 written = 0u;
        if (l.stopCount > 0u && static_cast<u32>(l.stopBegin) + l.stopCount <= stopCount) {
            for (u32 si = 0u; si < l.stopCount && ioStopCursor < kMaxStops; ++si) {
                const Stop& st = stops[static_cast<u32>(l.stopBegin) + si];
                outStopsXY[ioStopCursor * 2u + 0u] = st.isPx ? (st.pos / normLenPx) : st.pos;
                outStopsXY[ioStopCursor * 2u + 1u] = st.alpha;
                ++ioStopCursor;
                ++written;
            }
        }
        outDesc0[0] = static_cast<float>(packedKind);
        outDesc0[1] = static_cast<float>(outBeg);
        outDesc0[2] = static_cast<float>(written);
        outDesc0[3] = 0.0f;
    }
};

} // namespace surf

} // namespace stockcut
