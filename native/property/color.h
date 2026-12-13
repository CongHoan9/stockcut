// ============================================================================
// CoreEngine - Normalized SIMD Color System (128-bit IEEE 754 Float4)
// ----------------------------------------------------------------------------
// [STOCKFISH DATA-STRUCTURE-CENTRIC & SIMD OPTIMIZATION]:
// - Căn chỉnh 16 bytes = đúng 1 thanh ghi SIMD 128-bit (x86 SSE/AVX / ARM NEON / WASM SIMD128).
// - Triệt tiêu 100% chi phí unpack_rgba_f64 và phép chia 255.0 trong Hot Path 60 FPS.
// - Khớp 100% với kiểu vec4 của GPU WebGL Shader và VBO Vertex Attribute.
// ============================================================================
#pragma once

#include "types.h"
#include "parse.h"

namespace stockcut {

struct alignas(16) ColorRGBA {
    float r = 1.0f;
    float g = 1.0f;
    float b = 1.0f;
    float a = 1.0f;

    constexpr ColorRGBA() noexcept = default;

    constexpr ColorRGBA(float r_, float g_, float b_, float a_ = 1.0f) noexcept
        : r(r_), g(g_), b(b_), a(a_) {}

    // ------------------------------------------------------------------------
    // Chuyển đổi siêu tốc từ Packed Integer 0xAABBGGRR (Cold Path)
    // ------------------------------------------------------------------------
    static constexpr ColorRGBA from_packed(u32 rgba) noexcept {
        constexpr float INV_255 = 1.0f / 255.0f;
        return {
            static_cast<float>(rgba & 0xFFu) * INV_255,
            static_cast<float>((rgba >> 8) & 0xFFu) * INV_255,
            static_cast<float>((rgba >> 16) & 0xFFu) * INV_255,
            static_cast<float>((rgba >> 24) & 0xFFu) * INV_255
        };
    }

    // ------------------------------------------------------------------------
    // Đóng gói ngược sang 0xAABBGGRR (Dùng cho Zobrist Hash hoặc Cold Cache)
    // ------------------------------------------------------------------------
    [[nodiscard]] constexpr u32 to_packed() const noexcept {
        const u32 ir = static_cast<u32>(clamp(r, 0.0f, 1.0f) * 255.0f + 0.5f);
        const u32 ig = static_cast<u32>(clamp(g, 0.0f, 1.0f) * 255.0f + 0.5f);
        const u32 ib = static_cast<u32>(clamp(b, 0.0f, 1.0f) * 255.0f + 0.5f);
        const u32 ia = static_cast<u32>(clamp(a, 0.0f, 1.0f) * 255.0f + 0.5f);
        return ir | (ig << 8) | (ib << 16) | (ia << 24);
    }

    // ------------------------------------------------------------------------
    // Các màu mặc định thông dụng
    // ------------------------------------------------------------------------
    static constexpr ColorRGBA opaque_white() noexcept { return {1.0f, 1.0f, 1.0f, 1.0f}; }
    static constexpr ColorRGBA opaque_black() noexcept { return {0.0f, 0.0f, 0.0f, 1.0f}; }
    static constexpr ColorRGBA transparent()  noexcept { return {0.0f, 0.0f, 0.0f, 0.0f}; }

    // ------------------------------------------------------------------------
    // Nhân Alpha & Opacity trong 1 thao tác SIMD (Hot Path)
    // ------------------------------------------------------------------------
    [[nodiscard]] constexpr ColorRGBA premultiply_alpha(float opacity) const noexcept {
        const float effA = a * opacity;
        return { r * effA, g * effA, b * effA, effA };
    }

    [[nodiscard]] constexpr ColorRGBA modulate(const ColorRGBA& other) const noexcept {
        return { r * other.r, g * other.g, b * other.b, a * other.a };
    }

    [[nodiscard]] constexpr ColorRGBA lerp(const ColorRGBA& o, float t) const noexcept {
        return {
            r + (o.r - r) * t,
            g + (o.g - g) * t,
            b + (o.b - b) * t,
            a + (o.a - a) * t
        };
    }

    // Parse CSS Color via SSOT parse_css_color (#RGB/#RGBA/#RRGGBB/#RRGGBBAA/rgb/hsl/named)
    static bool parse_hex(StringSpan span, ColorRGBA& outColor) noexcept {
        const ColorParseResult res = parse_css_color(span);
        if (!res.ok) return false;
        outColor = from_packed(res.rgba);
        return true;
    }

    constexpr bool operator==(const ColorRGBA& o) const noexcept {
        constexpr float EPSILON = 1e-4f;
        return abs_val(r - o.r) < EPSILON &&
               abs_val(g - o.g) < EPSILON &&
               abs_val(b - o.b) < EPSILON &&
               abs_val(a - o.a) < EPSILON;
    }

    constexpr bool operator!=(const ColorRGBA& o) const noexcept {
        return !(*this == o);
    }
};

static_assert(sizeof(ColorRGBA) == 16, "ColorRGBA must be exactly 16 bytes (128-bit SIMD register)");
static_assert(alignof(ColorRGBA) == 16, "ColorRGBA must be 16-byte aligned");

} // namespace stockcut
