// ============================================================================
// CoreEngine - Normalized SIMD Color Algebra (Pure Anonymous Vec4f)
// ----------------------------------------------------------------------------
// Zero bespoke struct: ColorRGBA is an alias of Vec4f (16B alignas(16)),
// matching GPU WebGL vec4 registers 1:1. All color operations are pure
// constexpr/inline functions in namespace rgba.
// ============================================================================
#pragma once

#include "types.h"
#include "parse.h"

namespace stockcut {

using ColorRGBA = Vec4f; // x=r, y=g, z=b, w=a
static_assert(sizeof(ColorRGBA) == 16 && alignof(ColorRGBA) == 16,
              "ColorRGBA must be 16-byte SIMD128 aligned Vec4f");

namespace rgba {

[[nodiscard]] [[gnu::always_inline]] inline constexpr ColorRGBA from_packed(u32 packed) noexcept {
    constexpr float INV_255 = 1.0f / 255.0f;
    return ColorRGBA{
        static_cast<float>(packed & 0xFFu) * INV_255,
        static_cast<float>((packed >> 8) & 0xFFu) * INV_255,
        static_cast<float>((packed >> 16) & 0xFFu) * INV_255,
        static_cast<float>((packed >> 24) & 0xFFu) * INV_255
    };
}

[[nodiscard]] [[gnu::always_inline]] inline constexpr u32 to_packed(const ColorRGBA& c) noexcept {
    const u32 ir = static_cast<u32>(clamp(c.x, 0.0f, 1.0f) * 255.0f + 0.5f);
    const u32 ig = static_cast<u32>(clamp(c.y, 0.0f, 1.0f) * 255.0f + 0.5f);
    const u32 ib = static_cast<u32>(clamp(c.z, 0.0f, 1.0f) * 255.0f + 0.5f);
    const u32 ia = static_cast<u32>(clamp(c.w, 0.0f, 1.0f) * 255.0f + 0.5f);
    return ir | (ig << 8) | (ib << 16) | (ia << 24);
}

[[nodiscard]] [[gnu::always_inline]] inline constexpr ColorRGBA opaque_white() noexcept { return {1.0f, 1.0f, 1.0f, 1.0f}; }
[[nodiscard]] [[gnu::always_inline]] inline constexpr ColorRGBA opaque_black() noexcept { return {0.0f, 0.0f, 0.0f, 1.0f}; }
[[nodiscard]] [[gnu::always_inline]] inline constexpr ColorRGBA transparent()  noexcept { return {0.0f, 0.0f, 0.0f, 0.0f}; }

[[nodiscard]] [[gnu::always_inline]] inline constexpr ColorRGBA premult(const ColorRGBA& c, float opacity) noexcept {
    const float effA = c.w * opacity;
    return ColorRGBA{ c.x * effA, c.y * effA, c.z * effA, effA };
}

[[nodiscard]] [[gnu::always_inline]] inline constexpr ColorRGBA modulate(const ColorRGBA& a, const ColorRGBA& b) noexcept {
    return ColorRGBA{ a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w };
}

[[nodiscard]] [[gnu::always_inline]] inline constexpr ColorRGBA lerp(const ColorRGBA& a, const ColorRGBA& b, float t) noexcept {
    return ColorRGBA{
        a.x + (b.x - a.x) * t,
        a.y + (b.y - a.y) * t,
        a.z + (b.z - a.z) * t,
        a.w + (b.w - a.w) * t
    };
}

[[nodiscard]] inline bool parse_hex(StringSpan span, ColorRGBA& outColor) noexcept {
    const ColorParseResult res = parse_css_color(span);
    if (!res.ok) return false;
    outColor = from_packed(res.rgba);
    return true;
}

[[nodiscard]] [[gnu::always_inline]] inline constexpr bool near_eq(const ColorRGBA& a, const ColorRGBA& b) noexcept {
    constexpr float EPSILON = 1e-4f;
    return (abs_val(a.x - b.x) < EPSILON) &
           (abs_val(a.y - b.y) < EPSILON) &
           (abs_val(a.z - b.z) < EPSILON) &
           (abs_val(a.w - b.w) < EPSILON);
}

} // namespace rgba
} // namespace stockcut
