// ============================================================================
// CoreEngine - Universal Anonymous Register & Bit Block (Absolute Anonymous)
// ----------------------------------------------------------------------------
// Implements the architecture specified in CANH_GIOI_VO_DANH_TUYET_DOI_MASTER.md:
// 1. Block<FloatCount, BitBlocks, RegBlocks>:
//    - Mask<BitBlocks> bits   : Discrete bools, bit-packed enums, mode flags
//    - Mask<RegBlocks> active : Presence / keyframed float register bitmask
//    - MultiArray<float, N> reg: Continuous 16B-aligned float registers (NO {})
// 2. Canonical Zero-Decoding Raw Coercion:
//    - ONLY get_value<T, int Size>(usize addr) and set_value<T>(usize addr, T val)
//    - NO typed wrappers, NO view structs, NO intermediate decoding helpers
// 3. 4-Tier Effect & MediaType Specializations (Zero-Waste L1 Cache Density)
// 4. Sparse Dynamic Slicing & Static Step Keyframe Track (32B Header)
// ============================================================================
#pragma once

#include <cstdint>
#include <cstring>
#include <cmath>
#include <type_traits>
#include <bit>
#include "../core/types.h"
#include "../core/memory.h"
#include "../core/ds.h"
#include "../core/mask.h"

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace stockcut {

// ============================================================================
// 1. UNIVERSAL ANONYMOUS BLOCK: Block<FloatCount, BitBlocks, RegBlocks>
// All physical bit & register meanings are documented in:
// BIT_AND_REGISTER_DICTIONARY.txt (Zero-Enum Architecture)
// ============================================================================
template <
    usize FloatCount,
    usize BitBlocks = 1,
    usize RegBlocks = (FloatCount + 63) / 64
>
struct alignas(16) Block {
    static_assert((FloatCount % 4) == 0, "FloatCount must be vec4-aligned for SIMD128/std140");
    static_assert(BitBlocks >= 1, "BitBlocks must be at least 1");
    static_assert(RegBlocks >= 1, "RegBlocks must be at least 1");

    static constexpr usize kFloatCount = FloatCount;
    static constexpr usize kBitBlocks  = BitBlocks;
    static constexpr usize kRegBlocks  = RegBlocks;

    Mask<u64[BitBlocks]> bits;                  // Tier 1: Bool, Enum (1..6 bit), Flags, Mode
    Mask<u64[RegBlocks]> active;                // Tier 2: Presence / Active Float Mask
    alignas(16) MultiArray<float, FloatCount> reg; // Tier 3: 16B SIMD128-aligned float registers (NO {})

    // ------------------------------------------------------------------------
    // STOCKFISH-STYLE UNIFIED DIRECT REGISTER & BIT ACCESS (RAW, DECISIVE, ZERO-FLAG)
    // - set_value<Addr, BitWidth>(val) / set_value(addr, val): Direct raw store
    // - get_value<T, Addr, BitWidth>() / get_value<T>(addr): Direct raw fetch
    // ------------------------------------------------------------------------
    template <usize Addr, usize BitWidth = 0, typename T>
    [[gnu::always_inline]] inline void set_value(T val) noexcept {
        if constexpr (BitWidth == 1 || (BitWidth == 0 && std::is_same_v<T, bool>)) {
            static_assert((Addr >> 6) < BitBlocks, "Block::set_value bit address out of bounds");
            bits.set_bit(static_cast<u32>(Addr), static_cast<bool>(val));
        } else if constexpr (BitWidth > 1) {
            static_assert((Addr >> 6) < BitBlocks && ((Addr & 63u) + BitWidth) <= 64u, "Block::set_value bitfield out of bounds");
            constexpr u64 mask = (1ULL << BitWidth) - 1ULL;
            constexpr usize wIdx = Addr >> 6;
            constexpr usize shift = Addr & 63u;
            bits.words[wIdx] = (bits.words[wIdx] & ~(mask << shift)) | ((static_cast<u64>(val) & mask) << shift);
        } else if constexpr (std::is_same_v<T, float>) {
            static_assert(Addr < FloatCount, "Block::set_value float register address out of bounds");
            reg[Addr] = val;
        } else if constexpr (sizeof(T) == sizeof(float)) {
            static_assert(Addr < FloatCount, "Block::set_value 32-bit register address out of bounds");
            reg[Addr] = std::bit_cast<float>(val);
        } else {
            static_assert(Addr * sizeof(float) + sizeof(T) <= FloatCount * sizeof(float), "Block::set_value multi-reg out of bounds");
            std::memcpy(&reg[Addr], &val, sizeof(T));
        }
    }

    template <typename T>
    [[gnu::always_inline]] inline void set_value(usize addr, T val) noexcept {
        if constexpr (std::is_same_v<T, bool>) {
            bits.set_bit(static_cast<u32>(addr), val);
        } else if constexpr (std::is_same_v<T, float>) {
            reg[addr] = val;
        } else if constexpr (sizeof(T) == sizeof(float)) {
            reg[addr] = std::bit_cast<float>(val);
        } else {
            std::memcpy(&reg[addr], &val, sizeof(T));
        }
    }

    [[gnu::always_inline]] inline void set_value(usize bitAddr, u8 bitWidth, u64 val) noexcept {
        const u64 mask = (1ULL << bitWidth) - 1ULL;
        const usize wIdx = bitAddr >> 6;
        const usize shift = bitAddr & 63u;
        bits.words[wIdx] = (bits.words[wIdx] & ~(mask << shift)) | ((val & mask) << shift);
    }

    template <usize Addr, typename T>
    [[gnu::always_inline]] inline void set_preset_value(T val) noexcept {
        set_value<Addr>(val);
        active.set_bit(static_cast<u32>(Addr));
    }

    [[nodiscard]] [[gnu::always_inline]] inline bool has_prop(u32 regAddr) const noexcept {
        return active.test_bit(regAddr);
    }

    [[nodiscard]] [[gnu::always_inline]] inline bool has_any_prop() const noexcept {
        return active.any() || bits.any();
    }

    // Pure Data-Plane SIMD128 Overwrite ("Ghi De"): 0 if, 0 loop!
    // Hoists per-64-reg allowWord once per word, uniting active mask merge + 4-lane v128 bitselect.
    template <bool PreserveReg6 = true, bool HasAllowMask = true>
    [[gnu::always_inline]] inline void overwrite_from_impl(
        const Block& base,
        const Block& parent,
        const Mask<u64[RegBlocks]>& parentAllowMask,
        u64 parentBitAllowMask
    ) noexcept {
        static_assert((FloatCount % 4u) == 0u, "FloatCount must be vec4-aligned");
        bits = base.bits;
        bits.words[0] = (base.bits.words[0] & ~parentBitAllowMask) | (parent.bits.words[0] & parentBitAllowMask);
#if defined(__wasm_simd128__)
        const v128_t vBit  = wasm_i32x4_make(1, 2, 4, 8);
        const v128_t vZero = wasm_i32x4_splat(0);
#endif
        #pragma clang loop unroll(full)
        for (usize k = 0; k < RegBlocks; ++k) {
            u64 allow = HasAllowMask ? (parent.active.words[k] & parentAllowMask.words[k]) : parent.active.words[k];
            if constexpr (PreserveReg6 && FloatCount > 6u) {
                if (k == 0u) allow &= ~(1ULL << 6u);
            }
            active.words[k] = base.active.words[k] | allow;
            constexpr usize kWordFloats = 64u;
            const usize iBegin = k * kWordFloats;
            const usize iEnd   = ((iBegin + kWordFloats) < FloatCount) ? (iBegin + kWordFloats) : FloatCount;
#if defined(__wasm_simd128__)
            #pragma clang loop unroll(full)
            for (usize i = iBegin; i < iEnd; i += 4u) {
                const i32 nib = static_cast<i32>((allow >> (i & 63u)) & 0xFu);
                const v128_t laneMask = wasm_i32x4_ne(wasm_v128_and(wasm_i32x4_splat(nib), vBit), vZero);
                const v128_t vBase = wasm_v128_load(&base.reg[i]);
                const v128_t vPar  = wasm_v128_load(&parent.reg[i]);
                wasm_v128_store(&reg[i], wasm_v128_bitselect(vPar, vBase, laneMask));
            }
#else
            #pragma clang loop unroll(full)
            for (usize i = iBegin; i < iEnd; ++i) {
                const u32 sel = 0u - static_cast<u32>((allow >> (i & 63u)) & 1ULL);
                const u32 b = std::bit_cast<u32>(base.reg[i]);
                const u32 p = std::bit_cast<u32>(parent.reg[i]);
                reg[i] = std::bit_cast<float>((p & sel) | (b & ~sel));
            }
#endif
        }
    }

    template <bool PreserveReg6 = true>
    [[gnu::always_inline]] inline void overwrite_from(
        const Block& base,
        const Block& parent,
        const Mask<u64[RegBlocks]>& parentAllowMask,
        u64 parentBitAllowMask = 0ULL
    ) noexcept {
        overwrite_from_impl<PreserveReg6, true>(base, parent, parentAllowMask, parentBitAllowMask);
    }

    [[gnu::always_inline]] inline void overwrite_from(const Block& base, const Block& parent) noexcept {
        overwrite_from_impl<true, false>(base, parent, active, 0ULL);
    }

    template <typename T, usize Addr, usize BitWidth = 0>
    [[nodiscard]] [[gnu::always_inline]] inline T get_value() const noexcept {
        if constexpr (BitWidth == 1 || (BitWidth == 0 && std::is_same_v<T, bool>)) {
            static_assert((Addr >> 6) < BitBlocks, "Block::get_value bit address out of bounds");
            return static_cast<T>(bits.test_bit(static_cast<u32>(Addr)));
        } else if constexpr (BitWidth > 1) {
            static_assert((Addr >> 6) < BitBlocks && ((Addr & 63u) + BitWidth) <= 64u, "Block::get_value bitfield out of bounds");
            constexpr u64 mask = (1ULL << BitWidth) - 1ULL;
            return static_cast<T>((bits.words[Addr >> 6] >> (Addr & 63u)) & mask);
        } else if constexpr (sizeof(T) == sizeof(float)) {
            static_assert(Addr < FloatCount, "Block::get_value 32-bit register address out of bounds");
            return std::bit_cast<T>(reg[Addr]);
        } else {
            static_assert(Addr * sizeof(float) + sizeof(T) <= FloatCount * sizeof(float), "Block::get_value multi-reg out of bounds");
            T out;
            std::memcpy(&out, &reg[Addr], sizeof(T));
            return out;
        }
    }

    template <usize Addr, typename T = float>
    [[nodiscard]] [[gnu::always_inline]] inline T get_value() const noexcept {
        return get_value<T, Addr, 0>();
    }

    template <typename T, int Size = static_cast<int>(sizeof(T))>
    [[nodiscard]] [[gnu::always_inline]] inline T get_value(usize addr) const noexcept {
        if constexpr (std::is_same_v<T, bool>) {
            return bits.test_bit(static_cast<u32>(addr));
        } else if constexpr (sizeof(T) == sizeof(float) && Size == sizeof(float)) {
            return std::bit_cast<T>(reg[addr]);
        } else {
            T out;
            std::memcpy(&out, &reg[addr], Size);
            return out;
        }
    }

    [[gnu::always_inline]] inline void clear() noexcept {
        std::memset(static_cast<void*>(this), 0, sizeof(Block));
    }

    // ------------------------------------------------------------------------
    // SIMD128 ZERO-BRANCH REGISTER-ACCUMULATED XOR FIELD DIFF
    // Accumulates 64-bit diff word in CPU register before single store (0 stack RMW).
    // ------------------------------------------------------------------------
    [[nodiscard]] [[gnu::always_inline]] inline Mask<u64[RegBlocks]> diff_reg_mask(const Block& other) const noexcept {
        Mask<u64[RegBlocks]> diff;
        #pragma clang loop unroll(full)
        for (usize k = 0; k < RegBlocks; ++k) {
            u64 acc = 0ULL;
            const usize iBegin = k * 64u;
            const usize iEnd   = ((iBegin + 64u) < FloatCount) ? (iBegin + 64u) : FloatCount;
#if defined(__wasm_simd128__)
            #pragma clang loop unroll(full)
            for (usize i = iBegin; i < iEnd; i += 4u) {
                const v128_t va = wasm_v128_load(&reg[i]);
                const v128_t vb = wasm_v128_load(&other.reg[i]);
                const u64 laneBits = static_cast<u64>(wasm_i32x4_bitmask(wasm_i32x4_ne(va, vb)));
                acc |= (laneBits << (i & 63u));
            }
#else
            #pragma clang loop unroll(full)
            for (usize i = iBegin; i < iEnd; ++i) {
                const u32 a = std::bit_cast<u32>(reg[i]);
                const u32 b = std::bit_cast<u32>(other.reg[i]);
                acc |= (static_cast<u64>(a != b) << (i & 63u));
            }
#endif
            diff.words[k] = acc;
        }
        return diff;
    }

    [[nodiscard]] [[gnu::always_inline]] inline Mask<u64[BitBlocks]> diff_bit_mask(const Block& other) const noexcept {
        return bits ^ other.bits;
    }
};

// ============================================================================
// 3. RIGHT-SIZED TEMPLATE SPECIALIZATIONS (MEDIA TYPES & 4 EFFECT TIERS)
// ============================================================================
using TextBlock = Block<24, 1>; // 112 bytes

namespace effect {
    using Small  = Block<16, 1>; // 80 bytes  (<= 16 floats: 164/215 effects)
    using Medium = Block<32, 1>; // 144 bytes (<= 32 floats: 36/215 effects)
    using Large  = Block<64, 2>; // 288 bytes (<= 64 floats: 14/215 effects)
    using Huge   = Block<96, 2>; // 416 bytes (<= 96 floats: _LayerStyles2, _CPUSaber)
}

using EffectBlock = effect::Huge;

static_assert(sizeof(effect::Small)== 80  && (offsetof(effect::Small, reg) % 16u) == 0u, "Block<16, 1> must be 80 bytes & 16B-aligned reg");
static_assert(sizeof(TextBlock)    == 112 && offsetof(TextBlock, reg) == 16u,           "TextBlock must be 112 bytes with reg at ABI offset 16");
static_assert(sizeof(effect::Large)== 288 && (offsetof(effect::Large, reg) % 16u) == 0u,"effect::Large must be 288 bytes with 16B-aligned reg");
static_assert(sizeof(EffectBlock)  == 416 && (offsetof(EffectBlock, reg) % 16u) == 0u,  "EffectBlock must be 416 bytes with 16B-aligned reg");
static_assert(sizeof(Vec4f)        == 16 && std::is_trivially_copyable_v<Vec4f>, "Vec4f replaces duplicate RectF");

// ============================================================================
// 4. ZERO-SEMANTIC SIMD128 BLOCK INTERPOLATION & ANONYMOUS KEYFRAME<M> / TRACK
// ============================================================================
template <typename T>
[[gnu::always_inline]] inline T load_unaligned(const void* src) noexcept {
    T val;
    std::memcpy(&val, src, sizeof(T));
    return val;
}

template <typename T>
[[gnu::always_inline]] inline void store_unaligned(void* dst, const T& val) noexcept {
    std::memcpy(dst, &val, sizeof(T));
}

// 4-lane SIMD128 RGBA8 color interpolation (0xAABBGGRR): exact +0.5f rounding, 0 branches
[[nodiscard]] [[gnu::always_inline]] inline u32 lerp_rgba8(u32 a, u32 b, float t) noexcept {
#if defined(__wasm_simd128__)
    const v128_t va8  = wasm_u32x4_make(a, 0u, 0u, 0u);
    const v128_t vb8  = wasm_u32x4_make(b, 0u, 0u, 0u);
    const v128_t va16 = wasm_u16x8_extend_low_u8x16(va8);
    const v128_t vb16 = wasm_u16x8_extend_low_u8x16(vb8);
    const v128_t vaf  = wasm_f32x4_convert_u32x4(wasm_u32x4_extend_low_u16x8(va16));
    const v128_t vbf  = wasm_f32x4_convert_u32x4(wasm_u32x4_extend_low_u16x8(vb16));
    const v128_t vt   = wasm_f32x4_splat(t);
    const v128_t vr   = wasm_f32x4_add(vaf, wasm_f32x4_mul(wasm_f32x4_sub(vbf, vaf), vt));
    const v128_t vi   = wasm_u32x4_trunc_sat_f32x4(wasm_f32x4_add(vr, wasm_f32x4_splat(0.5f)));
    const v128_t v16  = wasm_u16x8_narrow_i32x4(vi, vi);
    const v128_t v8   = wasm_u8x16_narrow_i16x8(v16, v16);
    return wasm_u32x4_extract_lane(v8, 0);
#else
    const auto ch = [t](u32 c0, u32 c1) noexcept -> u32 {
        const float f0 = static_cast<float>(c0 & 0xFFu);
        const float f1 = static_cast<float>(c1 & 0xFFu);
        const float r  = f0 + (f1 - f0) * t;
        const i32 iv   = static_cast<i32>(r + 0.5f);
        return static_cast<u32>(iv < 0 ? 0 : (iv > 255 ? 255 : iv));
    };
    return ch(a, b) | (ch(a >> 8, b >> 8) << 8) | (ch(a >> 16, b >> 16) << 16) | (ch(a >> 24, b >> 24) << 24);
#endif
}

// Single 16B-aligned quadratic easing basis table (shared by scalar & SIMD128 QuadPoly4; 0 duplicate LUT!)
alignas(16) inline constexpr MultiArray<float, 5, 4> kQuadBasis = {{
    {{ 0.0f,  1.0f,  0.0f, 0.0f }}, // 0: Linear
    {{ 0.0f,  0.0f,  1.0f, 0.0f }}, // 1: EaseIn
    {{ 0.0f,  2.0f, -1.0f, 0.0f }}, // 2: EaseOut
    {{ 0.0f,  0.0f,  2.0f, 0.0f }}, // 3: EaseInOut[0..0.5)
    {{-1.0f,  4.0f, -2.0f, 0.0f }}  // 4: EaseInOut[0.5..1]
}};

// Evaluate quadratic easing curve (mode 0..4) in 3 flops — exact parity with Horner::bake_quad_mode
[[nodiscard]] [[gnu::always_inline]] inline float eval_quad_mode_scalar(u32 mode, float t) noexcept {
    const auto& m = kQuadBasis[mode];
    return (m[2] * t + m[1]) * t + m[0];
}

// Raw Block<N, B> interpolation (all floats continuous)
template <usize FloatCount, usize BitBlocks, usize RegBlocks>
[[gnu::always_inline]] inline void interpolate_block(
    const Block<FloatCount, BitBlocks, RegBlocks>& a,
    const Block<FloatCount, BitBlocks, RegBlocks>& b,
    float alpha,
    Block<FloatCount, BitBlocks, RegBlocks>& out
) noexcept {
    out.bits = a.bits;
    out.active = a.active | b.active;
#if defined(__wasm_simd128__)
    const v128_t vAlpha = wasm_f32x4_splat(alpha);
    #pragma clang loop unroll(full)
    for (usize i = 0; i < FloatCount; i += 4) {
        const v128_t va = wasm_v128_load(&a.reg[i]);
        const v128_t vb = wasm_v128_load(&b.reg[i]);
        const v128_t vo = wasm_f32x4_add(va, wasm_f32x4_mul(wasm_f32x4_sub(vb, va), vAlpha));
        wasm_v128_store(&out.reg[i], vo);
    }
#else
    #pragma clang loop unroll(full)
    for (usize i = 0; i < FloatCount; ++i) {
        out.reg[i] = a.reg[i] + (b.reg[i] - a.reg[i]) * alpha;
    }
#endif
}

// Physics-aware anonymous interpolation for any M providing kLerpMask / kColorMask / kStepMask
// (Media<M> and Effect<B>): handles float SIMD128 lerp, RGBA8 4-lane lerp, and discrete step registers.
template <typename M>
requires requires { M::kLerpMask; M::kColorMask; M::kStepMask; }
[[gnu::always_inline]] inline void interpolate_state(
    const M& a,
    const M& b,
    float alpha,
    M& out
) noexcept {
    // 1. Discrete bits: step semantics from keyframe 'a'
    out.bits = a.bits;
    out.active = a.active | b.active;

    // 2. Continuous float registers: unrolled SIMD128 pass
#if defined(__wasm_simd128__)
    const v128_t vAlpha = wasm_f32x4_splat(alpha);
    #pragma clang loop unroll(full)
    for (usize i = 0; i < M::kFloatCount; i += 4) {
        const v128_t va = wasm_v128_load(&a.reg[i]);
        const v128_t vb = wasm_v128_load(&b.reg[i]);
        const v128_t vo = wasm_f32x4_add(va, wasm_f32x4_mul(wasm_f32x4_sub(vb, va), vAlpha));
        wasm_v128_store(&out.reg[i], vo);
    }
#else
    #pragma clang loop unroll(full)
    for (usize i = 0; i < M::kFloatCount; ++i) {
        out.reg[i] = a.reg[i] + (b.reg[i] - a.reg[i]) * alpha;
    }
#endif

    // 3. Packed RGBA8 color registers: compile-time mask drives 4-lane u8x4 lerp
    if constexpr (M::kColorMask.any()) {
        M::kColorMask.for_each_active([&](u32 r) noexcept {
            const u32 ca = std::bit_cast<u32>(a.reg[r]);
            const u32 cb = std::bit_cast<u32>(b.reg[r]);
            out.reg[r] = std::bit_cast<float>(lerp_rgba8(ca, cb, alpha));
        });
    }

    // 4. Discrete step registers (hashes, font IDs, enums): exact bit copy from 'a'
    if constexpr (M::kStepMask.any()) {
        M::kStepMask.for_each_active([&](u32 r) noexcept {
            out.reg[r] = a.reg[r];
        });
    }
}

// ============================================================================
// 5. UNIFIED ANONYMOUS KEYFRAME<M>, KFARENA & 32-BYTE SPARSE TRACK
// Replaces hardcoded Kf (32B), ColorKf (48B), and KfTrack (32B) with ONE
// universal sparse keyframe engine shared by ALL Media<M> AND ALL Effect<B>.
// ============================================================================
struct KfArena {
    static constexpr usize INITIAL_SLAB_BYTES = 32768u;
    AlignedPtr<u8[]> buffer;
    usize capacity = 0;
    usize cursor = 0;

    inline void reset_cursor() noexcept {
        cursor = 0;
    }

    [[nodiscard]] inline u8* alloc_aligned(usize bytes, usize alignment, u32& outOffset) noexcept {
        const usize alignMask = (alignment > 1u) ? (alignment - 1u) : 0u;
        const usize alignedPos = (cursor + alignMask) & ~alignMask;
        const usize needed = alignedPos + bytes;
        if (needed > capacity) {
            usize newCap = (capacity == 0) ? INITIAL_SLAB_BYTES : capacity;
            while (newCap < needed) newCap *= 2u;
            AlignedPtr<u8[]> next = make_unique_aligned_uninit<u8[]>(newCap);
            if (!next) return nullptr;
            if (buffer && cursor > 0) {
                std::memcpy(next.get(), buffer.get(), cursor);
            }
            buffer = std::move(next);
            capacity = newCap;
        }
        outOffset = static_cast<u32>(alignedPos);
        cursor = needed;
        return buffer.get() + alignedPos;
    }
};

template <typename M>
struct alignas(16) Keyframe {
    i32 offsetMs;       // Mili-giây tính từ startMs của item / effect (KHONG CO {}: trivial aggregate)
    u8  easing;         // Per-segment easing (0=Linear, 1=EaseIn, 2=EaseOut, 3=EaseInOut)
    M   state;          // Toàn bộ trạng thái vô danh của Media<M> hoặc Effect<B>
};

constexpr u8 TRACK_FLAG_HAS_BIT_ANIM = 1u << 7;
constexpr u8 TRACK_FLAG_HAS_SPATIAL  = 1u << 6;
constexpr u8 TRACK_EASING_MASK       = 0x03u;

// ============================================================================
// SINGLE-CACHELINE QUADRATIC POLYNOMIAL EVALUATOR (64B = 1 EXACT L1 CACHELINE)
// Replaces 192B Horner<8> + 8B key (4 cachelines) for pure AABB/4-ch tracks!
// Zero c3 zero-multiply, zero c2 load on linear segments, 1 v128_store out!
// ============================================================================
struct alignas(64) QuadPoly4 {
    MultiArray<float, 4> c0; // 0..15  (v128_t: intercept)
    MultiArray<float, 4> c1; // 16..31 (v128_t: linear slope)
    MultiArray<float, 4> c2; // 32..47 (v128_t: quadratic coeff)
    u64 key;                 // 48..55 ((epoch<<32) | (rawIdx<<4) | quadMode)
    u8  mode;                // 56     (0 = linear, 1..4 = quad, 0xFF = plateau)

    [[gnu::always_inline]] inline void eval_to(float tau, float* __restrict out4) const noexcept {
#if defined(__wasm_simd128__)
        const v128_t v0 = wasm_v128_load(c0.data());
        if (__builtin_expect(mode == 0u, 1)) {
            const v128_t vt = wasm_f32x4_splat(tau);
            const v128_t v1 = wasm_v128_load(c1.data());
            wasm_v128_store(out4, wasm_f32x4_add(wasm_f32x4_mul(v1, vt), v0));
        } else {
            const v128_t vt = wasm_f32x4_splat(tau);
            const v128_t v2 = wasm_v128_load(c2.data());
            const v128_t v1 = wasm_v128_load(c1.data());
            v128_t acc = wasm_f32x4_add(wasm_f32x4_mul(v2, vt), v1);
            acc        = wasm_f32x4_add(wasm_f32x4_mul(acc, vt), v0);
            wasm_v128_store(out4, acc);
        }
#else
        if (mode == 0u) {
            for (u32 i = 0u; i < 4u; ++i) out4[i] = c1[i] * tau + c0[i];
        } else {
            for (u32 i = 0u; i < 4u; ++i) out4[i] = (c2[i] * tau + c1[i]) * tau + c0[i];
        }
#endif
    }
};
static_assert(sizeof(QuadPoly4) == 64 && alignof(QuadPoly4) == 64,
              "QuadPoly4 must be exactly 1 L1 cacheline (64 bytes)");

struct alignas(32) Track {
    u32 timeOff       = INVALID_U32; // 0..3:   i32 times[N+2] + float invSpans[N+2] + u8 segEasings[N+2]
    u32 lerpOff       = INVALID_U32; // 4..7:   16B-aligned float vals[(N+2)*stride4] + u8 addrs[stride4]
    u32 colorOff      = INVALID_U32; // 8..11:  u32 rgba8[(N+2)*colorCh] + u8 addrs[colorCh]
    u32 stepOff       = INVALID_U32; // 12..15: [optional u64 bits[N+2]] + u32 stepVals[(N+2)*stepCh] + u8 addrs[stepCh]
    u32 contentMask   = 0u;          // 16..19: Bitmask keyframes carrying discrete text content steps
    u32 animRegMaskLo = 0u;          // 20..23: Low 32-bit mask of animated registers (O(1) dirty/shape check)
    u16 count         = 0u;          // 24..25: Number of real keyframes N (sentinels at 0 and N+1)
    u8  lerpCh        = 0u;          // 26:     Active continuous float channels
    u8  colorCh       = 0u;          // 27:     Active RGBA8 u32 color channels
    u8  stepCh        = 0u;          // 28:     Active discrete u32 step channels
    u8  meta          = 0u;          // 29:     [0..1]: defaultEasing, bit 6: hasSpatial, bit 7: hasBitAnim
    mutable u8 cursor = 0u;          // 30:     O(1) sequential cursor hint (0..N+1)
    mutable u8 contentCursor = 0u;   // 31:     O(1) sequential cursor hint for content steps

    [[nodiscard]] [[gnu::always_inline]] inline bool has_frames() const noexcept {
        return timeOff != INVALID_U32 && count > 0u;
    }
    [[nodiscard]] [[gnu::always_inline]] inline u8 default_easing() const noexcept {
        return meta & TRACK_EASING_MASK;
    }
    [[nodiscard]] [[gnu::always_inline]] inline bool has_bit_anim() const noexcept {
        return (meta & TRACK_FLAG_HAS_BIT_ANIM) != 0u;
    }
    [[nodiscard]] [[gnu::always_inline]] inline bool has_spatial() const noexcept {
        return (meta & TRACK_FLAG_HAS_SPATIAL) != 0u;
    }
    [[nodiscard]] [[gnu::always_inline]] inline bool has_any_anim() const noexcept {
        return (lerpCh | colorCh | stepCh) != 0u || has_bit_anim();
    }
    [[nodiscard]] [[gnu::always_inline]] inline u32 lerp_stride() const noexcept {
        return (static_cast<u32>(lerpCh) + 3u) & ~3u;
    }

    // Raw typed pointers into KfArena (Zero bounds branches in hot path)
    [[nodiscard]] [[gnu::always_inline]] inline const i32* times_ptr(const KfArena& arena) const noexcept {
        return reinterpret_cast<const i32*>(arena.buffer.get() + timeOff);
    }
    [[nodiscard]] [[gnu::always_inline]] inline i32* times_ptr_mut(KfArena& arena) const noexcept {
        return reinterpret_cast<i32*>(arena.buffer.get() + timeOff);
    }
    [[nodiscard]] [[gnu::always_inline]] inline const float* inv_spans_ptr(const KfArena& arena) const noexcept {
        return reinterpret_cast<const float*>(arena.buffer.get() + timeOff + (static_cast<usize>(count) + 2u) * sizeof(i32));
    }
    [[nodiscard]] [[gnu::always_inline]] inline float* inv_spans_ptr_mut(KfArena& arena) const noexcept {
        return reinterpret_cast<float*>(arena.buffer.get() + timeOff + (static_cast<usize>(count) + 2u) * sizeof(i32));
    }
    [[nodiscard]] [[gnu::always_inline]] inline const u8* seg_easings_ptr(const KfArena& arena) const noexcept {
        return arena.buffer.get() + timeOff + (static_cast<usize>(count) + 2u) * (sizeof(i32) + sizeof(float));
    }
    [[nodiscard]] [[gnu::always_inline]] inline u8* seg_easings_ptr_mut(KfArena& arena) const noexcept {
        return arena.buffer.get() + timeOff + (static_cast<usize>(count) + 2u) * (sizeof(i32) + sizeof(float));
    }
    [[nodiscard]] [[gnu::always_inline]] inline const float* lerp_vals_ptr(const KfArena& arena) const noexcept {
        return reinterpret_cast<const float*>(arena.buffer.get() + lerpOff);
    }
    [[nodiscard]] [[gnu::always_inline]] inline float* lerp_vals_ptr_mut(KfArena& arena) const noexcept {
        return reinterpret_cast<float*>(arena.buffer.get() + lerpOff);
    }
    [[nodiscard]] [[gnu::always_inline]] inline const u8* lerp_addrs_ptr(const KfArena& arena) const noexcept {
        const usize n2 = static_cast<usize>(count) + 2u;
        return arena.buffer.get() + lerpOff + n2 * static_cast<usize>(lerp_stride()) * sizeof(float);
    }
    [[nodiscard]] [[gnu::always_inline]] inline const u32* color_vals_ptr(const KfArena& arena) const noexcept {
        return reinterpret_cast<const u32*>(arena.buffer.get() + colorOff);
    }
    [[nodiscard]] [[gnu::always_inline]] inline const u8* color_addrs_ptr(const KfArena& arena) const noexcept {
        const usize n2 = static_cast<usize>(count) + 2u;
        return arena.buffer.get() + colorOff + n2 * static_cast<usize>(colorCh) * sizeof(u32);
    }

    [[nodiscard]] inline i32 offset_ms(const KfArena& arena, u32 kfIdx) const noexcept {
        if (!has_frames() || kfIdx >= count || !arena.buffer) return 0;
        return times_ptr(arena)[kfIdx + 1u];
    }

    // O(1) Sequential cursor walk directly over 4-byte stride timestamps (16 keyframes / 64B cacheline!)
    [[gnu::always_inline]] inline u16 walk_cursor(const KfArena& arena, u8& cur, i32 relMs) const noexcept {
        if (!has_frames() || !arena.buffer) return 0u;
        const i32* times = times_ptr(arena);
        Sentinel<i32, 0>::step_raw_moment(times, cur, relMs, [](i32 t) noexcept { return t; });
        return cur;
    }

    // Read a single channel's value at keyframe index kfIdx (0..count-1) — cold/audit helper
    [[nodiscard]] inline bool read_lerp_val(const KfArena& arena, u32 kfIdx, u8 regAddr, float& outVal) const noexcept {
        if (!has_frames() || lerpOff == INVALID_U32 || kfIdx >= count || !arena.buffer) return false;
        const u8* addrs = lerp_addrs_ptr(arena);
        const u32 stride = lerp_stride();
        const float* vals = lerp_vals_ptr(arena);
        for (u32 c = 0u; c < lerpCh; ++c) {
            if (addrs[c] == regAddr) {
                outVal = vals[(static_cast<usize>(kfIdx) + 1u) * stride + c];
                return true;
            }
        }
        return false;
    }

    // Bake anonymous Keyframe<M>[0..n-1] into sparse SoA slices in KfArena.
    // Automatically discovers exact animated registers via Block::diff_reg_mask() (SIMD128)
    // and partitions into Lerp / Color / Step / Bits using M's compile-time physics masks!
    template <typename M>
    inline bool bake_from_keyframes(
        KfArena& arena,
        const Keyframe<M>* inKfs,
        u32 inCount,
        const M& baseState,
        u8 defaultEasing,
        u32 inContentMask = 0u,
        bool forceSpatialFlag = false,
        Mask<u64[M::kRegBlocks]> forceAnimMask = Mask<u64[M::kRegBlocks]>{}
    ) noexcept {
        *this = Track{};
        contentMask = inContentMask;
        meta = static_cast<u8>((defaultEasing & TRACK_EASING_MASK) | (forceSpatialFlag ? TRACK_FLAG_HAS_SPATIAL : 0u));
        if (!inKfs || inCount == 0u) return false;

        const u32 n = (inCount <= MAX_KEYFRAMES_PER_SLOT) ? inCount : MAX_KEYFRAMES_PER_SLOT;
        const usize n2 = static_cast<usize>(n) + 2u;

        // 1. Discover exact changed registers across all keyframes via SIMD128 diff
        //    By bit-equality transitivity, diff(base, kf[i]) covers all inter-keyframe diffs in N passes (0 2N duplicate work!).
        Mask<u64[M::kRegBlocks]> changedRegs = forceAnimMask;
        Mask<u64[M::kBitBlocks]> changedBits;
        for (u32 i = 0u; i < n; ++i) {
            changedRegs |= baseState.diff_reg_mask(inKfs[i].state);
            changedBits |= baseState.diff_bit_mask(inKfs[i].state);
        }

        const Mask<u64[M::kRegBlocks]> lerpMask  = changedRegs & M::kLerpMask;
        const Mask<u64[M::kRegBlocks]> colorMask = changedRegs & M::kColorMask;
        const Mask<u64[M::kRegBlocks]> stepMask  = changedRegs & M::kStepMask;
        const bool bitAnim = changedBits.any();

        // 2. Allocate 4-byte-stride timestamp + invSpan + segEasing stream
        const usize timeBytes = n2 * (sizeof(i32) + sizeof(float) + sizeof(u8));
        u32 tOff = INVALID_U32;
        u8* tMem = arena.alloc_aligned(timeBytes, 4u, tOff);
        if (!tMem) return false;

        count = static_cast<u16>(n);
        timeOff = tOff;
        animRegMaskLo = static_cast<u32>(changedRegs.words[0] & 0xFFFFFFFFULL);

        i32* times = times_ptr_mut(arena);
        float* invSpans = inv_spans_ptr_mut(arena);
        u8* segEasings = seg_easings_ptr_mut(arena);

        for (u32 i = 0u; i < n; ++i) {
            times[i + 1u] = inKfs[i].offsetMs;
            segEasings[i + 1u] = static_cast<u8>((inKfs[i].easing & TRACK_EASING_MASK));
        }
        times[0] = KF_GATEKEEPER_MIN_I32;
        times[n + 1u] = KF_GATEKEEPER_MAX_I32;
        segEasings[0] = defaultEasing & TRACK_EASING_MASK;
        segEasings[n + 1u] = defaultEasing & TRACK_EASING_MASK;

        invSpans[0] = 0.0f;
        invSpans[n + 1u] = 0.0f;
        for (u32 i = 0u; i < n; ++i) {
            if (i + 1u < n) {
                const i32 span = times[i + 2u] - times[i + 1u];
                invSpans[i + 1u] = (span > 0) ? (1.0f / static_cast<float>(span)) : 0.0f;
            } else {
                invSpans[i + 1u] = 0.0f;
            }
        }

        // 3. Allocate sparse continuous float channels (16B-aligned stride4 for SIMD128 Horner)
        const u32 lCh = lerpMask.popcount();
        if (lCh > 0u) {
            lerpCh = static_cast<u8>(lCh);
            const u32 stride = lerp_stride();
            const usize valsBytes = n2 * static_cast<usize>(stride) * sizeof(float);
            const usize totalBytes = valsBytes + static_cast<usize>(stride);
            u32 lOff = INVALID_U32;
            u8* lMem = arena.alloc_aligned(totalBytes, 16u, lOff);
            if (!lMem) { *this = Track{}; return false; }
            lerpOff = lOff;

            float* vals = reinterpret_cast<float*>(lMem);
            u8* addrs = lMem + valsBytes;
            std::memset(vals, 0, valsBytes);
            std::memset(addrs, 0, stride);

            u32 c = 0u;
            lerpMask.for_each_active([&](u32 regIdx) noexcept {
                addrs[c++] = static_cast<u8>(regIdx);
            });
            for (u32 i = 0u; i < n; ++i) {
                float* row = vals + (static_cast<usize>(i) + 1u) * stride;
                for (u32 k = 0u; k < lCh; ++k) {
                    row[k] = inKfs[i].state.reg[addrs[k]];
                }
            }
            // Sentinels [0] = [1], [n+1] = [n]
            std::memcpy(vals, vals + stride, static_cast<usize>(stride) * sizeof(float));
            std::memcpy(vals + (static_cast<usize>(n) + 1u) * stride,
                        vals + static_cast<usize>(n) * stride,
                        static_cast<usize>(stride) * sizeof(float));
        }

        // 4. Allocate sparse RGBA8 color channels (0 bytes if no color animates!)
        const u32 cCh = colorMask.popcount();
        if (cCh > 0u) {
            colorCh = static_cast<u8>(cCh);
            const usize valsBytes = n2 * static_cast<usize>(cCh) * sizeof(u32);
            const usize totalBytes = valsBytes + static_cast<usize>(cCh);
            u32 cOff = INVALID_U32;
            u8* cMem = arena.alloc_aligned(totalBytes, 4u, cOff);
            if (!cMem) { *this = Track{}; return false; }
            colorOff = cOff;

            u32* vals = reinterpret_cast<u32*>(cMem);
            u8* addrs = cMem + valsBytes;
            u32 c = 0u;
            colorMask.for_each_active([&](u32 regIdx) noexcept {
                addrs[c++] = static_cast<u8>(regIdx);
            });
            for (u32 i = 0u; i < n; ++i) {
                u32* row = vals + (static_cast<usize>(i) + 1u) * cCh;
                for (u32 k = 0u; k < cCh; ++k) {
                    row[k] = std::bit_cast<u32>(inKfs[i].state.reg[addrs[k]]);
                }
            }
            std::memcpy(vals, vals + cCh, static_cast<usize>(cCh) * sizeof(u32));
            std::memcpy(vals + (static_cast<usize>(n) + 1u) * cCh,
                        vals + static_cast<usize>(n) * cCh,
                        static_cast<usize>(cCh) * sizeof(u32));
        }

        // 5. Allocate sparse discrete step registers + optional bits[N+2][kBitBlocks] (0 bytes if unused!)
        const u32 sCh = stepMask.popcount();
        if (sCh > 0u || bitAnim) {
            stepCh = static_cast<u8>(sCh);
            if (bitAnim) meta |= TRACK_FLAG_HAS_BIT_ANIM;
            const usize bitsBytes = bitAnim ? (n2 * M::kBitBlocks * sizeof(u64)) : 0u;
            const usize stepBytes = n2 * static_cast<usize>(sCh) * sizeof(u32);
            const usize totalBytes = bitsBytes + stepBytes + static_cast<usize>(sCh);
            u32 sOff = INVALID_U32;
            u8* sMem = arena.alloc_aligned(totalBytes, 8u, sOff);
            if (!sMem) { *this = Track{}; return false; }
            stepOff = sOff;

            if (bitAnim) {
                u64* bVals = reinterpret_cast<u64*>(sMem);
                for (u32 i = 0u; i < n; ++i) {
                    for (usize b = 0u; b < M::kBitBlocks; ++b) {
                        bVals[(static_cast<usize>(i) + 1u) * M::kBitBlocks + b] = inKfs[i].state.bits.words[b];
                    }
                }
                for (usize b = 0u; b < M::kBitBlocks; ++b) {
                    bVals[b] = bVals[M::kBitBlocks + b];
                    bVals[(static_cast<usize>(n) + 1u) * M::kBitBlocks + b] = bVals[static_cast<usize>(n) * M::kBitBlocks + b];
                }
            }
            if (sCh > 0u) {
                u32* sVals = reinterpret_cast<u32*>(sMem + bitsBytes);
                u8* sAddrs = sMem + bitsBytes + stepBytes;
                u32 c = 0u;
                stepMask.for_each_active([&](u32 regIdx) noexcept {
                    sAddrs[c++] = static_cast<u8>(regIdx);
                });
                for (u32 i = 0u; i < n; ++i) {
                    u32* row = sVals + (static_cast<usize>(i) + 1u) * sCh;
                    for (u32 k = 0u; k < sCh; ++k) {
                        row[k] = std::bit_cast<u32>(inKfs[i].state.reg[sAddrs[k]]);
                    }
                }
                std::memcpy(sVals, sVals + sCh, static_cast<usize>(sCh) * sizeof(u32));
                std::memcpy(sVals + (static_cast<usize>(n) + 1u) * sCh,
                            sVals + static_cast<usize>(n) * sCh,
                            static_cast<usize>(sCh) * sizeof(u32));
            }
        }

        if (has_any_anim()) meta |= TRACK_FLAG_HAS_SPATIAL;
        return true;
    }

    // Hot-Path Evaluator with Horner SIMD128 cache — writes ONLY active animated channels into outBlock!
    // Works for ANY BlockT (Media<Text>, Media<Path>, Media<Image>, Media<Audio>, Effect<B>).
    template <typename BlockT, usize HornerN>
    inline bool eval_into(
        const KfArena& arena,
        i32 relMs,
        BlockT& outBlock,
        Horner<HornerN>& hm,
        u64& hmKey,
        u32 epoch,
        u16 slotTag,
        bool& outRamping,
        TimePoint* outPlateauRelEndMs = nullptr
    ) const noexcept {
        if (__builtin_expect(!has_frames() || !arena.buffer, 0)) return false;

        const i32* times = times_ptr(arena);
        const float* invSpans = inv_spans_ptr(arena);
        Sentinel<i32, 0>::step_raw_moment(times, cursor, relMs, [](i32 t) noexcept { return t; });
        const u32 rawIdx = cursor;
        const float invSpan = invSpans[rawIdx];

        if (invSpan == 0.0f) {
            // Plateau: direct O(1) scatter (with 1-op SIMD128 fast-path when AABB reg[0..3] are contiguous!)
            if (lerpCh > 0u) {
                const u32 stride = lerp_stride();
                const float* row = lerp_vals_ptr(arena) + static_cast<usize>(rawIdx) * stride;
                const u8* addrs = lerp_addrs_ptr(arena);
                u32 c = 0u;
#if defined(__wasm_simd128__)
                if ((animRegMaskLo & 0x0Fu) == 0x0Fu) {
                    wasm_v128_store(&outBlock.reg[0], wasm_v128_load(row));
                    c = 4u;
                }
#endif
                for (; c < lerpCh; ++c) {
                    outBlock.reg[addrs[c]] = row[c];
                }
            }
            if (__builtin_expect(colorCh > 0u, 0)) {
                const u32* row = color_vals_ptr(arena) + static_cast<usize>(rawIdx) * colorCh;
                const u8* addrs = color_addrs_ptr(arena);
                for (u32 c = 0u; c < colorCh; ++c) {
                    outBlock.reg[addrs[c]] = std::bit_cast<float>(row[c]);
                }
            }
            if (__builtin_expect(stepOff != INVALID_U32, 0)) {
                apply_step_and_bits(arena, rawIdx, outBlock);
            }
            outRamping = false;
            if (outPlateauRelEndMs) *outPlateauRelEndMs = static_cast<TimePoint>(times[rawIdx + 1u]);
            return true;
        }

        outRamping = true;
        const float linear = static_cast<float>(relMs - times[rawIdx]) * invSpan;
        const u32 curve = static_cast<u32>(seg_easings_ptr(arena)[rawIdx] & TRACK_EASING_MASK);
        const u32 quadMode = curve + static_cast<u32>((curve == 3u) & (linear >= 0.5f));

        if (lerpCh > 0u) {
            const u32 stride = lerp_stride();
            const u8* addrs = lerp_addrs_ptr(arena);
            const float* baseVals = lerp_vals_ptr(arena);
            if (__builtin_expect(stride <= HornerN, 1)) {
                const u64 expectedKey = (static_cast<u64>(epoch) << 32) |
                                        (static_cast<u64>(rawIdx) << 4) |
                                        static_cast<u64>(quadMode);
                if (__builtin_expect(hmKey != expectedKey, 0)) {
                    const float* r0 = baseVals + static_cast<usize>(rawIdx) * stride;
                    const float* r1 = r0 + stride;
                    hm.trackCount = 0u;
                    for (u32 c = 0u; c < stride; ++c) {
                        const float v0 = (c < lerpCh) ? r0[c] : 0.0f;
                        const float v1 = (c < lerpCh) ? r1[c] : 0.0f;
                        hm.bake_quad_mode(quadMode, slotTag, static_cast<u8>(c), v0, v1);
                    }
                    hmKey = expectedKey;
                }
                if (lerpCh == 4u && (animRegMaskLo & 0x0Fu) == 0x0Fu) {
                    // Direct 16B SIMD128 store straight into outBlock.reg[0..3] (0 stack buffer, 0 scatter!)
                    hm.template eval_tau_fixed<1u>(linear, &outBlock.reg[0]);
                } else {
                    alignas(16) MultiArray<float, HornerN> evVals;
                    if (stride == 4u) {
                        hm.template eval_tau_fixed<1u>(linear, evVals.data());
                    } else if constexpr (HornerN >= 8u) {
                        if (stride == 8u) hm.template eval_tau_fixed<2u>(linear, evVals.data());
                        else              hm.eval_tau(linear, evVals.data());
                    } else {
                        hm.eval_tau(linear, evVals.data());
                    }
                    u32 c = 0u;
#if defined(__wasm_simd128__)
                    if ((animRegMaskLo & 0x0Fu) == 0x0Fu) {
                        wasm_v128_store(&outBlock.reg[0], wasm_v128_load(evVals.data()));
                        c = 4u;
                    }
#endif
                    for (; c < lerpCh; ++c) {
                        outBlock.reg[addrs[c]] = evVals[c];
                    }
                }
            } else {
                const float t = eval_quad_mode_scalar(quadMode, linear);
                const float* r0 = baseVals + static_cast<usize>(rawIdx) * stride;
                const float* r1 = r0 + stride;
                for (u32 c = 0u; c < lerpCh; ++c) {
                    outBlock.reg[addrs[c]] = r0[c] + (r1[c] - r0[c]) * t;
                }
            }
        }

        if (__builtin_expect(colorCh > 0u, 0)) {
            const float t = eval_quad_mode_scalar(quadMode, linear);
            const u32* baseC = color_vals_ptr(arena);
            const u32* c0 = baseC + static_cast<usize>(rawIdx) * colorCh;
            const u32* c1 = c0 + colorCh;
            const u8* addrs = color_addrs_ptr(arena);
            for (u32 c = 0u; c < colorCh; ++c) {
                outBlock.reg[addrs[c]] = std::bit_cast<float>(lerp_rgba8(c0[c], c1[c], t));
            }
        }

        if (__builtin_expect(stepOff != INVALID_U32, 0)) {
            apply_step_and_bits(arena, rawIdx, outBlock);
        }
        return true;
    }

    // Ultra-Fast Single-Cacheline Direct Evaluator (AABB4 or 1 scalar register via SingleReg template!)
    // Precondition (AABB4): (animRegMaskLo & ~0x0Fu) == 0u && colorCh == 0u && stepOff == INVALID_U32
    // Precondition (SingleReg < 24): only SingleReg is animated in lerpCh
    template <usize SingleReg = 0xFFFFu>
    [[gnu::always_inline]] inline bool eval_aabb4_direct(
        const KfArena& arena,
        i32 relMs,
        const float* __restrict baseRegs,
        QuadPoly4& poly,
        u32 epoch,
        float* __restrict outVals,
        bool& outRamping
    ) const noexcept {
        if (__builtin_expect(!has_frames() || !arena.buffer || lerpCh == 0u, 0)) return false;

        const i32* times = times_ptr(arena);
        const float* invSpans = inv_spans_ptr(arena);
        Sentinel<i32, 0>::step_raw_moment(times, cursor, relMs, [](i32 t) noexcept { return t; });
        const u32 rawIdx = cursor;
        const float invSpan = invSpans[rawIdx];

        if (invSpan == 0.0f) {
            const u64 expectedKey = (static_cast<u64>(epoch) << 32) |
                                    (static_cast<u64>(rawIdx) << 4) | 0x0FULL;
            if (__builtin_expect(poly.key != expectedKey, 0)) {
                if constexpr (SingleReg < 0xFFFFu) {
                    poly.c0[0] = baseRegs[SingleReg];
                    const u32 stride = lerp_stride();
                    const float* row = lerp_vals_ptr(arena) + static_cast<usize>(rawIdx) * stride;
                    const u8* addrs = lerp_addrs_ptr(arena);
                    for (u32 c = 0u; c < lerpCh; ++c) {
                        if (addrs[c] == SingleReg) poly.c0[0] = row[c];
                    }
                    poly.c1[0] = 0.0f;
                    poly.c2[0] = 0.0f;
                } else {
                    poly.c0[0] = baseRegs[0]; poly.c0[1] = baseRegs[1];
                    poly.c0[2] = baseRegs[2]; poly.c0[3] = baseRegs[3];
                    const u32 stride = lerp_stride();
                    const float* row = lerp_vals_ptr(arena) + static_cast<usize>(rawIdx) * stride;
                    const u8* addrs = lerp_addrs_ptr(arena);
                    for (u32 c = 0u; c < lerpCh; ++c) poly.c0[addrs[c]] = row[c];
                    poly.c1[0] = 0.0f; poly.c1[1] = 0.0f; poly.c1[2] = 0.0f; poly.c1[3] = 0.0f;
                    poly.c2[0] = 0.0f; poly.c2[1] = 0.0f; poly.c2[2] = 0.0f; poly.c2[3] = 0.0f;
                }
                poly.mode = 0xFFu;
                poly.key = expectedKey;
            }
            if constexpr (SingleReg < 0xFFFFu) {
                outVals[0] = poly.c0[0];
            } else {
#if defined(__wasm_simd128__)
                wasm_v128_store(outVals, wasm_v128_load(poly.c0.data()));
#else
                outVals[0] = poly.c0[0]; outVals[1] = poly.c0[1];
                outVals[2] = poly.c0[2]; outVals[3] = poly.c0[3];
#endif
            }
            outRamping = false;
            return true;
        }

        outRamping = true;
        const float linear = static_cast<float>(relMs - times[rawIdx]) * invSpan;
        const u32 curve = static_cast<u32>(seg_easings_ptr(arena)[rawIdx] & TRACK_EASING_MASK);
        const u32 quadMode = curve + static_cast<u32>((curve == 3u) & (linear >= 0.5f));
        const u64 expectedKey = (static_cast<u64>(epoch) << 32) |
                                (static_cast<u64>(rawIdx) << 4) | static_cast<u64>(quadMode);
        if (__builtin_expect(poly.key != expectedKey, 0)) {
            const u32 stride = lerp_stride();
            const float* r0 = lerp_vals_ptr(arena) + static_cast<usize>(rawIdx) * stride;
            const float* r1 = r0 + stride;
            const u8* addrs = lerp_addrs_ptr(arena);
            const auto& m = kQuadBasis[quadMode];
            if constexpr (SingleReg < 0xFFFFu) {
                poly.c0[0] = baseRegs[SingleReg];
                poly.c1[0] = 0.0f;
                poly.c2[0] = 0.0f;
                for (u32 c = 0u; c < lerpCh; ++c) {
                    if (addrs[c] == SingleReg) {
                        const float v0 = r0[c];
                        const float d  = r1[c] - v0;
                        poly.c0[0] = v0 + d * m[0];
                        poly.c1[0] = d * m[1];
                        poly.c2[0] = d * m[2];
                    }
                }
            } else {
#if defined(__wasm_simd128__)
                if (__builtin_expect(animRegMaskLo == 0x0Fu, 1)) {
                    const v128_t v0 = wasm_v128_load(r0);
                    const v128_t vd = wasm_f32x4_sub(wasm_v128_load(r1), v0);
                    wasm_v128_store(poly.c0.data(), wasm_f32x4_add(v0, wasm_f32x4_mul(vd, wasm_f32x4_splat(m[0]))));
                    wasm_v128_store(poly.c1.data(), wasm_f32x4_mul(vd, wasm_f32x4_splat(m[1])));
                    wasm_v128_store(poly.c2.data(), wasm_f32x4_mul(vd, wasm_f32x4_splat(m[2])));
                } else
#endif
                {
                    poly.c0[0] = baseRegs[0]; poly.c0[1] = baseRegs[1];
                    poly.c0[2] = baseRegs[2]; poly.c0[3] = baseRegs[3];
                    poly.c1[0] = 0.0f; poly.c1[1] = 0.0f; poly.c1[2] = 0.0f; poly.c1[3] = 0.0f;
                    poly.c2[0] = 0.0f; poly.c2[1] = 0.0f; poly.c2[2] = 0.0f; poly.c2[3] = 0.0f;
                    for (u32 c = 0u; c < lerpCh; ++c) {
                        const u32 a = addrs[c];
                        const float v0 = r0[c];
                        const float d  = r1[c] - v0;
                        poly.c0[a] = v0 + d * m[0];
                        poly.c1[a] = d * m[1];
                        poly.c2[a] = d * m[2];
                    }
                }
            }
            poly.mode = static_cast<u8>(quadMode);
            poly.key  = expectedKey;
        }
        if constexpr (SingleReg < 0xFFFFu) {
            outVals[0] = poly.c0[0] + linear * (poly.c1[0] + linear * poly.c2[0]);
        } else {
            poly.eval_to(linear, outVals);
        }
        return true;
    }

    // Stateless direct evaluator (ideal for Surface/Effect<B> tracks inside RegimeTable or hot reads)
    template <typename BlockT>
    inline bool eval_direct(const KfArena& arena, i32 relMs, BlockT& outBlock, bool* outIsRamping = nullptr) const noexcept {
        if (__builtin_expect(!has_frames() || !arena.buffer, 0)) {
            if (outIsRamping) *outIsRamping = false;
            return false;
        }
        const i32* times = times_ptr(arena);
        const float* invSpans = inv_spans_ptr(arena);
        Sentinel<i32, 0>::step_raw_moment(times, cursor, relMs, [](i32 t) noexcept { return t; });
        const u32 rawIdx = cursor;
        const float invSpan = invSpans[rawIdx];
        if (outIsRamping) *outIsRamping = (invSpan != 0.0f);
        const float t = (invSpan == 0.0f)
            ? 0.0f
            : eval_quad_mode_scalar(
                  static_cast<u32>(seg_easings_ptr(arena)[rawIdx] & TRACK_EASING_MASK) +
                      static_cast<u32>(((seg_easings_ptr(arena)[rawIdx] & TRACK_EASING_MASK) == 3u) &
                                       ((static_cast<float>(relMs - times[rawIdx]) * invSpan) >= 0.5f)),
                  static_cast<float>(relMs - times[rawIdx]) * invSpan);

        if (lerpCh > 0u) {
            const u32 stride = lerp_stride();
            const float* r0 = lerp_vals_ptr(arena) + static_cast<usize>(rawIdx) * stride;
            const u8* addrs = lerp_addrs_ptr(arena);
            if (invSpan == 0.0f) {
                u32 c = 0u;
#if defined(__wasm_simd128__)
                if ((animRegMaskLo & 0x0Fu) == 0x0Fu) {
                    wasm_v128_store(&outBlock.reg[0], wasm_v128_load(r0));
                    c = 4u;
                }
#endif
                for (; c < lerpCh; ++c) outBlock.reg[addrs[c]] = r0[c];
            } else {
                const float* r1 = r0 + stride;
                u32 c = 0u;
#if defined(__wasm_simd128__)
                const v128_t vt = wasm_f32x4_splat(t);
                if ((animRegMaskLo & 0x0Fu) == 0x0Fu) {
                    const v128_t va = wasm_v128_load(r0);
                    const v128_t vb = wasm_v128_load(r1);
                    wasm_v128_store(&outBlock.reg[0], wasm_f32x4_add(va, wasm_f32x4_mul(wasm_f32x4_sub(vb, va), vt)));
                    c = 4u;
                }
                for (; c + 3u < lerpCh; c += 4u) {
                    alignas(16) MultiArray<float, 4> tmp;
                    const v128_t va = wasm_v128_load(r0 + c);
                    const v128_t vb = wasm_v128_load(r1 + c);
                    wasm_v128_store(tmp.data(), wasm_f32x4_add(va, wasm_f32x4_mul(wasm_f32x4_sub(vb, va), vt)));
                    outBlock.reg[addrs[c + 0u]] = tmp[0];
                    outBlock.reg[addrs[c + 1u]] = tmp[1];
                    outBlock.reg[addrs[c + 2u]] = tmp[2];
                    outBlock.reg[addrs[c + 3u]] = tmp[3];
                }
#endif
                for (; c < lerpCh; ++c) outBlock.reg[addrs[c]] = r0[c] + (r1[c] - r0[c]) * t;
            }
        }
        if (colorCh > 0u) {
            const u32* c0 = color_vals_ptr(arena) + static_cast<usize>(rawIdx) * colorCh;
            const u8* addrs = color_addrs_ptr(arena);
            if (invSpan == 0.0f) {
                for (u32 c = 0u; c < colorCh; ++c) outBlock.reg[addrs[c]] = std::bit_cast<float>(c0[c]);
            } else {
                const u32* c1 = c0 + colorCh;
                for (u32 c = 0u; c < colorCh; ++c) outBlock.reg[addrs[c]] = std::bit_cast<float>(lerp_rgba8(c0[c], c1[c], t));
            }
        }
        if (stepOff != INVALID_U32) {
            apply_step_and_bits(arena, rawIdx, outBlock);
        }
        return true;
    }

private:
    template <typename BlockT>
    [[gnu::always_inline]] inline void apply_step_and_bits(const KfArena& arena, u32 rawIdx, BlockT& outBlock) const noexcept {
        const usize n2 = static_cast<usize>(count) + 2u;
        const u8* base = arena.buffer.get() + stepOff;
        const usize bitsBytes = has_bit_anim() ? (n2 * BlockT::kBitBlocks * sizeof(u64)) : 0u;
        if (has_bit_anim()) {
            const u64* bVals = reinterpret_cast<const u64*>(base) + static_cast<usize>(rawIdx) * BlockT::kBitBlocks;
            for (usize b = 0u; b < BlockT::kBitBlocks; ++b) {
                outBlock.bits.words[b] = bVals[b];
            }
        }
        if (stepCh > 0u) {
            const u32* sVals = reinterpret_cast<const u32*>(base + bitsBytes) + static_cast<usize>(rawIdx) * stepCh;
            const u8* sAddrs = base + bitsBytes + n2 * static_cast<usize>(stepCh) * sizeof(u32);
            for (u32 c = 0u; c < stepCh; ++c) {
                outBlock.reg[sAddrs[c]] = std::bit_cast<float>(sVals[c]);
            }
        }
    }
};
static_assert(sizeof(Track) == 32, "Track must be exactly 32 bytes (1/2 L1 Cacheline)");

// Generic Compile-Time Keyframe Codec Adapter over any Block<N, B> (eliminates wrapper structs)
template <typename B, MediaType M, u64 LerpLo, u64 ColorLo, u64 StepLo = 0ULL>
struct alignas(alignof(B)) Codec : public B {
    static constexpr MediaType mediaType = M;
    static constexpr Mask<u64[B::kRegBlocks]> kLerpMask  = Mask<u64[B::kRegBlocks]>(LerpLo);
    static constexpr Mask<u64[B::kRegBlocks]> kColorMask = Mask<u64[B::kRegBlocks]>(ColorLo);
    static constexpr Mask<u64[B::kRegBlocks]> kStepMask  = Mask<u64[B::kRegBlocks]>(StepLo);
};

} // namespace stockcut
