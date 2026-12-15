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
        } else if constexpr (sizeof(T) == 16u && (Addr % 4u) == 0u) {
            static_assert(Addr + 4u <= FloatCount, "Block::set_value 128-bit lane out of bounds");
#if defined(__wasm_simd128__)
            wasm_v128_store(&reg[Addr], wasm_v128_load(&val));
#else
            std::memcpy(&reg[Addr], &val, 16u);
#endif
        } else {
            static_assert(Addr * sizeof(float) + sizeof(T) <= FloatCount * sizeof(float), "Block::set_value multi-reg out of bounds");
            std::memcpy(&reg[Addr], &val, sizeof(T));
        }
    }

    // Axiom F6 Differential Update (state += delta) directly on Block registers (1 SIMD128 op for Vec4f!)
    template <usize Addr, typename T>
    [[gnu::always_inline]] inline void add_value(const T& delta) noexcept {
        if constexpr (std::is_same_v<T, float>) {
            static_assert(Addr < FloatCount, "Block::add_value float register address out of bounds");
            reg[Addr] += delta;
        } else if constexpr (sizeof(T) == 16u && (Addr % 4u) == 0u) {
            static_assert(Addr + 4u <= FloatCount, "Block::add_value 128-bit lane out of bounds");
#if defined(__wasm_simd128__)
            wasm_v128_store(&reg[Addr], wasm_f32x4_add(wasm_v128_load(&reg[Addr]), wasm_v128_load(&delta)));
#else
            float d[4];
            std::memcpy(d, &delta, 16u);
            reg[Addr + 0u] += d[0];
            reg[Addr + 1u] += d[1];
            reg[Addr + 2u] += d[2];
            reg[Addr + 3u] += d[3];
#endif
        }
    }

    template <usize WordIdx = 0u>
    [[nodiscard]] [[gnu::always_inline]] inline u64 get_bit_word() const noexcept {
        static_assert(WordIdx < BitBlocks, "Block::get_bit_word out of bounds");
        return bits.words[WordIdx];
    }
    template <usize WordIdx = 0u>
    [[gnu::always_inline]] inline void set_bit_word(u64 w) noexcept {
        static_assert(WordIdx < BitBlocks, "Block::set_bit_word out of bounds");
        bits.words[WordIdx] = w;
    }
    template <usize WordIdx = 0u>
    [[nodiscard]] [[gnu::always_inline]] inline u64 get_active_word() const noexcept {
        static_assert(WordIdx < RegBlocks, "Block::get_active_word out of bounds");
        return active.words[WordIdx];
    }
    template <usize WordIdx = 0u>
    [[gnu::always_inline]] inline void set_active_word(u64 w) noexcept {
        static_assert(WordIdx < RegBlocks, "Block::set_active_word out of bounds");
        active.words[WordIdx] = w;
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
        } else if constexpr (sizeof(T) == 16u && (Addr % 4u) == 0u) {
            static_assert(Addr + 4u <= FloatCount, "Block::get_value 128-bit lane out of bounds");
            T out;
#if defined(__wasm_simd128__)
            wasm_v128_store(&out, wasm_v128_load(&reg[Addr]));
#else
            std::memcpy(&out, &reg[Addr], 16u);
#endif
            return out;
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

class AudioMap;

// ============================================================================
// 5. UNIFIED ANONYMOUS KEYFRAME<M>, CURVETOKEN, KFARENA & 32-BYTE SPARSE TRACK
// ============================================================================
struct KfArena {
    static constexpr usize INITIAL_SLAB_BYTES = 32768u;
    static constexpr usize DEDUP_SLOTS        = 64u;
    AlignedPtr<u8[]> buffer;
    usize capacity = 0;
    usize cursor = 0;
    MultiArray<u64, DEDUP_SLOTS> dedupKeys{};
    MultiArray<u32, DEDUP_SLOTS> dedupTokens{};

    inline void reset_cursor() noexcept {
        cursor = 0;
        dedupKeys.fill(0ULL);
    }

    [[nodiscard]] inline u32 find_curve(u64 key) const noexcept {
        if (key == 0ULL) return INVALID_U32;
        for (usize p = 0u, idx = static_cast<usize>(key) & (DEDUP_SLOTS - 1u);
             p < DEDUP_SLOTS; ++p, idx = (idx + 1u) & (DEDUP_SLOTS - 1u)) {
            const u64 k = dedupKeys[idx];
            if (k == 0ULL) return INVALID_U32;
            if (k == key)  return dedupTokens[idx];
        }
        return INVALID_U32;
    }

    inline void put_curve(u64 key, u32 token) noexcept {
        if (key == 0ULL) return;
        for (usize p = 0u, idx = static_cast<usize>(key) & (DEDUP_SLOTS - 1u);
             p < DEDUP_SLOTS; ++p, idx = (idx + 1u) & (DEDUP_SLOTS - 1u)) {
            if (dedupKeys[idx] == 0ULL || dedupKeys[idx] == key) {
                dedupKeys[idx]   = key;
                dedupTokens[idx] = token;
                return;
            }
        }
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

using CurveToken = u32;

namespace curve {

constexpr u32 CURVE_LINEAR           = 0u; // 0u = Linear (zero-init invariant!)
constexpr u32 CURVE_HOLD             = 1u; // Step-end plateau (w = 0, invSpan = 0)
constexpr u32 CURVE_POLY_BUILTIN     = 2u; // [8..15] = builtin exact polynomial / bounce ID
constexpr u32 CURVE_CUBIC_ARENA      = 3u; // [8..31] = 16B-aligned offset >> 4 -> float c[4]
constexpr u32 CURVE_LUT16_ARENA      = 4u; // [8..31] = 16B-aligned offset >> 4 -> float seg[16][4]
constexpr u32 CURVE_STEPS            = 5u; // [8..19] = stepCount (1..4095), [20..23] = jumpMode
constexpr u32 CURVE_VM_TAPE          = 6u; // [8..23] = u16 vm::Tape ID
constexpr u32 CURVE_KIND_MASK        = 0x0Fu;

constexpr u32 CURVE_FLAG_OVERSHOOT   = 1u << 4;
constexpr u32 CURVE_FLAG_DYNAMIC     = 1u << 5;
constexpr u32 CURVE_FLAG_VALUE_SPACE = 1u << 6;
constexpr u32 CURVE_INVALID          = 0xFFFFFFFFu;

enum PolyId : u8 {
    POLY_IN_QUAD       = 0u,
    POLY_OUT_QUAD      = 1u,
    POLY_IN_OUT_QUAD   = 2u,
    POLY_IN_CUBIC      = 3u,
    POLY_OUT_CUBIC     = 4u,
    POLY_IN_OUT_CUBIC  = 5u,
    POLY_SMOOTHSTEP    = 6u,
    POLY_OUT_BOUNCE    = 7u,
    POLY_IN_BOUNCE     = 8u,
    POLY_IN_OUT_BOUNCE = 9u
};

enum JumpMode : u8 {
    JUMP_END   = 0u,
    JUMP_START = 1u,
    JUMP_BOTH  = 2u,
    JUMP_NONE  = 3u
};

[[nodiscard]] constexpr u32 make_poly(u8 polyId) noexcept {
    return CURVE_POLY_BUILTIN | (static_cast<u32>(polyId) << 8);
}

[[nodiscard]] constexpr u32 make_steps(u32 steps, u8 jumpMode) noexcept {
    const u32 n = (steps < 1u) ? 1u : ((steps > 4095u) ? 4095u : steps);
    return CURVE_STEPS | (n << 8) | (static_cast<u32>(jumpMode & 3u) << 20);
}

// Implemented in native/core/vm.cpp (zero circular header dependency on vm.h)
float eval_vm_tape(
    u16 tapeId,
    float u,
    float relSec,
    float spanSec,
    float nowSec,
    float bass,
    float v0,
    float v1,
    const AudioMap* audio = nullptr
) noexcept;

u32 compile_fn_spec(
    KfArena& arena,
    const char* exprPtr,
    u32 exprLen
) noexcept;

// Exact 16B-aligned polynomial basis table for single- & two-piece built-ins
alignas(16) inline constexpr MultiArray<float, 10, 4> kPolyTable = {{
    {{  0.0f,  1.0f,   0.0f,  0.0f }}, // 0: linear
    {{  0.0f,  0.0f,   1.0f,  0.0f }}, // 1: in-quad
    {{  0.0f,  2.0f,  -1.0f,  0.0f }}, // 2: out-quad
    {{  0.0f,  0.0f,   2.0f,  0.0f }}, // 3: in-out-quad [0..0.5)
    {{ -1.0f,  4.0f,  -2.0f,  0.0f }}, // 4: in-out-quad [0.5..1]
    {{  0.0f,  0.0f,   0.0f,  1.0f }}, // 5: in-cubic
    {{  0.0f,  3.0f,  -3.0f,  1.0f }}, // 6: out-cubic
    {{  0.0f,  0.0f,   0.0f,  4.0f }}, // 7: in-out-cubic [0..0.5)
    {{ -3.0f, 12.0f, -12.0f,  4.0f }}, // 8: in-out-cubic [0.5..1]
    {{  0.0f,  0.0f,   3.0f, -2.0f }}  // 9: smoothstep
}};

// Exact 4-piece Robert Penner bounce basis in z in [0, 1]: outBounce(z) = q0 + q1*z + q2*z^2
consteval MultiArray<MultiArray<float, 4>, 4> build_bounce_pieces() noexcept {
    constexpr double n1 = 7.5625;
    constexpr double d1 = 2.75;
    constexpr double a1 = 1.5   / d1, b1 = 0.75;
    constexpr double a2 = 2.25  / d1, b2 = 0.9375;
    constexpr double a3 = 2.625 / d1, b3 = 0.984375;
    return {{
        {{ 0.0f,                            0.0f,                           static_cast<float>(n1), 0.0f }},
        {{ static_cast<float>(n1*a1*a1+b1), static_cast<float>(-2.0*n1*a1), static_cast<float>(n1), 0.0f }},
        {{ static_cast<float>(n1*a2*a2+b2), static_cast<float>(-2.0*n1*a2), static_cast<float>(n1), 0.0f }},
        {{ static_cast<float>(n1*a3*a3+b3), static_cast<float>(-2.0*n1*a3), static_cast<float>(n1), 0.0f }}
    }};
}
alignas(16) inline constexpr auto kBouncePieces = build_bounce_pieces();

[[nodiscard]] [[gnu::always_inline]] inline u32 bounce_piece_of(float z) noexcept {
    constexpr float kT0 = 1.0f / 2.75f;
    constexpr float kT1 = 2.0f / 2.75f;
    constexpr float kT2 = 2.5f / 2.75f;
    return static_cast<u32>(z >= kT0) + static_cast<u32>(z >= kT1) + static_cast<u32>(z >= kT2);
}

// Pre-Baked Unified 16B-Aligned Built-In Curve Coefficient Bank (0 runtime bounce algebra, 0 switch!)
// [0]=Linear, [1]=Hold, [2]=InQuad, [3]=OutQuad, [4..5]=InOutQuad, [6]=InCubic, [7]=OutCubic,
// [8..9]=InOutCubic, [10]=Smoothstep, [11..14]=OutBounce, [15..18]=InBounce,
// [19..22]=InOutBounce[0..3], [23..26]=InOutBounce[4..7]
consteval MultiArray<MultiArray<float, 4>, 27> build_builtin_pieces() noexcept {
    MultiArray<MultiArray<float, 4>, 27> t{};
    t[0] = {{ 0.0f, 1.0f, 0.0f, 0.0f }}; // Linear
    t[1] = {{ 0.0f, 0.0f, 0.0f, 0.0f }}; // Hold
    for (usize i = 1u; i < 10u; ++i) {
        for (usize j = 0u; j < 4u; ++j) t[i + 1u][j] = kPolyTable[i][j];
    }
    for (usize p = 0u; p < 4u; ++p) {
        const auto& q = kBouncePieces[p];
        t[11u + p] = q;
        t[15u + p] = {{ 1.0f - q[0], -q[1], -q[2], 0.0f }};
        t[19u + p] = {{ 0.5f - 0.5f * q[0], -0.5f * q[1], -0.5f * q[2], 0.0f }};
        t[23u + p] = {{ 0.5f + 0.5f * q[0],  0.5f * q[1],  0.5f * q[2], 0.0f }};
    }
    return t;
}
alignas(16) inline constexpr auto kBuiltinPieces = build_builtin_pieces();
inline constexpr MultiArray<u8, 16> kPolyPieceBase = {{
    2u, 3u, 4u, 6u, 7u, 8u, 10u, 11u, 15u, 19u,
    0u, 0u, 0u, 0u, 0u, 0u
}};
inline constexpr MultiArray<u8, 16> kPolyPieceMask = {{
    0u, 0u, 1u, 0u, 0u, 1u, 0u, 3u, 3u, 7u,
    0u, 0u, 0u, 0u, 0u, 0u
}};

using SubTauFn    = void (*)(u32 token, float u, u32& outSubIdx, float& outLocalTau) noexcept;
using LoadPieceFn = void (*)(u32 token, const KfArena& arena, u32 subIdx, float outK[4]) noexcept;

inline void sub_tau_identity(u32, float u, u32& s, float& tau) noexcept { s = 0u; tau = u; }
inline void sub_tau_hold(u32, float, u32& s, float& tau) noexcept { s = 0u; tau = 0.0f; }
inline void sub_tau_half(u32, float u, u32& s, float& tau) noexcept { s = static_cast<u32>(u >= 0.5f); tau = u; }
inline void sub_tau_out_bounce(u32, float u, u32& s, float& tau) noexcept { s = bounce_piece_of(u); tau = u; }
inline void sub_tau_in_bounce(u32, float u, u32& s, float& tau) noexcept {
    const float z = 1.0f - u;
    s = bounce_piece_of(z);
    tau = z;
}
inline void sub_tau_in_out_bounce(u32, float u, u32& s, float& tau) noexcept {
    const bool hi = (u >= 0.5f);
    const float z = hi ? (2.0f * u - 1.0f) : (1.0f - 2.0f * u);
    s = (static_cast<u32>(hi) << 2u) + bounce_piece_of(z);
    tau = z;
}
inline constexpr MultiArray<SubTauFn, 16> kPolySubTauDispatch = {{
    &sub_tau_identity,      // 0: POLY_IN_QUAD
    &sub_tau_identity,      // 1: POLY_OUT_QUAD
    &sub_tau_half,          // 2: POLY_IN_OUT_QUAD
    &sub_tau_identity,      // 3: POLY_IN_CUBIC
    &sub_tau_identity,      // 4: POLY_OUT_CUBIC
    &sub_tau_half,          // 5: POLY_IN_OUT_CUBIC
    &sub_tau_identity,      // 6: POLY_SMOOTHSTEP
    &sub_tau_out_bounce,    // 7: POLY_OUT_BOUNCE
    &sub_tau_in_bounce,     // 8: POLY_IN_BOUNCE
    &sub_tau_in_out_bounce, // 9: POLY_IN_OUT_BOUNCE
    &sub_tau_identity, &sub_tau_identity, &sub_tau_identity,
    &sub_tau_identity, &sub_tau_identity, &sub_tau_identity
}};
inline void sub_tau_poly_builtin(u32 token, float u, u32& s, float& tau) noexcept {
    kPolySubTauDispatch[(token >> 8) & 15u](token, u, s, tau);
}
inline void sub_tau_lut16(u32, float u, u32& s, float& tau) noexcept {
    const float scaled = u * 16.0f;
    const u32 seg = (scaled >= 15.0f) ? 15u : static_cast<u32>(scaled);
    s = seg;
    tau = scaled - static_cast<float>(seg);
}
inline void sub_tau_steps(u32 token, float u, u32& s, float& tau) noexcept {
    const u32 n = (token >> 8) & 0xFFFu;
    const u32 cnt = (n > 0u) ? n : 1u;
    const u32 raw = static_cast<u32>(u * static_cast<float>(cnt));
    s = (u >= 1.0f) ? cnt : ((raw < cnt) ? raw : (cnt - 1u));
    tau = 0.0f;
}
inline constexpr MultiArray<SubTauFn, 16> kSubTauDispatch = {{
    &sub_tau_identity,     // 0: CURVE_LINEAR
    &sub_tau_hold,         // 1: CURVE_HOLD
    &sub_tau_poly_builtin, // 2: CURVE_POLY_BUILTIN
    &sub_tau_identity,     // 3: CURVE_CUBIC_ARENA
    &sub_tau_lut16,        // 4: CURVE_LUT16_ARENA
    &sub_tau_steps,        // 5: CURVE_STEPS
    &sub_tau_identity,     // 6: CURVE_VM_TAPE
    &sub_tau_identity, &sub_tau_identity, &sub_tau_identity, &sub_tau_identity,
    &sub_tau_identity, &sub_tau_identity, &sub_tau_identity, &sub_tau_identity, &sub_tau_identity
}};

// Fast Hot-Path Sub-Segment & Local-Tau Resolver (O(1) Static Table Dispatch, 0 switch, 0 KfArena reads!)
[[gnu::always_inline]] inline void resolve_sub_tau(
    u32 token, float linearU, u32& outSubIdx, float& outLocalTau
) noexcept {
    const float u = (linearU < 0.0f) ? 0.0f : ((linearU > 1.0f) ? 1.0f : linearU);
    kSubTauDispatch[token & CURVE_KIND_MASK](token, u, outSubIdx, outLocalTau);
}

inline void load_piece_linear(u32, const KfArena&, u32, float outK[4]) noexcept {
    std::memcpy(outK, kBuiltinPieces[0].data(), 16u);
}
inline void load_piece_hold(u32, const KfArena&, u32, float outK[4]) noexcept {
    std::memcpy(outK, kBuiltinPieces[1].data(), 16u);
}
inline void load_piece_poly_builtin(u32 token, const KfArena&, u32 subIdx, float outK[4]) noexcept {
    const u32 pid = (token >> 8) & 15u;
    const u32 idx = static_cast<u32>(kPolyPieceBase[pid]) + (subIdx & static_cast<u32>(kPolyPieceMask[pid]));
    std::memcpy(outK, kBuiltinPieces[idx].data(), 16u);
}
inline void load_piece_cubic_arena(u32 token, const KfArena& arena, u32, float outK[4]) noexcept {
    const usize off = static_cast<usize>(token >> 8) << 4u;
    const void* src = (arena.buffer && off + 16u <= arena.cursor)
        ? static_cast<const void*>(arena.buffer.get() + off)
        : static_cast<const void*>(kBuiltinPieces[0].data());
    std::memcpy(outK, src, 16u);
}
inline void load_piece_lut16_arena(u32 token, const KfArena& arena, u32 subIdx, float outK[4]) noexcept {
    const usize off = (static_cast<usize>(token >> 8) << 4u) + static_cast<usize>(subIdx & 15u) * 16u;
    const void* src = (arena.buffer && off + 16u <= arena.cursor)
        ? static_cast<const void*>(arena.buffer.get() + off)
        : static_cast<const void*>(kBuiltinPieces[0].data());
    std::memcpy(outK, src, 16u);
}
inline void load_piece_steps(u32 token, const KfArena&, u32 subIdx, float outK[4]) noexcept {
    const u32 rawN = (token >> 8) & 0xFFFu;
    const u32 n    = (rawN > 0u) ? rawN : 1u;
    const u32 mode = (token >> 20) & 3u;
    float w = 1.0f;
    if (subIdx < n) {
        const float fn = static_cast<float>(n);
        const float fs = static_cast<float>(subIdx);
        // Branchless jumpMode arithmetic: END=fs/fn, START=(fs+1)/fn, BOTH=(fs+1)/(fn+1), NONE=fs/max(1,fn-1)
        const float num = fs + static_cast<float>((mode == JUMP_START) | (mode == JUMP_BOTH));
        const float den = (mode == JUMP_BOTH) ? (fn + 1.0f)
                        : ((mode == JUMP_NONE) ? ((n > 1u) ? (fn - 1.0f) : 1.0f) : fn);
        w = ((mode == JUMP_NONE) & (n <= 1u)) ? 0.0f : (num / den);
    }
    outK[0] = w; outK[1] = 0.0f; outK[2] = 0.0f; outK[3] = 0.0f;
}
inline constexpr MultiArray<LoadPieceFn, 16> kLoadPieceDispatch = {{
    &load_piece_linear,       // 0: CURVE_LINEAR
    &load_piece_hold,         // 1: CURVE_HOLD
    &load_piece_poly_builtin, // 2: CURVE_POLY_BUILTIN
    &load_piece_cubic_arena,  // 3: CURVE_CUBIC_ARENA
    &load_piece_lut16_arena,  // 4: CURVE_LUT16_ARENA
    &load_piece_steps,        // 5: CURVE_STEPS
    &load_piece_linear,       // 6: CURVE_VM_TAPE
    &load_piece_linear, &load_piece_linear, &load_piece_linear, &load_piece_linear,
    &load_piece_linear, &load_piece_linear, &load_piece_linear, &load_piece_linear, &load_piece_linear
}};

// Cache-Miss Piece Coefficient Loader: O(1) Static Table Dispatch, 0 switch!
inline void load_piece_coeffs(
    u32 token, const KfArena& arena, u32 subIdx, float outK[4]
) noexcept {
    kLoadPieceDispatch[token & CURVE_KIND_MASK](token, arena, subIdx, outK);
}

// Universal Scalar Curve Weight Evaluator (used by color channels, eval_direct, AudioSlot)
[[nodiscard]] inline float eval_scalar(
    u32 token,
    const KfArena& arena,
    float linearU,
    float relSec = 0.0f,
    float spanSec = 1.0f,
    float nowSec = 0.0f,
    float bass = 0.0f,
    float v0 = 0.0f,
    float v1 = 1.0f,
    const AudioMap* audio = nullptr
) noexcept {
    if ((token & CURVE_KIND_MASK) == CURVE_VM_TAPE) {
        const u16 tid = static_cast<u16>((token >> 8) & 0xFFFFu);
        return eval_vm_tape(tid, clamp(linearU, 0.0f, 1.0f), relSec, spanSec, nowSec, bass, v0, v1, audio);
    }
    u32 subIdx = 0u;
    float tau  = 0.0f;
    resolve_sub_tau(token, linearU, subIdx, tau);
    alignas(16) float k[4];
    load_piece_coeffs(token, arena, subIdx, k);
    return ((k[3] * tau + k[2]) * tau + k[1]) * tau + k[0];
}

// ============================================================================
// COLD-PATH 64-BIT ANALYTICAL CURVE BAKERS & STRICT DECLARATIVE PARSER
// ============================================================================
[[nodiscard]] inline u64 mix64_curve(u64 h, u64 v) noexcept {
    h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBULL;
    return h ^ (h >> 31);
}

[[nodiscard]] inline u64 bits_f64(double d) noexcept {
    const double z = (std::fabs(d) < 1e-15) ? 0.0 : d;
    return std::bit_cast<u64>(z);
}

[[nodiscard]] inline u32 bake_cubic_raw(KfArena& arena, double c0, double c1, double c2, double c3) noexcept {
    if (std::fabs(c0) < 1e-7 && std::fabs(c1 - 1.0) < 1e-7 && std::fabs(c2) < 1e-7 && std::fabs(c3) < 1e-7) {
        return CURVE_LINEAR;
    }
    u64 key = mix64_curve(0x435542494334ULL, bits_f64(c0));
    key = mix64_curve(key, bits_f64(c1));
    key = mix64_curve(key, bits_f64(c2));
    key = mix64_curve(key, bits_f64(c3));
    if (key == 0ULL) key = 1ULL;
    if (const u32 ex = arena.find_curve(key); ex != INVALID_U32) return ex;

    u32 off = INVALID_U32;
    u8* mem = arena.alloc_aligned(16u, 16u, off);
    if (!mem || (off >> 4u) > 0x00FFFFFFu) return CURVE_INVALID;
    float* dst = reinterpret_cast<float*>(mem);
    dst[0] = static_cast<float>(c0);
    dst[1] = static_cast<float>(c1);
    dst[2] = static_cast<float>(c2);
    dst[3] = static_cast<float>(c3);

    bool overshoot = false;
    for (u32 i = 0u; i <= 32u; ++i) {
        const double u = static_cast<double>(i) / 32.0;
        const double w = ((c3 * u + c2) * u + c1) * u + c0;
        if (w < -1e-5 || w > 1.0 + 1e-5) { overshoot = true; break; }
    }
    const u32 tok = CURVE_CUBIC_ARENA | (overshoot ? CURVE_FLAG_OVERSHOOT : 0u) | ((off >> 4u) << 8u);
    arena.put_curve(key, tok);
    return tok;
}

[[nodiscard]] inline u32 bake_hermite(KfArena& arena, double m0, double m1) noexcept {
    return bake_cubic_raw(arena, 0.0, m0, 3.0 - 2.0 * m0 - m1, m0 + m1 - 2.0);
}

[[nodiscard]] inline u32 bake_in_back(KfArena& arena, double s = 1.70158) noexcept {
    return bake_cubic_raw(arena, 0.0, 0.0, -s, s + 1.0);
}

[[nodiscard]] inline u32 bake_out_back(KfArena& arena, double s = 1.70158) noexcept {
    return bake_cubic_raw(arena, 0.0, s + 3.0, -(2.0 * s + 3.0), s + 1.0);
}

template <typename EvalFn>
[[nodiscard]] inline u32 bake_lut16(KfArena& arena, u64 key, EvalFn&& fn) noexcept {
    if (key != 0ULL) {
        if (const u32 ex = arena.find_curve(key); ex != INVALID_U32) return ex;
    }
    u32 off = INVALID_U32;
    u8* mem = arena.alloc_aligned(16u * 4u * sizeof(float), 16u, off);
    if (!mem || (off >> 4u) > 0x00FFFFFFu) return CURVE_INVALID;

    double w[17];
    double m[17];
    bool overshoot = false;
    constexpr double kH   = 1.0 / 16.0;
    constexpr double kEps = 1e-5;

    for (u32 i = 0u; i <= 16u; ++i) {
        const double u = static_cast<double>(i) * kH;
        w[i] = fn(u);
        if (w[i] < -1e-5 || w[i] > 1.0 + 1e-5) overshoot = true;
        if (i < 16u) {
            const double mid = fn((static_cast<double>(i) + 0.5) * kH);
            if (mid < -1e-5 || mid > 1.0 + 1e-5) overshoot = true;
        }
        double deriv = 0.0;
        if (i == 0u) {
            deriv = (-3.0 * w[0] + 4.0 * fn(kEps) - fn(2.0 * kEps)) / (2.0 * kEps);
        } else if (i == 16u) {
            deriv = (3.0 * w[16] - 4.0 * fn(1.0 - kEps) + fn(1.0 - 2.0 * kEps)) / (2.0 * kEps);
        } else {
            deriv = (fn(u + kEps) - fn(u - kEps)) / (2.0 * kEps);
        }
        m[i] = deriv * kH;
    }

    // Guard vertical-tangent endpoints (e.g. cubic-bezier(0, y1, x2, y2)) against Runge overshoot
    const double d0  = w[1] - w[0];
    const double d15 = w[16] - w[15];
    if (std::fabs(m[0])  > 4.0 * std::fabs(d0)  + 1e-6) m[0]  = (m[0]  >= 0.0 ? 1.0 : -1.0) * 3.0 * std::fabs(d0);
    if (std::fabs(m[16]) > 4.0 * std::fabs(d15) + 1e-6) m[16] = (m[16] >= 0.0 ? 1.0 : -1.0) * 3.0 * std::fabs(d15);

    float* dst = reinterpret_cast<float*>(mem);
    for (u32 j = 0u; j < 16u; ++j) {
        const double w0 = w[j], w1 = w[j + 1u];
        const double m0 = m[j], m1 = m[j + 1u];
        dst[j * 4u + 0u] = static_cast<float>(w0);
        dst[j * 4u + 1u] = static_cast<float>(m0);
        dst[j * 4u + 2u] = static_cast<float>(3.0 * (w1 - w0) - 2.0 * m0 - m1);
        dst[j * 4u + 3u] = static_cast<float>(2.0 * (w0 - w1) + m0 + m1);
    }

    const u32 tok = CURVE_LUT16_ARENA | (overshoot ? CURVE_FLAG_OVERSHOOT : 0u) | ((off >> 4u) << 8u);
    if (key != 0ULL) arena.put_curve(key, tok);
    return tok;
}

[[nodiscard]] inline u32 bake_cubic_bezier(KfArena& arena, double x1, double y1, double x2, double y2) noexcept {
    if (!std::isfinite(x1) || !std::isfinite(y1) || !std::isfinite(x2) || !std::isfinite(y2) ||
        x1 < -1e-6 || x1 > 1.0 + 1e-6 || x2 < -1e-6 || x2 > 1.0 + 1e-6) {
        return CURVE_INVALID;
    }
    x1 = (x1 < 0.0) ? 0.0 : ((x1 > 1.0) ? 1.0 : x1);
    x2 = (x2 < 0.0) ? 0.0 : ((x2 > 1.0) ? 1.0 : x2);
    if (std::fabs(x1 - y1) < 1e-7 && std::fabs(x2 - y2) < 1e-7) return CURVE_LINEAR;

    u64 key = mix64_curve(0x42455A4945523244ULL, bits_f64(x1));
    key = mix64_curve(key, bits_f64(y1));
    key = mix64_curve(key, bits_f64(x2));
    key = mix64_curve(key, bits_f64(y2));
    if (key == 0ULL) key = 1ULL;

    const double ax = 1.0 + 3.0 * (x1 - x2), bx = 3.0 * (x2 - 2.0 * x1), cx = 3.0 * x1;
    const double ay = 1.0 + 3.0 * (y1 - y2), by = 3.0 * (y2 - 2.0 * y1), cy = 3.0 * y1;

    return bake_lut16(arena, key, [=](double u) noexcept -> double {
        if (u <= 0.0) return 0.0;
        if (u >= 1.0) return 1.0;
        double lo = 0.0, hi = 1.0, s = u;
        for (u32 it = 0u; it < 12u; ++it) {
            const double fx = ((ax * s + bx) * s + cx) * s - u;
            if (std::fabs(fx) < 1e-13) break;
            if (fx < 0.0) lo = s; else hi = s;
            const double dx = (3.0 * ax * s + 2.0 * bx) * s + cx;
            if (std::fabs(dx) > 1e-9) {
                const double cand = s - fx / dx;
                s = (cand > lo && cand < hi) ? cand : 0.5 * (lo + hi);
            } else {
                s = 0.5 * (lo + hi);
            }
        }
        return ((ay * s + by) * s + cy) * s;
    });
}

[[nodiscard]] inline u32 bake_spring(KfArena& arena, double stiffness, double damping, double mass = 1.0, double v0 = 0.0) noexcept {
    if (!std::isfinite(stiffness) || !std::isfinite(damping) || !std::isfinite(mass) || !std::isfinite(v0) ||
        stiffness <= 0.0 || damping < 0.0 || mass <= 0.0) {
        return CURVE_INVALID;
    }
    u64 key = mix64_curve(0x535052494E473634ULL, bits_f64(stiffness));
    key = mix64_curve(key, bits_f64(damping));
    key = mix64_curve(key, bits_f64(mass));
    key = mix64_curve(key, bits_f64(v0));
    if (key == 0ULL) key = 1ULL;

    const double w0   = std::sqrt(stiffness / mass);
    const double zeta = damping / (2.0 * std::sqrt(stiffness * mass));
    double settleSec  = 1.0;
    if (zeta < 1e-4) {
        settleSec = 1.0;
    } else if (zeta < 1.0) {
        settleSec = 6.5 / (zeta * w0);
    } else if (zeta < 1.0001) {
        settleSec = 8.5 / w0;
    } else {
        const double slowRate = w0 * (zeta - std::sqrt(zeta * zeta - 1.0));
        settleSec = 6.5 / ((slowRate > 1e-4) ? slowRate : 1e-4);
    }
    if (settleSec < 0.1)  settleSec = 0.1;
    if (settleSec > 10.0) settleSec = 10.0;

    auto evalRaw = [=](double t) noexcept -> double {
        if (zeta < 0.9999) {
            const double wd = w0 * std::sqrt(1.0 - zeta * zeta);
            const double env = std::exp(-zeta * w0 * t);
            return 1.0 - env * (std::cos(wd * t) + ((zeta * w0 - v0) / wd) * std::sin(wd * t));
        }
        if (zeta <= 1.0001) {
            return 1.0 - std::exp(-w0 * t) * (1.0 + (w0 - v0) * t);
        }
        const double s  = w0 * std::sqrt(zeta * zeta - 1.0);
        const double r1 = -w0 * zeta + s;
        const double r2 = -w0 * zeta - s;
        const double a  = (v0 + r2) / (r1 - r2);
        const double b  = -1.0 - a;
        return 1.0 + a * std::exp(r1 * t) + b * std::exp(r2 * t);
    };
    const double endVal = evalRaw(settleSec);
    const double endFix = 1.0 - endVal;

    return bake_lut16(arena, key, [=](double u) noexcept -> double {
        if (u <= 0.0) return 0.0;
        if (u >= 1.0) return 1.0;
        return evalRaw(u * settleSec) + u * endFix;
    });
}

[[nodiscard]] inline u32 bake_in_out_back(KfArena& arena, double s = 1.70158) noexcept {
    if (!std::isfinite(s)) return CURVE_INVALID;
    const u64 key = mix64_curve(0x494F4241434BULL, bits_f64(s));
    const double c2 = s * 1.525;
    return bake_lut16(arena, key, [=](double u) noexcept -> double {
        if (u < 0.5) {
            const double x = 2.0 * u;
            return 0.5 * (x * x * ((c2 + 1.0) * x - c2));
        }
        const double x = 2.0 * u - 2.0;
        return 0.5 * (x * x * ((c2 + 1.0) * x + c2) + 2.0);
    });
}

[[nodiscard]] inline u32 bake_elastic(KfArena& arena, u32 dir, double amp = 1.0, double period = 0.3) noexcept {
    if (!std::isfinite(amp) || !std::isfinite(period) || period <= 1e-6) return CURVE_INVALID;
    const double a = (amp < 1.0) ? 1.0 : amp;
    const double s = (period / (2.0 * 3.14159265358979323846)) * std::asin(1.0 / a);
    const double k2PiInvP = (2.0 * 3.14159265358979323846) / period;
    u64 key = mix64_curve(0x454C4153544943ULL + dir, bits_f64(a));
    key = mix64_curve(key, bits_f64(period));
    return bake_lut16(arena, key, [=](double u) noexcept -> double {
        if (u <= 0.0) return 0.0;
        if (u >= 1.0) return 1.0;
        if (dir == 0u) { // in-elastic
            return -a * std::pow(2.0, 10.0 * u - 10.0) * std::sin((u - 1.0 - s) * k2PiInvP);
        }
        if (dir == 1u) { // out-elastic
            return a * std::pow(2.0, -10.0 * u) * std::sin((u - s) * k2PiInvP) + 1.0;
        }
        // in-out-elastic
        if (u < 0.5) {
            return -0.5 * (a * std::pow(2.0, 20.0 * u - 10.0) * std::sin((2.0 * u - 1.0 - s) * k2PiInvP));
        }
        return 0.5 * (a * std::pow(2.0, -20.0 * u + 10.0) * std::sin((2.0 * u - 1.0 - s) * k2PiInvP)) + 1.0;
    });
}

[[nodiscard]] inline bool is_space_ch(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

[[nodiscard]] inline char lower_ch(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

[[nodiscard]] inline bool eq_icase(const char* s, u32 len, const char* lit) noexcept {
    u32 i = 0u;
    while (i < len && lit[i] != '\0') {
        if (lower_ch(s[i]) != lit[i]) return false;
        ++i;
    }
    return i == len && lit[i] == '\0';
}

[[nodiscard]] inline bool parse_f64_strict(const char* s, u32 len, double& outVal) noexcept {
    while (len > 0u && is_space_ch(*s)) { ++s; --len; }
    while (len > 0u && is_space_ch(s[len - 1u])) --len;
    if (len == 0u || len >= 64u) return false;
    char buf[64];
    std::memcpy(buf, s, len);
    buf[len] = '\0';
    char* endPtr = nullptr;
    const double v = std::strtod(buf, &endPtr);
    if (!endPtr || static_cast<u32>(endPtr - buf) != len || !std::isfinite(v)) return false;
    outVal = v;
    return true;
}

[[nodiscard]] inline u32 split_args(const char* s, u32 len, const char* (&ptrs)[8], u32 (&lens)[8]) noexcept {
    u32 cnt = 0u, start = 0u;
    i32 depth = 0;
    for (u32 i = 0u; i < len; ++i) {
        if (s[i] == '(') ++depth;
        else if (s[i] == ')' && depth > 0) --depth;
        else if (s[i] == ',' && depth == 0) {
            if (cnt >= 8u) return 99u;
            u32 a = start, b = i;
            while (a < b && is_space_ch(s[a])) ++a;
            while (b > a && is_space_ch(s[b - 1u])) --b;
            ptrs[cnt] = s + a;
            lens[cnt] = b - a;
            ++cnt;
            start = i + 1u;
        }
    }
    if (cnt >= 8u) return 99u;
    u32 a = start, b = len;
    while (a < b && is_space_ch(s[a])) ++a;
    while (b > a && is_space_ch(s[b - 1u])) --b;
    if (b > a || cnt > 0u) {
        ptrs[cnt] = s + a;
        lens[cnt] = b - a;
        ++cnt;
    }
    return cnt;
}

// Single Canonical Declarative Curve Spec Parser (covers all 6 Curve Families)
[[nodiscard]] inline u32 parse(KfArena& arena, const char* raw, u32 rawLen) noexcept {
    if (!raw) return CURVE_INVALID;
    while (rawLen > 0u && is_space_ch(*raw)) { ++raw; --rawLen; }
    while (rawLen > 0u && is_space_ch(raw[rawLen - 1u])) --rawLen;
    if (rawLen == 0u) return CURVE_INVALID;

    // 1. Bare declarative keywords
    if (eq_icase(raw, rawLen, "linear"))        return CURVE_LINEAR;
    if (eq_icase(raw, rawLen, "hold") ||
        eq_icase(raw, rawLen, "step-end"))      return CURVE_HOLD;
    if (eq_icase(raw, rawLen, "step-start"))    return make_steps(1u, JUMP_START);
    if (eq_icase(raw, rawLen, "in-quad"))       return make_poly(POLY_IN_QUAD);
    if (eq_icase(raw, rawLen, "out-quad"))      return make_poly(POLY_OUT_QUAD);
    if (eq_icase(raw, rawLen, "in-out-quad"))   return make_poly(POLY_IN_OUT_QUAD);
    if (eq_icase(raw, rawLen, "in-cubic"))      return make_poly(POLY_IN_CUBIC);
    if (eq_icase(raw, rawLen, "out-cubic"))     return make_poly(POLY_OUT_CUBIC);
    if (eq_icase(raw, rawLen, "in-out-cubic"))  return make_poly(POLY_IN_OUT_CUBIC);
    if (eq_icase(raw, rawLen, "smoothstep"))    return make_poly(POLY_SMOOTHSTEP);
    if (eq_icase(raw, rawLen, "out-bounce"))    return make_poly(POLY_OUT_BOUNCE);
    if (eq_icase(raw, rawLen, "in-bounce"))     return make_poly(POLY_IN_BOUNCE);
    if (eq_icase(raw, rawLen, "in-out-bounce")) return make_poly(POLY_IN_OUT_BOUNCE);

    if (eq_icase(raw, rawLen, "ease"))          return bake_cubic_bezier(arena, 0.25, 0.1, 0.25, 1.0);
    if (eq_icase(raw, rawLen, "ease-in"))       return bake_cubic_bezier(arena, 0.42, 0.0, 1.0,  1.0);
    if (eq_icase(raw, rawLen, "ease-out"))      return bake_cubic_bezier(arena, 0.0,  0.0, 0.58, 1.0);
    if (eq_icase(raw, rawLen, "ease-in-out"))   return bake_cubic_bezier(arena, 0.42, 0.0, 0.58, 1.0);

    if (eq_icase(raw, rawLen, "in-back"))       return bake_in_back(arena, 1.70158);
    if (eq_icase(raw, rawLen, "out-back"))      return bake_out_back(arena, 1.70158);
    if (eq_icase(raw, rawLen, "in-out-back"))   return bake_in_out_back(arena, 1.70158);

    if (eq_icase(raw, rawLen, "in-quart"))
        return bake_lut16(arena, 0x50454E5F49515254ULL, [](double u) noexcept { return u * u * u * u; });
    if (eq_icase(raw, rawLen, "out-quart"))
        return bake_lut16(arena, 0x50454E5F4F515254ULL, [](double u) noexcept { const double m = 1.0 - u; return 1.0 - m * m * m * m; });
    if (eq_icase(raw, rawLen, "in-out-quart"))
        return bake_lut16(arena, 0x50454E5F494F5152ULL, [](double u) noexcept {
            if (u < 0.5) return 8.0 * u * u * u * u;
            const double m = -2.0 * u + 2.0;
            return 1.0 - 0.5 * m * m * m * m;
        });
    if (eq_icase(raw, rawLen, "in-quint"))
        return bake_lut16(arena, 0x50454E5F49514E54ULL, [](double u) noexcept { return u * u * u * u * u; });
    if (eq_icase(raw, rawLen, "out-quint"))
        return bake_lut16(arena, 0x50454E5F4F514E54ULL, [](double u) noexcept { const double m = 1.0 - u; return 1.0 - m * m * m * m * m; });
    if (eq_icase(raw, rawLen, "in-out-quint"))
        return bake_lut16(arena, 0x50454E5F494F514EULL, [](double u) noexcept {
            if (u < 0.5) return 16.0 * u * u * u * u * u;
            const double m = -2.0 * u + 2.0;
            return 1.0 - 0.5 * m * m * m * m * m;
        });
    if (eq_icase(raw, rawLen, "in-sine"))
        return bake_lut16(arena, 0x50454E5F4953494EULL, [](double u) noexcept { return 1.0 - std::cos(u * 1.5707963267948966); });
    if (eq_icase(raw, rawLen, "out-sine"))
        return bake_lut16(arena, 0x50454E5F4F53494EULL, [](double u) noexcept { return std::sin(u * 1.5707963267948966); });
    if (eq_icase(raw, rawLen, "in-out-sine"))
        return bake_lut16(arena, 0x50454E5F494F534EULL, [](double u) noexcept { return -0.5 * (std::cos(3.1415926535897932 * u) - 1.0); });
    if (eq_icase(raw, rawLen, "in-expo"))
        return bake_lut16(arena, 0x50454E5F49455850ULL, [](double u) noexcept { return (u <= 0.0) ? 0.0 : std::pow(2.0, 10.0 * u - 10.0); });
    if (eq_icase(raw, rawLen, "out-expo"))
        return bake_lut16(arena, 0x50454E5F4F455850ULL, [](double u) noexcept { return (u >= 1.0) ? 1.0 : (1.0 - std::pow(2.0, -10.0 * u)); });
    if (eq_icase(raw, rawLen, "in-out-expo"))
        return bake_lut16(arena, 0x50454E5F494F4558ULL, [](double u) noexcept {
            if (u <= 0.0) return 0.0;
            if (u >= 1.0) return 1.0;
            return (u < 0.5) ? (0.5 * std::pow(2.0, 20.0 * u - 10.0)) : (1.0 - 0.5 * std::pow(2.0, -20.0 * u + 10.0));
        });
    if (eq_icase(raw, rawLen, "in-circ"))
        return bake_lut16(arena, 0x50454E5F49434952ULL, [](double u) noexcept { return 1.0 - std::sqrt(std::max(0.0, 1.0 - u * u)); });
    if (eq_icase(raw, rawLen, "out-circ"))
        return bake_lut16(arena, 0x50454E5F4F434952ULL, [](double u) noexcept { const double m = u - 1.0; return std::sqrt(std::max(0.0, 1.0 - m * m)); });
    if (eq_icase(raw, rawLen, "in-out-circ"))
        return bake_lut16(arena, 0x50454E5F494F4352ULL, [](double u) noexcept {
            if (u < 0.5) { const double m = 2.0 * u; return 0.5 * (1.0 - std::sqrt(std::max(0.0, 1.0 - m * m))); }
            const double m = -2.0 * u + 2.0;
            return 0.5 * (std::sqrt(std::max(0.0, 1.0 - m * m)) + 1.0);
        });
    if (eq_icase(raw, rawLen, "in-elastic"))     return bake_elastic(arena, 0u, 1.0, 0.3);
    if (eq_icase(raw, rawLen, "out-elastic"))    return bake_elastic(arena, 1u, 1.0, 0.3);
    if (eq_icase(raw, rawLen, "in-out-elastic")) return bake_elastic(arena, 2u, 1.0, 0.3);

    // 2. Functional curve specs: <name>(<inner>)
    u32 lp = 0u;
    while (lp < rawLen && raw[lp] != '(') ++lp;
    if (lp == 0u || lp >= rawLen || raw[rawLen - 1u] != ')') return CURVE_INVALID;
    u32 nameLen = lp;
    while (nameLen > 0u && is_space_ch(raw[nameLen - 1u])) --nameLen;
    const char* innerPtr = raw + lp + 1u;
    const u32   innerLen = rawLen - lp - 2u;

    // Validate balanced parentheses inside innerPtr
    {
        i32 dep = 0;
        for (u32 i = 0u; i < innerLen; ++i) {
            if (innerPtr[i] == '(') ++dep;
            else if (innerPtr[i] == ')') { --dep; if (dep < 0) return CURVE_INVALID; }
        }
        if (dep != 0) return CURVE_INVALID;
    }

    if (eq_icase(raw, nameLen, "fn")) {
        return compile_fn_spec(arena, innerPtr, innerLen);
    }

    const char* argP[8]{};
    u32         argL[8]{};
    const u32 argCnt = split_args(innerPtr, innerLen, argP, argL);
    if (argCnt == 0u || argCnt > 8u) return CURVE_INVALID;

    if (eq_icase(raw, nameLen, "cubic-bezier")) {
        double x1 = 0, y1 = 0, x2 = 0, y2 = 0;
        if (argCnt != 4u ||
            !parse_f64_strict(argP[0], argL[0], x1) ||
            !parse_f64_strict(argP[1], argL[1], y1) ||
            !parse_f64_strict(argP[2], argL[2], x2) ||
            !parse_f64_strict(argP[3], argL[3], y2)) return CURVE_INVALID;
        return bake_cubic_bezier(arena, x1, y1, x2, y2);
    }

    if (eq_icase(raw, nameLen, "hermite")) {
        double m0 = 0, m1 = 0;
        if (argCnt != 2u ||
            !parse_f64_strict(argP[0], argL[0], m0) ||
            !parse_f64_strict(argP[1], argL[1], m1)) return CURVE_INVALID;
        return bake_hermite(arena, m0, m1);
    }

    if (eq_icase(raw, nameLen, "in-back") || eq_icase(raw, nameLen, "out-back") || eq_icase(raw, nameLen, "in-out-back")) {
        double s = 1.70158;
        if (argCnt != 1u || !parse_f64_strict(argP[0], argL[0], s)) return CURVE_INVALID;
        if (eq_icase(raw, nameLen, "in-back"))  return bake_in_back(arena, s);
        if (eq_icase(raw, nameLen, "out-back")) return bake_out_back(arena, s);
        return bake_in_out_back(arena, s);
    }

    if (eq_icase(raw, nameLen, "in-elastic") || eq_icase(raw, nameLen, "out-elastic") || eq_icase(raw, nameLen, "in-out-elastic")) {
        double a = 1.0, p = 0.3;
        if ((argCnt != 1u && argCnt != 2u) || !parse_f64_strict(argP[0], argL[0], a)) return CURVE_INVALID;
        if (argCnt == 2u && !parse_f64_strict(argP[1], argL[1], p)) return CURVE_INVALID;
        const u32 dir = eq_icase(raw, nameLen, "in-elastic") ? 0u : (eq_icase(raw, nameLen, "out-elastic") ? 1u : 2u);
        return bake_elastic(arena, dir, a, p);
    }

    if (eq_icase(raw, nameLen, "spring")) {
        double k = 0, d = 0, m = 1.0, v0 = 0.0;
        if (argCnt < 2u || argCnt > 4u ||
            !parse_f64_strict(argP[0], argL[0], k) ||
            !parse_f64_strict(argP[1], argL[1], d)) return CURVE_INVALID;
        if (argCnt >= 3u && !parse_f64_strict(argP[2], argL[2], m)) return CURVE_INVALID;
        if (argCnt == 4u && !parse_f64_strict(argP[3], argL[3], v0)) return CURVE_INVALID;
        return bake_spring(arena, k, d, m, v0);
    }

    if (eq_icase(raw, nameLen, "steps")) {
        double nf = 0;
        if ((argCnt != 1u && argCnt != 2u) || !parse_f64_strict(argP[0], argL[0], nf)) return CURVE_INVALID;
        const i32 ni = static_cast<i32>(std::llround(nf));
        if (ni < 1 || std::fabs(nf - static_cast<double>(ni)) > 1e-6) return CURVE_INVALID;
        u8 mode = JUMP_END;
        if (argCnt == 2u) {
            if (eq_icase(argP[1], argL[1], "end")   || eq_icase(argP[1], argL[1], "jump-end"))   mode = JUMP_END;
            else if (eq_icase(argP[1], argL[1], "start") || eq_icase(argP[1], argL[1], "jump-start")) mode = JUMP_START;
            else if (eq_icase(argP[1], argL[1], "both")  || eq_icase(argP[1], argL[1], "jump-both"))  mode = JUMP_BOTH;
            else if (eq_icase(argP[1], argL[1], "none")  || eq_icase(argP[1], argL[1], "jump-none")) {
                if (ni < 2) return CURVE_INVALID;
                mode = JUMP_NONE;
            } else {
                return CURVE_INVALID;
            }
        }
        return make_steps(static_cast<u32>(ni), mode);
    }

    return CURVE_INVALID;
}

} // namespace curve

template <typename M>
struct alignas(16) Keyframe {
    i32 offsetMs; // Mili-giay tinh tu startMs cua item / effect (KHONG CO {}: trivial aggregate)
    u32 curve;    // Per-segment CurveToken (0u = curve::CURVE_LINEAR)
    M   state;    // Toan bo trang thai vo danh cua Media<M> hoac Effect<B>
};

constexpr u8 TRACK_FLAG_HAS_BIT_ANIM   = 1u << 7;
constexpr u8 TRACK_FLAG_HAS_SPATIAL    = 1u << 6;
constexpr u8 TRACK_FLAG_DYNAMIC_CURVE  = 1u << 5;
constexpr u8 TRACK_FLAG_HAS_OVERSHOOT  = 1u << 4;
constexpr u8 TRACK_FLAG_SPATIAL_DECOMP = 1u << 3;

// ============================================================================
// SINGLE-CACHELINE CUBIC POLYNOMIAL EVALUATOR (64B = 1 EXACT L1 CACHELINE)
// Evaluates ANY degree <= 3 polynomial piece (Linear, Quad, Cubic, Hermite,
// Back, Bezier LUT16, Spring LUT16, Steps, Bounce) in 3 SIMD128 mul-add ops!
// ============================================================================
struct alignas(64) Poly4 {
    MultiArray<float, 4> c0; // 0..15  (v128_t: tau^0)
    MultiArray<float, 4> c1; // 16..31 (v128_t: tau^1)
    MultiArray<float, 4> c2; // 32..47 (v128_t: tau^2)
    MultiArray<float, 4> c3; // 48..63 (v128_t: tau^3)

    [[gnu::always_inline]] inline void eval_to(float tau, float* __restrict out4) const noexcept {
#if defined(__wasm_simd128__)
        const v128_t vt = wasm_f32x4_splat(tau);
        const v128_t v3 = wasm_v128_load(c3.data());
        const v128_t v2 = wasm_v128_load(c2.data());
        const v128_t v1 = wasm_v128_load(c1.data());
        const v128_t v0 = wasm_v128_load(c0.data());
        v128_t acc = wasm_f32x4_add(wasm_f32x4_mul(v3, vt), v2);
        acc        = wasm_f32x4_add(wasm_f32x4_mul(acc, vt), v1);
        acc        = wasm_f32x4_add(wasm_f32x4_mul(acc, vt), v0);
        wasm_v128_store(out4, acc);
#else
        for (u32 i = 0u; i < 4u; ++i) {
            out4[i] = ((c3[i] * tau + c2[i]) * tau + c1[i]) * tau + c0[i];
        }
#endif
    }
};
static_assert(sizeof(Poly4) == 64 && alignof(Poly4) == 64,
              "Poly4 must be exactly 1 L1 cacheline (64 bytes)");

struct alignas(32) Track {
    u32 timeOff       = INVALID_U32; // 0..3:   i32 times[N+2] + float invSpans[N+2] + u32 segCurves[N+2]
    u32 lerpOff       = INVALID_U32; // 4..7:   16B-aligned float vals[(N+2)*stride4] + u8 addrs[stride4]
    u32 colorOff      = INVALID_U32; // 8..11:  u32 rgba8[(N+2)*colorCh] + u8 addrs[colorCh]
    u32 stepOff       = INVALID_U32; // 12..15: [optional u64 bits[N+2]] + u32 stepVals[(N+2)*stepCh] + u8 addrs[stepCh]
    u32 contentMask   = 0u;          // 16..19: Bitmask keyframes carrying discrete text content steps
    u32 animRegMaskLo = 0u;          // 20..23: Low 32-bit mask of animated registers (O(1) dirty/shape check)
    u16 count         = 0u;          // 24..25: Number of real keyframes N (sentinels at 0 and N+1)
    u8  lerpCh        = 0u;          // 26:     Active continuous float channels
    u8  colorCh       = 0u;          // 27:     Active RGBA8 u32 color channels
    u8  stepCh        = 0u;          // 28:     Active discrete u32 step channels
    u8  meta          = 0u;          // 29:     TRACK_FLAG_* bitmask
    mutable u8 cursor = 0u;          // 30:     O(1) sequential cursor hint (0..N+1)
    mutable u8 contentCursor = 0u;   // 31:     O(1) sequential cursor hint for content steps

    [[nodiscard]] [[gnu::always_inline]] inline bool has_frames() const noexcept {
        return timeOff != INVALID_U32 && count > 0u;
    }
    [[nodiscard]] [[gnu::always_inline]] inline bool has_bit_anim() const noexcept {
        return (meta & TRACK_FLAG_HAS_BIT_ANIM) != 0u;
    }
    [[nodiscard]] [[gnu::always_inline]] inline bool has_spatial() const noexcept {
        return (meta & TRACK_FLAG_HAS_SPATIAL) != 0u;
    }
    [[nodiscard]] [[gnu::always_inline]] inline bool has_dynamic_curve() const noexcept {
        return (meta & TRACK_FLAG_DYNAMIC_CURVE) != 0u;
    }
    [[nodiscard]] [[gnu::always_inline]] inline bool has_overshoot() const noexcept {
        return (meta & TRACK_FLAG_HAS_OVERSHOOT) != 0u;
    }
    [[nodiscard]] [[gnu::always_inline]] inline bool is_spatial_decomp() const noexcept {
        return (meta & TRACK_FLAG_SPATIAL_DECOMP) != 0u;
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
    [[nodiscard]] [[gnu::always_inline]] inline const u32* seg_curves_ptr(const KfArena& arena) const noexcept {
        return reinterpret_cast<const u32*>(arena.buffer.get() + timeOff + (static_cast<usize>(count) + 2u) * (sizeof(i32) + sizeof(float)));
    }
    [[nodiscard]] [[gnu::always_inline]] inline u32* seg_curves_ptr_mut(KfArena& arena) const noexcept {
        return reinterpret_cast<u32*>(arena.buffer.get() + timeOff + (static_cast<usize>(count) + 2u) * (sizeof(i32) + sizeof(float)));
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
    template <typename M>
    inline bool bake_from_keyframes(
        KfArena& arena,
        const Keyframe<M>* inKfs,
        u32 inCount,
        const M& baseState,
        u32 defaultCurve = curve::CURVE_LINEAR,
        u32 inContentMask = 0u,
        bool forceSpatialFlag = false,
        Mask<u64[M::kRegBlocks]> forceAnimMask = Mask<u64[M::kRegBlocks]>{}
    ) noexcept {
        *this = Track{};
        contentMask = inContentMask;
        meta = static_cast<u8>(forceSpatialFlag ? TRACK_FLAG_HAS_SPATIAL : 0u);
        if (!inKfs || inCount == 0u) return false;

        const u32 n = (inCount <= MAX_KEYFRAMES_PER_SLOT) ? inCount : MAX_KEYFRAMES_PER_SLOT;
        const usize n2 = static_cast<usize>(n) + 2u;

        // 1. Discover exact changed registers across all keyframes via SIMD128 diff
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

        // 2. Allocate 4-byte-stride timestamp + invSpan + u32 segCurve stream
        const usize timeBytes = n2 * (sizeof(i32) + sizeof(float) + sizeof(u32));
        u32 tOff = INVALID_U32;
        u8* tMem = arena.alloc_aligned(timeBytes, 4u, tOff);
        if (!tMem) return false;

        count = static_cast<u16>(n);
        timeOff = tOff;
        animRegMaskLo = static_cast<u32>(changedRegs.words[0] & 0xFFFFFFFFULL);

        i32* times      = times_ptr_mut(arena);
        float* invSpans = inv_spans_ptr_mut(arena);
        u32* segCurves  = seg_curves_ptr_mut(arena);

        for (u32 i = 0u; i < n; ++i) {
            times[i + 1u]     = inKfs[i].offsetMs;
            segCurves[i + 1u] = inKfs[i].curve;
            if (i + 1u < n) {
                if ((inKfs[i].curve & curve::CURVE_FLAG_DYNAMIC) != 0u)   meta |= TRACK_FLAG_DYNAMIC_CURVE;
                if ((inKfs[i].curve & curve::CURVE_FLAG_OVERSHOOT) != 0u) meta |= TRACK_FLAG_HAS_OVERSHOOT;
            }
        }
        times[0]          = KF_GATEKEEPER_MIN_I32;
        times[n + 1u]     = KF_GATEKEEPER_MAX_I32;
        segCurves[0]      = defaultCurve;
        segCurves[n + 1u] = defaultCurve;

        invSpans[0]      = 0.0f;
        invSpans[n + 1u] = 0.0f;
        for (u32 i = 0u; i < n; ++i) {
            if (i + 1u < n && (segCurves[i + 1u] & curve::CURVE_KIND_MASK) != curve::CURVE_HOLD) {
                const i32 span = times[i + 2u] - times[i + 1u];
                invSpans[i + 1u] = (span > 0) ? (1.0f / static_cast<float>(span)) : 0.0f;
            } else {
                // CURVE_HOLD forces invSpan = 0.0f -> automatic O(1) Plateau & Zobrist Breaker sleep!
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

        // 5. Allocate sparse discrete step registers + optional bits[N+2][kBitBlocks]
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
        TimePoint* outPlateauRelEndMs = nullptr,
        float liveBass = 0.0f,
        float nowSec = 0.0f,
        const AudioMap* audio = nullptr
    ) const noexcept {
        if (__builtin_expect(!has_frames() || !arena.buffer, 0)) return false;

        const i32* times = times_ptr(arena);
        const float* invSpans = inv_spans_ptr(arena);
        Sentinel<i32, 0>::step_raw_moment(times, cursor, relMs, [](i32 t) noexcept { return t; });
        const u32 rawIdx = cursor;
        const float invSpan = invSpans[rawIdx];

        if (invSpan == 0.0f) {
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
        const u32 segTok   = seg_curves_ptr(arena)[rawIdx];
        const u32 kind     = segTok & curve::CURVE_KIND_MASK;

        if (__builtin_expect(kind == curve::CURVE_VM_TAPE, 0)) {
            const u16 tid      = static_cast<u16>((segTok >> 8) & 0xFFFFu);
            const float relSec = static_cast<float>(relMs - times[rawIdx]) * 0.001f;
            const float spSec  = static_cast<float>(times[rawIdx + 1u] - times[rawIdx]) * 0.001f;
            const float uClamp = clamp(linear, 0.0f, 1.0f);
            if (lerpCh > 0u) {
                const u32 stride = lerp_stride();
                const u8* addrs = lerp_addrs_ptr(arena);
                const float* r0 = lerp_vals_ptr(arena) + static_cast<usize>(rawIdx) * stride;
                const float* r1 = r0 + stride;
                if ((segTok & curve::CURVE_FLAG_VALUE_SPACE) != 0u) {
                    for (u32 c = 0u; c < lerpCh; ++c) {
                        outBlock.reg[addrs[c]] = curve::eval_vm_tape(
                            tid, uClamp, relSec, spSec, nowSec, liveBass, r0[c], r1[c], audio);
                    }
                } else {
                    const float w = curve::eval_vm_tape(
                        tid, uClamp, relSec, spSec, nowSec, liveBass, 0.0f, 1.0f, audio);
                    for (u32 c = 0u; c < lerpCh; ++c) {
                        outBlock.reg[addrs[c]] = r0[c] + (r1[c] - r0[c]) * w;
                    }
                }
            }
            if (colorCh > 0u) {
                const float w = clamp(curve::eval_vm_tape(
                    tid, uClamp, relSec, spSec, nowSec, liveBass, 0.0f, 1.0f, audio), 0.0f, 1.0f);
                const u32* c0 = color_vals_ptr(arena) + static_cast<usize>(rawIdx) * colorCh;
                const u32* c1 = c0 + colorCh;
                const u8* addrs = color_addrs_ptr(arena);
                for (u32 c = 0u; c < colorCh; ++c) {
                    outBlock.reg[addrs[c]] = std::bit_cast<float>(lerp_rgba8(c0[c], c1[c], w));
                }
            }
            if (stepOff != INVALID_U32) apply_step_and_bits(arena, rawIdx, outBlock);
            return true;
        }

        u32 subIdx     = 0u;
        float localTau = linear;
        curve::resolve_sub_tau(segTok, linear, subIdx, localTau);

        if (lerpCh > 0u) {
            const u32 stride = lerp_stride();
            const u8* addrs = lerp_addrs_ptr(arena);
            const float* baseVals = lerp_vals_ptr(arena);
            if (__builtin_expect(stride <= HornerN, 1)) {
                const u64 expectedKey = (static_cast<u64>(epoch) << 32) |
                                        (static_cast<u64>(rawIdx) << 16) |
                                        static_cast<u64>(subIdx);
                if (__builtin_expect(hmKey != expectedKey, 0)) {
                    alignas(16) float k[4];
                    curve::load_piece_coeffs(segTok, arena, subIdx, k);
                    const float* r0 = baseVals + static_cast<usize>(rawIdx) * stride;
                    const float* r1 = r0 + stride;
                    hm.trackCount = 0u;
                    for (u32 c = 0u; c < stride; ++c) {
                        const float v0 = (c < lerpCh) ? r0[c] : 0.0f;
                        const float v1 = (c < lerpCh) ? r1[c] : 0.0f;
                        hm.bake_cubic_coeffs(k, slotTag, static_cast<u8>(c), v0, v1);
                    }
                    hmKey = expectedKey;
                }
                if (lerpCh == 4u && (animRegMaskLo & 0x0Fu) == 0x0Fu) {
                    hm.template eval_tau_fixed<1u>(localTau, &outBlock.reg[0]);
                } else {
                    alignas(16) MultiArray<float, HornerN> evVals;
                    if (stride == 4u) {
                        hm.template eval_tau_fixed<1u>(localTau, evVals.data());
                    } else if constexpr (HornerN >= 8u) {
                        if (stride == 8u) hm.template eval_tau_fixed<2u>(localTau, evVals.data());
                        else              hm.eval_tau(localTau, evVals.data());
                    } else {
                        hm.eval_tau(localTau, evVals.data());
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
                alignas(16) float k[4];
                curve::load_piece_coeffs(segTok, arena, subIdx, k);
                const float w = ((k[3] * localTau + k[2]) * localTau + k[1]) * localTau + k[0];
                const float* r0 = baseVals + static_cast<usize>(rawIdx) * stride;
                const float* r1 = r0 + stride;
                for (u32 c = 0u; c < lerpCh; ++c) {
                    outBlock.reg[addrs[c]] = r0[c] + (r1[c] - r0[c]) * w;
                }
            }
        }

        if (__builtin_expect(colorCh > 0u, 0)) {
            alignas(16) float k[4];
            curve::load_piece_coeffs(segTok, arena, subIdx, k);
            const float w = clamp(((k[3] * localTau + k[2]) * localTau + k[1]) * localTau + k[0], 0.0f, 1.0f);
            const u32* baseC = color_vals_ptr(arena);
            const u32* c0 = baseC + static_cast<usize>(rawIdx) * colorCh;
            const u32* c1 = c0 + colorCh;
            const u8* addrs = color_addrs_ptr(arena);
            for (u32 c = 0u; c < colorCh; ++c) {
                outBlock.reg[addrs[c]] = std::bit_cast<float>(lerp_rgba8(c0[c], c1[c], w));
            }
        }

        if (__builtin_expect(stepOff != INVALID_U32, 0)) {
            apply_step_and_bits(arena, rawIdx, outBlock);
        }
        return true;
    }

    // Encapsulated Block overload (Axiom F6: 0 external .reg.data() leakage!)
    template <usize SingleReg = 0xFFFFu, typename BlockT>
    [[gnu::always_inline]] inline bool eval_block_direct(
        const KfArena& arena,
        i32 relMs,
        const BlockT& baseBlock,
        Poly4& poly,
        u64& polyKey,
        u32 epoch,
        float* __restrict outVals,
        bool& outRamping
    ) const noexcept {
        return eval_aabb4_direct<SingleReg>(
            arena, relMs, baseBlock.reg.data(), poly, polyKey, epoch, outVals, outRamping);
    }

    // Ultra-Fast Single-Cacheline Direct Evaluator (AABB4 or 1 scalar register via SingleReg template!)
    template <usize SingleReg = 0xFFFFu>
    [[gnu::always_inline]] inline bool eval_aabb4_direct(
        const KfArena& arena,
        i32 relMs,
        const float* __restrict baseRegs,
        Poly4& poly,
        u64& polyKey,
        u32 epoch,
        float* __restrict outVals,
        bool& outRamping
    ) const noexcept {
        if (__builtin_expect(!has_frames() || !arena.buffer || lerpCh == 0u || has_dynamic_curve(), 0)) return false;

        const i32* times = times_ptr(arena);
        const float* invSpans = inv_spans_ptr(arena);
        Sentinel<i32, 0>::step_raw_moment(times, cursor, relMs, [](i32 t) noexcept { return t; });
        const u32 rawIdx = cursor;
        const float invSpan = invSpans[rawIdx];

        if (invSpan == 0.0f) {
            const u64 expectedKey = (static_cast<u64>(epoch) << 32) |
                                    (static_cast<u64>(rawIdx) << 16) | 0xFFFFULL;
            if (__builtin_expect(polyKey != expectedKey, 0)) {
                if constexpr (SingleReg < 0xFFFFu) {
                    poly.c0[0] = baseRegs[SingleReg];
                    const u32 stride = lerp_stride();
                    const float* row = lerp_vals_ptr(arena) + static_cast<usize>(rawIdx) * stride;
                    const u8* addrs = lerp_addrs_ptr(arena);
                    for (u32 c = 0u; c < lerpCh; ++c) {
                        if (addrs[c] == SingleReg) poly.c0[0] = row[c];
                    }
                    poly.c1[0] = 0.0f; poly.c2[0] = 0.0f; poly.c3[0] = 0.0f;
                } else {
                    poly.c0[0] = baseRegs[0]; poly.c0[1] = baseRegs[1];
                    poly.c0[2] = baseRegs[2]; poly.c0[3] = baseRegs[3];
                    const u32 stride = lerp_stride();
                    const float* row = lerp_vals_ptr(arena) + static_cast<usize>(rawIdx) * stride;
                    const u8* addrs = lerp_addrs_ptr(arena);
                    for (u32 c = 0u; c < lerpCh; ++c) poly.c0[addrs[c]] = row[c];
                    poly.c1.fill(0.0f); poly.c2.fill(0.0f); poly.c3.fill(0.0f);
                }
                polyKey = expectedKey;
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
        const u32 segTok   = seg_curves_ptr(arena)[rawIdx];
        if (__builtin_expect((segTok & curve::CURVE_KIND_MASK) == curve::CURVE_VM_TAPE, 0)) return false;

        u32 subIdx     = 0u;
        float localTau = linear;
        curve::resolve_sub_tau(segTok, linear, subIdx, localTau);
        const u64 expectedKey = (static_cast<u64>(epoch) << 32) |
                                (static_cast<u64>(rawIdx) << 16) | static_cast<u64>(subIdx);
        if (__builtin_expect(polyKey != expectedKey, 0)) {
            alignas(16) float k[4];
            curve::load_piece_coeffs(segTok, arena, subIdx, k);
            const u32 stride = lerp_stride();
            const float* r0 = lerp_vals_ptr(arena) + static_cast<usize>(rawIdx) * stride;
            const float* r1 = r0 + stride;
            const u8* addrs = lerp_addrs_ptr(arena);
            if constexpr (SingleReg < 0xFFFFu) {
                poly.c0[0] = baseRegs[SingleReg];
                poly.c1[0] = 0.0f; poly.c2[0] = 0.0f; poly.c3[0] = 0.0f;
                for (u32 c = 0u; c < lerpCh; ++c) {
                    if (addrs[c] == SingleReg) {
                        const float v0 = r0[c];
                        const float d  = r1[c] - v0;
                        poly.c0[0] = v0 + d * k[0];
                        poly.c1[0] = d * k[1];
                        poly.c2[0] = d * k[2];
                        poly.c3[0] = d * k[3];
                    }
                }
            } else {
#if defined(__wasm_simd128__)
                if (__builtin_expect(animRegMaskLo == 0x0Fu, 1)) {
                    const v128_t v0 = wasm_v128_load(r0);
                    const v128_t vd = wasm_f32x4_sub(wasm_v128_load(r1), v0);
                    wasm_v128_store(poly.c0.data(), wasm_f32x4_add(v0, wasm_f32x4_mul(vd, wasm_f32x4_splat(k[0]))));
                    wasm_v128_store(poly.c1.data(), wasm_f32x4_mul(vd, wasm_f32x4_splat(k[1])));
                    wasm_v128_store(poly.c2.data(), wasm_f32x4_mul(vd, wasm_f32x4_splat(k[2])));
                    wasm_v128_store(poly.c3.data(), wasm_f32x4_mul(vd, wasm_f32x4_splat(k[3])));
                } else
#endif
                {
                    poly.c0[0] = baseRegs[0]; poly.c0[1] = baseRegs[1];
                    poly.c0[2] = baseRegs[2]; poly.c0[3] = baseRegs[3];
                    poly.c1.fill(0.0f); poly.c2.fill(0.0f); poly.c3.fill(0.0f);
                    for (u32 c = 0u; c < lerpCh; ++c) {
                        const u32 a = addrs[c];
                        const float v0 = r0[c];
                        const float d  = r1[c] - v0;
                        poly.c0[a] = v0 + d * k[0];
                        poly.c1[a] = d * k[1];
                        poly.c2[a] = d * k[2];
                        poly.c3[a] = d * k[3];
                    }
                }
            }
            polyKey = expectedKey;
        }
        if constexpr (SingleReg < 0xFFFFu) {
            outVals[0] = ((poly.c3[0] * localTau + poly.c2[0]) * localTau + poly.c1[0]) * localTau + poly.c0[0];
        } else {
            poly.eval_to(localTau, outVals);
        }
        return true;
    }

    // Stateless direct evaluator (for Surface/Effect<B> tracks & RegimeTable culling)
    template <typename BlockT>
    inline bool eval_direct(
        const KfArena& arena,
        i32 relMs,
        BlockT& outBlock,
        bool* outIsRamping = nullptr,
        float liveBass = 0.0f,
        float nowSec = 0.0f,
        const AudioMap* audio = nullptr
    ) const noexcept {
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

        const float linear = (invSpan == 0.0f) ? 0.0f : (static_cast<float>(relMs - times[rawIdx]) * invSpan);
        const u32 segTok   = seg_curves_ptr(arena)[rawIdx];
        const float relSec = (invSpan == 0.0f) ? 0.0f : (static_cast<float>(relMs - times[rawIdx]) * 0.001f);
        const float spSec  = (invSpan == 0.0f) ? 1.0f : (static_cast<float>(times[rawIdx + 1u] - times[rawIdx]) * 0.001f);
        const bool isVmVal = (invSpan != 0.0f) &&
                             ((segTok & curve::CURVE_KIND_MASK) == curve::CURVE_VM_TAPE) &&
                             ((segTok & curve::CURVE_FLAG_VALUE_SPACE) != 0u);
        const float t = (invSpan == 0.0f || isVmVal)
            ? 0.0f
            : curve::eval_scalar(segTok, arena, linear, relSec, spSec, nowSec, liveBass, 0.0f, 1.0f, audio);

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
            } else if (isVmVal) {
                const float* r1 = r0 + stride;
                const u16 tid   = static_cast<u16>((segTok >> 8) & 0xFFFFu);
                const float uc  = clamp(linear, 0.0f, 1.0f);
                for (u32 c = 0u; c < lerpCh; ++c) {
                    outBlock.reg[addrs[c]] = curve::eval_vm_tape(
                        tid, uc, relSec, spSec, nowSec, liveBass, r0[c], r1[c], audio);
                }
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
                const float tc = isVmVal
                    ? clamp(curve::eval_scalar(segTok, arena, linear, relSec, spSec, nowSec, liveBass, 0.0f, 1.0f, audio), 0.0f, 1.0f)
                    : clamp(t, 0.0f, 1.0f);
                const u32* c1 = c0 + colorCh;
                for (u32 c = 0u; c < colorCh; ++c) outBlock.reg[addrs[c]] = std::bit_cast<float>(lerp_rgba8(c0[c], c1[c], tc));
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
