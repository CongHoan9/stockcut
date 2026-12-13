// ============================================================================
// CoreEngine - Types, Foundation Data Structures & Canonical Constants
// ----------------------------------------------------------------------------
// [STOCKFISH DATA-STRUCTURE-CENTRIC & MASTER TYPE SYSTEM]:
// - Phân chia chuyên ngành kiến trúc Stockfish:
//   * types.h: Kiểu vô hướng nguyên thủy, hằng số, BitOps<T>, toán tử mặt nạ không rẽ nhánh.
//   * memory.h: Quản lý bộ nhớ căn lề, MultiArray, SentinelArray, ValueList, LinearStream, Span.
//   * history.h: RelaxedAtomic, StatsEntry, BoundVal, Envelopes, DynStats.
//   * ds.h: MonoidComposer, Group<T>, Ring<T>, BucketList, Packed, Cluster, Sparse.
//   * scientific_foundations.h: 5 trụ cột toán lý (Symplectic, Sheaf, Gibbs, Wavefront, Galois).
// ============================================================================
#pragma once

#if defined(__wasm_simd128__) && __has_include(<wasm_simd128.h>)
#include <wasm_simd128.h>
#define HAS_WASM_SIMD 1
#else
#define HAS_WASM_SIMD 0
#endif

#define WASM_EXPORT(name) extern "C" __attribute__((used, visibility("default"), export_name(#name)))

#include <atomic>
#include <type_traits>
#include <cstddef>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <utility>
#include "ssot.h"

namespace stockcut
{
    // ------------------------------------------------------------------------
    // 1. Canonical Fixed-Width Primitives & Domain Aliases
    // ------------------------------------------------------------------------
    using u64 = unsigned long long;
    using u32 = unsigned int;
    using u16 = unsigned short;
    using u8  = unsigned char;
    using i64 = long long;
    using i32 = int;
    using i16 = short;
    using i8  = signed char;
    using usize = __SIZE_TYPE__;
    using isize = __PTRDIFF_TYPE__;
    using Key       = u64;
    using TimePoint = i64;

    // ------------------------------------------------------------------------
    // Hardware-Aligned Standard Size Tiers (Stockfish Cacheline Multiples)
    // ------------------------------------------------------------------------
    namespace tier {
        constexpr usize Tiny   = 16;  // 16 bytes: 1 SIMD 128-bit Vector / 4 floats
        constexpr usize Small  = 32;  // 32 bytes: Half L1 Cacheline / 8 floats
        constexpr usize Normal = 64;  // 64 bytes: 1 Exact L1 Cacheline / 16 floats
        constexpr usize Large  = 128; // 128 bytes: 2 L1 Cachelines / 32 floats
        constexpr usize Huge   = 256; // 256 bytes: 4 L1 Cachelines / 64 floats
    }

    enum class SizeTier : usize {
        Tiny   = tier::Tiny,
        Small  = tier::Small,
        Normal = tier::Normal,
        Large  = tier::Large,
        Huge   = tier::Huge
    };

    using Tiny   = std::integral_constant<usize, tier::Tiny>;
    using Small  = std::integral_constant<usize, tier::Small>;
    using Normal = std::integral_constant<usize, tier::Normal>;
    using Large  = std::integral_constant<usize, tier::Large>;
    using Huge   = std::integral_constant<usize, tier::Huge>;

    // Canonical 16-byte SIMD128 Vector-Plane element (4 elements / 64B L1 cacheline)
    template <typename T>
    struct alignas(16) Vec4T {
        T x, y, z, w;
        [[nodiscard]] [[gnu::always_inline]] inline T* data() noexcept { return &x; }
        [[nodiscard]] [[gnu::always_inline]] inline const T* data() const noexcept { return &x; }
        [[nodiscard]] [[gnu::always_inline]] inline T dot(const Vec4T& o) const noexcept {
            return x * o.x + y * o.y + z * o.z + w * o.w;
        }
    };
    using Vec4f = Vec4T<float>;
    using Vec4u = Vec4T<u32>;
    using Vec4i = Vec4T<i32>;
    static_assert(sizeof(Vec4f) == 16 && alignof(Vec4f) == 16 &&
                  std::is_standard_layout_v<Vec4f> && std::is_trivially_copyable_v<Vec4f>);
    static_assert(sizeof(Vec4u) == 16 && alignof(Vec4u) == 16 && std::is_trivially_copyable_v<Vec4u>);
    static_assert(sizeof(Vec4i) == 16 && alignof(Vec4i) == 16 && std::is_trivially_copyable_v<Vec4i>);

    // ------------------------------------------------------------------------
    // 2. Single-Source Math & Numerical Constants
    // ------------------------------------------------------------------------
    constexpr double DBL_MAX_VAL          = 1.7976931348623157e+308;
    constexpr float  FLT_MAX_SAFE         = 3.402823466e+38f;
    constexpr float  PI_VAL               = 3.14159265358979323846f;
    constexpr double PI_F64               = 3.14159265358979323846;
    constexpr float  TWO_PI_F32           = 6.28318530717958647692f;
    constexpr double TWO_PI_F64           = 6.28318530717958647692;
    constexpr float  INV_TWO_PI_F32       = 0.15915494309189535f;
    constexpr float  DEG_TO_RAD_F32       = PI_VAL / 180.0f;
    constexpr double DEG_TO_RAD_F64       = PI_F64 / 180.0;
    constexpr double GRAD_TO_RAD_F64      = PI_F64 / 200.0;
    constexpr float  RAD_TO_DEG_F32       = 180.0f / PI_VAL;
    constexpr float  INV_255_F32          = 1.0f / 255.0f;
    constexpr double INV_255_F64          = 1.0 / 255.0;

    // ------------------------------------------------------------------------
    // 3. Single-Source Sentinels, Gatekeepers & Epsilons
    // ------------------------------------------------------------------------
    constexpr u32    INVALID_U32          = 0xFFFFFFFFu;
    constexpr u16    INVALID_U16          = 0xFFFFu;
    constexpr u8     INVALID_U8           = 0xFFu;
    constexpr i32    KF_GATEKEEPER_MIN_I32 = -(1 << 30);
    constexpr i32    KF_GATEKEEPER_MAX_I32 = (1 << 30) - 1;
    constexpr double KF_GATEKEEPER_MIN_F64 = -1.0e30;
    constexpr double KF_GATEKEEPER_MAX_F64 = 1.0e30;
    constexpr i64    TIME_MIN_SENTINEL_I64 = -(1LL << 60);
    constexpr i64    TIME_MAX_SENTINEL_I64 = 0x7FFFFFFFFFFFFFFFLL;

    constexpr float  OPACITY_EPSILON      = limits::Eps::ALPHA;
    constexpr float  OPACITY_OPAQUE_MIN   = 0.999f;
    constexpr float  IDENTITY_EPSILON     = limits::Eps::IDENTITY;
    constexpr float  DELTA_EPSILON        = limits::Eps::DELTA;
    constexpr float  AABB_INF_BOUND       = 1.0e9f;
    constexpr float  RENDER_OFFSCREEN_BOUND = 3.0e38f;
    constexpr float  TEXT_UNCONSTRAINED_W = 100000.0f;

    // ------------------------------------------------------------------------
    // 4. Single-Source Stage, Timeline & Engine Constants (from core/limits.h)
    // ------------------------------------------------------------------------
    constexpr double DEFAULT_STAGE_WIDTH      = limits::Stage::DEFAULT_W_F64;
    constexpr double DEFAULT_STAGE_HEIGHT     = limits::Stage::DEFAULT_H_F64;
    constexpr float  DEFAULT_STAGE_WIDTH_F32  = limits::Stage::DEFAULT_W_F32;
    constexpr float  DEFAULT_STAGE_HEIGHT_F32 = limits::Stage::DEFAULT_H_F32;
    constexpr u32    DEFAULT_STAGE_WIDTH_U32  = limits::Stage::DEFAULT_W;
    constexpr u32    DEFAULT_STAGE_HEIGHT_U32 = limits::Stage::DEFAULT_H;

    constexpr u32    MAX_TIMELINE_SLOTS       = limits::Timeline::MAX_SLOTS;
    constexpr u32    MAX_KEYFRAMES_PER_SLOT   = limits::Timeline::MAX_KEYFRAMES_PER_SLOT;
    constexpr double DEFAULT_DURATION_1H_MS   = 3600000.0;
    constexpr double DEFAULT_ITEM_DURATION_MS = 1000.0;
    constexpr double PROJECT_TIME_SENTINEL_MS = 999999.0;
    constexpr double MAX_SAFE_Z_INDEX         = 9000000000000000.0;
    constexpr i64    Z_INDEX_SORT_BIAS        = 0x80000000LL;
    constexpr i32    PERMILLE_MAX             = 1000;
    constexpr double DEFAULT_BASS_HOP_SEC     = 0.05;
    constexpr float  DEFAULT_BASS_HOP_F32     = 0.05f;
    constexpr double DEFAULT_FONT_SIZE        = 32.0;
    constexpr double DEFAULT_LINE_HEIGHT      = 1.25;
    constexpr double DIRTY_AREA_FULL_RATIO    = 0.65;
    constexpr int    DIRTY_TILE_FULL_THRESHOLD = limits::Spatial::DIRTY_TILE_FULL_COUNT;
    constexpr double SEEK_DELTA_THRESHOLD_MS  = limits::Timeline::SEEK_DELTA_MS;

    constexpr u32    RGBA_OPAQUE_BLACK        = 0xFF000000u;
    constexpr u32    RGBA_OPAQUE_WHITE        = 0xFFFFFFFFu;
    constexpr const char* DEFAULT_FONT_MANIFEST_PATH = "Asset/font/fonts.json";

    // ------------------------------------------------------------------------
    // 5. Canonical Engine Enumerations & Bitflags
    // ------------------------------------------------------------------------
    enum class MediaType : u16
    {
        Root           = 0, // Tầng -1 Root Stage Canvas (luôn hiện diện ở đáy)
        None           = 0, // Sentinel
        Background     = 1,
        Video          = 2,
        Image          = 3,
        Path           = 4,
        Text           = 5, // Unified 3-Tier Text Control (Flat Steps + Multi-Run Inlines + Per-Char Glyphs)
        Audio          = 6,
        TypeNb         = 7  // Effect là Fx Control (Block<4,1>) riêng biệt
    };
    constexpr u32 MEDIA_TYPE_NB = static_cast<u32>(MediaType::TypeNb);
    constexpr u32 ALL_ITEMS     = 0u; // Chuẩn Stockfish: byTypeBB[ALL_ITEMS] lưu toàn bộ occupied slots
    constexpr u16 ROOT_SLOT_SENTINEL = 0xFFFEu;
    constexpr MediaType MEDIA_TYPE_INVALID = MediaType::TypeNb;

    enum class EffectKind : u8
    {
        None         = 0,
        GaussianBlur = 1, // Multi-pass separable Gaussian blur (ABI_GEOM)
        Glow         = 2, // Multi-pass glow composite (ABI_GEOM)
        Flicker      = 3, // Tier-1 CPU Monoid AffineColor (ColorOp)
        Zoom         = 4, // Tier-1 CPU Monoid Affine2D (Transform2D)
        Shake        = 5, // Tier-1 CPU Monoid Affine2D (Transform2D)
        Bloom        = 6, // Multi-pass 6-level HDR Bloom pyramid (ABI_GEOM)
        Intro        = 7, // Analytical transition curve (engine.cpp)
        Outro        = 8, // Analytical transition curve (engine.cpp)
        External     = 9, // Anonymous EffectCenter .zip / .glsl Effect (Fast-Tier Fusion or Graph-Tier)
        EffectNb     = 10
    };
    constexpr u32 EFFECT_KIND_NB = static_cast<u32>(EffectKind::EffectNb);

    enum class TrackMode : u8
    {
        Static     = 0,
        Harmonic   = 1,
        Kinematic  = 2,
        Procedural = 3,
        ModeNb     = 4
    };
    constexpr u32 TRACK_MODE_NB = static_cast<u32>(TrackMode::ModeNb);

    enum class MediaTier : u8
    {
        Static     = 0,
        Finite     = 1,
        Continuous = 2,
        TierNb     = 3
    };
    constexpr u32 MEDIA_TIER_NB = static_cast<u32>(MediaTier::TierNb);

    using PackedMediaTag = u8;
    inline constexpr PackedMediaTag make_media(MediaTier tier, MediaType type) noexcept {
        return static_cast<PackedMediaTag>((static_cast<u8>(tier) << 4) | (static_cast<u8>(type) & 0x0F));
    }
    inline constexpr MediaType type_of(PackedMediaTag m) noexcept {
        return static_cast<MediaType>(m & 0x0F);
    }
    inline constexpr MediaTier tier_of(PackedMediaTag m) noexcept {
        return static_cast<MediaTier>((m >> 4) & 0x07);
    }

    // Unified QuadStream OpCodes (Single Rendering IR across Position -> QuadStream -> Renderer)
    constexpr u16 CMD_NOP          = 0;
    constexpr u16 CMD_DRAW_RECT    = 2;
    constexpr u16 CMD_DRAW_TEXT    = 3;
    constexpr u16 CMD_DRAW_IMAGE   = 4;
    constexpr u16 CMD_DRAW_VIDEO   = 5;
    constexpr u16 CMD_DRAW_PATH    = 10;
    constexpr u16 CMD_SENTINEL_END = 0xFFu;
    constexpr u32 MAX_DISPLAY_COMMANDS = limits::Timeline::MAX_DISPLAY_COMMANDS;

    enum class DynamicNature : u8
    {
        IntrinsicStatic  = 0,
        IntrinsicDynamic = 1,
        NatureNb         = 2
    };
    constexpr u32 DYNAMIC_NATURE_NB = static_cast<u32>(DynamicNature::NatureNb);

    enum class DynamicAxis : u8
    {
        Intrinsic       = 0,
        IntrinsicVisual = 1,
        Keyframe        = 2,
        KeyframeVisual  = 3,
        AxisNb          = 4
    };
    constexpr u32 DYNAMIC_AXIS_NB = static_cast<u32>(DynamicAxis::AxisNb);

    enum TimelineItemFlag : u32
    {
        ITEM_FLAG_NONE            = 0u,
        ITEM_FLAG_HIDDEN          = 1u << 0,
        ITEM_FLAG_SPIN            = 1u << 2,
        ITEM_FLAG_EXPLICIT_WIDTH  = 1u << 3,
        ITEM_FLAG_EXPLICIT_HEIGHT = 1u << 4,
        ITEM_FLAG_EXPLICIT_BG     = 1u << 7
    };

    enum RenderQuadMode : u32
    {
        QUAD_MODE_COLOR   = 0u,
        QUAD_MODE_TEXTURE = 1u,
        QUAD_MODE_TEXT    = 3u
    };

    enum class TextTransformMode : u8
    {
        None       = 0,
        Uppercase  = 1,
        Lowercase  = 2,
        Capitalize = 3,
        ModeNb     = 4
    };
    constexpr u32 TEXT_TRANSFORM_MODE_NB = static_cast<u32>(TextTransformMode::ModeNb);

    enum class TextAlignMode : u8
    {
        Left    = 0,
        Center  = 1,
        Right   = 2,
        Justify = 3,
        ModeNb  = 4
    };
    constexpr u32 TEXT_ALIGN_MODE_NB = static_cast<u32>(TextAlignMode::ModeNb);

    enum class FontCategory : u8
    {
        Sans      = 0,
        Serif     = 1,
        Mono      = 2,
        Condensed = 3,
        Script    = 4,
        CatNb     = 5
    };
    constexpr u32 FONT_CATEGORY_NB = static_cast<u32>(FontCategory::CatNb);

    enum class EasingCurve : u8
    {
        Linear    = 0,
        EaseIn    = 1,
        EaseOut   = 2,
        EaseInOut = 3,
        CurveNb   = 4
    };
    constexpr u32 EASING_CURVE_NB = static_cast<u32>(EasingCurve::CurveNb);

    template <typename T, typename U>
    constexpr inline auto min(T a, U b) noexcept { return (a < b) ? a : b; }
    template <typename T, typename U>
    constexpr inline auto max(T a, U b) noexcept { return (a > b) ? a : b; }
    template <typename T>
    constexpr inline T clamp(T v, T lo, T hi) noexcept { return (v < lo) ? lo : ((v > hi) ? hi : v); }
    template <typename T>
    constexpr inline T abs_val(T v) noexcept { return (v < static_cast<T>(0)) ? -v : v; }

    // ========================================================================
    // 0. BitOps<T>: Toán tử Bit Nguyên Tử Thống Nhất Template <T>
    // ========================================================================
    template <typename T = u64>
    struct BitOps {
        [[nodiscard]] static inline constexpr u32 popcount(T val) noexcept {
            if constexpr (sizeof(T) <= 4) {
                return static_cast<u32>(__builtin_popcount(static_cast<unsigned int>(val)));
            } else {
                return static_cast<u32>(__builtin_popcountll(static_cast<unsigned long long>(val)));
            }
        }

        [[nodiscard]] static inline constexpr u32 popcount64(u64 val) noexcept {
            return static_cast<u32>(__builtin_popcountll(val));
        }

        [[nodiscard]] static inline constexpr u32 lsb(T val) noexcept {
            if constexpr (sizeof(T) <= 4) {
                return static_cast<u32>(__builtin_ctz(static_cast<unsigned int>(val)));
            } else {
                return static_cast<u32>(__builtin_ctzll(static_cast<unsigned long long>(val)));
            }
        }

        [[nodiscard]] static inline constexpr u32 safe_lsb(T val, u32 defaultVal = static_cast<u32>(sizeof(T) * 8)) noexcept {
            if (val == 0) return defaultVal;
            return lsb(val);
        }

        [[nodiscard]] static inline constexpr u32 msb(T val) noexcept {
            if constexpr (sizeof(T) <= 4) {
                return static_cast<u32>(31 - __builtin_clz(static_cast<unsigned int>(val)));
            } else {
                return static_cast<u32>(63 - __builtin_clzll(static_cast<unsigned long long>(val)));
            }
        }

        [[nodiscard]] static inline constexpr i32 safe_msb(T val, i32 defaultVal = -1) noexcept {
            if (val == 0) return defaultVal;
            return static_cast<i32>(msb(val));
        }

        // Stockfish-style pop_lsb: trích xuất lsb và xóa nó khỏi biến truyền vào
        static inline u32 pop_lsb(T& val) noexcept {
            const u32 s = lsb(val);
            val &= val - static_cast<T>(1);
            return s;
        }
    };

    // ========================================================================
    // Toán tử mặt nạ không rẽ nhánh (Branchless Masking & Arithmetic)
    // ========================================================================
    template<bool Cond, typename U = u64>
    [[nodiscard]] constexpr U branchless_mask() noexcept {
        static_assert(std::is_unsigned_v<U>, "branchless_mask requires an unsigned integer type");
        if constexpr (Cond) {
            return static_cast<U>(~static_cast<U>(0));
        } else {
            return static_cast<U>(0);
        }
    }

    template<typename U = u64>
    [[nodiscard]] constexpr U branchless_mask(bool cond) noexcept {
        static_assert(std::is_unsigned_v<U>, "branchless_mask requires an unsigned integer type");
        return static_cast<U>(0) - static_cast<U>(cond);
    }

    // ========================================================================
    // Compile-Time Capacity Scaling Traits (Zero Hardcoded 64-Bit / u8 Walls)
    // - SlotIdxOf<Cap>: Strictly < 256 uses u8 so Capacity itself stays a valid
    //   sentinel & count (e.g. Capacity=256 uses u16 so static_cast(256) != 0).
    // - kSlotBitsOf<Cap>: Minimum bits for [0..Cap-1] (64->6, 256->8, 512->9, 1024->10).
    // ========================================================================
    template <usize Capacity>
    using SlotIdxOf = std::conditional_t<(Capacity < 256u), u8, u16>;

    template <usize Capacity>
    inline constexpr usize kMaskBlocksOf = (Capacity + 63u) / 64u;

    template <usize Capacity>
    inline constexpr u32 kSlotBitsOf = (Capacity <= 1u) ? 1u : (BitOps<u64>::msb(Capacity - 1u) + 1u);

    using DefaultSlotIdx = SlotIdxOf<MAX_TIMELINE_SLOTS>;

} // namespace stockcut

// ============================================================================
// Phân Tầng Chuyên Ngành Kỹ Thuật (Stockfish Architecture):
// - memory.h: Continuous memory containers, MultiArray, ValueList, Span.
// - history.h: Heuristic decay, RelaxedAtomic, StatsEntry, BoundedGravity, Envelopes.
// - mask.h: Mask<Blocks> & Radix-64 Arena<T, Capacity> (Zero 64-slot limit).
// - ds.h: Monoid algebra, Group, Ring, BucketList, Packed, Cluster, Horner, Sparse.
// - wave.h: 5 scientific pillars (Hamiltonian, Sheaf, Gibbs, Wavefront, Galois).
// ============================================================================
#include "memory.h"
#include "history.h"
#include "mask.h"
#include "ds.h"
#include "wave.h"
