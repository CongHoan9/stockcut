// ============================================================================
// [ĐÁNH GIÁ ĐIỂM NGHẼN HỆ THỐNG]:
// 1. Duyệt cây phân cấp đệ quy trong Hot Path 60 FPS:
//    - Duyệt qua lại các node timeline làm phát sinh cache miss và chi phí con trỏ.
// 2. Kế thừa template lặp lại ở mỗi khung hình:
//    - Hỏi quan hệ cha-con liên tục làm giảm hiệu suất xử lý khung hình.
//
// [HƯỚNG KHẮC PHỤC TRIỆT ĐỂ — KHÔNG VÁ]:
// 1. Kế thừa 1 lần duy nhất ở Cold Path & Bộ nhớ chia sẻ:
//    - Con trỏ trực tiếp vào bộ nhớ phẳng của cha, đọc O(1) không duyệt cây.
// 2. Bitboard Layer Masking & Ngăn xếp lịch sử StateInfo:
//    - Lọc trạng thái layer bằng bitmask 64-bit và lưu vết vi sai kiểu Stockfish.
// ============================================================================
#pragma once
// ============================================================================
// CoreEngine - Nanosecond Timeline Engine & TrackMode Subsystem
// ----------------------------------------------------------------------------
// [CẤU TRÚC ĐỘT PHÁ SÁNG TẠO - BẢN QUYỀN HỆ THỐNG]:
// 1. TrackMode Bitboard Partitioning (Tương tự MoveList<T> nhưng siêu việt hóa):
//    - Tự động phân loại 64 timeline slots vào 4 tập hợp Bitboard bất biến:
//      + byModeBB[Static]: 0% math, 0% search, O(1) direct blit từ Rect<float>
//      + byModeBB[Harmonic]: Nghiệm giải tích đóng f(t) = w*t trong đúng 1 chu kỳ ALU
//      + byModeBB[Kinematic]: Vectorized SIMD piecewise linear/cubic interpolation
//      + byModeBB[Procedural]: Dẫn xuất thời gian thực (Audio reactive, dynamic reveal)
// 2. Canonical Stage Space (CSS) & Rect<float> (Căn chỉnh 16 bytes = 128-bit SIMD):
//    - Hệ trục tọa độ không gian bất biến chuẩn hóa: x0, y0, x1, y1
//    - Triệt tiêu hoàn toàn sự xáo trộn DOM và sai lệch tâm xoay
// 3. Geometry is expressed in canonical stage coordinates for every visual.
// ============================================================================
#include "types.h"
#include "consts.h"
#include "rect.h"
#include "timeline/bitboard.h"
#include "timeline/fields.h"
#include "calc.h"
#include "audio/script.h"
#include "timeline/effect.h"
#include "effect/monoid.h"
#include "cache/zobrist.h"
#include "core/sort.h"
#include "../property/surface.h"
#include "../property/planes.h"
#include "geom/path.h"
#include "property/color.h"
#include "property/props.h"
#include "property/block.h"
#include "property/media.h"
#include "property/text.h"
#include "text/flow.h"
#include "effect/arena.h"
#include "property/bass.h"
#include "render/spec.h"
#include "timeline/group.h"
#include <cstring>
#include <cstddef>
namespace stockcut
{
   // Keyframe<M>, KfArena và 32-byte Track được định nghĩa thống nhất tại property/block.h
   // (1 cơ chế vô danh dùng chung cho mọi Media<M> và mọi Effect<B>, xóa sạch Kf/ColorKf/KfTrack).
   // ----------------------------------------------------------------------------
   // Cấu trúc TimelineItem (Căn chỉnh 64 bytes - Đúng 1 L1 Cacheline)
   // ----------------------------------------------------------------------------
   struct alignas(64) TimelineItem
   {
       u32 uid;           // 0..3: UID duy nhất của item
       MediaType type;    // 4..5: Loại media (MediaType u16)
       u8 tier;           // 6: TIER_STATIC / TIER_REVEAL / TIER_DYNAMIC
       u8 flags;          // 7: Cờ trạng thái (DIRTY, OPAQUE, SPINNING)
       TimePoint startMs; // 8..15: Mốc bắt đầu (ms)
       TimePoint endMs;   // 16..23: Mốc kết thúc (ms)
       float baseW;       // 24..27: Chiều rộng cơ sở
       float baseH;       // 28..31: Chiều cao cơ sở
       float spinSpeed;   // 32..35: Vận tốc góc xoay (độ/giây)
       float reserved0;   // 36..39: Reserved (64B alignment; CSS masks live in surf::Slab)
       float volume;      // 40..43: Mức âm lượng
       i32 zIndex;        // 44..47: Thứ tự hiển thị z
       u32 resourceId;    // 48..51: Mã băm tài nguyên media / texture handle
       float baseX;       // 52..55: Tọa độ gốc X
       float baseY;       // 56..59: Tọa độ gốc Y
       float rotateDeg;   // 60..63: Góc xoay cơ sở (độ) thay cho pad
   };
   static_assert(sizeof(TimelineItem) == 64, "TimelineItem must be exactly 64 bytes");
   struct Present
   {
       u32 renderTier;
       u32 flags;
       u32 maskHandle;
       float rotateDeg;
       float spinSpeed;
       float volume;
   };
   static_assert(sizeof(Present) == 24);
   // ----------------------------------------------------------------------------
   // [PHÂN TẦNG KIẾN TRÚC KINH ĐIỂN]:
   // TÁCH BIỆT BIẾN KHAI BÁO (AUTHORING STATE) VÀ BIẾN ĐỌC RUNTIME (RUNTIME EVALUATED STATE)
   // - Authoring State (TimelineItem, KfTrack, TextBlock, BassCfg):
   //   Lưu trữ ý đồ khai báo (Cold Path), chỉnh sửa qua JSON/UI, không truy vấn đệ quy trong hot path.
   // - Runtime Evaluated State (Pure Vector-Plane SoA + Bit-Planes — ZERO 64B AoS!):
   //   Plane 0 (HOTTEST, 16B/slot = 4 slots/CL): evalBox4_   = Vec4f { x0, y0, x1, y1 }
   //   Plane 1 (WARM,    16B/slot = 4 slots/CL): evalXform4_ = Vec4f { rotDeg, opacity, pivotOx, pivotOy }
   //   Plane 2 (COLD,    16B/slot = 4 slots/CL): evalMeta_   = EvalMeta { resourceId, filter, opCode, flags, shadowBlur }
   //   Plane 3 (REGISTERS, 1 bit/slot):          evalVisibleBB, evalCustomPivotBB, evalNonZeroRotBB, evalDynamicModeBB
   // ----------------------------------------------------------------------------
   struct alignas(16) EvalMeta
   {
       u32   resourceId; // 0..3:  RGBA color or texture handle at time T
       u32   filter;     // 4..7:  Packed mask / reveal filter
       u16   opCode;     // 8..9:  CMD_DRAW_*
       u16   flags;      // 10..11: Rotate packed / progress permille
       float shadowBlur; // 12..15: Live animated text shadow blur
   };
   static_assert(sizeof(EvalMeta) == 16 && alignof(EvalMeta) == 16 &&
                 std::is_standard_layout_v<EvalMeta> && std::is_trivially_copyable_v<EvalMeta>,
                 "EvalMeta must be exactly 16 bytes (4 slots / L1 cacheline)");

   // Zero-copy C++ view into Position's Pure SoA EvalPlanes
   struct EvalPlanesView
   {
       const Vec4f*    box4;
       const Vec4f*    xform4;
       const EvalMeta* meta;
       u32             capacity;
   };

   // Zero-copy 32-byte WASM ABI descriptor for JS Debug Inspector SoA reads (32-bit wasm pointers)
   struct alignas(8) EvalPlanesAbi
   {
       u32 box4Ptr;      // 0..3:   Vec4f*    (16B/slot: x0, y0, x1, y1)
       u32 xform4Ptr;    // 4..7:   Vec4f*    (16B/slot: rotDeg, opacity, pivotOx, pivotOy)
       u32 metaPtr;      // 8..11:  EvalMeta* (16B/slot: resourceId, filter, opCode, flags, shadowBlur)
       u32 slotCap;      // 12..15: live slot capacity
       u32 visWordsPtr;  // 16..19: u64* evalVisibleBB words
       u32 dynWordsPtr;  // 20..23: u64* evalDynamicModeBB words
       u32 zRankPtr;     // 24..27: SlotIdx* slotToZRank_
       u32 visDepth;     // 28..31: word count of visWordsPtr
   };
   static_assert(sizeof(EvalPlanesAbi) == 32 && std::is_standard_layout_v<EvalPlanesAbi>);
   // ----------------------------------------------------------------------------
   // ----------------------------------------------------------------------------
   // [TEMPORAL REGIME RAIL + INVARIANT HORIZON (STOCKFISH STRAIGHT-LINE EXECUTION)]
   // Không có khái niệm overflow, fallback, hay kiểm tra tính hợp lệ trên hot path:
   //   - Constructor thiết lập sẵn sentinel [TIME_MIN, TIME_MAX) -> mọi chỉ số luôn hợp lệ
   //   - dir[0].first = 0 (pre-zero sentinel), dir[last].last = tail (post-end sentinel)
   //   - Hot path chỉ chạy 1 phép so sánh đường chân trời [horizonStart_, horizonEnd_)
   // ----------------------------------------------------------------------------
   constexpr u32 TIME_CHUNK_SHIFT = limits::Timeline::TIME_CHUNK_SHIFT;

   enum RegimeFlags : u8 {
       REGIME_FLAG_NONE              = 0u,
       REGIME_FLAG_VARYING_LIVE      = 1u << 0,
       REGIME_FLAG_FULL_OPAQUE       = 1u << 1,
       REGIME_FLAG_HAS_LIVE_VIS      = 1u << 2,
       REGIME_FLAG_HAS_DYN_OPAQUE_BG = 1u << 3,
       REGIME_FLAG_HAS_STYLE         = 1u << 4,
       REGIME_FLAG_HAS_MEDIA_VARYING = 1u << 5,
       REGIME_FLAG_HAS_INTRINSIC     = 1u << 6,
   };

   struct Plane {
       enum : u8 {
           None    = 0u,
           Box     = 1u << 0, // evalBox4_ (AABB x0..y1)
           Rot     = 1u << 1, // evalXform4_.x (rotation / spin)
           Opacity = 1u << 2, // evalXform4_.y (opacity)
           Meta    = 1u << 3, // evalMeta_ (color / blur / font / path / text-step)
           Vis     = 1u << 4, // visibility bitplane (display / visibility keyframes)
           Style   = 1u << 5, // extended surface style (border-radius / border / shadow / object-fit)
           All     = 0x3Fu
       };
   };

   enum class StepGen : u8 {
       STATIC_PURE         = 0u, // 0 varying visual slots -> 0 eval, 0 dirtyBB, 0 Zobrist
       VARYING_SINGLE_PAIR = 1u, // Exactly 1 (Mode, Type) varying pair, 0 style, 0 dynOpaqueBg, 0 media
       VARYING_MULTI_CLEAN = 2u, // >=2 varying pairs, 0 style, 0 dynOpaqueBg, 0 media
       VARYING_MEDIA       = 3u, // Has 16-phase media clock (+ optional clean varying), 0 style, 0 dynOpaqueBg
       VARYING_FULL        = 4u, // Has StyleSegment and/or Dynamic Opaque Bg (+ optional media)
   };

   struct alignas(64) RegimeEntry {
       TimePoint tStart          = TIME_MIN_SENTINEL_I64;
       TimePoint tEnd            = TIME_MAX_SENTINEL_I64;
       Key       baseZobrist     = 0ULL;
       Bitboard  opaqueTiles     = 0ULL;
       u64       activeHash      = 0ULL;
       u32       topoId          = 0u; // Exact equivalence class of (activeBB, occBB, culledBB, styleSegIdx)
       u32       styleSegIdx     = INVALID_U32;
       u32       varyingPairMask = 0u; // bit ((mode << 3) | type) for non-mediaOnly varying visual slots
       u16       activeCount     = 0u;
       u16       liveVisualCount = 0u;
       u16       activeBgSlot    = 0xFFFFu;
       u16       activeVisualCount = 0u; // (active & visualSlotsBB).popcount() pre-baked once per regime
       u8        flags           = REGIME_FLAG_NONE;
       u8        stepGen         = static_cast<u8>(StepGen::STATIC_PURE); // Pre-baked Stockfish GenType
       u8        singlePairIdx   = 0u; // ((mode << 3) | type) when stepGen == VARYING_SINGLE_PAIR
       u8        varyingPairCount = 0u; // popcount(varyingPairMask) — 0 dead padding bytes
   };
   static_assert(sizeof(RegimeEntry) == 64, "RegimeEntry must be exactly 64 bytes (1 L1 Cacheline)");
   static_assert(TRACK_MODE_NB * MEDIA_TYPE_NB <= 32u, "varyingPairMask requires TRACK_MODE_NB * MEDIA_TYPE_NB <= 32");

   struct alignas(8) RegimeDirEntry {
       u32 firstRegime = 0u;
       u32 lastRegime  = 0u; // inclusive upper bound
   };
   static_assert(sizeof(RegimeDirEntry) == 8, "RegimeDirEntry must be 8 bytes");

   template <typename Mask = DefaultSlotMask>
   struct alignas(64) TemporalRegimeTable {
       static constexpr usize kBankBlocks    = Mask::kFixedWords;
       static constexpr u32   kRowsPerRegime = 5u; // 0=active, 1=kfActive, 2=occluded, 3=culledSlots, 4=varyingLive
       static constexpr u32   kMaxDirBuckets = 4096u;
       using MaskBank      = typename stockcut::Mask<u64[], kBankBlocks>::Bank;
       using MaskView      = stockcut::Mask<u64*, kBankBlocks>;
       using ConstMaskView = stockcut::Mask<const u64*, kBankBlocks>;

       MultiArray<RegimeEntry[], 64>     entries;
       MultiArray<RegimeDirEntry[], 128> dir;
       MaskBank                          maskBank;
       u32                               regimeCount = 1u;
       u32                               dirCount    = 1u;
       u32                               dirShift    = TIME_CHUNK_SHIFT;
       bool                              dirty       = true;

       TemporalRegimeTable() noexcept {
           reset_to_empty();
       }

       inline void reset_to_empty() noexcept {
           if (entries.capacity() < 1u) entries.ensure_zeroed(1u);
           if (dir.capacity() < 1u)     dir.ensure_zeroed(1u);
           maskBank.reshape(kRowsPerRegime, static_cast<u32>(kBankBlocks));
           maskBank.clear_all();
           entries[0] = RegimeEntry{};
           dir[0]     = { 0u, 0u };
           regimeCount = 1u;
           dirCount    = 1u;
           dirShift    = TIME_CHUNK_SHIFT;
           dirty       = true;
       }

       inline void prepare_rebuild(u32 totalRegimes, u32 bucketCount, u32 shift, u32 maskDepth) noexcept {
           if (entries.capacity() < totalRegimes) entries.ensure_zeroed(totalRegimes);
           if (dir.capacity() < bucketCount)      dir.ensure_zeroed(bucketCount);
           const u32 sd = (maskDepth > static_cast<u32>(kBankBlocks)) ? maskDepth : static_cast<u32>(kBankBlocks);
           maskBank.reshape(totalRegimes * kRowsPerRegime, sd);
           maskBank.clear_all();
           regimeCount = totalRegimes;
           dirCount    = bucketCount;
           dirShift    = shift;
       }

       [[gnu::always_inline]] inline RegimeEntry&       entry(u32 r) noexcept       { return entries[r]; }
       [[gnu::always_inline]] inline const RegimeEntry& entry(u32 r) const noexcept { return entries[r]; }

       [[gnu::always_inline]] inline MaskView      active_bb(u32 r) noexcept             { return maskBank[r * kRowsPerRegime + 0u]; }
       [[gnu::always_inline]] inline ConstMaskView active_bb(u32 r) const noexcept       { return maskBank[r * kRowsPerRegime + 0u]; }
       [[gnu::always_inline]] inline MaskView      kf_bb(u32 r) noexcept                 { return maskBank[r * kRowsPerRegime + 1u]; }
       [[gnu::always_inline]] inline ConstMaskView kf_bb(u32 r) const noexcept           { return maskBank[r * kRowsPerRegime + 1u]; }
       [[gnu::always_inline]] inline MaskView      occ_bb(u32 r) noexcept                { return maskBank[r * kRowsPerRegime + 2u]; }
       [[gnu::always_inline]] inline ConstMaskView occ_bb(u32 r) const noexcept          { return maskBank[r * kRowsPerRegime + 2u]; }
       [[gnu::always_inline]] inline MaskView      culled_bb(u32 r) noexcept             { return maskBank[r * kRowsPerRegime + 3u]; }
       [[gnu::always_inline]] inline ConstMaskView culled_bb(u32 r) const noexcept       { return maskBank[r * kRowsPerRegime + 3u]; }
       [[gnu::always_inline]] inline MaskView      varying_live_bb(u32 r) noexcept       { return maskBank[r * kRowsPerRegime + 4u]; }
       [[gnu::always_inline]] inline ConstMaskView varying_live_bb(u32 r) const noexcept { return maskBank[r * kRowsPerRegime + 4u]; }

       // Một đường thẳng duy nhất khi chuyển đoạn hoặc seek (0 overflow, 0 fallback, 0 kiểm tra t<0/t>=max):
       [[nodiscard]] inline u32 find_regime(TimePoint t, u32 hintId) const noexcept {
           // Bước 1: Playback bước sang đoạn kề tiếp ngay sát -> 1 phép kiểm tra, 0 chạm directory
           const u32 nextId = hintId + 1u;
           if (nextId < regimeCount && t >= entries[nextId].tStart && t < entries[nextId].tEnd) [[likely]] {
               return nextId;
           }
           // Bước 2: Seek bất kỳ -> clamp không nhánh + 1 vòng lặp thu hẹp duy nhất (0 lần lặp khi first == last)
           const u64 clampedT = (t > 0) ? static_cast<u64>(t) : 0ULL;
           const u32 rawB     = static_cast<u32>(clampedT >> dirShift);
           const u32 bi       = (rawB < dirCount) ? rawB : (dirCount - 1u);
           u32 lo = dir[bi].firstRegime;
           u32 hi = dir[bi].lastRegime;
           while (lo < hi) {
               const u32 mid = lo + ((hi - lo) >> 1u);
               if (t >= entries[mid].tEnd) lo = mid + 1u;
               else hi = mid;
           }
           return lo;
       }
   };
   // ============================================================================
    // COMPILE-TIME MEDIA CONSTANTS & TRAITS (CANH GIOI VO DANH TUYET DOI)
    // 0 Runtime Nominal Trait Tables, 0 Nominal Queries, Folded by Inliner
    // ============================================================================
    // Stockfish numeric LUT indexed directly by MediaType ordinal (0 switch!)
    constexpr u16 media_opcode(MediaType t) noexcept {
        constexpr MultiArray<u16, MEDIA_TYPE_NB> kOpCodeLut = {{
            CMD_NOP,        // 0: None / Root
            CMD_DRAW_RECT,  // 1: Background
            CMD_DRAW_VIDEO, // 2: Video
            CMD_DRAW_IMAGE, // 3: Image
            CMD_DRAW_PATH,  // 4: Path
            CMD_DRAW_TEXT,  // 5: Text
            CMD_NOP         // 6: Audio
        }};
        const u32 idx = static_cast<u32>(t);
        return (idx < MEDIA_TYPE_NB) ? kOpCodeLut[idx] : CMD_NOP;
    }

   template <MediaType Type>
   struct MediaTraits
   {
       using CtrlT = typename CtrlOf<Type>::type;
       static constexpr MediaType kType = Type;
       static constexpr u32 kTypeIdx = static_cast<u32>(Type);
       static constexpr bool kIsVisual = (Type != MediaType::None) && CtrlT::kSpatial;
       static constexpr bool kIsText = (CtrlT::kKind == Kind::Text);
       static constexpr bool kIsBackground = (CtrlT::kKind == Kind::Bg);
       static constexpr bool kIsImage = (CtrlT::kKind == Kind::Image);
       static constexpr bool kIsVideo = (CtrlT::kKind == Kind::Video);
       static constexpr bool kIsPath = (CtrlT::kKind == Kind::Path);
       static constexpr bool kIsAudio = (CtrlT::kKind == Kind::Audio);
       static constexpr bool kIsContinuous = CtrlT::kContinuous;
       static constexpr u16 kOpCode = media_opcode(Type);
   };
   template <typename Fn>
   [[gnu::always_inline]] constexpr decltype(auto) visit_media_type(MediaType t, Fn&& fn) noexcept {
       switch (t) {
           case MediaType::Background: return fn(std::integral_constant<MediaType, MediaType::Background>{});
           case MediaType::Video:      return fn(std::integral_constant<MediaType, MediaType::Video>{});
           case MediaType::Image:      return fn(std::integral_constant<MediaType, MediaType::Image>{});
           case MediaType::Path:       return fn(std::integral_constant<MediaType, MediaType::Path>{});
           case MediaType::Text:       return fn(std::integral_constant<MediaType, MediaType::Text>{});
           case MediaType::Audio:      return fn(std::integral_constant<MediaType, MediaType::Audio>{});
           default:                    return fn(std::integral_constant<MediaType, MediaType::None>{});
       }
   }
   template <MediaType Type>
   constexpr u16 media_opcode_T()
   {
       return MediaTraits<Type>::kOpCode;
   }
   // ----------------------------------------------------------------------------
   // Cấu trúc StateInfo (Căn chỉnh 64 bytes - 2 L1 Cachelines = 128 bytes)
   // ----------------------------------------------------------------------------
    enum StateFlags : u32
    {
        STATE_FLAG_NONE         = 0u,
        STATE_FLAG_EVAL_PENDING = 1u << 0,
        STATE_FLAG_FULL_OPAQUE  = 1u << 1,
        STATE_FLAG_HAS_DIRTY    = 1u << 2,
    };

    template <typename Mask = DefaultSlotMask>
    struct alignas(64) StateInfo
    {
        // Cacheline 0 (0..63): ALL hot scalars packed contiguously (0 internal alignment padding!)
        Key        key;               //  0.. 7: Khóa băm Zobrist của toàn bộ frame hiện tại
        Key        visualExactKey;    //  8..15: Khóa Zobrist chính xác tuyệt đối cấp IEEE-754
        TimePoint  timeMs;            // 16..23: Mốc mili-giây chính xác của frame này
        Bitboard   occludedBB;        // 24..31: Spatial 8x8 Bitboard các vùng bị che khuất (luôn 64 bit)
        StateInfo *previous;          // 32..35 (wasm32) / 32..39 (x64): Con trỏ lùi về frame trước
        u32        regimeId;          // 36..39 / 40..43: Chỉ số RegimeEntry bất biến (0..N, INVALID_U32 = none)
        u32        activeVisualCount; // 40..43 / 44..47: Pre-baked visual layer count (0 popcount in renderer!)
        u32        generation;        // 44..47 / 48..51: Vòng đời frame (không tràn 16-bit)
        u32        stateFlags;        // 48..51 / 52..55: Bitflags trạng thái (bit 0 = evalPending, bit 1 = fullOpaque)
        u32        activeCount;       // 52..55 / 56..59: Pre-baked active slot count (reg.activeCount)

        // Contiguous Bitboard Planes (16-byte aligned for Mask<u64[], 4>, 0B inter-field padding):
        Mask activeBB;                // Bitmask các layer đang active (start <= t < end)
        Mask dirtyBB;                 // Bitmask các layer có biến thiên (animation / lerp)
        Mask occludedSlotsBB;         // Bitmask các slot bị che phủ hoàn toàn (Composite O(1))
        Mask culledSlotsBB;           // Bitmask các slot bị loại sớm (Occlusion + Offscreen + Alpha-Zero)
        Mask dirtyTransformBB;        // Bitmask các layer có Transform bẩn
        Mask dirtyOpacityBB;          // Bitmask các layer có Opacity bẩn
        Mask dirtyContentBB;          // Bitmask các layer có Content / Uniforms bẩn
    };
    static_assert(sizeof(StateInfo<Mask<u64[1]>>) == 128, "StateInfo must be exactly 128 bytes");
         // Normalizes a finite angle into the interval [0, 360) without library calls.
   constexpr float FULL_CIRCLE_DEG_F32 = 360.0f;
   constexpr float INV_360_F32         = 1.0f / FULL_CIRCLE_DEG_F32;
   constexpr double MS_PER_SECOND_F64  = 1000.0;
   constexpr float INV_MS_PER_SEC_F32  = 0.001f;
   [[nodiscard]] [[gnu::always_inline]] inline float fast_fmod360(float angle) noexcept
   {
       return angle - __builtin_floorf(angle * INV_360_F32) * FULL_CIRCLE_DEG_F32;
   }
   using EasingFn = float (*)(float) noexcept;
   inline constexpr MultiArray<EasingFn, EASING_CURVE_NB> kEasingTable{{
       &eval_quad_easing<EasingCurve::Linear, float>,
       &eval_quad_easing<EasingCurve::EaseIn, float>,
       &eval_quad_easing<EasingCurve::EaseOut, float>,
       &eval_quad_easing<EasingCurve::EaseInOut, float>,
   }};
   // ----------------------------------------------------------------------------
   // Lớp Position (Vận hành thế trận kịch bản ở tốc độ Nano-giây)
   // Áp dụng triết lý C++20 <T> Template Specialization chuẩn Stockfish
   // ----------------------------------------------------------------------------
    static_assert(MEDIA_TYPE_NB == 7u && TRACK_MODE_NB == 4u, "MediaType/TrackMode contract");
    static_assert(path_reg::EFFECTIVE_STROKE_W == text_reg::STROKE_WIDTH, "Path & Text stroke width share reg 12");
    static_assert(path_reg::EFFECTIVE_FILL_COL == text_reg::COLOR,        "Path & Text fill color share reg 16");
    static_assert(path_reg::EFFECTIVE_STROKE_C == text_reg::STROKE_COLOR, "Path & Text stroke color share reg 17");

    // ----------------------------------------------------------------------------
    // Cấu trúc StyleSegment & StyleEnv (Data-Plane Overwrite Source)
    // targets[type] trực tiếp ghi đè vào activeSlotBlocks[s] qua SIMD128 bitselect.
    // Khi không có style active, targets[type] là Sentinel rỗng (active == 0) -> 0 if!
    // ----------------------------------------------------------------------------
    struct alignas(64) StyleSegment {
        TimePoint startMs = 0;
        TimePoint endMs = 0;
        Key segmentZobristKey = 0ULL;
        u16 activeTypesMask = 0;
        MultiArray<TextBlock, MEDIA_TYPE_NB> targets;
        MultiArray<Mask<u64[TextBlock::kRegBlocks]>, MEDIA_TYPE_NB> importantReg;
        MultiArray<u64, MEDIA_TYPE_NB> bitMask;
        MultiArray<u64, MEDIA_TYPE_NB> importantBits;
    };

    struct alignas(64) StyleEnv {
        TimePoint currentStartMs = -1;
        TimePoint currentEndMs = -1;
        u32 activeSegmentIndex = INVALID_U32;
        u16 activeTypesMask = 0;
        Key styleZobristToken = 0ULL;
        MultiArray<float, MEDIA_TYPE_NB> opacityMul;
        MultiArray<TextBlock, MEDIA_TYPE_NB> targets;
        MultiArray<Mask<u64[TextBlock::kRegBlocks]>, MEDIA_TYPE_NB> importantReg;
        MultiArray<u64, MEDIA_TYPE_NB> bitMask;
        MultiArray<u64, MEDIA_TYPE_NB> importantBits;

        inline void clear() noexcept {
            currentStartMs = -1;
            currentEndMs = -1;
            activeSegmentIndex = INVALID_U32;
            activeTypesMask = 0;
            styleZobristToken = 0ULL;
            for (u32 i = 0; i < MEDIA_TYPE_NB; ++i) {
                opacityMul[i] = 1.0f;
                targets[i].clear();
                targets[i].set_value<text_reg::OPACITY>(1.0f);
                targets[i].set_value<text_reg::LINE_HEIGHT>(1.25f);
                targets[i].set_value<text_reg::FONT_WEIGHT>(400u);
                importantReg[i].clear();
                bitMask[i] = 0ULL;
                importantBits[i] = 0ULL;
            }
        }
    };
    static_assert(alignof(StyleEnv) == 64, "StyleEnv must be 64-byte aligned");

   template <typename Mask = DefaultSlotMask>
   class Position
   {
   public:
       static constexpr usize CAPACITY    = Mask::BITS;
       static constexpr usize BLOCK_COUNT = Mask::BLOCK_COUNT;
       using SlotIdx = std::conditional_t<Mask::kIsDynamic, u16, SlotIdxOf<CAPACITY>>;
       static constexpr u32 kSlotBits = Mask::kIsDynamic ? 16u : kSlotBitsOf<CAPACITY>;
       static constexpr SlotIdx BG_SENTINEL = Mask::kIsDynamic ? static_cast<SlotIdx>(0xFFFFu) : static_cast<SlotIdx>(CAPACITY);
       template <typename T>
       using SlotStorage = std::conditional_t<Mask::kIsDynamic, MultiArray<T[], CAPACITY>, MultiArray<T, CAPACITY>>;
       using RegimeTableT = TemporalRegimeTable<Mask>;

        [[nodiscard]] [[gnu::always_inline]] inline u32 capacity_slots() const noexcept {
            if constexpr (Mask::kIsDynamic) return slotCap_;
            else return static_cast<u32>(CAPACITY);
        }
        [[nodiscard]] [[gnu::always_inline]] inline u32 clamp_slot(u32 slot) const noexcept {
            if constexpr (Mask::kIsDynamic) return slot & (slotCap_ - 1u);
            else return slot & static_cast<u32>(CAPACITY - 1u);
        }
        [[nodiscard]] inline TextBlock make_default_slot_block() const noexcept {
            TextBlock b; // KHONG CO {}: b.clear() zeroes once (eliminates double zero-fill)
            b.clear();
            b.set_value(0, true);
            b.set_value(0, Rect<float>{stageW * 0.5f, stageH * 0.5f, stageW * 0.5f, stageH * 0.5f});
            b.set_value(5, 1.0f);
            b.set_value(6, 1.0f);
            b.set_value(7, 0.5f);
            b.set_value(8, 0.5f);
            b.set_value(9, 32.0f);
            b.set_value(10, 1.25f);
            b.set_value(16, RGBA_OPAQUE_WHITE);
            b.set_value(17, RGBA_OPAQUE_BLACK);
            b.set_value(20, 400u);
            b.template set_value<text_bit::LINE_COUNT_BASE, 8>(1u);
            return b;
        }
        // Enforces Zero-Compare Pre-Populated Spatial Defaults on baseSlotBlocks[s] & activeSlotBlocks[s]:
        // reg[0..3] = canonical AABB {x0, y0, x1, y1}, reg[4] = rotateDeg (visual non-Audio slots).
        inline void sync_slot_block_spatial_defaults(u32 s) noexcept {
            const TimelineItem& it = items[s];
            if (it.type == MediaType::Audio || it.type == MediaType::None) return;
            const Rect<float> aabb{it.baseX, it.baseY, it.baseX + it.baseW, it.baseY + it.baseH};
            const auto apply = [&](TextBlock& blk) noexcept {
                blk.reg[0] = aabb.x0;
                blk.reg[1] = aabb.y0;
                blk.reg[2] = aabb.x1;
                blk.reg[3] = aabb.y1;
                blk.reg[text_reg::ROTATE_DEG] = it.rotateDeg;
            };
            apply(baseSlotBlocks[s]);
            apply(activeSlotBlocks[s]);
        }
        [[gnu::always_inline]] inline void ensure_slot_capacity(u32 needed) noexcept {
            if constexpr (Mask::kIsDynamic) {
                if (needed > slotCap_ || items.capacity() < slotCap_) [[unlikely]] {
                    grow_slot_capacity(needed);
                }
            }
        }
        [[gnu::noinline]] void grow_slot_capacity(u32 needed) noexcept {
            if constexpr (Mask::kIsDynamic) {
                const u32 oldCap = (items.capacity() >= slotCap_) ? slotCap_ : 0u;
                u32 newCap = (oldCap > 0u) ? oldCap : static_cast<u32>(CAPACITY);
                while (newCap < needed) newCap <<= 1u;
                newCap = (newCap + 63u) & ~63u;
                if (newCap > 65536u) newCap = 65536u;
                items.ensure_zeroed(newCap);
                ctrls.ensure_zeroed(newCap);
                zBucketLevels.ensure_zeroed(newCap);
                slotVisibleTiles.ensure_zeroed(newCap);
                slotScissorBoxes.ensure_zeroed(newCap);
                zRankToSlot_.ensure_zeroed(newCap);
                slotToZRank_.ensure_zeroed(newCap);
                slotZLevel_.ensure_zeroed(newCap);
                slotOrderKey_.ensure_zeroed(newCap);
                staticLayout.ensure_zeroed(newCap);
                tracks.ensure_zeroed(newCap);
                slotDefProps.ensure_zeroed(newCap);
                slotKfProps.ensure_zeroed(newCap);
                slotImportantProps.ensure_zeroed(newCap);
                slotImportantReg_.ensure_zeroed(newCap);
                slotImportantBits_.ensure_zeroed(newCap);
                slotAnimPlaneMask_.ensure_zeroed(newCap);
                surfaces_.sync_slots(newCap);
                surfTracks_.sync_slots(newCap);
                bassParams.ensure_zeroed(newCap);
                evalBox4_.ensure_zeroed(newCap);
                evalXform4_.ensure_zeroed(newCap);
                evalMeta_.ensure_zeroed(newCap);
                baseSlotBlocks.ensure_zeroed(newCap);
                activeSlotBlocks.ensure_zeroed(newCap);
                slotHorner.ensure_zeroed(newCap);
                slotHornerKey.ensure_zeroed(newCap);
                slotPoly4.ensure_zeroed(newCap);
                const TextBlock defBlk = make_default_slot_block();
                for (u32 i = oldCap; i < newCap; ++i) {
                    items[i].type = MediaType::None;
                    cn::init(ctrls[i]);
                    staticLayout[i] = Slot{};
                    staticLayout[i].topLevelIndex = static_cast<u16>(i);
                    tracks[i] = Track{};
                    bassParams[i].clear();
                    baseSlotBlocks[i] = defBlk;
                    activeSlotBlocks[i] = defBlk;
                    evalBox4_[i]   = Vec4f{0.0f, 0.0f, 0.0f, 0.0f};
                    evalXform4_[i] = Vec4f{0.0f, 0.0f, 0.0f, 0.0f};
                    evalMeta_[i]   = EvalMeta{0u, 0u, 0u, 0u, 0.0f};
                    zRankToSlot_[i] = static_cast<SlotIdx>(i);
                    slotToZRank_[i] = static_cast<SlotIdx>(i);
                    slotZLevel_[i]  = 0u;
                    slotOrderKey_[i] = 0;
                }
                const u32 newDepth = (newCap + 63u) >> 6;
                zBuckets.reshape(newCap, newDepth);
                zPrefixBelow_.reshape(1u, newDepth);
                zShadowsDirty_ = true;
                slotCap_ = newCap;
            }
        }

        struct alignas(64) Slot {
            Rect<float> aabb{0.0f, 0.0f, 0.0f, 0.0f}; // 0..15
            Key staticZobristKey = 0ULL;              // 16..23
            Key dynamicZobristKey = 0ULL;             // 24..31 (Fused dynamic Zobrist delta key)
            Bitboard tileFootprint = 0ULL;            // 32..39
            Bitboard innerFootprint = 0ULL;           // 40..47
            u32 resolvedResource = 0u;                // 48..51: Pre-baked Zero-Compare resourceId / Text color / Path fill / Bg color
            float resolvedOpacity = 1.0f;             // 52..55: Pre-baked Zero-Compare style opacity multiplier (default 1.0f)
            u16 reserved0 = 0u;                       // 56..57
            u16 rotateFlags = 0u;                     // 58..59
            u16 topLevelIndex = 0u;                   // 60..61: Top-level item index (up to 65,535)
            u8 varyingProps = 0u;                     // 62: 7-bit varying property mask
            TrackMode mode : 3 = TrackMode::Static;   // 63 (bits 0..2): Preclassified runtime motion mode
            u8 isFullyOccluded : 1 = 0u;              // 63 (bit 3)
            u8 isPartiallyOccluded : 1 = 0u;          // 63 (bit 4)
            u8 isGroupChild : 1 = 0u;                 // 63 (bit 5)
        };
        static_assert(sizeof(Slot) == 64, "Slot must be exactly 64 bytes");
        static_assert(alignof(Slot) == 64, "Slot must be 64-byte aligned");

        // Unified Typed Keyframe Arena (stockcut::KfArena in property/block.h)
        using KfArena = stockcut::KfArena;

        static constexpr usize MAX_STYLE_SEGMENTS = 32;
        Sentinel<StyleSegment, MAX_STYLE_SEGMENTS, 0, 1> styleSegments;
        u32 styleSegmentCount = 0;
        StyleEnv activeStyleEnv;

        inline void clear_style_segments() noexcept {
            styleSegmentCount = 0;
            styleSegments[0].startMs = TIME_MAX_SENTINEL_I64;
            styleSegments[0].endMs = TIME_MAX_SENTINEL_I64;
            activeStyleEnv.clear();
            temporalTable.dirty = true;
            invalidate_horizon();
        }

        inline void add_style_segment(
            TimePoint startMs,
            TimePoint endMs,
            const TextBlock* inTargets,
            u16 typesMask,
            Key zobrist,
            const stockcut::Mask<u64[TextBlock::kRegBlocks]>* inImportantReg = nullptr,
            const u64* inBitMask = nullptr,
            const u64* inImportantBits = nullptr
        ) noexcept {
            if (styleSegmentCount >= MAX_STYLE_SEGMENTS) return;
            // Maintain startMs ascending order (preserving tie insertion order) so Sentinel tail stop is exact
            u32 ins = styleSegmentCount;
            while (ins > 0u && styleSegments[ins - 1u].startMs > startMs) {
                styleSegments[ins] = styleSegments[ins - 1u];
                --ins;
            }
            ++styleSegmentCount;
            StyleSegment& seg = styleSegments[ins];
            seg.startMs = startMs;
            seg.endMs = endMs;
            seg.segmentZobristKey = zobrist;
            seg.activeTypesMask = typesMask;
            for (u32 i = 0; i < MEDIA_TYPE_NB; ++i) {
                if (inTargets) seg.targets[i] = inTargets[i];
                else seg.targets[i].clear();
                if (inImportantReg) seg.importantReg[i] = inImportantReg[i];
                else seg.importantReg[i].clear();
                seg.bitMask[i] = inBitMask ? inBitMask[i] : 0ULL;
                seg.importantBits[i] = inImportantBits ? inImportantBits[i] : 0ULL;
            }
            styleSegments[styleSegmentCount].startMs = TIME_MAX_SENTINEL_I64;
            styleSegments[styleSegmentCount].endMs = TIME_MAX_SENTINEL_I64;
            temporalTable.dirty = true;
            invalidate_horizon();
        }

        // Data-Plane Overwrite ("Ghi De"): overwrites activeSlotBlocks[s] from baseSlotBlocks[s] + parent StyleEnv
        // via 0-if SIMD128 bitselect honoring !important locks, then updates hot 64B Slot::resolvedOpacity & resolvedResource.
        // Single contract: sl.resolvedOpacity ALWAYS holds baseOpacity * (opLocked ? 1.0f : activeStyleEnv.opacityMul[typeIdx]).
        template <MediaType Type>
        static void sync_slot_style_T(Position& pos, u32 s) noexcept {
            using Traits = MediaTraits<Type>;
            const TimelineItem& it = pos.items[s];
            Slot& sl = pos.staticLayout[s];
            const TextBlock& parentStyle = pos.activeStyleEnv.targets[Traits::kTypeIdx];
            const u32 slotImpReg = pos.slotImportantReg_[s];
            stockcut::Mask<u64[TextBlock::kRegBlocks]> parentAllow;
            parentAllow.words[0] = ~static_cast<u64>(slotImpReg) | pos.activeStyleEnv.importantReg[Traits::kTypeIdx].words[0];
            if constexpr (TextBlock::kRegBlocks > 1u) {
                for (usize k = 1u; k < TextBlock::kRegBlocks; ++k) {
                    parentAllow.words[k] = ~0ULL;
                }
            }
            const u64 bitAllow = (pos.activeStyleEnv.bitMask[Traits::kTypeIdx] & (~pos.slotImportantBits_[s])) |
                                 (pos.activeStyleEnv.importantBits[Traits::kTypeIdx] & (~pos.slotImportantBits_[s]));
            pos.activeSlotBlocks[s].overwrite_from(pos.baseSlotBlocks[s], parentStyle, parentAllow, bitAllow);
            const float baseOp = pos.baseSlotBlocks[s].reg[text_reg::OPACITY];
            pos.activeSlotBlocks[s].reg[text_reg::OPACITY] = baseOp;
            const bool opLocked = ((slotImpReg & (1u << text_reg::OPACITY)) != 0u) &&
                                  !pos.activeStyleEnv.importantReg[Traits::kTypeIdx].test_bit(text_reg::OPACITY);
            sl.resolvedOpacity = baseOp * (opLocked ? 1.0f : pos.activeStyleEnv.opacityMul[Traits::kTypeIdx]);
            if constexpr (Traits::kIsBackground) {
                const bool bgLocked = (slotImpReg & (1u << text_reg::COLOR)) != 0u &&
                                      !pos.activeStyleEnv.importantReg[Traits::kTypeIdx].test_bit(text_reg::COLOR);
                sl.resolvedResource = (!bgLocked && (it.flags & 128u) == 0u && parentStyle.has_prop(text_reg::COLOR))
                    ? parentStyle.template get_value<u32, text_reg::COLOR>()
                    : it.resourceId;
            } else if constexpr (Traits::kIsText) {
                const bool colLocked = (slotImpReg & (1u << text_reg::COLOR)) != 0u &&
                                       !pos.activeStyleEnv.importantReg[Traits::kTypeIdx].test_bit(text_reg::COLOR);
                const u32 m = 0u - static_cast<u32>(!colLocked && parentStyle.has_prop(text_reg::COLOR));
                const u32 activeCol = pos.activeSlotBlocks[s].template get_value<u32, text_reg::COLOR>();
                const u32 fallbackCol = (it.resourceId != 0u)
                    ? it.resourceId
                    : ((activeCol != 0u) ? activeCol : RGBA_OPAQUE_WHITE);
                sl.resolvedResource = (activeCol & m) | (fallbackCol & ~m);
            } else if constexpr (Traits::kIsPath) {
                sl.resolvedResource = pos.activeSlotBlocks[s].template get_value<u32, path_reg::EFFECTIVE_FILL_COL>();
            } else {
                sl.resolvedResource = it.resourceId;
            }
        }

        inline void sync_slot_resolved_style(u32 s) noexcept {
            visit_media_type(items[s].type, [this, s](auto tag) noexcept {
                sync_slot_style_T<decltype(tag)::value>(*this, s);
            });
        }

        inline void sync_active_slot_blocks() noexcept {
            this->activeRootBlock.overwrite_from(
                this->baseRootBlock, activeStyleEnv.targets[static_cast<u32>(MediaType::Root)]);
            populated_slots().for_each_active([this](u32 s) noexcept {
                sync_slot_resolved_style(s);
            });
        }

        [[nodiscard]] inline u32 find_style_segment(TimePoint nowMs) const noexcept {
            // Sentinel-terminated walk: styleSegments[styleSegmentCount].startMs == TIME_MAX_SENTINEL_I64 (0 bounds check!)
            const StyleSegment* const base = styleSegments.data();
            for (const StyleSegment* p = base; p->startMs <= nowMs; ++p) {
                if (nowMs < p->endMs) return static_cast<u32>(p - base);
            }
            return INVALID_U32;
        }

        [[gnu::noinline]] bool apply_style_segment(u32 foundIdx) noexcept {
            if (foundIdx == activeStyleEnv.activeSegmentIndex) return false;
            activeStyleEnv.activeSegmentIndex = foundIdx;
            if (foundIdx != INVALID_U32) {
                const StyleSegment& seg = styleSegments[foundIdx];
                activeStyleEnv.currentStartMs    = seg.startMs;
                activeStyleEnv.currentEndMs      = seg.endMs;
                activeStyleEnv.styleZobristToken = seg.segmentZobristKey;
                activeStyleEnv.activeTypesMask   = seg.activeTypesMask;
                activeStyleEnv.targets           = seg.targets;
                activeStyleEnv.importantReg      = seg.importantReg;
                activeStyleEnv.bitMask           = seg.bitMask;
                activeStyleEnv.importantBits     = seg.importantBits;
                // Materialize Root -> Background alias ONCE on segment transition (0 runtime alias lookup!)
                if (!activeStyleEnv.targets[static_cast<u32>(MediaType::Root)].has_any_prop()) {
                    activeStyleEnv.targets[static_cast<u32>(MediaType::Root)] =
                        activeStyleEnv.targets[static_cast<u32>(MediaType::Background)];
                }
                for (u32 i = 0u; i < MEDIA_TYPE_NB; ++i) {
                    const TextBlock& tb = activeStyleEnv.targets[i];
                    activeStyleEnv.opacityMul[i] = tb.has_prop(text_reg::OPACITY)
                        ? tb.template get_value<float, text_reg::OPACITY>()
                        : 1.0f;
                }
            } else {
                activeStyleEnv.clear();
            }
            sync_active_slot_blocks();
            evalVisibleBB.clear();
            evalInitializedBB.clear();
            return true;
        }

        inline bool update_style_environment(TimePoint nowMs) noexcept {
            return apply_style_segment(find_style_segment(nowMs));
        }

        inline const StyleEnv& active_style_env() const noexcept {
            return activeStyleEnv;
        }

        inline TextBlock& base_slot_block(u32 slot) noexcept {
            assert(slot < capacity_slots());
            return this->baseSlotBlocks[slot];
        }
        inline const TextBlock& base_slot_block(u32 slot) const noexcept {
            assert(slot < capacity_slots());
            return this->baseSlotBlocks[slot];
        }
        inline TextBlock& slot_block(u32 slot) noexcept {
            assert(slot < capacity_slots());
            return this->activeSlotBlocks[slot];
        }
        inline const TextBlock& slot_block(u32 slot) const noexcept {
            assert(slot < capacity_slots());
            return this->activeSlotBlocks[slot];
        }

        // Lazy Sparse Surface Pool + Flat Contiguous Mask Slab (0 B when unused!)
        [[nodiscard]] [[gnu::always_inline]] inline bool has_surface(u32 slot) const noexcept {
            return surfaces_.has(clamp_slot(slot));
        }
        [[nodiscard]] [[gnu::always_inline]] inline const Surface* find_surface(u32 slot) const noexcept {
            return surfaces_.find(clamp_slot(slot));
        }
        [[nodiscard]] inline const Surface& slot_surface(u32 slot) const noexcept {
            static const Surface kDefaultEmptySurface = surf::make_default();
            return surfaces_.get(clamp_slot(slot), kDefaultEmptySurface);
        }
        [[nodiscard]] [[gnu::always_inline]] inline surf::Slab& mask_slab() noexcept { return maskSlab_; }
        [[nodiscard]] [[gnu::always_inline]] inline const surf::Slab& mask_slab() const noexcept { return maskSlab_; }
        [[nodiscard]] [[gnu::always_inline]] inline css::Planes<limits::Timeline::MAX_HIER_SLOTS>& planes() noexcept { return planes_; }
        [[nodiscard]] [[gnu::always_inline]] inline const css::Planes<limits::Timeline::MAX_HIER_SLOTS>& planes() const noexcept { return planes_; }
        [[nodiscard]] [[gnu::always_inline]] inline bool has_mask(u32 slot) const noexcept {
            const Surface* sf = surfaces_.find(clamp_slot(slot));
            return sf && sf->template get_value<bool, surf::bit::HAS_MASK, 1>() &&
                   maskSlab_.valid_handle(sf->template get_value<u32, surf::reg::MASK_HANDLE>());
        }
        inline void clear_slot_surface(u32 slot) noexcept {
            const u32 s = clamp_slot(slot);
            surfaces_.erase(s);
            surfTracks_.erase(s);
            surfAnimBB_.clear_bit(s);
            slotAnimPlaneMask_[s] &= static_cast<u8>(~Plane::Style);
        }
        inline void set_slot_surface(u32 slot, const Surface& s) noexcept {
            ensure_slot_capacity(slot + 1u);
            const u32 slIdx = clamp_slot(slot);
            surfaces_.ensure_slot(slIdx, surf::make_default(), 16u) = s;
            if (staticLayout[slIdx].staticZobristKey != 0ULL) {
                staticLayout[slIdx].staticZobristKey = compute_slot_static_zobrist_key(slIdx);
                recompute_slot_static_occlusion(slIdx);
            }
        }
        inline void set_surface_keyframes(
            u32 slot,
            const Keyframe<surf::TrackCodec>* frames,
            u32 count,
            const Surface& baseSurf,
            u8 defaultEasing,
            const stockcut::Mask<u64[Surface::kRegBlocks]>& forceMask = stockcut::Mask<u64[Surface::kRegBlocks]>(0ULL)
        ) noexcept {
            if (!frames || count == 0u) return;
            ensure_slot_capacity(slot + 1u);
            const u32 s = clamp_slot(slot);
            set_slot_surface(s, baseSurf);
            Track& tr = surfTracks_.ensure_slot(s, Track{}, 8u);
            surf::TrackCodec baseM{};
            static_cast<Surface&>(baseM) = baseSurf;
            tr.template bake_from_keyframes<surf::TrackCodec>(
                keyframeArena, frames, count, baseM, defaultEasing, 0u, true, forceMask);
            if (tr.has_any_anim()) {
                surfAnimBB_.set_bit(s);
                slotAnimPlaneMask_[s] |= Plane::Style;
                pureBoxSlotsBB_.clear_bit(s);
            } else {
                surfAnimBB_.clear_bit(s);
            }
            recompute_track_mode(s);
            touch();
        }
        [[gnu::always_inline]] inline void eval_surface_at(u32 slot, i32 relMs) noexcept {
            if (__builtin_expect(!surfAnimBB_.test_bit(slot), 1)) return;
            if (Track* tr = surfTracks_.find(slot)) {
                if (Surface* dst = surfaces_.find(slot)) {
                    bool isRamping = false;
                    tr->eval_direct(keyframeArena, relMs, *dst, &isRamping);
                    if (isRamping) rampingSlotsBB.set_bit(slot);
                }
            }
        }

        template <MediaType Type>
        [[nodiscard]] [[gnu::always_inline]] inline Media<Type>& slot_media(u32 slot) noexcept {
            assert(slot < capacity_slots());
            return reinterpret_cast<Media<Type>&>(this->activeSlotBlocks[slot]);
        }
        template <MediaType Type>
        [[nodiscard]] [[gnu::always_inline]] inline const Media<Type>& slot_media(u32 slot) const noexcept {
            assert(slot < capacity_slots());
            return reinterpret_cast<const Media<Type>&>(this->activeSlotBlocks[slot]);
        }
        template <MediaType Type>
        [[nodiscard]] [[gnu::always_inline]] inline Media<Type>& base_slot_media(u32 slot) noexcept {
            assert(slot < capacity_slots());
            return reinterpret_cast<Media<Type>&>(this->baseSlotBlocks[slot]);
        }
        template <MediaType Type>
        [[nodiscard]] [[gnu::always_inline]] inline const Media<Type>& base_slot_media(u32 slot) const noexcept {
            assert(slot < capacity_slots());
            return reinterpret_cast<const Media<Type>&>(this->baseSlotBlocks[slot]);
        }
        inline const TextBlock* slot_blocks_arena() const noexcept {
            return this->activeSlotBlocks.data();
        }
        inline TextBlock& base_root_block() noexcept {
            return this->baseRootBlock;
        }
        inline const TextBlock& base_root_block() const noexcept {
            return this->baseRootBlock;
        }
        inline TextBlock& root_block() noexcept {
            return this->activeRootBlock;
        }
        [[nodiscard]] inline const Mask& eval_visible_bb() const noexcept {
            return this->evalVisibleBB;
        }
        [[nodiscard]] inline const Mask& eval_custom_pivot_bb() const noexcept {
            return this->evalCustomPivotBB;
        }
        [[nodiscard]] inline const Mask& eval_non_zero_rot_bb() const noexcept {
            return this->evalNonZeroRotBB;
        }
        [[nodiscard]] inline const Mask& eval_dynamic_mode_bb() const noexcept {
            return this->evalDynamicModeBB;
        }
        [[nodiscard]] inline const Mask& pure_box_slots_bb() const noexcept {
            return this->pureBoxSlotsBB_;
        }
        [[nodiscard]] inline u32 text_bg_rgba(u32 slot) const noexcept {
            const u32 s = clamp_slot(slot);
            const u32 rawBg = resolve_text_bg_color(s);
            if ((rawBg >> 24) == 0u) return 0u;
            ColorRGBA bg = ColorRGBA::from_packed(rawBg);
            bg.a *= evalXform4_[s].y;
            return bg.to_packed();
        }
        [[nodiscard]] inline const Mask& drawable_visual_bb() const noexcept {
            return this->drawableVisualBB;
        }
        [[nodiscard]] inline Bitboard static_tile_footprint(u32 slot) const noexcept {
            assert(slot < capacity_slots());
            return this->staticLayout[slot].tileFootprint;
        }
        [[nodiscard]] inline Bitboard slot_visible_tiles(u32 slot) const noexcept {
            assert(slot < capacity_slots());
            ensure_z_shadows();
            return this->slotVisibleTiles[slot];
        }
        [[nodiscard]] inline const Rect<float>& slot_scissor_box(u32 slot) const noexcept {
            assert(slot < capacity_slots());
            ensure_z_shadows();
            return this->slotScissorBoxes[slot];
        }
        [[nodiscard]] inline bool is_slot_fully_occluded(u32 slot) const noexcept {
            assert(slot < capacity_slots());
            ensure_z_shadows();
            return this->staticLayout[slot].isFullyOccluded != 0u;
        }
        [[nodiscard]] inline bool is_slot_partially_occluded(u32 slot) const noexcept {
            assert(slot < capacity_slots());
            ensure_z_shadows();
            return this->staticLayout[slot].isPartiallyOccluded != 0u;
        }
        [[nodiscard]] inline const Mask& static_occluded_slots_bb() const noexcept {
            ensure_z_shadows();
            return this->staticOccludedSlotsBB;
        }
        inline const TextBlock& root_block() const noexcept {
            return this->activeRootBlock;
        }
        inline u32 active_root_color_packed() const noexcept {
            return this->activeRootBlock.template get_value<u32, 4>(16);
        }
        inline ColorRGBA active_root_color() const noexcept {
            return ColorRGBA::from_packed(this->activeRootBlock.template get_value<u32, 4>(16));
        }

        // ====================================================================
        // WARM PATH: ATOMIC IN-PLACE MUTATION API (< 100ns, Zero JSON)
        // ====================================================================
        // WARM PATH: ATOMIC IN-PLACE MUTATION API (< 100ns, Zero JSON)
        // ====================================================================
        inline void mark_slot_dirty(u32 slot, u16 fieldBits = DirtyField::All) noexcept {
            assert(slot < capacity_slots());
            warmDirtySlotsBB.set_bit(slot);
            hasWarmDirty_ = true;
            evalVisibleBB.clear_bit(slot);
            evalInitializedBB.clear_bit(slot);
            slotPoly4[slot].key = 0ULL;
            diffAccumulator.mark_field(slot, fieldBits);
            if (st != &rootState_) {
                st->dirtyBB.set_bit(slot);
                st->stateFlags |= STATE_FLAG_HAS_DIRTY;
                if (fieldBits & DirtyField::Transform) st->dirtyTransformBB.set_bit(slot);
                if (fieldBits & DirtyField::Opacity)   st->dirtyOpacityBB.set_bit(slot);
                if (fieldBits & (DirtyField::Resource | DirtyField::TextLayout | DirtyField::Uniforms | DirtyField::Visibility))
                    st->dirtyContentBB.set_bit(slot);
            }
            ++epoch;
            invalidate_horizon();
        }

        inline void mutate_slot_reg_f32(u32 slot, u32 regIdx, float val) noexcept {
            assert(slot < capacity_slots());
            baseSlotBlocks[slot].set_value(regIdx, val);
            activeSlotBlocks[slot].set_value(regIdx, val);

            TimelineItem& it = items[slot];
            static constexpr MultiArray<float TimelineItem::*, 5> kRegFieldLut = {{
                &TimelineItem::baseX, &TimelineItem::baseY, &TimelineItem::baseW, &TimelineItem::baseH, &TimelineItem::rotateDeg
            }};
            static constexpr MultiArray<u16, 8> kRegDirtyLut = {{
                DirtyField::TransformAABB, DirtyField::TransformAABB,
                DirtyField::TransformAABB, DirtyField::TransformAABB,
                DirtyField::TransformRot,  DirtyField::All,
                DirtyField::Opacity,       DirtyField::All
            }};
            if (regIdx < 5u) it.*kRegFieldLut[regIdx] = val;
            const u16 dirtyField = kRegDirtyLut[(regIdx < 7u) ? regIdx : 7u];
            if (regIdx >= 4u) {
                pureBoxSlotsBB_.clear_bit(slot);
                ++topologyEpoch;
            }
            if (regIdx <= 3) {
                const Rect<float> aabb{it.baseX, it.baseY, it.baseX + it.baseW, it.baseY + it.baseH};
                staticLayout[slot].aabb = aabb;
                evalBox4_[slot] = Vec4f{aabb.x0, aabb.y0, aabb.x1, aabb.y1};
                if (it.type != MediaType::Audio && it.type != MediaType::None) {
                    baseSlotBlocks[slot].reg[0] = aabb.x0;
                    baseSlotBlocks[slot].reg[1] = aabb.y0;
                    baseSlotBlocks[slot].reg[2] = aabb.x1;
                    baseSlotBlocks[slot].reg[3] = aabb.y1;
                    activeSlotBlocks[slot].reg[0] = aabb.x0;
                    activeSlotBlocks[slot].reg[1] = aabb.y0;
                    activeSlotBlocks[slot].reg[2] = aabb.x1;
                    activeSlotBlocks[slot].reg[3] = aabb.y1;
                }
            }
            if (regIdx == 4) {
                evalXform4_[slot].x = val;
                evalNonZeroRotBB.set_bit(slot, val != 0.0f);
                staticLayout[slot].rotateFlags = static_cast<u16>(fast_fmod360(val));
            } else if (regIdx == 6) {
                sync_slot_resolved_style(slot);
                evalXform4_[slot].y = staticLayout[slot].resolvedOpacity;
            }
            staticLayout[slot].staticZobristKey = compute_slot_static_zobrist_key(slot);
            recompute_slot_static_occlusion(slot);
            mark_slot_dirty(slot, dirtyField);
        }

        inline void mutate_slot_reg_u32(u32 slot, u32 regIdx, u32 val) noexcept {
            assert(slot < capacity_slots());
            baseSlotBlocks[slot].set_value(regIdx, val);
            activeSlotBlocks[slot].set_value(regIdx, val);
            if (regIdx == 16) {
                evalMeta_[slot].resourceId = val;
            }
            sync_slot_resolved_style(slot);
            const u16 dirtyField = (regIdx == 16 || regIdx == 17) ? DirtyField::Resource : DirtyField::All;
            mark_slot_dirty(slot, dirtyField);
        }

        inline void mutate_slot_bit(u32 slot, u32 bitIdx, u32 val) noexcept {
            assert(slot < capacity_slots());
            baseSlotBlocks[slot].set_value(bitIdx, val != 0);
            activeSlotBlocks[slot].set_value(bitIdx, val != 0);
            if (bitIdx == 0) {
                if (val == 0) items[slot].flags |= 1u;
                else items[slot].flags &= ~1u;
            }
            sync_slot_resolved_style(slot);
            mark_slot_dirty(slot, DirtyField::All);
        }

        [[nodiscard]] inline float get_slot_reg_f32(u32 slot, u32 regIdx) const noexcept {
            assert(slot < capacity_slots());
            return activeSlotBlocks[slot].template get_value<float, 4>(regIdx);
        }

        [[nodiscard]] inline u32 get_slot_reg_u32(u32 slot, u32 regIdx) const noexcept {
            assert(slot < capacity_slots());
            return activeSlotBlocks[slot].template get_value<u32, 4>(regIdx);
        }

        [[nodiscard]] inline bool get_slot_bit(u32 slot, u32 bitIdx) const noexcept {
            assert(slot < capacity_slots());
            return activeSlotBlocks[slot].template get_value<bool, 1>(bitIdx);
        }

        [[nodiscard]] inline bool has_warm_dirty(u32 slot) const noexcept {
            assert(slot < capacity_slots());
            return warmDirtySlotsBB.test_bit(slot);
        }

        [[nodiscard]] inline const Mask& warm_dirty_mask() const noexcept {
            return warmDirtySlotsBB;
        }

       // Initializes fixed arrays and bitboards for a fresh, allocation-free timeline instance.
       Position()
           : st(&rootState_), currentTimeMs(0), projectDurationMs(0),
             stageW(DEFAULT_STAGE_WIDTH_F32), stageH(DEFAULT_STAGE_HEIGHT_F32)
       {
           clear();
       }
        // Clears all configured items, cached geometry, and type/tier/mode indexes in-place.
       void clear()
       {
            clear_style_segments();
            keyframeArena.reset_cursor();
            ensure_slot_capacity(static_cast<u32>(CAPACITY));
            const u32 capSlots = capacity_slots();
            const u32 maskDepth = (capSlots + 63u) >> 6;
            zBuckets.reshape(capSlots, maskDepth);
            zBuckets.clear_all();
            zPrefixBelow_.reshape(1u, maskDepth);
            zPrefixBelow_.clear_all();
            zShadowsDirty_ = false;
           topLevelCount = 0;
           const TextBlock defaultSlotBlock = make_default_slot_block();
           for (u32 i = 0; i < capSlots; ++i)
           {
               items[i].uid = 0;
               items[i].type = MediaType::None;
               items[i].tier = 0;
               items[i].baseX = 0.0f;
               items[i].baseY = 0.0f;
               items[i].baseW = 0.0f;
               items[i].baseH = 0.0f;
               cn::init(ctrls[i]);
               staticLayout[i] = Slot{};
               staticLayout[i].topLevelIndex = static_cast<u16>(i);
               tracks[i] = Track{};
               slotDefProps[i].clear();
               slotKfProps[i].clear();
               slotImportantProps[i].clear();
               slotImportantReg_[i] = 0u;
               slotImportantBits_[i] = 0ULL;
               slotAnimPlaneMask_[i] = 0u;
               bassParams[i].clear();
               baseSlotBlocks[i] = defaultSlotBlock;
               activeSlotBlocks[i] = defaultSlotBlock;
               evalBox4_[i]   = Vec4f{0.0f, 0.0f, 0.0f, 0.0f};
               evalXform4_[i] = Vec4f{0.0f, 0.0f, 0.0f, 0.0f};
               evalMeta_[i]   = EvalMeta{0u, 0u, 0u, 0u, 0.0f};
               slotVisibleTiles[i] = 0ULL;
               slotScissorBoxes[i] = Rect<float>{};
               zRankToSlot_[i] = static_cast<SlotIdx>(i);
               slotToZRank_[i] = static_cast<SlotIdx>(i);
               slotZLevel_[i]  = 0u;
               slotOrderKey_[i] = 0;
           }
           explicitOrderKeyBB_.clear();
           nonOccluderSlotsBB_.clear();
            surfaces_.clear();
            surfTracks_.clear();
            surfAnimBB_.clear();
            maskSlab_.clear();
            planes_.reset();
            paths_.reset();
            units_.clear();
            specs_.clear();
            flows_.clear();
            steps_.clear();
            fxArena_.clear();
            bassHits_.clear();
            scopes_.clear();
           zRankCount_ = 0;
           baseBgInsertRank_ = 0;
           staticFullscreenBlockersBB.clear();
           staticOccludedSlotsBB.clear();
           baseRootBlock.clear();
           baseRootBlock.set_value(0, true);
           baseRootBlock.set_value(0, Vec4f{0.0f, 0.0f, stageW, stageH});
           baseRootBlock.set_value(5, 1.0f);
           baseRootBlock.set_value(6, 1.0f);
           baseRootBlock.set_value(7, 0.5f);
           baseRootBlock.set_value(8, 0.5f);
           baseRootBlock.set_value(9, 32.0f);
           baseRootBlock.set_value(10, 1.25f);
           baseRootBlock.set_value(16, RGBA_OPAQUE_BLACK);
           baseRootBlock.set_value(17, RGBA_OPAQUE_BLACK);
           baseRootBlock.set_value(20, 400u);
           activeRootBlock = baseRootBlock;
           byTypeBB.clear();
           presentTypesMask = 0;
           byTierBB.clear();
           byModeBB.clear();
           byNatureBB.clear();
           byDynamicAxisBB.clear();
           visualSlotsBB.clear();
           drawableVisualBB.clear();
           textSlotsBB.clear();
           continuousDynBB.clear();
           runningDynamicZobrist = 0ULL;
           prevChunkKfActiveBB.clear();
           rampingSlotsBB.clear();
           evalVisibleBB.clear();
           evalInitializedBB.clear();
           evalCustomPivotBB.clear();
           evalNonZeroRotBB.clear();
           evalDynamicModeBB.clear();
           pureBoxSlotsBB_.clear();
           staticOffscreenBB.clear();
           bassActiveBB_.clear();
           hookedSlotsBB.clear();
           timeHookBB.clear();
           audioHookBB.clear();
           cn::init(rootCtrl_);
           cn::set_kind(rootCtrl_, Kind::Panel);
           cn::set_type_id(rootCtrl_, CtrlReg::get().builtin(Kind::Panel));
           rootCtrl_.set_value<cn_b::PANEL, 1>(true);
           hasAnyBass_ = false;
           zBucketCount = 0;
           rootState_ = StateInfo<Mask>{};
           rootState_.timeMs = TIME_MIN_SENTINEL_I64;
           st = &rootState_;
           historyCursor_ = 0u;
           historyDepth_ = 0u;
           currentTimeMs = -1;
           projectDurationMs = 0;
           temporalTable.reset_to_empty();
           lastRegimeId_ = 0u;
           invalidate_horizon();
           warmDirtySlotsBB.clear();
           hasWarmDirty_ = false;
           zBucketsDirty_ = false;
           batchDirty_ = false;
           diffAccumulator.clear();
           ++epoch;
           ++topologyEpoch;
           rebuild_dynamic_caches();
       }
        // Updates canonical stage size and recomputes geometry for the already-configured slots.
       inline void set_stage_dimensions(float w, float h)
       {
           stageW = (w > 0.0f) ? w : DEFAULT_STAGE_WIDTH_F32;
           stageH = (h > 0.0f) ? h : DEFAULT_STAGE_HEIGHT_F32;
           for (Mask occ = populated_slots(); occ;)
           {
               recompute_track_mode(occ.pop_lsb());
           }
           zShadowsDirty_ = true;
           touch();
       }
       // Returns the canonical stage width used by geometry and display-list generation.
       inline float stage_w() const { return stageW; }
       // Returns the canonical stage height used by geometry and display-list generation.
       inline float stage_h() const { return stageH; }
        template <MediaType Type>
        static void init_slot_type_T(Position& pos, u32 slot) noexcept {
            using Traits = MediaTraits<Type>;
            const TimelineItem& item = pos.items[slot];
            if constexpr (Traits::kIsPath) {
                if (!pos.baseSlotBlocks[slot].template get_value<bool>(path_bit::HAS_FILL)) {
                    pos.baseSlotBlocks[slot].template set_value<path_reg::EFFECTIVE_FILL_COL>(0u);
                    pos.activeSlotBlocks[slot].template set_value<path_reg::EFFECTIVE_FILL_COL>(0u);
                }
                if (!pos.baseSlotBlocks[slot].template get_value<bool>(path_bit::HAS_STROKE)) {
                    pos.baseSlotBlocks[slot].template set_value<path_reg::EFFECTIVE_STROKE_C>(0u);
                    pos.baseSlotBlocks[slot].template set_value<path_reg::EFFECTIVE_STROKE_W>(0.0f);
                    pos.activeSlotBlocks[slot].template set_value<path_reg::EFFECTIVE_STROKE_C>(0u);
                    pos.activeSlotBlocks[slot].template set_value<path_reg::EFFECTIVE_STROKE_W>(0.0f);
                }
            }
            pos.staticLayout[slot].reserved0 = 0u;
            pos.staticLayout[slot].rotateFlags = static_cast<u16>(fast_fmod360(item.rotateDeg));
            if (pos.items[slot].tier >= MEDIA_TIER_NB) {
                pos.items[slot].tier = 0; // khong bao gio roi khoi bitboard
            }
            pos.byTypeBB[ALL_ITEMS].set_bit(slot);
            pos.byTypeBB[Traits::kTypeIdx].set_bit(slot);
            pos.presentTypesMask |= static_cast<u16>(1u << Traits::kTypeIdx);
            if constexpr (Type != MediaType::Audio && Type != MediaType::None) {
                pos.visualSlotsBB.set_bit(slot);
            }
            if constexpr (Traits::kIsText) {
                pos.textSlotsBB.set_bit(slot);
            }
            if constexpr (Traits::kIsContinuous) {
                pos.continuousDynBB.set_bit(slot);
            }
            const u32 tierIdx = static_cast<u32>(pos.items[slot].tier);
            assert(tierIdx < MEDIA_TIER_NB);
            pos.byTierBB[tierIdx].set_bit(slot);
        }

        template <bool HasInitialBlock>
        inline void put_item_impl(u32 slot, const TimelineItem &item, const TextBlock *initialBlock)
        {
            ensure_slot_capacity(slot + 1u);
            if (byTypeBB[ALL_ITEMS].test_bit(slot))
                remove_item(slot);
            evalVisibleBB.clear_bit(slot);
            evalInitializedBB.clear_bit(slot);
            items[slot] = item;
            {
                CtrlNode& cnNode = ctrls[slot];
                const Kind ck = ctrl_kind(item.type);
                cn::set_kind(cnNode, ck);
                cn::set_uid(cnNode, item.uid);
                if (cn::type_id(cnNode) == 0u) {
                    const u16 bid = CtrlReg::get().builtin(ck);
                    cn::set_type_id(cnNode, bid);
                    if (const CtrlDef* cd = CtrlReg::get().def(bid)) {
                        cn::set_hooks(cnNode, cd->hooks());
                        cn::set_deps(cnNode, cd->deps());
                        hookedSlotsBB.set_bit(slot, cd->hooks() != 0u);
                        timeHookBB.set_bit(slot, (cd->deps() & DEP_TIME) != 0u);
                        audioHookBB.set_bit(slot, (cd->deps() & DEP_AUDIO) != 0u);
                    }
                }
            }
            if constexpr (HasInitialBlock) {
                baseSlotBlocks[slot] = *initialBlock;
                activeSlotBlocks[slot] = *initialBlock;
            } else {
                sync_slot_block_spatial_defaults(slot);
            }
            visit_media_type(item.type, [this, slot](auto tag) noexcept {
                init_slot_type_T<decltype(tag)::value>(*this, slot);
            });
            recompute_track_mode(slot);
            insert_z_order_slot(slot);
            zShadowsDirty_ = true;
            recompute_slot_static_occlusion(slot);
            touch();
        }
        // Stores one normalized item and updates its fixed bitboard memberships.
        inline void put_item(u32 slot, const TimelineItem &item)
        {
            put_item_impl<false>(slot, item, nullptr);
        }
        inline void put_item(u32 slot, const TimelineItem &item, const TextBlock &initialBlock)
        {
            put_item_impl<true>(slot, item, &initialBlock);
        }
        // Removes one slot and clears its media, tier, mode, text, and bass state.
       inline void remove_item(u32 slot)
       {
           const u32 s = clamp_slot(slot);
           remove_z_order_slot(slot);
           explicitOrderKeyBB_.clear_bit(slot);
           slotOrderKey_[s] = 0;
           visualSlotsBB.clear_bit(slot);
           drawableVisualBB.clear_bit(slot);
           textSlotsBB.clear_bit(slot);
           continuousDynBB.clear_bit(slot);
           const u32 typeIdx = static_cast<u32>(items[slot].type);
           assert(typeIdx < MEDIA_TYPE_NB);
           byTypeBB[typeIdx].clear_bit(slot);
           if (byTypeBB[typeIdx].empty())
           {
               presentTypesMask &= static_cast<u16>(~(1u << typeIdx));
           }
           byTypeBB[ALL_ITEMS].clear_bit(slot);
           const u32 tierIdx = static_cast<u32>(items[slot].tier);
           assert(tierIdx < MEDIA_TIER_NB);
           byTierBB[tierIdx].clear_bit(slot);
           for (u32 m = 0; m < TRACK_MODE_NB; ++m)
           {
               byModeBB[m].clear_bit(slot);
           }
           for (u32 n = 0; n < DYNAMIC_NATURE_NB; ++n)
           {
               byNatureBB[n].clear_bit(slot);
           }
           for (u32 a = 0; a < DYNAMIC_AXIS_NB; ++a)
           {
               byDynamicAxisBB[a].clear_bit(slot);
           }
           items[slot].type = MediaType::None;
           items[slot].uid = 0;
           evalVisibleBB.clear_bit(slot);
           evalInitializedBB.clear_bit(slot);
           evalCustomPivotBB.clear_bit(slot);
           evalNonZeroRotBB.clear_bit(slot);
           evalDynamicModeBB.clear_bit(slot);
           staticLayout[slot] = Slot{};
           staticLayout[slot].topLevelIndex = static_cast<u16>(s);
           evalBox4_[slot]   = Vec4f{0.0f, 0.0f, 0.0f, 0.0f};
           evalXform4_[slot] = Vec4f{0.0f, 0.0f, 0.0f, 0.0f};
           evalMeta_[slot]   = EvalMeta{0u, 0u, 0u, 0u, 0.0f};
           tracks[slot] = Track{};
           slotDefProps[slot].clear();
           slotKfProps[slot].clear();
           slotImportantProps[slot].clear();
           slotImportantReg_[slot] = 0u;
           slotImportantBits_[slot] = 0ULL;
           slotAnimPlaneMask_[slot] = 0u;
           surfaces_.erase(slot);
           surfTracks_.erase(slot);
           surfAnimBB_.clear_bit(slot);
           {
               const TextBlock defBlk = make_default_slot_block();
               baseSlotBlocks[slot] = defBlk;
               activeSlotBlocks[slot] = defBlk;
           }
           unlink_child(slot);
           cn::init(ctrls[slot]);
           hookedSlotsBB.clear_bit(slot);
           timeHookBB.clear_bit(slot);
           audioHookBB.clear_bit(slot);
           paths_.clear_slot(slot);
           units_.clear_slot(slot);
           specs_.clear_slot(slot);
           bassParams[slot].clear();
           bassActiveBB_.clear_bit(slot);
           hasAnyBass_ = bassActiveBB_.any();
           zShadowsDirty_ = true;
           touch();
       }
       // ---------------------------------------------------------------------
       // CORE CONTROL FRAMEWORK API (VisualTree + .effects[] + Lifecycle Hooks)
       // ---------------------------------------------------------------------
       [[nodiscard]] inline CtrlNode& ctrl(u32 slot) noexcept {
           ensure_slot_capacity(slot + 1u);
           return ctrls[clamp_slot(slot)];
       }
       [[nodiscard]] inline const CtrlNode& ctrl(u32 slot) const noexcept {
           return ctrls[clamp_slot(slot)];
       }
       [[nodiscard]] inline CtrlNode& root_ctrl() noexcept { return rootCtrl_; }
       [[nodiscard]] inline const CtrlNode& root_ctrl() const noexcept { return rootCtrl_; }

       inline void set_ctrl_type(u32 slot, u16 typeId) noexcept {
           ensure_slot_capacity(slot + 1u);
           const u32 s = clamp_slot(slot);
           CtrlNode& n = ctrls[s];
           cn::set_type_id(n, typeId);
           u32 hks = 0u, deps = 0u;
           if (const CtrlDef* cd = CtrlReg::get().def(typeId)) {
               hks  = cd->hooks();
               deps = cd->deps();
               if (cd->kind() != Kind::None) cn::set_kind(n, cd->kind());
           }
           cn::set_hooks(n, hks);
           cn::set_deps(n, deps);
           hookedSlotsBB.set_bit(s, hks != 0u);
           timeHookBB.set_bit(s, (deps & DEP_TIME) != 0u);
           audioHookBB.set_bit(s, (deps & DEP_AUDIO) != 0u);
           if (items[s].type != MediaType::None) {
               recompute_track_mode(s);
           }
           touch();
       }
       [[nodiscard]] inline u16 ctrl_type(u32 slot) const noexcept {
           return cn::type_id(ctrls[clamp_slot(slot)]);
       }

       inline void unlink_child(u32 childSlot) noexcept {
           const u32 c = clamp_slot(childSlot);
           CtrlNode& ch = ctrls[c];
           const u16 pSlot = cn::parent(ch);
           if (pSlot == INVALID_U16) return;
           CtrlNode& par = (pSlot == ROOT_SLOT_SENTINEL) ? rootCtrl_ : ctrls[clamp_slot(pSlot)];
           u16 cur = cn::first(par);
           u16 prev = INVALID_U16;
           u32 guard = 0u;
           const u32 cap = capacity_slots();
           while (cur != INVALID_U16 && cur < cap && guard < cap) {
               const u16 nxt = cn::next(ctrls[cur]);
               if (cur == static_cast<u16>(c)) {
                   if (prev == INVALID_U16) cn::set_first(par, nxt);
                   else cn::set_next(ctrls[prev], nxt);
                   if (cn::last(par) == static_cast<u16>(c)) cn::set_last(par, prev);
                   break;
               }
               prev = cur;
               cur = nxt;
               ++guard;
           }
           cn::set_parent(ch, INVALID_U16);
           cn::set_next(ch, INVALID_U16);
       }

       inline void link_child(u32 parentSlot, u32 childSlot, void* addArg = nullptr) noexcept {
           ensure_slot_capacity(childSlot + 1u);
           if (parentSlot != ROOT_SLOT_SENTINEL) ensure_slot_capacity(parentSlot + 1u);
           const u32 c = clamp_slot(childSlot);
           if (parentSlot == c) return;
           unlink_child(c);
           CtrlNode& par = (parentSlot == ROOT_SLOT_SENTINEL) ? rootCtrl_ : ctrls[clamp_slot(parentSlot)];
           CtrlNode& ch  = ctrls[c];
           cn::set_parent(ch, static_cast<u16>(parentSlot));
           cn::set_next(ch, INVALID_U16);
           const u16 tail = cn::last(par);
           if (tail == INVALID_U16) {
               cn::set_first(par, static_cast<u16>(c));
               cn::set_last(par, static_cast<u16>(c));
           } else {
               cn::set_next(ctrls[tail], static_cast<u16>(c));
               cn::set_last(par, static_cast<u16>(c));
           }
           if (parentSlot != ROOT_SLOT_SENTINEL && cn::has_hook(par, HK_ADD)) {
               fire_hook(parentSlot, HK_ADD, static_cast<double>(currentTimeMs), addArg, c);
           }
       }

       template <typename Fn>
       inline void for_each_child(u32 parentSlot, Fn&& fn) const noexcept {
           const CtrlNode& par = (parentSlot == ROOT_SLOT_SENTINEL) ? rootCtrl_ : ctrls[clamp_slot(parentSlot)];
           u16 cur = cn::first(par);
           u32 idx = 0u;
           const u32 cap = capacity_slots();
           while (cur != INVALID_U16 && cur < cap && idx < cap) {
               const u16 nxt = cn::next(ctrls[cur]);
               fn(idx, cur);
               cur = nxt;
               ++idx;
           }
       }

       [[nodiscard]] [[gnu::always_inline]] inline Specs& specs() noexcept { return specs_; }
       [[nodiscard]] [[gnu::always_inline]] inline const Specs& specs() const noexcept { return specs_; }
       [[nodiscard]] [[gnu::always_inline]] inline unit::Arena& units() noexcept { return units_; }
       [[nodiscard]] [[gnu::always_inline]] inline const unit::Arena& units() const noexcept { return units_; }
       [[nodiscard]] [[gnu::always_inline]] inline txt::FlowArena& flows() noexcept { return flows_; }
       [[nodiscard]] [[gnu::always_inline]] inline const txt::FlowArena& flows() const noexcept { return flows_; }
       [[nodiscard]] [[gnu::always_inline]] inline txt::StepArena& steps() noexcept { return steps_; }
       [[nodiscard]] [[gnu::always_inline]] inline const txt::StepArena& steps() const noexcept { return steps_; }
       [[nodiscard]] [[gnu::always_inline]] inline effect_catalog::FxArena& fx_arena() noexcept { return fxArena_; }
       [[nodiscard]] [[gnu::always_inline]] inline const effect_catalog::FxArena& fx_arena() const noexcept { return fxArena_; }
       [[nodiscard]] [[gnu::always_inline]] inline BassHitArena& bass_hits() noexcept { return bassHits_; }
       [[nodiscard]] [[gnu::always_inline]] inline const BassHitArena& bass_hits() const noexcept { return bassHits_; }
       [[nodiscard]] [[gnu::always_inline]] inline AudioMap& music_script() noexcept { return musicScript_; }
       [[nodiscard]] [[gnu::always_inline]] inline const AudioMap& music_script() const noexcept { return musicScript_; }
       [[nodiscard]] [[gnu::always_inline]] inline timeline::ScopeArena<Mask>& scopes() noexcept { return scopes_; }
       [[nodiscard]] [[gnu::always_inline]] inline const timeline::ScopeArena<Mask>& scopes() const noexcept { return scopes_; }
       [[nodiscard]] [[gnu::always_inline]] inline path::PathArena& paths() noexcept { return paths_; }
       [[nodiscard]] [[gnu::always_inline]] inline const path::PathArena& paths() const noexcept { return paths_; }

       inline bool solve_flow(u32 slot, double nowMs, float scaleX, float bass = 0.0f) noexcept {
           return flows_.solve_flow(slot, nowMs, scaleX, slot_block(slot), units_, specs_, fxArena_, bass);
       }
       inline bool eval_units_to_glyph_dyn(
           u32 slot, double nowMs, double startMs, double durMs, float bass,
           float itemX, float itemY, float itemW, float itemH
       ) noexcept {
           return flows_.eval_units_to_glyph_dyn(
               slot, nowMs, startMs, durMs, bass, itemX, itemY, itemW, itemH, units_, fxArena_, &musicScript_);
       }

       [[nodiscard]] inline effect_catalog::FxList effects(u32 slot) noexcept {
           ensure_slot_capacity(slot + 1u);
           const u32 s = clamp_slot(slot);
           return effect_catalog::FxList{ &fxArena_, &ctrls[s], static_cast<u16>(s) };
       }
       [[nodiscard]] inline effect_catalog::FxList stage_effects() noexcept {
           return effect_catalog::FxList{ &fxArena_, &rootCtrl_, INVALID_U16 };
       }

       inline bool fire_hook(u32 slot, Hook hk, double nowMs = 0.0, void* arg = nullptr, u32 sub = 0u) noexcept {
           const bool isRoot = (slot == ROOT_SLOT_SENTINEL);
           const CtrlNode& n = isRoot ? rootCtrl_ : ctrls[clamp_slot(slot)];
           if (!cn::has_hook(n, hk)) return false;
           HookCtx ctx{};
           ctx.pos   = this;
           ctx.fx    = &fxArena_;
           ctx.specs = &specs_;
           ctx.audio = &musicScript_;
           ctx.blk   = isRoot ? static_cast<void*>(&activeRootBlock) : static_cast<void*>(&activeSlotBlocks[clamp_slot(slot)]);
           ctx.arg   = arg;
           ctx.t     = nowMs;
           ctx.lt    = isRoot ? nowMs : (nowMs - static_cast<double>(items[clamp_slot(slot)].startMs));
           ctx.bass  = (musicScript_.totalSamples > 0u)
               ? musicScript_.sample_level(nowMs >= 0.0 ? nowMs : 0.0)
               : 0.0f;
           ctx.slot  = slot;
           ctx.sub   = sub;
           ctx.bits  = 0u;
           CtrlReg::get().call(cn::type_id(n), hk, ctx);
           return (ctx.bits & 1u) == 0u;
       }

       inline void activate_hooks(u32 slot, u32 extraDepMask) noexcept {
           ensure_slot_capacity(slot + 1u);
           const u32 s = clamp_slot(slot);
           CtrlNode& n = ctrls[s];
           const u32 deps = cn::deps(n) | (extraDepMask & 0x3Fu);
           cn::set_deps(n, deps);
           hookedSlotsBB.set_bit(s, true);
           if (deps & DEP_TIME)  timeHookBB.set_bit(s, true);
           if (deps & DEP_AUDIO) audioHookBB.set_bit(s, true);
           if (items[s].type != MediaType::None) {
               recompute_track_mode(s);
           }
           touch();
       }

       // Universal OnEmit -> OnAdd(Unit&) driver for Image/Video GridNxM, Path, & custom Controls
       inline u32 emit_units(u32 slot) noexcept {
           const u32 s = clamp_slot(slot);
           CtrlNode& n = ctrls[s];
           auto& ua = units_;
           if (cn::has_hook(n, HK_EMIT)) {
               fire_hook(s, HK_EMIT, static_cast<double>(items[s].startMs), &ua);
               if (ua.has(s)) {
                   cn::set_units(n, true);
                   return ua.slot(s)->count;
               }
           }
           // Text units (slot-level OR per-span autonomous split) are emitted after HarfBuzz shaping
           if (items[s].type == MediaType::Text) {
               const auto* fs = flows_.get_slot(s);
               if (!ua.has_rules(s) && !(fs && fs->hasSpanUnits != 0u)) return 0u;
               const u32 cnt = flows_.emit_units(s, units_, specs_, fxArena_, cn::type_id(n), this);
               if (cnt > 0u) cn::set_units(n, true);
               return cnt;
           }
           if (!ua.has_rules(s)) return 0u;
           const unit::Slot* sd0 = ua.slot(s);
           if (!sd0) return 0u;

           // Image / Video GridNxM tiling or Whole-item Unit emission
           const u32 gx = (sd0->split == 4u && sd0->gridX > 0u) ? sd0->gridX : 1u;
           const u32 gy = (sd0->split == 4u && sd0->gridY > 0u) ? sd0->gridY : 1u;
           const u32 total = gx * gy;
           if (!ua.begin_emit(s, total)) return 0u;

           unit::Slot* sd = ua.slot_mut(s);
           const unit::Rule* rules = (sd && sd->ruleCount > 0u) ? ua.rules(sd->ruleBegin) : nullptr;
           const u32 ruleCnt       = sd ? sd->ruleCount : 0u;
           const auto& engine      = vm::VM::get();
           const float bw          = max(1.0f, items[s].baseW);
           const float bh          = max(1.0f, items[s].baseH);
           const float invX        = 1.0f / static_cast<float>(gx);
           const float invY        = 1.0f / static_cast<float>(gy);
           const u8 ukind          = (items[s].type == MediaType::Video) ? 2u
                                   : (items[s].type == MediaType::Path)  ? 3u : 1u;
           float maxSettle         = 0.0f;

           u32 idx = 0u;
           for (u32 ry = 0u; ry < gy; ++ry) {
               for (u32 rx = 0u; rx < gx; ++rx, ++idx) {
                   const float u0 = static_cast<float>(rx) * invX;
                   const float v0 = static_cast<float>(ry) * invY;
                   const float u1 = static_cast<float>(rx + 1u) * invX;
                   const float v1 = static_cast<float>(ry + 1u) * invY;
                   const float cx = (u0 + u1) * 0.5f * bw;
                   const float cy = (v0 + v1) * 0.5f * bh;
                   const u32 sh   = murmur3_fmix32((s + 1u) * 73856093u ^ (idx + 1u) * 19349663u);
                   const float seed = static_cast<float>(sh & 0x00FFFFFFu) * (1.0f / 16777216.0f);

                   Unit u;
                   un::init(u, ukind, static_cast<u16>(s));
                   un::set_slice(u, static_cast<u16>(idx), static_cast<u16>(idx + 1u));
                   un::set_uv(u, u0, v0, u1, v1);
                   const float sMs = static_cast<float>(idx) * (sd ? sd->staggerMs : 0.0f);
                   un::set_timing(u, sMs, sMs + (sd ? sd->durMs : 0.0f));

                   for (u32 r = 0u; r < ruleCnt; ++r) {
                       const unit::Rule& rule = rules[r];
                       if (!engine.pred(rule.whenTape, idx, total, ry, cx, cy, seed)) continue;
                       if (rule.flags & 1u) {
                           const float rs = static_cast<float>(idx) * rule.staggerMs;
                           un::set_timing(u, rs, rs + rule.durMs);
                       }
                       if (rule.cpuTape != 0u) un::set_tape(u, rule.cpuTape);
                       if (rule.gpuSchema != 0u) un::set_schema(u, rule.gpuSchema);
                       if (rule.fxSlot != INVALID_U16) {
                           un::set_fx_head(u, rule.fxSlot);
                           un::set_fx_cnt(u, static_cast<u8>(min<u32>(255u, un::fx_cnt(u) + 1u)));
                       }
                       if (rule.blend != 0u) un::set_blend(u, rule.blend);
                       if (rule.settleMs > 0.0f) {
                           const float endH = un::start_ms(u) + rule.settleMs;
                           if (endH > maxSettle) maxSettle = endH;
                       }
                   }

                   const unit::Meta meta{
                       static_cast<u16>(idx), static_cast<u16>(total),
                       static_cast<u16>(ry), static_cast<u16>(rx), cx, cy
                   };
                   u32 localIdx = 0u;
                   Unit* pushed = ua.push(s, u, meta, localIdx);
                   if (pushed && cn::has_hook(n, HK_ADD)) {
                       fire_hook(s, HK_ADD, static_cast<double>(items[s].startMs), pushed, localIdx);
                   }
               }
           }

           ua.finalize(s);
           if (const unit::Slot* fsd = ua.slot(s)) {
               const auto& fxA = fxArena_;
               bool allSettle = (fsd->bucketCount > 0u) && (maxSettle > 0.0f);
               const unit::Bucket* bks = ua.buckets(fsd->bucketBegin);
               for (u32 b = 0u; b < fsd->bucketCount && allSettle; ++b) {
                   const vm::Tape* tp = engine.at(bks[b].tape);
                   if (!tp || !(tp->flags & vm::tf::SETTLE) ||
                       (bks[b].fxSlot != INVALID_U16 && fxA.has_sub(bks[b].fxSlot))) {
                       allSettle = false;
                   }
               }
               ua.set_horizon(s, maxSettle, allSettle);
           }
           cn::set_units(n, true);
           return total;
       }

       inline void eval_ctrl_hook(u32 slot, TimePoint nowMs) noexcept {
           const u32 s = clamp_slot(slot);
           const CtrlNode& n = ctrls[s];

           // 0. Data-Plane Overwrite for keyframed Fx p[0..15] from shared KfArena -> regSlab (0 if downstream!)
           auto& fxArena = fxArena_;
           if (__builtin_expect(fxArena.has_kf() && cn::fx_cnt(n) > 0u, 0)) {
               const i32 localMs = static_cast<i32>(nowMs - items[s].startMs);
               bool anyFxRamping = false;
               fxArena.for_each_in(n, [&](u32, u16 fxSlot, const Fx&) noexcept {
                   if (fxArena.has_kf(fxSlot)) {
                       bool fxRamp = false;
                       fxArena.eval_kf<false>(fxSlot, keyframeArena, localMs, &fxRamp);
                       anyFxRamping |= fxRamp;
                   }
               });
               if (anyFxRamping) rampingSlotsBB.set_bit(s);
           }

           // 1. Evaluate nested sub-effects (`fx.effects[]`) live into parent Fx regSlab
           if (__builtin_expect(fxArena.has_sub() && cn::fx_cnt(n) > 0u, 0)) {
               const float localSec = static_cast<float>(nowMs - items[s].startMs) * 0.001f;
               const float durSec   = static_cast<float>(max<TimePoint>(0, items[s].endMs - items[s].startMs)) * 0.001f;
               const float nowSec   = static_cast<float>(nowMs) * 0.001f;
               const float bass = (musicScript_.totalSamples > 0u)
                   ? musicScript_.sample_level(nowMs >= 0 ? static_cast<double>(nowMs) : 0.0)
                   : 0.0f;
               fxArena.for_each_in(n, [&](u32, u16 fxSlot, const Fx&) noexcept {
                   if (fxArena.has_sub(fxSlot)) {
                       fxArena.eval_sub(fxSlot, localSec, durSec, nowSec, bass);
                   }
               });
           }

           // 2. HK_GEOM (Video/Audio TimeMap remap or Path Trim -> writes Spec)
           if (__builtin_expect(cn::has_hook(n, HK_GEOM), 0)) {
               Spec& spec = specs_.mut(s);
               fire_hook(s, HK_GEOM, static_cast<double>(nowMs), &spec);
               cn::set_spec(ctrls[s], true);
           }

           // 3. HK_EVAL (item-level Block / EvalPlanes transform)
           if (cn::has_hook(n, HK_EVAL)) {
               TextBlock& ab = activeSlotBlocks[s];
               Vec4f& bx     = evalBox4_[s];
               Vec4f& xf     = evalXform4_[s];
               EvalMeta& mt  = evalMeta_[s];
               ab.reg[0] = bx.x;
               ab.reg[1] = bx.y;
               ab.reg[2] = bx.z;
               ab.reg[3] = bx.w;
               ab.reg[text_reg::ROTATE_DEG] = xf.x;
               ab.reg[text_reg::OPACITY]    = xf.y;
               const TextBlock pre = ab;
               fire_hook(s, HK_EVAL, static_cast<double>(nowMs));
               if (ab.reg[0] != pre.reg[0] || ab.reg[1] != pre.reg[1] ||
                   ab.reg[2] != pre.reg[2] || ab.reg[3] != pre.reg[3]) {
                   bx = Vec4f{ ab.reg[0], ab.reg[1], ab.reg[2], ab.reg[3] };
               }
               if (ab.reg[text_reg::ROTATE_DEG] != pre.reg[text_reg::ROTATE_DEG]) {
                   xf.x = ab.reg[text_reg::ROTATE_DEG];
                   evalNonZeroRotBB.set_bit(s, xf.x != 0.0f);
               }
               if (ab.reg[text_reg::OPACITY] != pre.reg[text_reg::OPACITY]) {
                   xf.y = ab.reg[text_reg::OPACITY];
               }
               if (ab.reg[text_reg::COLOR] != pre.reg[text_reg::COLOR]) {
                   mt.resourceId = ab.template get_value<u32, text_reg::COLOR>();
               }
               evalVisibleBB.set_bit(s, xf.y > OPACITY_EPSILON);
           }

           // 4. Non-Text Unit 8-Wide SIMD128 evaluation (Image/Video Grid tiles, Path units) + Settle Horizon
           auto& ua = units_;
           if (__builtin_expect(items[s].type != MediaType::Text && ua.has(s), 0)) {
               const unit::Slot* sd = ua.slot(s);
               if (sd && sd->bucketCount > 0u) {
                   const float localMs = static_cast<float>(nowMs - items[s].startMs);
                   float bass = 0.0f;
                   if (!(sd->flags & unit::sf::CAN_SETTLE) && musicScript_.totalSamples > 0u) {
                       bass = musicScript_.sample_level(nowMs >= 0 ? static_cast<double>(nowMs) : 0.0);
                   }
                   const bool extLive = !(sd->flags & unit::sf::CAN_SETTLE) && (bass != 0.0f || fxArena.has_sub() || fxArena.has_kf());
                   if (!ua.can_skip_eval(s, localMs, extLive)) {
                       const float localSec = localMs * 0.001f;
                       const float durSec   = static_cast<float>(max<TimePoint>(0, items[s].endMs - items[s].startMs)) * 0.001f;
                       const float nowSec   = static_cast<float>(nowMs) * 0.001f;
                       const Vec4f& bx      = evalBox4_[s];
                       const auto& engine   = vm::VM::get();
                       unit::Dyn* dynBase   = ua.dyn_mut(0u);
                       const unit::Bucket* buckets = ua.buckets(sd->bucketBegin);
                       for (u32 b = 0u; b < sd->bucketCount; ++b) {
                           const unit::Bucket& bk = buckets[b];
                           if (bk.tape == 0u || bk.count == 0u) continue;
                           const float* pPtr = nullptr;
                           u32 pCnt = 0u;
                           if (bk.fxSlot != INVALID_U16 && bk.fxSlot < fxArena.instanceCount) {
                               const Fx& fx = fxArena.item(bk.fxSlot);
                               pCnt = fx.floats();
                               pPtr = (pCnt > 0u) ? fxArena.reg_ptr(fx.roff()) : nullptr;
                           }
                           engine.exec_bucket(
                               bk.tape, ua, sd->begin, bk,
                               localSec, durSec, nowSec, bass,
                               bx.x, bx.y, bx.z - bx.x, bx.w - bx.y,
                               pPtr, pCnt, dynBase, &musicScript_
                           );
                       }
                       ua.commit_eval(s, localMs);
                   }
               }
           }

           // 5. Symbolic HK_SAMPLE(Spec&) & HK_RENDER(Spec&) hooks
           if (__builtin_expect(cn::has_hook(n, HK_SAMPLE), 0)) {
               Spec& spec = specs_.mut(s);
               fire_hook(s, HK_SAMPLE, static_cast<double>(nowMs), &spec);
               cn::set_spec(ctrls[s], true);
           }
           if (__builtin_expect(cn::has_hook(n, HK_RENDER), 0)) {
               Spec& spec = specs_.mut(s);
               fire_hook(s, HK_RENDER, static_cast<double>(nowMs), &spec);
               cn::set_spec(ctrls[s], true);
           }
       }
        // Configures bass analysis cadence, palette size, and activation for one slot.
       inline void set_bass_params(u32 slot, float hop, u32 colorCount, u32 isBassActive)
       {
           ensure_slot_capacity(slot + 1u);
           const u32 s = clamp_slot(slot);
        bassParams[s].hop = (hop > 0.0f) ? hop : DEFAULT_BASS_HOP_F32;
           bassParams[s].colorCount = (colorCount <= MAX_BASS_COLORS) ? colorCount : MAX_BASS_COLORS;
           bassParams[s].isBassActive = isBassActive;
           bassActiveBB_.set_bit(s, (isBassActive != 0u) && (bassParams[s].colorCount != 0u));
           hasAnyBass_ = bassActiveBB_.any();
           recompute_track_mode(s);
           touch();
       }
        // Writes one background/text palette pair into the slot's fixed color arrays.
       inline void set_bass_color(u32 slot, u32 colorIdx, u32 bgRgba, u32 textRgba)
       {
           ensure_slot_capacity(slot + 1u);
           const u32 s = clamp_slot(slot);
        const u32 c = colorIdx & (MAX_BASS_COLORS - 1u);
        bassParams[s].colorsBg[c] = bgRgba;
           bassParams[s].colorsText[c] = textRgba;
           touch();
       }
        // Stores hit-index data in this Position's owned hit arena.
       inline void set_bass_hit_data(u32 slot, const u16 *hits, u32 count)
       {
           if (!hits) return;
           ensure_slot_capacity(slot + 1u);
        const u32 s = clamp_slot(slot);
        const u32 n = (count <= MAX_BASS_HITS) ? count : MAX_BASS_HITS;
           bassParams[s].hitCount = n;
           bassParams[s].hitOffset = bassHits_.append(hits, n);
           touch();
       }
        // Reports whether the requested fixed slot is configured for bass reactivity.
       inline bool is_bass_active(u32 slot) const noexcept
       {
           return bassParams[clamp_slot(slot)].isBassActive != 0;
       }
        // Maps timeline time to a palette index using this Position's music script / hit arena.
       inline u32 resolve_bass_hit_index(u32 slot, TimePoint nowMs) const
       {
           const u32 s = clamp_slot(slot);
        const BassCfg &bp = bassParams[slot];
           if (!bp.isBassActive || bp.colorCount == 0)
               return 0;
           const auto& script = musicScript_;
           if (script.totalSamples > 0)
           {
               const u32 curHit = script.sample_hit_index(static_cast<double>(nowMs));
               const TimePoint startMs = items[slot].startMs;
               const u32 startHit = (startMs > 0) ? script.sample_hit_index(static_cast<double>(startMs)) : 0;
               const u32 relHit = (curHit >= startHit) ? (curHit - startHit) : 0;
               return relHit % bp.colorCount;
           }
           if (bp.hop <= 0.0f)
               return 0;
           const float hop = bp.hop;
           const u32 n = bp.hitCount;
           if (n == 0)
               return 0;
           const u32 curPos = (nowMs > 0) ? static_cast<u32>((static_cast<double>(nowMs) / MS_PER_SECOND_F64) / static_cast<double>(hop)) : 0;
           const TimePoint startMs = items[slot].startMs;
           const u32 startPos = (startMs > 0) ? static_cast<u32>((static_cast<double>(startMs) / MS_PER_SECOND_F64) / static_cast<double>(hop)) : 0;
           const u16 *hitSlice = bassHits_.slice(bp.hitOffset);
           if (!hitSlice) return 0;
           const u32 curHit = (curPos < n) ? hitSlice[curPos] : hitSlice[n - 1];
           const u32 startHit = (startPos < n) ? hitSlice[startPos] : hitSlice[n - 1];
           const u32 relHit = (curHit >= startHit) ? (curHit - startHit) : 0;
           return relHit % bp.colorCount;
       }
        // Resolves a slot's current bass-reactive background color or its pre-overwritten staticLayout color.
       inline u32 resolve_bass_bg_color(u32 slot, TimePoint nowMs) const
        {
            const u32 s = clamp_slot(slot);
            const BassCfg &bp = bassParams[s];
            if (!bp.isBassActive || bp.colorCount == 0)
                return staticLayout[s].resolvedResource;
            return bp.colorsBg[resolve_bass_hit_index(s, nowMs)];
        }
        inline u32 resolve_bass_text_color(u32 slot, TimePoint nowMs) const
       {
           const u32 s = clamp_slot(slot);
           const BassCfg &bp = bassParams[s];
           if (!bp.isBassActive || bp.colorCount == 0)
               return activeSlotBlocks[s].template get_value<u32, text_reg::COLOR>();
           return bp.colorsText[resolve_bass_hit_index(s, nowMs)];
       }
        // Background active trên cùng tại một tập activeBB (dùng chung cho Cold-Path & Hot-Path Fallback)
       inline SlotIdx eval_active_bg_from_bb(const Mask& activeBB) const noexcept
       {
           auto bb = activeBB & byTypeBB[static_cast<u32>(MediaType::Background)];
           u32 best = static_cast<u32>(BG_SENTINEL);
           i64 bestKey = -1;
           bb.for_each_active([this, &best, &bestKey](u32 s) {
               const i64 key = ((static_cast<i64>(effective_order_key(s)) + Z_INDEX_SORT_BIAS) << kSlotBits) | static_cast<i64>(s);
               const i64 take = static_cast<i64>(key > bestKey);
               const i64 mask = -take;
               best = static_cast<u32>((static_cast<i64>(s) & mask) | (static_cast<i64>(best) & ~mask));
               bestKey = (key & mask) | (bestKey & ~mask);
           });
           return static_cast<SlotIdx>(best);
       }
        // Background active trên cùng tại nowMs (zIndex lớn nhất; hòa -> slot lớn hơn).
       inline u32 active_background_slot(TimePoint nowMs) const
       {
           if (st != &rootState_ && nowMs == currentTimeMs)
               return static_cast<u32>(temporalTable.entry(lastRegimeId_).activeBgSlot);
           Mask bgCandidates = byTypeBB[static_cast<u32>(MediaType::Background)];
           Mask bgActive;
           bgCandidates.for_each_active([this, nowMs, &bgActive](u32 s) {
               const TimelineItem &it = items[s];
               const bool inRange = (nowMs >= it.startMs) & (nowMs < it.endMs);
               bgActive.set_bit(s, inRange);
           });
           return static_cast<u32>(eval_active_bg_from_bb(bgActive));
       }
        // Direct Data-Plane Reads (0 activeStyleEnv touch, 0 if): activeSlotBlocks[s] is already overwritten!
        [[nodiscard]] inline ColorRGBA resolve_slot_color(u32 slot, TimePoint nowMs) const noexcept
        {
            const u32 s = clamp_slot(slot);
            if (__builtin_expect(hasAnyBass_, 0))
            {
                const BassCfg &bp = bassParams[s];
                if (bp.isBassActive && bp.colorCount)
                {
                    const u32 packed = (items[s].type == MediaType::Background)
                        ? bp.colorsBg[resolve_bass_hit_index(s, nowMs)]
                        : bp.colorsText[resolve_bass_hit_index(s, nowMs)];
                    return ColorRGBA::from_packed(packed);
                }
            }
            return ColorRGBA::from_packed(activeSlotBlocks[s].template get_value<u32, text_reg::COLOR>());
        }

        inline u32 resolve_text_color(u32 slot, TimePoint nowMs) const noexcept
        {
            const u32 s = clamp_slot(slot);
            if (__builtin_expect(hasAnyBass_, 0))
            {
                const BassCfg &bp = bassParams[s];
                if (bp.isBassActive && bp.colorCount)
                    return bp.colorsText[resolve_bass_hit_index(s, nowMs)];
            }
            return activeSlotBlocks[s].template get_value<u32, text_reg::COLOR>();
        }
        [[gnu::noinline]] u32 resolve_text_color_or_res(u32 slot, TimePoint nowMs) const noexcept
        {
            const u32 s = clamp_slot(slot);
            const u32 typeIdx = static_cast<u32>(items[s].type);
            if (activeStyleEnv.targets[typeIdx].has_prop(text_reg::COLOR) || items[s].resourceId != 0u)
                return staticLayout[s].resolvedResource;
            return resolve_text_color(s, nowMs);
        }
        [[nodiscard]] [[gnu::always_inline]] inline u32 resolve_text_bg_color(u32 slot) const noexcept
        {
            return activeSlotBlocks[clamp_slot(slot)].template get_value<u32, text_reg::BG_COLOR>();
        }
        [[nodiscard]] [[gnu::always_inline]] inline u32 resolve_path_fill_color(u32 slot, TimePoint) const noexcept
        {
            return activeSlotBlocks[clamp_slot(slot)].template get_value<u32, path_reg::EFFECTIVE_FILL_COL>();
        }
        [[nodiscard]] [[gnu::always_inline]] inline u32 resolve_path_stroke_color(u32 slot, TimePoint) const noexcept
        {
            return activeSlotBlocks[clamp_slot(slot)].template get_value<u32, path_reg::EFFECTIVE_STROKE_C>();
        }
        [[nodiscard]] [[gnu::always_inline]] inline float resolve_path_stroke_width(u32 slot, TimePoint) const noexcept
        {
            return activeSlotBlocks[clamp_slot(slot)].template get_value<float, path_reg::EFFECTIVE_STROKE_W>();
        }
        inline const BassCfg &get_bass_params(u32 slot) const
       {
           return bassParams[clamp_slot(slot)];
       }
        // Stores normalized text/media layout parameters and enforces Zero-Compare Pre-Populated Default invariants.
       inline void set_slot_text_block(u32 slot, const TextBlock &b)
       {
           ensure_slot_capacity(slot + 1u);
           const u32 s = clamp_slot(slot);
           const float prevOpacity = baseSlotBlocks[s].reg[text_reg::OPACITY];
           TextBlock normalized = b;
           // Normalize cold authoring defaults so Hot Path reads unconditionally without cmp/test
           if (!normalized.template get_value<bool>(0) && normalized.reg[text_reg::OPACITY] == 0.0f) {
               normalized.reg[text_reg::OPACITY] = (prevOpacity > 0.0f) ? prevOpacity : 1.0f;
           }
           if (normalized.reg[text_reg::LINE_HEIGHT] <= 0.0f) {
               normalized.reg[text_reg::LINE_HEIGHT] = static_cast<float>(DEFAULT_LINE_HEIGHT);
           }
           const MediaType t = items[s].type;
           if (t == MediaType::Text &&
               normalized.template get_value<u32, text_reg::COLOR>() == 0u) {
               normalized.template set_value<text_reg::COLOR>(RGBA_OPAQUE_WHITE);
           } else if (t == MediaType::Path) {
               if (!normalized.template get_value<bool>(path_bit::HAS_FILL)) {
                   normalized.template set_value<path_reg::EFFECTIVE_FILL_COL>(0u);
               }
               if (!normalized.template get_value<bool>(path_bit::HAS_STROKE)) {
                   normalized.template set_value<path_reg::EFFECTIVE_STROKE_C>(0u);
                   normalized.template set_value<path_reg::EFFECTIVE_STROKE_W>(0.0f);
               }
           }
           baseSlotBlocks[s] = normalized;
           activeSlotBlocks[s] = normalized;
           sync_slot_block_spatial_defaults(s);
           recompute_track_mode(s);
           touch();
       }
        // Returns immutable unified 32-byte Track header for the requested slot.
       inline const Track &get_track(u32 slot) const noexcept
       {
           return tracks[clamp_slot(slot)];
       }
       [[nodiscard]] inline const KfArena &keyframe_arena() const noexcept
       {
           return keyframeArena;
       }
       [[nodiscard]] inline KfArena &keyframe_arena_mut() noexcept
       {
           return keyframeArena;
       }
       [[nodiscard]] inline bool has_animated_text_shape(u32 slot) const noexcept
       {
           return (tracks[clamp_slot(slot)].animRegMaskLo & text_reg::kShapeRegMask) != 0u;
       }
       inline const TextBlock &slot_text_block(u32 slot) const noexcept
       {
           return activeSlotBlocks[clamp_slot(slot)];
       }
        // Exposes the slot blocks arena for zero-copy host reads.
       inline const TextBlock *text_params_arena() const noexcept
       {
           return activeSlotBlocks.data();
       }

       // Universal Anonymous Keyframe Setter: accepts Keyframe<M> for ANY Media<M>
       // (Text, Lyric, Path, Image, Video, Background, Audio) and bakes sparse SoA into KfArena.
       template <typename M>
       inline void set_keyframes(
           u32 slot,
           const Keyframe<M>* inKfs,
           u32 count,
           const M& baseState,
           u32 easing = 0u,
           u32 contentMask = 0u,
           u64 kfPropsWord0 = 0ULL,
           bool forceSpatialFlag = false,
           stockcut::Mask<u64[M::kRegBlocks]> forceAnimMask = stockcut::Mask<u64[M::kRegBlocks]>{}
       ) noexcept
       {
           ensure_slot_capacity(slot + 1u);
           const u32 s = clamp_slot(slot);
           Track& hdr = tracks[s];
           const u32 prevContentMask = (contentMask != 0u) ? contentMask : hdr.contentMask;
           hdr.template bake_from_keyframes<M>(
               keyframeArena,
               inKfs,
               count,
               baseState,
               static_cast<u8>(easing & TRACK_EASING_MASK),
               prevContentMask,
               forceSpatialFlag,
               forceAnimMask);
           if (kfPropsWord0 != 0ULL) {
               slotKfProps[s].clear();
               slotKfProps[s].words[0] = kfPropsWord0;
           }
           activeSlotBlocks[s] = baseSlotBlocks[s];
           slotHornerKey[s] = 0ULL;
           slotPoly4[s].key = 0ULL;
           evalVisibleBB.clear_bit(s);
           evalInitializedBB.clear_bit(s);
           recompute_track_mode(s);
           touch();
       }

       // C-ABI single-keyframe writer: writes directly into anonymous Keyframe<Media<MediaType::Text>> -> Track.
       // Zero Kf / ColorKf / KfTrack structs!
       inline void set_keyframe(u32 slot, u32 kfIdx, i32 offsetMs, float opacity, float x, float y, float w, float h, float rotateDeg, float scale)
       {
           ensure_slot_capacity(slot + 1u);
           const u32 s = clamp_slot(slot);
           const u32 k = (kfIdx < MAX_KEYFRAMES_PER_SLOT) ? kfIdx : (MAX_KEYFRAMES_PER_SLOT - 1u);
           const Track& oldTr = tracks[s];
           const u32 newCount = (k + 1u > oldTr.count) ? (k + 1u) : oldTr.count;
           const u8 easing = oldTr.default_easing();
           const u32 prevContentMask = oldTr.contentMask;

           using UniversalMedia = Media<MediaType::Text, TextBlock>;
           UniversalMedia baseM{};
           static_cast<TextBlock&>(baseM) = baseSlotBlocks[s];
           const TimelineItem& it = items[s];
           baseM.reg[0] = it.baseX;
           baseM.reg[1] = it.baseY;
           baseM.reg[2] = it.baseX + it.baseW;
           baseM.reg[3] = it.baseY + it.baseH;
           baseM.reg[4] = it.rotateDeg;
           baseM.reg[5] = 1.0f;
           baseM.reg[6] = baseSlotBlocks[s].template get_value<float, text_reg::OPACITY>();

           MultiArray<Keyframe<UniversalMedia>, MAX_KEYFRAMES_PER_SLOT> staging;
           for (u32 i = 0u; i < newCount; ++i) {
               staging[i].offsetMs = (i < oldTr.count) ? oldTr.offset_ms(keyframeArena, i) : 0;
               staging[i].easing = easing;
               staging[i].state = baseM;
               if (i < oldTr.count && oldTr.has_frames() && oldTr.lerpOff != INVALID_U32) {
                   const u8* addrs = oldTr.lerp_addrs_ptr(keyframeArena);
                   const float* row = oldTr.lerp_vals_ptr(keyframeArena) + (static_cast<usize>(i) + 1u) * oldTr.lerp_stride();
                   for (u32 c = 0u; c < oldTr.lerpCh; ++c) {
                       staging[i].state.reg[addrs[c]] = row[c];
                   }
               }
           }

           const float effW = (w > 0.0f || scale == 0.0f) ? w : it.baseW;
           const float effH = (h > 0.0f || scale == 0.0f) ? h : it.baseH;
           staging[k].offsetMs = offsetMs;
           staging[k].easing = easing;
           staging[k].state.reg[0] = x;
           staging[k].state.reg[1] = y;
           staging[k].state.reg[2] = x + effW;
           staging[k].state.reg[3] = y + effH;
           staging[k].state.reg[4] = rotateDeg;
           staging[k].state.reg[5] = scale;
           staging[k].state.reg[6] = opacity;

           tracks[s].template bake_from_keyframes<UniversalMedia>(
               keyframeArena,
               staging.data(),
               newCount,
               baseM,
               easing,
               prevContentMask,
               true,
               stockcut::Mask<u64[1]>(0x7FULL));
           slotHornerKey[s] = 0ULL;
           slotPoly4[s].key = 0ULL;
           evalVisibleBB.clear_bit(s);
           evalInitializedBB.clear_bit(s);
           touch();
       }

       [[nodiscard]] inline i32 keyframe_offset_ms(u32 slot, u32 kfIdx) const noexcept
       {
           return tracks[clamp_slot(slot)].offset_ms(keyframeArena, kfIdx);
       }

       // Evaluates slot's sparse Track directly into target TextBlock via Horner SIMD128 + RGBA8 SIMD128.
       inline bool eval_slot_track(
           u32 slot,
           i32 relMs,
           TextBlock& outBlock,
           bool& outRamping,
           TimePoint* outPlateauRelEndMs = nullptr
       ) const noexcept
       {
           const u32 s = clamp_slot(slot);
           return tracks[s].eval_into(
               keyframeArena,
               relMs,
               outBlock,
               slotHorner[s],
               slotHornerKey[s],
               epoch,
               static_cast<u16>(s),
               outRamping,
               outPlateauRelEndMs);
       }

       inline void set_slot_custom_origin(u32 slot, float ox, float oy) noexcept
       {
           ensure_slot_capacity(slot + 1u);
           const u32 s = clamp_slot(slot);
           evalCustomPivotBB.set_bit(s);
           pureBoxSlotsBB_.clear_bit(s);
           evalXform4_[s].z = ox;
           evalXform4_[s].w = oy;
           touch();
       }

       inline void clear_slot_custom_origin(u32 slot) noexcept
       {
           ensure_slot_capacity(slot + 1u);
           const u32 s = clamp_slot(slot);
           evalCustomPivotBB.clear_bit(s);
           evalXform4_[s].z = 0.0f;
           evalXform4_[s].w = 0.0f;
       }

       // Sets keyframe metadata (easing/contentMask/spatial/kfProps) and recomputes track specialization.
       inline void set_track_info(u32 slot, u32 count, u32 easing, u32 contentMask = 0, u32 hasSpatial = 1, u64 kfProps = 0ULL)
       {
           ensure_slot_capacity(slot + 1u);
           const u32 s = clamp_slot(slot);
           Track &tr = tracks[s];
           const u8 e = static_cast<u8>(easing & TRACK_EASING_MASK);
           if (count == 0u) {
               tr.count = 0u;
           } else if (tr.count == 0u) {
               tr.count = static_cast<u16>((count <= MAX_KEYFRAMES_PER_SLOT) ? count : MAX_KEYFRAMES_PER_SLOT);
           }
           tr.contentMask = contentMask;
           tr.meta = static_cast<u8>((tr.meta & ~(TRACK_EASING_MASK | TRACK_FLAG_HAS_SPATIAL)) |
                                     e |
                                     ((hasSpatial != 0u || tr.has_any_anim()) ? TRACK_FLAG_HAS_SPATIAL : 0u));
           if (tr.has_frames() && keyframeArena.buffer) {
               u8* segEasings = tr.seg_easings_ptr_mut(keyframeArena);
               const u32 n2 = static_cast<u32>(tr.count) + 2u;
               for (u32 i = 0u; i < n2; ++i) segEasings[i] = e;
               tr.cursor = 0u;
               tr.contentCursor = 0u;
           }
           if (kfProps != 0ULL) {
               slotKfProps[s].words[0] |= kfProps;
           }
           slotHornerKey[s] = 0ULL;
           slotPoly4[s].key = 0ULL;
           evalVisibleBB.clear_bit(s);
           evalInitializedBB.clear_bit(s);
           recompute_track_mode(s);
           staticLayout[s].staticZobristKey = compute_slot_static_zobrist_key(s);
           recompute_slot_static_occlusion(s);
           touch();
       }
        // ------------------------------------------------------------------------
       // C++20 <T> Template Specialization cho Tính Toán Hình Học Từng MediaType
       // ------------------------------------------------------------------------
       // Updates a text or lyric slot's geometry with real shaped bounds from font metrics.
       inline void update_slot_text_bounds(u32 slot, float realW, float realH)
       {
           if (realW <= 0.0f || realH <= 0.0f)
               return;
           const u32 s = clamp_slot(slot);
           TimelineItem &it = items[s];
           if (it.type != MediaType::Text)
               return;
           const float anchorX = activeSlotBlocks[s].template get_value<float, text_reg::ANCHOR_X>();
           const float anchorY = activeSlotBlocks[s].template get_value<float, text_reg::ANCHOR_Y>();
           const float originX = it.baseX + anchorX * it.baseW;
           const float originY = it.baseY + anchorY * it.baseH;
           const bool hasExplicitWidth = (it.flags & ITEM_FLAG_EXPLICIT_WIDTH) != 0;
           const bool hasExplicitHeight = (it.flags & ITEM_FLAG_EXPLICIT_HEIGHT) != 0;
           const float effW = hasExplicitWidth ? it.baseW : realW;
           const float effH = hasExplicitHeight ? it.baseH : realH;
           const float newX0 = originX - anchorX * effW;
           const float newY0 = originY - anchorY * effH;
           constexpr float TEXT_BOUNDS_EPSILON_F32 = 0.05f;
           if (abs_val(effW - it.baseW) < TEXT_BOUNDS_EPSILON_F32 &&
               abs_val(effH - it.baseH) < TEXT_BOUNDS_EPSILON_F32 &&
               abs_val(newX0 - it.baseX) < TEXT_BOUNDS_EPSILON_F32 &&
               abs_val(newY0 - it.baseY) < TEXT_BOUNDS_EPSILON_F32)
           {
               return;
           }
           const float oldBaseW = it.baseW;
           const float oldBaseH = it.baseH;
           it.baseX = newX0;
           it.baseY = newY0;
           it.baseW = effW;
           it.baseH = effH;
           staticLayout[s].aabb = {newX0, newY0, newX0 + effW, newY0 + effH};
           evalBox4_[s] = Vec4f{newX0, newY0, newX0 + effW, newY0 + effH};
           sync_slot_block_spatial_defaults(s);
           Track &tr = tracks[s];
           if (tr.has_frames() && tr.lerpOff != INVALID_U32 && keyframeArena.buffer)
           {
               const u8* addrs = tr.lerp_addrs_ptr(keyframeArena);
               i32 cX0 = -1, cY0 = -1, cX1 = -1, cY1 = -1;
               for (u32 c = 0u; c < tr.lerpCh; ++c) {
                   if (addrs[c] == 0u) cX0 = static_cast<i32>(c);
                   else if (addrs[c] == 1u) cY0 = static_cast<i32>(c);
                   else if (addrs[c] == 2u) cX1 = static_cast<i32>(c);
                   else if (addrs[c] == 3u) cY1 = static_cast<i32>(c);
               }
               if (cX1 >= 0 || cY1 >= 0) {
                   const u32 stride = tr.lerp_stride();
                   float* vals = tr.lerp_vals_ptr_mut(keyframeArena);
                   const u32 n2 = static_cast<u32>(tr.count) + 2u;
                   for (u32 rowIdx = 0u; rowIdx < n2; ++rowIdx) {
                       float* row = vals + static_cast<usize>(rowIdx) * stride;
                       const float rx0 = (cX0 >= 0) ? row[cX0] : newX0;
                       const float ry0 = (cY0 >= 0) ? row[cY0] : newY0;
                       if (cX1 >= 0) {
                           const float curW = row[cX1] - rx0;
                           if (curW <= 0.0f || abs_val(curW - oldBaseW) < TEXT_BOUNDS_EPSILON_F32)
                               row[cX1] = rx0 + effW;
                       }
                       if (cY1 >= 0) {
                           const float curH = row[cY1] - ry0;
                           if (curH <= 0.0f || abs_val(curH - oldBaseH) < TEXT_BOUNDS_EPSILON_F32)
                               row[cY1] = ry0 + effH;
                       }
                   }
                   slotHornerKey[s] = 0ULL;
                   slotPoly4[s].key = 0ULL;
                   evalInitializedBB.clear_bit(s);
                   if (st == &rootState_ || !st->activeBB.test_bit(s)) {
                       evalVisibleBB.clear_bit(s);
                   }
               }
           }
           staticLayout[s].staticZobristKey = compute_slot_static_zobrist_key(s);
           recompute_slot_static_occlusion(s);
           // In-place Warm-Path spatial update: NEVER call touch() here!
           // update_slot_text_bounds runs mid-frame inside QuadStream::build_from_position
           // (e.g. when onAdd with flowBefore=0 grows text line count). Calling touch()
           // resets st = &rootState_ (0 active items), causing subsequent renderEffectsOnly()
           // on the SAME frame to emit a ClearScene-only pass (1-frame black flash).
           slotHornerKey[s] = 0ULL;
           slotPoly4[s].key = 0ULL;
           diffAccumulator.mark_field(s, DirtyField::TransformAABB | DirtyField::TextLayout);
           if (st != &rootState_) {
               st->dirtyBB.set_bit(s);
               st->stateFlags |= STATE_FLAG_HAS_DIRTY;
               st->dirtyTransformBB.set_bit(s);
               st->dirtyContentBB.set_bit(s);
           }
           invalidate_horizon();
           ++epoch;
       }
        [[nodiscard]] inline bool slot_has_fx_kf(u32 slot) const noexcept
        {
            const auto& fxArena = fxArena_;
            if (__builtin_expect(!fxArena.has_kf(), 1)) return false;
            const CtrlNode& n = ctrls[slot];
            if (cn::fx_cnt(n) == 0u) return false;
            bool found = false;
            fxArena.for_each_in(n, [&](u32, u16 fxSlot, const Fx&) noexcept {
                if (fxArena.has_kf(fxSlot)) found = true;
            });
            return found;
        }
        // Initializes canonical geometry and selects the compile-time media track path.
        template <MediaType Type>
        inline void init_slot_geometry_T(u32 slot)
        {
            const TimelineItem &it = items[slot];
            if constexpr (Type == MediaType::None)
            {
                staticLayout[slot].mode = TrackMode::Static;
                return;
            }
            else
            {
                staticLayout[slot].aabb = {it.baseX, it.baseY, it.baseX + it.baseW, it.baseY + it.baseH};
            }
            const Track &tr = tracks[slot];
            const bool surfKin = surfAnimBB_.test_bit(slot);
            if (surfKin || slot_has_fx_kf(slot) || (tr.count > 1 && (tr.has_spatial() || tr.has_any_anim())))
            {
                staticLayout[slot].mode = TrackMode::Kinematic;
                byModeBB[static_cast<u32>(TrackMode::Kinematic)].set_bit(slot);
            }
           else if (it.spinSpeed != 0.0f)
           {
               staticLayout[slot].mode = TrackMode::Harmonic;
               byModeBB[static_cast<u32>(TrackMode::Harmonic)].set_bit(slot);
           }
           else if constexpr (Type == MediaType::Text)
           {
               if (steps_.has_steps(slot) ||
                   flows_.is_flow(slot) ||
                   tr.contentMask != 0 ||
                   bassParams[slot].isBassActive != 0 ||
                   cn::has_dep(ctrls[slot], DEP_TIME | DEP_AUDIO))
               {
                   staticLayout[slot].mode = TrackMode::Procedural;
                   byModeBB[static_cast<u32>(TrackMode::Procedural)].set_bit(slot);
               }
               else
               {
                   staticLayout[slot].mode = TrackMode::Static;
                   byModeBB[static_cast<u32>(TrackMode::Static)].set_bit(slot);
               }
           }
           else if (bassParams[slot].isBassActive != 0 || cn::has_dep(ctrls[slot], DEP_TIME | DEP_AUDIO))
           {
               staticLayout[slot].mode = TrackMode::Procedural;
               byModeBB[static_cast<u32>(TrackMode::Procedural)].set_bit(slot);
           }
           else
           {
               staticLayout[slot].mode = TrackMode::Static;
               byModeBB[static_cast<u32>(TrackMode::Static)].set_bit(slot);
           }
       }
        // Adapts one MediaType template specialization to the runtime geometry function table.
       template <MediaType Type>
       static void dispatch_init_geometry(Position &pos, u32 slot)
       {
           pos.init_slot_geometry_T<Type>(slot);
       }
        // --------------------------------------------------------------------
        // DUAL-AXIS DYNAMIC CLASSIFICATION & HOMOMORPHIC ZOBRIST CHANNELS
        // - Axis 1 (IntrinsicDynamic): Video, Audio, Effect, Spin, Bass
        // - Axis 2 (KeyframeDynamic) : Các thuộc tính thực sự biến đổi theo Keyframe/Reveal
        // --------------------------------------------------------------------
        static constexpr u64 VARY_GEOM_BIT         = (1ULL << 0);
        static constexpr u64 VARY_ROTATE_BIT       = (1ULL << 1);
        static constexpr u64 VARY_OPACITY_BIT      = (1ULL << 2);
        static constexpr u64 VARY_COLOR_BIT        = (1ULL << 3);
        static constexpr u64 VARY_CONTENT_STEP_BIT = (1ULL << 4);
        static constexpr u64 VARY_MEDIA_BIT        = (1ULL << 5);
        static constexpr u64 VARY_VOLUME_BIT       = (1ULL << 6);
        static constexpr u64 VARY_HOOK_BIT         = (1ULL << 7);
        static constexpr float VARY_POS_EPSILON     = 0.01f;
        static constexpr float VARY_SCALE_EPSILON   = 0.001f;
        static constexpr float VARY_OPACITY_EPSILON = 0.0005f;
        static constexpr TimePoint MEDIA_FRAME_QUANT_MS = 16;
       inline u64 compute_slot_varying_props_mask(u32 slot) const noexcept
        {
            slot = clamp_slot(slot);
            const TimelineItem &it = items[slot];
            if (it.type == MediaType::None) return 0ULL;
            u64 vMask = 0ULL;
            const Track &tr = tracks[slot];
            // 1. O(1) sparse channel variance analysis across ALL Media<M> registers (Zero Kf!)
            if (tr.count > 1u && tr.has_frames() && keyframeArena.buffer)
            {
                if (tr.lerpCh > 0u && tr.lerpOff != INVALID_U32)
                {
                    const u8* addrs = tr.lerp_addrs_ptr(keyframeArena);
                    const float* vals = tr.lerp_vals_ptr(keyframeArena);
                    const u32 stride = tr.lerp_stride();
                    const float* r0 = vals + stride; // kf[0]
                    for (u32 c = 0u; c < tr.lerpCh; ++c)
                    {
                        const u8 reg = addrs[c];
                        const float eps = (reg == 6u) ? VARY_OPACITY_EPSILON
                                                      : ((reg == 5u) ? VARY_SCALE_EPSILON : VARY_POS_EPSILON);
                        bool varies = false;
                        for (u32 k = 1u; k < tr.count; ++k)
                        {
                            if (abs_val(vals[(static_cast<usize>(k) + 1u) * stride + c] - r0[c]) > eps)
                            {
                                varies = true;
                                break;
                            }
                        }
                        if (!varies) continue;
                        if (reg <= 3u || reg == 5u)      vMask |= VARY_GEOM_BIT;
                        else if (reg == 4u)              vMask |= VARY_ROTATE_BIT;
                        else if (reg == 6u)              vMask |= (it.type == MediaType::Audio) ? VARY_VOLUME_BIT : VARY_OPACITY_BIT;
                        else                             vMask |= VARY_COLOR_BIT; // fontSize, blur, strokeW, trimStart, etc.
                    }
                }
                if (tr.colorCh > 0u || tr.stepCh > 0u || tr.has_bit_anim())
                {
                    vMask |= VARY_COLOR_BIT;
                }
            }
            // 2. Unified Text Content Steps & Inline Flow Runs
            if (it.type == MediaType::Text)
            {
                if (steps_.has_steps(slot) ||
                    flows_.is_flow(slot) ||
                    tr.contentMask != 0)
                {
                    vMask |= VARY_CONTENT_STEP_BIT;
                }
                if (bassParams[slot].isBassActive != 0)
                {
                    vMask |= VARY_COLOR_BIT;
                }
            }
            // 3. Phân tích Bản chất Động học Nội tại (Intrinsic Dynamic: Spin, Bass, Video, Effect)
            if (it.spinSpeed != 0.0f)
            {
                vMask |= VARY_ROTATE_BIT;
            }
            if (bassParams[slot].isBassActive != 0 || tr.colorCh != 0u)
            {
                vMask |= VARY_COLOR_BIT;
            }
            if (it.type == MediaType::Video || it.type == MediaType::Audio)
            {
                vMask |= VARY_MEDIA_BIT;
            }
            if (surfAnimBB_.test_bit(slot) || slot_has_fx_kf(slot))
            {
                vMask |= VARY_COLOR_BIT;
            }
            if (cn::has_dep(ctrls[slot], DEP_TIME | DEP_AUDIO))
            {
                vMask |= (VARY_HOOK_BIT | VARY_GEOM_BIT | VARY_ROTATE_BIT | VARY_OPACITY_BIT | VARY_COLOR_BIT);
            }
            return vMask;
        }
       // Tự động phân loại TrackMode, Dual-Axis Dynamic Bitboards & Khóa Tĩnh Zobrist
        inline void recompute_track_mode(u32 slot)
        {
            slot = clamp_slot(slot);
            for (u32 m = 0; m < TRACK_MODE_NB; ++m)
            {
                byModeBB[m].clear_bit(slot);
            }
            for (u32 n = 0; n < DYNAMIC_NATURE_NB; ++n)
            {
                byNatureBB[n].clear_bit(slot);
            }
            for (u32 a = 0; a < DYNAMIC_AXIS_NB; ++a)
            {
                byDynamicAxisBB[a].clear_bit(slot);
            }
            const TimelineItem &it = items[slot];
            visit_media_type(it.type, [this, slot](auto tag) noexcept {
                dispatch_init_geometry<decltype(tag)::value>(*this, slot);
            });
           if (it.type == MediaType::None || static_cast<u32>(it.type) >= MEDIA_TYPE_NB)
            {
                staticLayout[slot].varyingProps = 0u;
                staticLayout[slot].staticZobristKey = 0ULL;
                staticLayout[slot].dynamicZobristKey = 0ULL;
                evalVisibleBB.clear_bit(slot);
                return;
            }
           // Trục 1: Bản chất nội tại (IntrinsicDynamic: Video, Audio, Temporal ItemFX, Spin, Bass)
           // Static CSS filters & static Projection stay IntrinsicStatic -> StepGen::STATIC_PURE -> L0 Zobrist Skip!
            const Spec* slotSpec = specs_.at(slot);
            const bool hasItemTimeFx = (slotSpec != nullptr) && slotSpec->has_time_fx();
            const bool isIntrinsicDynamic =
                (it.type == MediaType::Video || it.type == MediaType::Audio) ||
                (it.spinSpeed != 0.0f) ||
                (bassParams[slot].isBassActive != 0) ||
                hasItemTimeFx ||
                cn::has_dep(ctrls[slot], DEP_TIME | DEP_AUDIO);
            if (isIntrinsicDynamic)
            {
                byNatureBB[static_cast<u32>(DynamicNature::IntrinsicDynamic)].set_bit(slot);
                byDynamicAxisBB[static_cast<u32>(DynamicAxis::Intrinsic)].set_bit(slot);
                if (it.type != MediaType::Audio && it.type != MediaType::None)
                {
                    byDynamicAxisBB[static_cast<u32>(DynamicAxis::IntrinsicVisual)].set_bit(slot);
                }
            }
            else
            {
                byNatureBB[static_cast<u32>(DynamicNature::IntrinsicStatic)].set_bit(slot);
            }
            // Trục 2: Động học do Keyframe / Content Steps / Surface / Effect Keyframes (KeyframeDynamic -> Bounded Horizon!)
            const u64 vMask = compute_slot_varying_props_mask(slot);
            staticLayout[slot].varyingProps = static_cast<u8>(vMask);
            const bool hasSurfAnim = surfAnimBB_.test_bit(slot);
            const bool hasFxKf = slot_has_fx_kf(slot);
            {
                u8 pMask = 0u;
                const Track &tr = tracks[slot];
                if (tr.count > 1u && tr.has_frames())
                {
                    if ((tr.animRegMaskLo & 0x0Fu) != 0u)               pMask |= Plane::Box;
                    if ((tr.animRegMaskLo & (1u << text_reg::ROTATE_DEG)) != 0u) pMask |= Plane::Rot;
                    if ((tr.animRegMaskLo & (1u << text_reg::OPACITY)) != 0u)    pMask |= Plane::Opacity;
                    if ((tr.animRegMaskLo & ~0x7Fu) != 0u || tr.colorCh > 0u || tr.stepCh > 0u)
                        pMask |= Plane::Meta;
                    if (tr.has_bit_anim()) pMask |= Plane::Vis;
                }
                if (it.spinSpeed != 0.0f) pMask |= Plane::Rot;
                if (bassParams[slot].isBassActive != 0) pMask |= Plane::Meta;
                if (it.type == MediaType::Text &&
                    (flows_.is_flow(slot) || steps_.has_steps(slot) || tr.contentMask != 0u))
                {
                    pMask |= Plane::Meta;
                }
                if (hasSurfAnim || hasFxKf) pMask |= Plane::Style;
                if (cn::has_dep(ctrls[slot], DEP_TIME | DEP_AUDIO)) pMask = Plane::All;
                slotAnimPlaneMask_[slot] = pMask;
            }
            const u64 kfVaryMask = vMask & (VARY_GEOM_BIT | VARY_ROTATE_BIT | VARY_OPACITY_BIT | VARY_COLOR_BIT | VARY_CONTENT_STEP_BIT | VARY_VOLUME_BIT);
            const bool isText = (it.type == MediaType::Text);
            const bool hasKfOrContent = ((tracks[slot].count > 1) && kfVaryMask != 0ULL) ||
                                        hasSurfAnim ||
                                        hasFxKf ||
                                        (isText && (vMask & VARY_CONTENT_STEP_BIT) != 0ULL);
            if (hasKfOrContent)
            {
                byDynamicAxisBB[static_cast<u32>(DynamicAxis::Keyframe)].set_bit(slot);
                if (it.type != MediaType::Audio && it.type != MediaType::None)
                {
                    byDynamicAxisBB[static_cast<u32>(DynamicAxis::KeyframeVisual)].set_bit(slot);
                }
            }
            staticLayout[slot].staticZobristKey = compute_slot_static_zobrist_key(slot);
            sync_slot_resolved_style(slot);
            recompute_slot_static_occlusion(slot);
        }
       // --------------------------------------------------------------------
        // HOMOMORPHIC CHUNK-DELTA ZOBRIST PRE-BAKING & INCREMENTAL DELTA O(1)
        // --------------------------------------------------------------------
        inline Key compute_slot_static_zobrist_key(u32 slot) const noexcept
        {
            slot = clamp_slot(slot);
            const TimelineItem &it = items[slot];
            if (it.type == MediaType::None) return 0ULL;
            const auto &sl = staticLayout[slot];
            const u8 vMask = sl.varyingProps;
            Key k = hzobrist_identity(slot, static_cast<u16>(it.type), it.zIndex, it.tier, it.flags);
            if ((vMask & VARY_GEOM_BIT) == 0u)
            {
                const Rect<float> &box = sl.aabb;
                k ^= hzobrist_geom(slot, box.x0, box.y0, box.x1, box.y1);
            }
            if ((vMask & VARY_ROTATE_BIT) == 0u)
            {
                k ^= hzobrist_rot(slot, it.rotateDeg);
            }
            if ((vMask & VARY_COLOR_BIT) == 0u)
            {
                const u32 extraCol = (it.type == MediaType::Text)
                                         ? activeSlotBlocks[slot].template get_value<u32, text_reg::COLOR>()
                                         : 0u;
                k ^= hzobrist_resource(slot, it.resourceId, extraCol);
            }
            if ((vMask & VARY_CONTENT_STEP_BIT) == 0u)
            {
                k ^= hzobrist_content_step(slot, 0u, 0u);
            }
            if (const Surface* sf = surfaces_.find(slot))
            {
                k ^= surf::hash(*sf);
                const u32 mHandle = sf->template get_value<u32, surf::reg::MASK_HANDLE>();
                if (mHandle != 0u) k ^= maskSlab_.hash_handle(mHandle);
            }
            if (cn::fx_cnt(ctrls[slot]) > 0u && !slot_has_fx_kf(slot))
            {
                k ^= fxArena_.hash_chain_regs(ctrls[slot]);
            }
            return k;
        }
        // Single-Source Dynamic Zobrist Key: fast-path geometry-only slots with 0 MediaType load/dispatch,
        // falling back to Stockfish direct numeric LUT indexed by MediaType ordinal (0 switch!).
        [[nodiscard]] inline Key compute_slot_dynamic_key(u32 slot, TimePoint nowMs) const noexcept
        {
            slot = clamp_slot(slot);
            const u8 vMask = staticLayout[slot].varyingProps;
            if (vMask == 0u || !visualSlotsBB.test_bit(slot)) return 0ULL;
            if (__builtin_expect(vMask == VARY_GEOM_BIT, 1))
            {
                const Vec4f& bx = evalBox4_[slot];
#if defined(__wasm_simd128__)
                return hzobrist_bijective_zero_hi(
                    slot, hzobrist_pack_geom64_v128(wasm_v128_load(bx.data())));
#else
                return hzobrist_bijective_zero_hi(
                    slot, hzobrist_pack_geom64(bx.x, bx.y, bx.z, bx.w));
#endif
            }
            using DynKeyFn = Key (*)(const Position*, u32, TimePoint) noexcept;
            static constexpr MultiArray<DynKeyFn, MEDIA_TYPE_NB> kDynKeyLut = {{
                [](const Position*, u32, TimePoint) noexcept -> Key { return 0ULL; },
                [](const Position* p, u32 s, TimePoint t) noexcept -> Key { return p->compute_slot_dynamic_key_T<MediaType::Background>(s, t); },
                [](const Position* p, u32 s, TimePoint t) noexcept -> Key { return p->compute_slot_dynamic_key_T<MediaType::Video>(s, t); },
                [](const Position* p, u32 s, TimePoint t) noexcept -> Key { return p->compute_slot_dynamic_key_T<MediaType::Image>(s, t); },
                [](const Position* p, u32 s, TimePoint t) noexcept -> Key { return p->compute_slot_dynamic_key_T<MediaType::Path>(s, t); },
                [](const Position* p, u32 s, TimePoint t) noexcept -> Key { return p->compute_slot_dynamic_key_T<MediaType::Text>(s, t); },
                [](const Position*, u32, TimePoint) noexcept -> Key { return 0ULL; }
            }};
            const u32 tIdx = static_cast<u32>(items[slot].type);
            return (tIdx < MEDIA_TYPE_NB) ? kDynKeyLut[tIdx](this, slot, nowMs) : 0ULL;
        }
        // Compile-Time MediaType Specialized Dynamic Zobrist Key (0 runtime type/valid checks on verified varying slots)
        template <MediaType Type>
        [[nodiscard]] [[gnu::always_inline]] inline Key compute_slot_dynamic_key_T(u32 slot, TimePoint nowMs) const noexcept
        {
            assert(slot < capacity_slots());
            const u8 vMask = staticLayout[slot].varyingProps;
            assert(vMask != 0u && visualSlotsBB.test_bit(slot) && items[slot].type == Type);
            const Vec4f& bx = evalBox4_[slot];
            // Straight-line fast gate for geometry-only kinematic slots (zero TimelineItem / EvalXform / EvalMeta load!)
            if (__builtin_expect(vMask == VARY_GEOM_BIT, 1))
            {
#if defined(__wasm_simd128__)
                return hzobrist_bijective_zero_hi(
                    slot, hzobrist_pack_geom64_v128(wasm_v128_load(bx.data())));
#else
                return hzobrist_bijective_zero_hi(
                    slot, hzobrist_pack_geom64(bx.x, bx.y, bx.z, bx.w));
#endif
            }
            const Vec4f& xf = evalXform4_[slot];
            const EvalMeta& mt = evalMeta_[slot];
            const TimelineItem &it = items[slot];
            u64 relFrame = 0ULL;
            if constexpr (MediaTraits<Type>::kIsVideo)
            {
                relFrame = (vMask & VARY_MEDIA_BIT)
                               ? (static_cast<u64>(nowMs > it.startMs ? (nowMs - it.startMs) : 0) >> 4u)
                               : 0ULL;
                if (vMask == VARY_MEDIA_BIT)
                {
                    const u64 lo = (relFrame << 32) | static_cast<u64>(it.resourceId);
                    const u64 hi = (relFrame & INVALID_U16) << 48;
                    return hzobrist_bijective128_to_64(slot, lo, hi);
                }
            }
            u32 resolvedCol = mt.resourceId;
            if constexpr (MediaTraits<Type>::kIsText)
            {
                if ((vMask & VARY_COLOR_BIT) != 0u &&
                    (vMask & VARY_HOOK_BIT) == 0u &&
                    (tracks[slot].animRegMaskLo & (1u << text_reg::COLOR)) == 0u)
                {
                    resolvedCol = resolve_text_color(slot, nowMs);
                }
            }
            const u64 lo = (vMask & VARY_GEOM_BIT)
                               ? hzobrist_pack_geom64(bx.x, bx.y, bx.z, bx.w)
                               : ((relFrame << 32) | static_cast<u64>(resolvedCol));
            const u64 qRot = (vMask & VARY_ROTATE_BIT)
                                 ? static_cast<u64>(hzobrist_pack_rot16(xf.x))
                                 : 0ULL;
            const u64 qOpVis = (vMask & (VARY_OPACITY_BIT | VARY_VOLUME_BIT))
                                   ? (static_cast<u64>(hzobrist_pack_opacity16(xf.y)) |
                                      (static_cast<u64>(evalVisibleBB.test_bit(slot) ? 1u : 0u) << 15))
                                   : 0ULL;
            u64 qRevFlags = 0ULL;
            u16 aux16 = 0u;
            if constexpr (MediaTraits<Type>::kIsText)
            {
                if (vMask & VARY_CONTENT_STEP_BIT)
                {
                    qRevFlags = static_cast<u64>(mt.flags);
                    aux16 = static_cast<u16>(mt.filter);
                }
            }
            if (vMask & VARY_COLOR_BIT)
            {
                aux16 ^= static_cast<u16>((resolvedCol ^ (resolvedCol >> 16)) & INVALID_U16);
            }
            if constexpr (MediaTraits<Type>::kIsVideo)
            {
                if (vMask & VARY_MEDIA_BIT)
                {
                    aux16 ^= static_cast<u16>(relFrame & INVALID_U16);
                }
            }
            if (__builtin_expect((vMask & VARY_HOOK_BIT) != 0u, 0))
            {
                if (timeHookBB.test_bit(slot) || audioHookBB.test_bit(slot))
                {
                    const u64 tMix = hzobrist_mix64(static_cast<u64>(nowMs) ^ (static_cast<u64>(slot) * HASH_GOLDEN_64));
                    qRevFlags ^= (tMix & 0xFFFFu);
                    aux16     ^= static_cast<u16>((tMix >> 16) & 0xFFFFu);
                }
            }
            if (surfAnimBB_.test_bit(slot))
            {
                if (const Surface* sf = surfaces_.find(slot))
                {
                    const u64 sH = surf::hash(*sf);
                    qRevFlags ^= (sH & 0xFFFFu);
                    aux16     ^= static_cast<u16>((sH >> 16) & 0xFFFFu);
                }
            }
            if (__builtin_expect(cn::fx_cnt(ctrls[slot]) > 0u && fxArena_.has_kf(), 0))
            {
                const u64 fH = fxArena_.hash_chain_regs(ctrls[slot]);
                qRevFlags ^= (fH & 0xFFFFu);
                aux16     ^= static_cast<u16>((fH >> 16) & 0xFFFFu);
            }
            const u64 hi = qRot | (qOpVis << 16) | (qRevFlags << 32) | (static_cast<u64>(aux16) << 48);
            return hzobrist_bijective128_to_64(slot, lo, hi);
        }
        // Merkle Pyramid Tier 0: Evaluated visual leaf hash for slot s (Single L1 Cacheline Read)
        [[nodiscard]] inline Key slot_leaf_hash(u32 slot, const StateInfo<Mask> &stateRecord) const noexcept
        {
            const u32 s = clamp_slot(slot);
            if (!stateRecord.activeBB.test_bit(s) || stateRecord.culledSlotsBB.test_bit(s) || !visualSlotsBB.test_bit(s))
            {
                return 0ULL;
            }
            const auto &sl = staticLayout[s];
            return sl.staticZobristKey ^ ((sl.varyingProps != 0u) ? sl.dynamicZobristKey : 0ULL);
        }
        [[nodiscard]] inline Key slot_leaf_hash(u32 slot) const noexcept
        {
            const u32 s = clamp_slot(slot);
            if (!visualSlotsBB.test_bit(s))
            {
                return 0ULL;
            }
            const auto &sl = staticLayout[s];
            return sl.staticZobristKey ^ ((sl.varyingProps != 0u) ? sl.dynamicZobristKey : 0ULL);
        }
        // Pha E: Direct Visual Bounds Resolution from Evaluated (0 DisplayCommand reads)
        inline void resolve_slot_visual_bounds(
            u32 slot,
            float stageW,
            float stageH,
            float scaleX,
            float scaleY,
            Rect<float>& outBounds,
            bool& outIsContinuous,
            u32& outExtraKey
        ) const noexcept
        {
            const u32 s = clamp_slot(slot);
            const Vec4f& bx = evalBox4_[s];
            const Vec4f& xf = evalXform4_[s];
            const EvalMeta& mt = evalMeta_[s];
            const TimelineItem& it = items[s];
            float x0 = bx.x * scaleX;
            float y0 = bx.y * scaleY;
            float x1 = bx.z * scaleX;
            float y1 = bx.w * scaleY;

            const bool isText = textSlotsBB.test_bit(s);
            if (isText)
            {
                constexpr float MIN_DIRTY_PAD_PX = 128.0f;
                constexpr float PAD_FONT_MUL_F32 = 1.5f;
                constexpr float MAX_TEXT_W_PX    = 4096.0f;
                constexpr float MAX_TEXT_H_PX    = 2048.0f;
                const float effFsVal = activeSlotBlocks[s].template get_value<float, text_reg::FONT_SIZE>();
                const float effFs = (effFsVal > 0.0f) ? effFsVal : static_cast<float>(DEFAULT_FONT_SIZE);
                const float lineMulVal = activeSlotBlocks[s].template get_value<float, text_reg::LINE_HEIGHT>();
                const float lineMul = (lineMulVal > 0.0f) ? lineMulVal : static_cast<float>(DEFAULT_LINE_HEIGHT);
                const float lines = static_cast<float>(max<u16>(1u, activeSlotBlocks[s].template get_value<u16, text_bit::LINE_COUNT_BASE, 8>()));
                const float scaledFs = effFs * scaleY;
                const float basePad = max(MIN_DIRTY_PAD_PX, scaledFs * PAD_FONT_MUL_F32);
                const float bw = x1 - x0;
                const float bh = y1 - y0;
                const float effH = max(bh, lines * scaledFs * lineMul);
                const float extraY = effH - bh;
                const float padX = min(basePad, max(0.0f, (MAX_TEXT_W_PX - bw) * 0.5f));
                const float padY = min(basePad, max(0.0f, (MAX_TEXT_H_PX - effH) * 0.5f)) + extraY * 0.5f;
                x0 = max(0.0f, x0 - padX);
                y0 = max(0.0f, y0 - padY);
                x1 = min(stageW, x1 + padX);
                y1 = min(stageH, y1 + padY);
            }

            const bool hasRot = isText
                ? (mt.filter == 0u && mt.flags != 0u)
                : (xf.x != 0.0f || mt.flags != 0u);
            if (hasRot)
            {
                const float cx = (x0 + x1) * 0.5f;
                const float cy = (y0 + y1) * 0.5f;
                const float hw = (x1 - x0) * 0.5f;
                const float hh = (y1 - y0) * 0.5f;
                const float rad = sqrt_f32(hw * hw + hh * hh);
                x0 = cx - rad;
                y0 = cy - rad;
                x1 = cx + rad;
                y1 = cy + rad;
            }

            outBounds.x0 = max(0.0f, x0);
            outBounds.y0 = max(0.0f, y0);
            outBounds.x1 = min(stageW, x1);
            outBounds.y1 = min(stageH, y1);
            outExtraKey = isText
                ? ((static_cast<u32>(mt.filter & INVALID_U16) << 16) | (static_cast<u32>(mt.flags) & INVALID_U16))
                : (mt.resourceId ^ (static_cast<u32>(mt.filter & INVALID_U16) << 16));
            outIsContinuous = (it.type == MediaType::Video) ||
                              (isText && mt.filter > 0u && static_cast<i32>(mt.flags) < PERMILLE_MAX);
        }
        // Pha E: Single-Pass O(1) Commit Digest (replaces triple SlotSnapshot rebuild in NnueBrain)
        inline void compute_slot_commit_digest(u32 slot, u64& outFullKey, u32& outSubCheck) const noexcept
        {
            const u32 s = clamp_slot(slot);
            const TimelineItem& it = items[s];
            if (it.type == MediaType::None)
            {
                outFullKey = 0ULL;
                outSubCheck = 0u;
                return;
            }
            const auto mix8 = [](u64 v) noexcept -> u32 {
                return static_cast<u32>((v ^ (v >> 17) ^ (v >> 37)) & 0xFFu);
            };
            const u64 tHash = (static_cast<u64>(it.startMs) * SPLITMIX_MUL1) ^
                              (static_cast<u64>(it.endMs) * SPLITMIX_MUL2);
            const Track& tr = tracks[s];
            const u64 kHash = (static_cast<u64>(tr.count) << 40) ^
                              (static_cast<u64>(tr.meta) << 32) ^
                              static_cast<u64>(tr.contentMask) ^
                              slotKfProps[s].words[0] ^
                              static_cast<u64>(tr.animRegMaskLo);
            const BassCfg& bp = bassParams[s];
            const u64 sHash = staticLayout[s].staticZobristKey ^
                              (static_cast<u64>(activeSlotBlocks[s].template get_value<u32, text_reg::COLOR>()) << 32) ^
                              static_cast<u64>(activeSlotBlocks[s].template get_value<u32, text_reg::RESOLVED_FONT_ID>()) ^
                              static_cast<u64>(bp.isBassActive) << 16 ^
                              static_cast<u64>(bp.colorCount);
            const u64 gHash = (static_cast<u64>(__builtin_bit_cast(u32, it.baseX)) << 32) ^
                              static_cast<u64>(__builtin_bit_cast(u32, it.baseY)) ^
                              (static_cast<u64>(static_cast<u32>(it.zIndex)) << 16) ^
                              static_cast<u64>(__builtin_bit_cast(u32, it.rotateDeg));
            const u64 full = (staticLayout[s].staticZobristKey ^ tHash ^ kHash ^ sHash ^ gHash);
            outFullKey = full ? full : 1ULL;
            outSubCheck = mix8(tHash) |
                          (mix8(kHash) << 8) |
                          (mix8(gHash) << 16) |
                          (mix8(sHash) << 24);
        }
       // Kiểm tra xem trong khoảng thời gian [winStartMs, winEndMs], slot có thực sự đang biến đổi
        inline bool is_slot_keyframe_varying_in_window(u32 slot, TimePoint winStartMs, TimePoint winEndMs) const noexcept
        {
            slot = clamp_slot(slot);
            const TimelineItem &it = items[slot];
            if (it.type == MediaType::None) return false;
           const i64 relStart = winStartMs - it.startMs;
            const i64 relEnd   = winEndMs - it.startMs;
            const Track &tr = tracks[slot];
            if (it.type == MediaType::Text)
            {
                const auto& stepArena = steps_;
                if (stepArena.has_steps(slot))
                {
                    const i32 s0 = stepArena.resolve_active_step(slot, static_cast<i32>(relStart - 1));
                    const i32 s1 = stepArena.resolve_active_step(slot, static_cast<i32>(relEnd));
                    if (s0 != s1) return true;
                }
                const auto& fa = flows_;
                if (const auto* fs = fa.get_slot(slot))
                {
                    const double w0 = static_cast<double>(winStartMs);
                    const double w1 = static_cast<double>(winEndMs);
                    for (u32 i = 0u; i < fs->spanCount; ++i)
                    {
                        const auto* sp = fa.get_span(fs->spanBegin + i);
                        if (!sp) continue;
                        const double spStart = fs->parentStartMs + static_cast<double>(sp->startRelMs);
                        const double spEnd   = fs->parentStartMs + static_cast<double>(sp->endRelMs);
                        if ((spStart >= w0 && spStart <= w1) ||
                            (spEnd   >= w0 && spEnd   <= w1))
                        {
                            return true;
                        }
                        if (((sp->flags & (txt::SF_HAS_TRACK | txt::SF_FLOW_ANIM)) != 0u || sp->spanTape != 0u) &&
                            w1 >= spStart && w0 <= spEnd)
                        {
                            return true;
                        }
                    }
                }
            }
            auto trackVaryingInWindow = [&](const Track &tk) noexcept -> bool {
                if (tk.count <= 1u || !tk.has_frames() || !keyframeArena.buffer) return false;
                const i32* times = tk.times_ptr(keyframeArena);
                const float* lerpVals = (tk.lerpOff != INVALID_U32) ? tk.lerp_vals_ptr(keyframeArena) : nullptr;
                const u32 stride = tk.lerp_stride();
                for (u32 i = 0u; i + 1u < tk.count; ++i)
                {
                    const i64 s0 = static_cast<i64>(times[i + 1u]);
                    const i64 s1 = static_cast<i64>(times[i + 2u]);
                    if (relEnd <= s0 || relStart >= s1) continue;
                    if (tk.colorCh != 0u || tk.stepCh != 0u || tk.has_bit_anim()) return true;
                    if (lerpVals) {
                        const float* r0 = lerpVals + (static_cast<usize>(i) + 1u) * stride;
                        const float* r1 = r0 + stride;
                        for (u32 c = 0u; c < tk.lerpCh; ++c) {
                            if (r1[c] != r0[c]) return true;
                        }
                    }
                }
                return false;
            };
            if (trackVaryingInWindow(tr)) return true;
            if (surfAnimBB_.test_bit(slot)) {
                if (const auto *st = surfTracks_.find(slot); st && trackVaryingInWindow(*st)) return true;
            }
            const auto& fxArena = fxArena_;
            if (__builtin_expect(fxArena.has_kf() && cn::fx_cnt(ctrls[slot]) > 0u, 0)) {
                bool fxVary = false;
                fxArena.for_each_in(ctrls[slot], [&](u32, u16 fxSlot, const Fx&) noexcept {
                    if (!fxVary) {
                        if (const Track* ftk = fxArena.kf_track(fxSlot); ftk && trackVaryingInWindow(*ftk)) {
                            fxVary = true;
                        }
                    }
                });
                if (fxVary) return true;
            }
            return false;
        }
        // O(1) Sequential Cursor + Two-Sided Gatekeeper trực tiếp trên 4-byte timestamps trong KfArena
        inline u16 walk_arena_kf_cursor(const Track &tr, u8 &cursorIdx, i32 relMs) const noexcept
        {
            return tr.walk_cursor(keyframeArena, cursorIdx, relMs);
        }
        inline u64 opacity_state_key(u32 slot, TimePoint nowMs) const
       {
           constexpr float OPACITY_HASH_QUANT = 1024.0f;
           const u32 s = clamp_slot(slot);
           const TimelineItem &it = items[s];
           const Track &tr = tracks[s];
           float op = baseSlotBlocks[s].template get_value<float, text_reg::OPACITY>();
           if (tr.has_frames() && (tr.animRegMaskLo & (1u << text_reg::OPACITY)) != 0u)
           {
               TextBlock tmp = baseSlotBlocks[s];
               tr.eval_direct(keyframeArena, static_cast<i32>(nowMs - it.startMs), tmp);
               op = tmp.reg[text_reg::OPACITY];
           }
           const u64 qOp = static_cast<u64>(static_cast<i64>(op * OPACITY_HASH_QUANT));
           const u64 h = HASH_GOLDEN_64 ^ (qOp * SPLITMIX_MUL1);
           return h ^ (h >> 31);
       }
        inline void set_property_masks(u32 slot, const prop::Bits& defMask, const prop::Bits& kfMask)
       {
           ensure_slot_capacity(slot + 1u);
           slot = clamp_slot(slot);
           slotDefProps[slot] = defMask;
           slotKfProps[slot]  = kfMask;
           recompute_track_mode(slot);
           touch();
       }
        inline void set_property_masks(u32 slot, u64 defMask, u64 kfMask)
       {
           ensure_slot_capacity(slot + 1u);
           slot = clamp_slot(slot);
           slotDefProps[slot].clear();
           slotDefProps[slot].words[0] = defMask;
           slotKfProps[slot].clear();
           slotKfProps[slot].words[0] = kfMask;
           recompute_track_mode(slot);
           touch();
       }
        inline void set_slot_important_masks(
           u32 slot,
           const prop::Bits& impProps,
           u32 impRegMask,
           u64 impBitMask = 0ULL)
       {
           ensure_slot_capacity(slot + 1u);
           slot = clamp_slot(slot);
           slotImportantProps[slot] = impProps;
           slotImportantReg_[slot]  = impRegMask;
           slotImportantBits_[slot] = impBitMask;
           sync_slot_resolved_style(slot);
           touch();
       }
        inline u64 defined_props(u32 slot) const noexcept
       {
           const u32 s = clamp_slot(slot);
           return slotDefProps[s].any() ? slotDefProps[s].words[0] : baseSlotBlocks[s].active.words[0];
       }
        inline u64 defined_props_word(u32 slot, u32 wordIdx) const noexcept
       {
           const u32 s = clamp_slot(slot);
           if (slotDefProps[s].any()) {
               return (wordIdx < prop::kPropWords) ? slotDefProps[s].words[wordIdx] : 0ULL;
           }
           return (wordIdx < TextBlock::kRegBlocks) ? baseSlotBlocks[s].active.words[wordIdx] : 0ULL;
       }
        inline const prop::Bits& defined_prop_mask(u32 slot) const noexcept
       {
           return slotDefProps[clamp_slot(slot)];
       }
        inline u64 keyframed_props(u32 slot) const noexcept
       {
           return slotKfProps[clamp_slot(slot)].words[0];
       }
        inline u64 keyframed_props_word(u32 slot, u32 wordIdx) const noexcept
       {
           const u32 s = clamp_slot(slot);
           return (wordIdx < prop::kPropWords) ? slotKfProps[s].words[wordIdx] : 0ULL;
       }
        inline const prop::Bits& keyframed_prop_mask(u32 slot) const noexcept
       {
           return slotKfProps[clamp_slot(slot)];
       }
        inline const prop::Bits& important_prop_mask(u32 slot) const noexcept
       {
           return slotImportantProps[clamp_slot(slot)];
       }
        inline u32 important_reg_mask(u32 slot) const noexcept
       {
           return slotImportantReg_[clamp_slot(slot)];
       }
        inline Key static_zobrist_key(u32 slot) const noexcept
       {
           return staticLayout[clamp_slot(slot)].staticZobristKey;
       }
        inline bool is_property_defined(u32 slot, prop::Id prop) const noexcept
       {
           const u32 s = clamp_slot(slot);
           if (prop >= prop::STANDARD_PROP_COUNT) return false;
           if (slotDefProps[s].any()) return slotDefProps[s].test_bit(prop);
           return (prop < 64u) && baseSlotBlocks[s].active.test_bit(prop);
       }
        inline bool is_property_keyframed(u32 slot, prop::Id prop) const noexcept
       {
           return (prop < prop::STANDARD_PROP_COUNT) && slotKfProps[clamp_slot(slot)].test_bit(prop);
       }
        inline bool is_property_important(u32 slot, prop::Id prop) const noexcept
       {
           return (prop < prop::STANDARD_PROP_COUNT) && slotImportantProps[clamp_slot(slot)].test_bit(prop);
       }
        // Stores the total project duration used by timeline consumers.
       inline void set_duration(TimePoint durMs)
       {
           projectDurationMs = durMs;
           temporalTable.dirty = true;
           touch();
       }
       // Returns the configured project duration in milliseconds.
       inline TimePoint duration() const { return projectDurationMs; }
       // Returns the timestamp associated with the current state.
       inline TimePoint time() const { return currentTimeMs; }
       // Returns the current history-linked state record.
       inline StateInfo<Mask> *state() const { return st; }
       // Tests whether any non-empty media type has a configured slot.
       inline bool has_items() const
       {
           return populated_slots().any();
       }
       inline const Mask& populated_slots() const noexcept {
           return byTypeBB[ALL_ITEMS];
       }
       inline bool empty(u32 slot) const noexcept {
           return !byTypeBB[ALL_ITEMS].test_bit(slot);
       }
       // Returns the active-slot mask directly via rootState_ invariant (0 null check, 0 copy!).
       [[nodiscard]] [[gnu::always_inline]] inline const Mask& active_items() const noexcept {
           return st->activeBB;
       }
       [[nodiscard]] [[gnu::always_inline]] inline u32 current_regime_id() const noexcept {
           return lastRegimeId_;
       }
       [[nodiscard]] [[gnu::always_inline]] inline const RegimeEntry& current_regime() const noexcept {
           return temporalTable.entry(lastRegimeId_);
       }
       [[nodiscard]] [[gnu::always_inline]] inline u64 regime_token() const noexcept {
           return regimeToken_;
       }
       [[nodiscard]] [[gnu::always_inline]] inline u32 current_live_visual_count() const noexcept {
           return temporalTable.entry(lastRegimeId_).liveVisualCount;
       }
       [[gnu::always_inline]] inline void invalidate_horizon() noexcept {
           horizonStart_ = 1;
           horizonEnd_   = 0;
           lastTopoId_   = INVALID_U32;
           ++regimeToken_;
       }
       // Returns the number of populated, sorted z-level bitboards.
       inline u32 z_bucket_count() const { return zBucketCount; }
       // Returns one sorted z-level value.
       inline i32 z_bucket_level(u32 index) const
       {
           return index < zBucketCount ? zBucketLevels[index] : 0;
       }
       // Returns the slots sharing one z level as a bitboard.
       inline Mask z_bucket(u32 index) const
       {
           return index < zBucketCount ? Mask(zBuckets[index]) : Mask{};
       }
       // Non-owning 0-copy view into zBuckets[index] (for 1-pass Lazy BitExpr)
       [[nodiscard]] [[gnu::always_inline]] inline stockcut::Mask<const u64*> z_bucket_view(u32 index) const noexcept
       {
           return (index < zBucketCount) ? zBuckets[index] : stockcut::Mask<const u64*>{};
       }
       // Returns active audio/video slots used by browser media synchronization.
       inline Mask active_media_items() const
       {
           return Mask(st->activeBB & (byTypeBB[static_cast<u32>(MediaType::Audio)] | byTypeBB[static_cast<u32>(MediaType::Video)]));
       }
       // Returns active audio slots.
       inline Mask active_audio_items() const
       {
           return Mask(st->activeBB & by_type_bb<MediaType::Audio>());
       }
        // Bitboard of intrinsic dynamic tracks (Video, Audio, Effect, Spin, Bass).
        inline const Mask& intrinsic_dynamic_bb() const noexcept
        {
            return byDynamicAxisBB[static_cast<u32>(DynamicAxis::Intrinsic)];
        }
       // Bitboard of visual-only intrinsic dynamic tracks (excludes Audio).
        inline const Mask& intrinsic_visual_dynamic_bb() const noexcept
        {
            return byDynamicAxisBB[static_cast<u32>(DynamicAxis::IntrinsicVisual)];
        }
        inline void mark_slot_intrinsic_visual(u32 slot) noexcept
        {
            if (slot >= capacity_slots()) return;
            if (__builtin_expect(byDynamicAxisBB[static_cast<u32>(DynamicAxis::IntrinsicVisual)].test_bit(slot), 1)) return;
            byNatureBB[static_cast<u32>(DynamicNature::IntrinsicStatic)].clear_bit(slot);
            byNatureBB[static_cast<u32>(DynamicNature::IntrinsicDynamic)].set_bit(slot);
            byDynamicAxisBB[static_cast<u32>(DynamicAxis::Intrinsic)].set_bit(slot);
            byDynamicAxisBB[static_cast<u32>(DynamicAxis::IntrinsicVisual)].set_bit(slot);
            cachedContinuousTracksBB.set_bit(slot);
            hasIntrinsicVisual_ = true;
            temporalTable.dirty = true;
            invalidate_horizon();
        }
       // Bitboard of keyframe-driven tracks (both intrinsic-static and intrinsic-dynamic items).
        inline const Mask& keyframe_dynamic_bb() const noexcept
        {
            return byDynamicAxisBB[static_cast<u32>(DynamicAxis::Keyframe)];
        }
       // Bitboard of visual-only keyframe-driven tracks (excludes Audio volume keyframes).
        inline const Mask& keyframe_visual_dynamic_bb() const noexcept
        {
            return byDynamicAxisBB[static_cast<u32>(DynamicAxis::KeyframeVisual)];
        }
               // Bitboard of all visual tracks that can exhibit variation across time.
        inline const Mask& continuous_tracks_bb() const noexcept
        {
            return cachedContinuousTracksBB;
        }
        [[gnu::always_inline]] inline void ensure_z_shadows() const noexcept {
            if (__builtin_expect(zShadowsDirty_, 0)) {
                const_cast<Position*>(this)->rebuild_z_shadows();
            }
        }
        // Bitboard of all active visual slots with strictly lower Z-order than slot (O(1) Prefix-Z Bank, 0 NxN matrix!).
        inline Mask z_shadow_bb(u32 slot) const noexcept
        {
            ensure_z_shadows();
            return Mask(zPrefixBelow_[slotZLevel_[clamp_slot(slot)]]);
        }
        [[nodiscard]] [[gnu::always_inline]] inline stockcut::Mask<const u64*> z_shadow_view(u32 slot) const noexcept
        {
            ensure_z_shadows();
            return zPrefixBelow_[slotZLevel_[clamp_slot(slot)]];
        }
        // Bitboard of all slots that are static fullscreen opaque blockers.
        inline const Mask& static_fullscreen_blockers_bb() const noexcept
        {
            return staticFullscreenBlockersBB;
        }
        // Bitboard of 8x8 spatial tiles covered by static slot.
        inline Bitboard static_tile_footprint_bb(u32 slot) const noexcept
        {
            return staticLayout[clamp_slot(slot)].tileFootprint;
        }
        [[nodiscard]] inline i32 effective_order_key(u32 slot) const noexcept {
            const u32 s = clamp_slot(slot);
            return explicitOrderKeyBB_.test_bit(s) ? slotOrderKey_[s] : items[s].zIndex;
        }
        inline void set_slot_order_key(u32 slot, i32 orderKey) noexcept {
            ensure_slot_capacity(slot + 1u);
            const u32 s = clamp_slot(slot);
            const bool inZ = visualSlotsBB.test_bit(s);
            if (inZ) remove_z_order_slot(s);
            slotOrderKey_[s] = orderKey;
            explicitOrderKeyBB_.set_bit(s);
            if (inZ) insert_z_order_slot(s);
            zShadowsDirty_ = true;
            if (inZ) touch();
        }
        inline void set_non_occluder_mask(const Mask& m) noexcept {
            nonOccluderSlotsBB_ = m;
            zShadowsDirty_ = true;
        }
        [[nodiscard]] [[gnu::always_inline]] inline const Mask& non_occluder_bb() const noexcept {
            return nonOccluderSlotsBB_;
        }
        [[nodiscard]] inline u32 z_rank_count() const noexcept { ensure_z_shadows(); return zRankCount_; }
        [[nodiscard]] inline u32 z_rank_to_slot(u32 rank) const noexcept { ensure_z_shadows(); return zRankToSlot_[clamp_slot(rank)]; }
        [[nodiscard]] inline u32 slot_to_z_rank(u32 slot) const noexcept { ensure_z_shadows(); return slotToZRank_[clamp_slot(slot)]; }
        [[nodiscard]] inline u32 base_bg_insert_rank() const noexcept { ensure_z_shadows(); return baseBgInsertRank_; }
        [[gnu::noinline]] inline void rebuild_z_shadows() noexcept
        {
            const u32 maskDepth = (capacity_slots() + 63u) >> 6;
            const u32 prefixRows = (zBucketCount > 0u) ? zBucketCount : 1u;
            zPrefixBelow_.reshape(prefixRows, maskDepth);
            zPrefixBelow_.clear_all();

            Mask accum{};
            u32 rank = 0u;
            u32 bgRank = 0u;
            bool bgRankFound = false;
            TimePoint minVisualStart = TIME_MAX_SENTINEL_I64;
            TimePoint maxVisualEnd   = TIME_MIN_SENTINEL_I64;
            constexpr i32 BASE_BG_Z = -1;
            for (u32 level = 0; level < zBucketCount; ++level)
            {
                if (!bgRankFound && zBucketLevels[level] >= BASE_BG_Z)
                {
                    bgRank = rank;
                    bgRankFound = true;
                }
                zPrefixBelow_[level] = accum;
                zBuckets[level].for_each_active([this, level, &rank, &minVisualStart, &maxVisualEnd](u32 slot) {
                    slotZLevel_[slot]  = static_cast<u16>(level);
                    zRankToSlot_[rank] = static_cast<SlotIdx>(slot);
                    slotToZRank_[slot] = static_cast<SlotIdx>(rank);
                    const TimePoint s0 = items[slot].startMs;
                    const TimePoint s1 = items[slot].endMs;
                    if (s0 < minVisualStart) minVisualStart = s0;
                    if (s1 > maxVisualEnd)   maxVisualEnd   = s1;
                    ++rank;
                });
                accum |= zBuckets[level];
            }
            if (!bgRankFound) bgRank = rank;
            zRankCount_ = static_cast<SlotIdx>(rank);
            baseBgInsertRank_ = static_cast<SlotIdx>(bgRank);
            zShadowsDirty_ = false;

            // ================================================================
            // KHÁM PHÁ CHE KHUẤT KHÔNG GIAN ĐA TẦNG (O(N) TOP-DOWN MONOTONIC SWEEP)
            // Duyệt 1 pass từ Z cao nhất xuống Z thấp nhất:
            //   - fullSpanUpper (u64): union các occluder phủ toàn thời lượng -> O(1) check.
            //   - occBuf (compact 24B Occ[]): chỉ chứa partial-span occluder chưa bị nuốt bởi fullSpanUpper.
            //   - Early break ngay khi (myCoverage & ~accum) == 0ULL.
            // ================================================================
            staticOccludedSlotsBB.clear();
            if (zBucketCount > 0)
            {
                struct Occ {
                    TimePoint startMs;
                    TimePoint endMs;
                    u64       inner;
                };
                u64 fullSpanUpper = 0ULL;
                u64 anyPartialUpper = 0ULL;
                TimePoint occMaxDur = 0;
                AlignedPtr<Occ[]> occBuf;
                u32 occCount = 0u;

                for (i32 level = static_cast<i32>(zBucketCount) - 1; level >= 0; --level)
                {
                    zBuckets[level].for_each_active([&](u32 slot) {
                        auto &sl = staticLayout[slot];
                        const Bitboard myCoverage = sl.tileFootprint;
                        if (nonOccluderSlotsBB_.test_bit(slot))
                        {
                            slotVisibleTiles[slot] = myCoverage;
                            sl.isFullyOccluded = 0;
                            sl.isPartiallyOccluded = 0;
                            return;
                        }
                        const u64 covBits = myCoverage.value;
                        u64 accumUpper = fullSpanUpper;
                        if (occCount > 0u && ((covBits & anyPartialUpper & ~accumUpper) != 0ULL))
                        {
                            const TimePoint myStart = items[slot].startMs;
                            const TimePoint myEnd   = items[slot].endMs;
                            if ((myEnd - myStart) <= occMaxDur)
                            {
                                const Occ* oc = occBuf.get();
                                for (u32 i = 0u; i < occCount; ++i)
                                {
                                    if (oc[i].startMs <= myStart && oc[i].endMs >= myEnd)
                                    {
                                        accumUpper |= oc[i].inner;
                                        if ((covBits & ~accumUpper) == 0ULL) break;
                                    }
                                }
                            }
                        }

                        const Bitboard myVisible(covBits & ~accumUpper);
                        slotVisibleTiles[slot] = myVisible;
                        if (covBits != 0ULL && myVisible.value == 0ULL)
                        {
                            sl.isFullyOccluded = 1;
                            sl.isPartiallyOccluded = 0;
                            staticOccludedSlotsBB.set_bit(slot);
                        }
                        else if (myVisible.value != covBits && myVisible.value != 0ULL)
                        {
                            sl.isFullyOccluded = 0;
                            sl.isPartiallyOccluded = 1;
                            double scX = 0.0, scY = 0.0, scW = 0.0, scH = 0.0;
                            if (myVisible.to_scissor_box(stageW, stageH, scX, scY, scW, scH))
                            {
                                slotScissorBoxes[slot] = Rect<float>{
                                    static_cast<float>(scX),
                                    static_cast<float>(scY),
                                    static_cast<float>(scX + scW),
                                    static_cast<float>(scY + scH)
                                };
                            }
                        }
                        else
                        {
                            sl.isFullyOccluded = 0;
                            sl.isPartiallyOccluded = 0;
                        }
                    });

                    // Commit occluders ở tầng hiện tại cho các tầng thấp hơn (uLevel > level)
                    if (level > 0 && fullSpanUpper != ~0ULL)
                    {
                        zBuckets[level].for_each_active([&](u32 slot) {
                            if (nonOccluderSlotsBB_.test_bit(slot)) return;
                            const u64 inner = staticLayout[slot].innerFootprint.value;
                            if ((inner & ~fullSpanUpper) == 0ULL) return;
                            const TimelineItem& it = items[slot];
                            if (it.startMs <= minVisualStart && it.endMs >= maxVisualEnd)
                            {
                                fullSpanUpper |= inner;
                            }
                            else
                            {
                                if (!occBuf) occBuf = make_unique_aligned_uninit<Occ[]>(rank > 0u ? rank : 1u);
                                if (occCount > 0u &&
                                    occBuf[occCount - 1u].startMs == it.startMs &&
                                    occBuf[occCount - 1u].endMs   == it.endMs)
                                {
                                    occBuf[occCount - 1u].inner |= inner;
                                }
                                else
                                {
                                    occBuf[occCount++] = Occ{ it.startMs, it.endMs, inner };
                                }
                                anyPartialUpper |= inner;
                                const TimePoint dur = it.endMs - it.startMs;
                                if (dur > occMaxDur) occMaxDur = dur;
                            }
                        });
                    }
                }
            }
        }
        inline void recompute_slot_static_occlusion(u32 slot) noexcept
        {
            slot = clamp_slot(slot);
            const TimelineItem &it = items[slot];
            staticFullscreenBlockersBB.clear_bit(slot);
            auto &sl = staticLayout[slot];
            sl.tileFootprint = 0ULL;
            sl.innerFootprint = 0ULL;
            if (it.type == MediaType::None) return;
            // Stockfish ordinal range check: MediaType::Background(1)..Text(5) in 1 sub+cmp!
            const bool isVisual = (static_cast<u32>(it.type) - 1u) < 5u;
            if (!isVisual) return;

            const Spec* sp = specs_.at(slot);
            const bool isProj = (sp != nullptr) && sp->has_project();
            const bool noKeyframeVariation = (sl.varyingProps == 0ULL);
            const bool noRotation = (it.rotateDeg == 0.0f && it.spinSpeed == 0.0f);
            const Surface* sf = surfaces_.find(slot);
            const bool noSurfaceAlpha = !sf || !surf::has_alpha_cut(*sf);
            const float baseOpacity = baseSlotBlocks[slot].template get_value<float, text_reg::OPACITY>();
            const bool solidColorOpaque = (it.type != MediaType::Background) || ((it.resourceId >> 24) == 255u);
            const bool canOcclude = !isProj && noKeyframeVariation && noRotation && noSurfaceAlpha && solidColorOpaque &&
                                    (baseOpacity >= OPACITY_OPAQUE_MIN) &&
                                    (it.type != MediaType::Text) && (it.type != MediaType::Path);
            const bool isStaticFullscreen = canOcclude &&
                                            (it.baseX <= 0.0f) && (it.baseY <= 0.0f) &&
                                            (it.baseX + it.baseW >= stageW) && (it.baseY + it.baseH >= stageH);
            const Rect<float>& aabb = sl.aabb;
            if (isStaticFullscreen)
            {
                staticFullscreenBlockersBB.set_bit(slot);
                sl.tileFootprint = ~0ULL;
                sl.innerFootprint = ~0ULL;
            } else {
                sl.tileFootprint = Bitboard::FromAABBT<Bitboard::SpatialCoverage::ExactAABB>(
                    aabb.x0, aabb.y0, aabb.x1, aabb.y1, stageW, stageH
                );
                sl.innerFootprint = canOcclude
                    ? Bitboard::FromAABBT<Bitboard::SpatialCoverage::ConservativeInner>(
                          aabb.x0, aabb.y0, aabb.x1, aabb.y1, stageW, stageH)
                    : Bitboard(0ULL);
            }
        }
        // Hash chuẩn dùng chung với Timeline::PlanTT (khớp 100% với runtime.cpp::hash_slot_mask)
        template <typename MaskSrc>
        [[nodiscard]] static inline u64 hash_regime_mask(const MaskSrc& m) noexcept {
            u64 h = m.fixed_word(0);
            if constexpr (MaskSrc::kFixedWords > 1u) {
                u64 hi = 0ULL;
                for (u32 b = 1u; b < MaskSrc::kFixedWords; ++b) hi |= m.fixed_word(b);
                if (hi != 0ULL) [[unlikely]] {
                    for (u32 b = 1u; b < MaskSrc::kFixedWords; ++b) {
                        const u64 w = m.fixed_word(b);
                        if (w != 0ULL) h = hzobrist_mix64(h ^ (w + static_cast<u64>(b) * HASH_GOLDEN_64));
                    }
                }
            }
            if (m.has_tail()) [[unlikely]] {
                const u32 wc = m.word_count();
                const u64 ts = m.tail_summary();
                u64 lo = ts & ~(1ULL << 63u);
                while (lo != 0ULL) {
                    const u32 ew = BitOps<u64>::pop_lsb(lo);
                    const u32 b = MaskSrc::kFixedWords + ew;
                    if (b >= wc) break;
                    const u64 w = m.word(b);
                    if (w != 0ULL) h = hzobrist_mix64(h ^ (w + static_cast<u64>(b) * HASH_GOLDEN_64));
                }
                if ((ts & (1ULL << 63u)) != 0ULL) [[unlikely]] {
                    for (u32 b = MaskSrc::kFixedWords + 63u; b < wc; ++b) {
                        const u64 w = m.word(b);
                        if (w != 0ULL) h = hzobrist_mix64(h ^ (w + static_cast<u64>(b) * HASH_GOLDEN_64));
                    }
                }
            }
            return h;
        }

        // Compile-Time Window Culling Analysis (Cold Path):
        // Kiểm tra Conservative Swept Spatial Envelope (Kinematic) và Alpha-Zero Dead Window trên [winStart, winEnd)
        [[nodiscard]] inline bool is_slot_culled_in_window(u32 slot, TimePoint winStart, TimePoint winEnd) const noexcept {
            if (hookedSlotsBB.test_bit(slot)) return false;
            if (const Spec* sp = specs_.at(slot); sp && sp->has_project()) return false;
            const auto& sl = staticLayout[slot];
            const TimelineItem& it = items[slot];
            const Track& tr = tracks[slot];
            const i32 relStart = static_cast<i32>(winStart - it.startMs);
            const i32 relEnd   = static_cast<i32>(winEnd - it.startMs);

            // Lớp 3: Alpha-Zero Dead Window (chỉ kích hoạt khi không có StyleSegment ghi đè opacity)
            if (styleSegmentCount == 0u) {
                if (sl.mode == TrackMode::Static) {
                    if (baseSlotBlocks[slot].reg[text_reg::OPACITY] <= OPACITY_EPSILON) return true;
                } else if (tr.count > 1u && tr.has_frames() && keyframeArena.buffer &&
                           (tr.animRegMaskLo & (1u << text_reg::OPACITY)) != 0u) {
                    TextBlock b0 = baseSlotBlocks[slot];
                    TextBlock b1 = baseSlotBlocks[slot];
                    tr.eval_direct(keyframeArena, relStart, b0);
                    tr.eval_direct(keyframeArena, relEnd,   b1);
                    float maxOp = stockcut::max(b0.reg[text_reg::OPACITY], b1.reg[text_reg::OPACITY]);
                    if (maxOp <= OPACITY_EPSILON) {
                        const i32* times = tr.times_ptr(keyframeArena);
                        for (u32 i = 0u; i < tr.count; ++i) {
                            const i32 kt = times[i + 1u];
                            if (kt > relStart && kt < relEnd) {
                                TextBlock bk = baseSlotBlocks[slot];
                                tr.eval_direct(keyframeArena, kt, bk);
                                if (bk.reg[text_reg::OPACITY] > maxOp) maxOp = bk.reg[text_reg::OPACITY];
                                if (maxOp > OPACITY_EPSILON) break;
                            }
                        }
                        if (maxOp <= OPACITY_EPSILON) return true;
                    }
                }
            }

            // Lớp 2: Conservative Swept Spatial Envelope cho Kinematic (không xoay, có đủ 4 biên AABB [0..3])
            if (sl.mode == TrackMode::Kinematic &&
                it.type != MediaType::Background &&
                it.rotateDeg == 0.0f && it.spinSpeed == 0.0f && sl.rotateFlags == 0u &&
                tr.count > 1u && tr.has_frames() && keyframeArena.buffer &&
                (tr.animRegMaskLo & (1u << text_reg::ROTATE_DEG)) == 0u &&
                (tr.animRegMaskLo & 0x0Fu) == 0x0Fu) {
                constexpr float PADDING_HALO = 32.0f;
                TextBlock b0 = baseSlotBlocks[slot];
                TextBlock b1 = baseSlotBlocks[slot];
                tr.eval_direct(keyframeArena, relStart, b0);
                tr.eval_direct(keyframeArena, relEnd,   b1);
                float minX0 = stockcut::min(b0.reg[0], b1.reg[0]);
                float minY0 = stockcut::min(b0.reg[1], b1.reg[1]);
                float maxX1 = stockcut::max(b0.reg[2], b1.reg[2]);
                float maxY1 = stockcut::max(b0.reg[3], b1.reg[3]);
                const i32* times = tr.times_ptr(keyframeArena);
                for (u32 i = 0u; i < tr.count; ++i) {
                    const i32 kt = times[i + 1u];
                    if (kt > relStart && kt < relEnd) {
                        TextBlock bk = baseSlotBlocks[slot];
                        tr.eval_direct(keyframeArena, kt, bk);
                        if (bk.reg[0] < minX0) minX0 = bk.reg[0];
                        if (bk.reg[1] < minY0) minY0 = bk.reg[1];
                        if (bk.reg[2] > maxX1) maxX1 = bk.reg[2];
                        if (bk.reg[3] > maxY1) maxY1 = bk.reg[3];
                    }
                }
                if ((maxX1 + PADDING_HALO <= 0.0f) || (minX0 - PADDING_HALO >= stageW) ||
                    (maxY1 + PADDING_HALO <= 0.0f) || (minY0 - PADDING_HALO >= stageH)) {
                    return true;
                }
            }
            return false;
        }

        // Xây dựng TemporalRegimeTable + Direct Directory + 3-Layer Speculative Culling (0 overflow, unbounded duration)
        inline void rebuild_temporal_index()
        {
            ensure_z_shadows();
            const Mask& popMask = populated_slots();
            const u32 popCount = popMask.popcount();
            const u32 maskDepth = (popMask.depth() > 0u) ? popMask.depth() : 1u;

            // Thu thập mọi mốc thời gian [startMs, endMs) + Differential Sweep-Line Edges + Pre-classified Culling Masks
            // Biến O(R * N) scan_active_slots + baseZobrist + Layer-1/2/3 thành O(N log N + R)!
            struct Edge {
                TimePoint t;
                u32       slotFlag; // (slot << 1) | isEnter
            };
            const auto& fxArena = fxArena_;
            const auto& ua = units_;
            const u32 fxEvCap = fxArena.has_kf() ? (fxArena.kfCount * 2u) : 0u;
            const u32 maxEvents = popCount * 7u + fxEvCap + styleSegmentCount * 2u + 2u;
            AlignedPtr<TimePoint[]> events = make_unique_aligned_uninit<TimePoint[]>(maxEvents);
            AlignedPtr<Edge[]>      edges  = make_unique_aligned_uninit<Edge[]>(popCount * 2u + 1u);
            u32 evCount   = 0u;
            u32 edgeCount = 0u;
            events[evCount++] = 0;
            TimePoint maxEnd = projectDurationMs;

            Mask tmpActive;
            Mask layer1BlockersBB = staticFullscreenBlockersBB;
            Mask staticCullBB = staticOffscreenBB;
            Mask dynCullCandidatesBB;
            u32 runningActiveCount = 0u;
            u32 runningVisualCount = 0u;
            Key runningBaseZobrist = 0ULL;
            const bool noStyleSegs = (styleSegmentCount == 0u);

            popMask.for_each_active([&](u32 s) {
                const TimelineItem& it = items[s];
                if (it.endMs <= it.startMs) return;
                if (it.endMs > maxEnd) maxEnd = it.endMs;
                if (it.startMs > 0 && evCount < maxEvents) events[evCount++] = it.startMs;
                if (it.endMs   > 0 && evCount < maxEvents) events[evCount++] = it.endMs;

                // Phát Differential Sweep-Line Edges cho active-set [startMs, endMs) trên miền t >= 0
                const bool isVis = visualSlotsBB.test_bit(s);
                if (it.endMs > 0) {
                    if (it.startMs <= 0) {
                        tmpActive.set_bit(s);
                        ++runningActiveCount;
                        if (isVis) {
                            ++runningVisualCount;
                            runningBaseZobrist ^= staticLayout[s].staticZobristKey;
                        }
                        edges[edgeCount++] = Edge{ it.endMs, s << 1u };
                    } else {
                        edges[edgeCount++] = Edge{ it.startMs, (s << 1u) | 1u };
                        edges[edgeCount++] = Edge{ it.endMs,   s << 1u };
                    }
                }

                // Tiền phân loại Blocker & Static/Dynamic Cull Candidates 1 lần duy nhất O(N)
                if (isVis) {
                    const auto& sl = staticLayout[s];
                    if (it.type == MediaType::Background &&
                        sl.varyingProps == 0u &&
                        sl.innerFootprint.value != 0ULL &&
                        baseSlotBlocks[s].template get_value<float, text_reg::OPACITY>() >= OPACITY_OPAQUE_MIN) {
                        layer1BlockersBB.set_bit(s);
                    }
                    const bool unhooked = !hookedSlotsBB.test_bit(s);
                    const Spec* sp = unhooked ? specs_.at(s) : nullptr;
                    const bool noProj = unhooked && !(sp && sp->has_project());
                    if (noProj) {
                        const Track& tr = tracks[s];
                        if (noStyleSegs && sl.mode == TrackMode::Static &&
                            baseSlotBlocks[s].reg[text_reg::OPACITY] <= OPACITY_EPSILON) {
                            staticCullBB.set_bit(s);
                        } else if (tr.count > 1u && tr.has_frames() && keyframeArena.buffer) {
                            const bool opAnim = noStyleSegs && ((tr.animRegMaskLo & (1u << text_reg::OPACITY)) != 0u);
                            const bool kinBox = (sl.mode == TrackMode::Kinematic &&
                                                 it.type != MediaType::Background &&
                                                 it.rotateDeg == 0.0f && it.spinSpeed == 0.0f && sl.rotateFlags == 0u &&
                                                 (tr.animRegMaskLo & (1u << text_reg::ROTATE_DEG)) == 0u &&
                                                 (tr.animRegMaskLo & 0x0Fu) == 0x0Fu);
                            if (opAnim || kinBox) dynCullCandidatesBB.set_bit(s);
                        }
                    }
                }

                auto pushTrackKfBounds = [&](const Track& tk) noexcept {
                    if (tk.count > 1u && tk.has_frames() && keyframeArena.buffer) {
                        const i32* times = tk.times_ptr(keyframeArena);
                        const TimePoint kfStart = it.startMs + static_cast<TimePoint>(times[1u]);
                        const TimePoint kfEnd   = it.startMs + static_cast<TimePoint>(times[tk.count]);
                        if (kfStart > it.startMs && kfStart < it.endMs && kfStart > 0 && evCount < maxEvents) events[evCount++] = kfStart;
                        if (kfEnd   > it.startMs && kfEnd   < it.endMs && kfEnd   > 0 && evCount < maxEvents) events[evCount++] = kfEnd;
                    }
                };
                pushTrackKfBounds(tracks[s]);
                if (surfAnimBB_.test_bit(s)) {
                    if (const auto* st = surfTracks_.find(s)) pushTrackKfBounds(*st);
                }
                if (__builtin_expect(fxArena.has_kf() && cn::fx_cnt(ctrls[s]) > 0u, 0)) {
                    fxArena.for_each_in(ctrls[s], [&](u32, u16 fxSlot, const Fx&) noexcept {
                        if (const Track* ftk = fxArena.kf_track(fxSlot)) pushTrackKfBounds(*ftk);
                    });
                }
                if (__builtin_expect(ua.has(s), 0)) {
                    if (const unit::Slot* sd = ua.slot(s); sd && (sd->flags & unit::sf::CAN_SETTLE) && sd->maxSettleMs > 0.0f) {
                        const TimePoint settleT = it.startMs + static_cast<TimePoint>(std::ceil(sd->maxSettleMs));
                        if (settleT > it.startMs && settleT < it.endMs && settleT > 0 && evCount < maxEvents) {
                            events[evCount++] = settleT;
                        }
                    }
                }
            });
            layer1BlockersBB -= nonOccluderSlotsBB_;

            for (u32 i = 0u; i < styleSegmentCount; ++i) {
                const StyleSegment& seg = styleSegments[i];
                if (seg.endMs <= seg.startMs) continue;
                if (seg.endMs > maxEnd) maxEnd = seg.endMs;
                if (seg.startMs > 0) events[evCount++] = seg.startMs;
                if (seg.endMs   > 0) events[evCount++] = seg.endMs;
            }
            if (maxEnd > 0) events[evCount++] = maxEnd;

            // Sắp xếp và khử trùng lặp mốc thời gian + sắp xếp Differential Sweep-Line Edges O(N log N)
            std::sort(events.get(), events.get() + evCount);
            if (edgeCount > 1u) {
                std::sort(edges.get(), edges.get() + edgeCount,
                          [](const Edge& a, const Edge& b) noexcept { return a.t < b.t; });
            }
            u32 uniqCount = 0u;
            for (u32 i = 0u; i < evCount; ++i) {
                if (uniqCount == 0u || events[i] != events[uniqCount - 1u]) {
                    events[uniqCount++] = events[i];
                }
            }

            const u32 spanCount    = (uniqCount >= 2u) ? (uniqCount - 1u) : 0u;
            const u32 totalRegimes = spanCount + 2u; // [0]=pre-zero, [1..spanCount]=active spans, [spanCount+1]=tail
            const u32 tailId       = spanCount + 1u;
            const TimePoint finalEndMs = (uniqCount > 0u) ? events[uniqCount - 1u] : 0;

            // Dynamic shift cho Direct Directory: <= 4096 buckets bất kể video dài 10 giây hay 10 giờ
            u32 shift = TIME_CHUNK_SHIFT;
            while (shift < 24u && finalEndMs > 0 && ((static_cast<u64>(finalEndMs) >> shift) + 1u) > RegimeTableT::kMaxDirBuckets) {
                ++shift;
            }
            const u32 bucketCount = (finalEndMs > 0) ? (static_cast<u32>(static_cast<u64>(finalEndMs) >> shift) + 1u) : 1u;
            temporalTable.prepare_rebuild(totalRegimes, bucketCount, shift, maskDepth);

            // Regime 0: Pre-zero sentinel [TIME_MIN, 0)
            {
                RegimeEntry& e0 = temporalTable.entry(0u);
                e0 = RegimeEntry{};
                e0.tStart = TIME_MIN_SENTINEL_I64;
                e0.tEnd   = 0;
                e0.activeBgSlot = static_cast<u16>(BG_SENTINEL);
            }

            // Nướng 3-Layer Culling + Pre-Baked Execution Schedule theo Differential Sweep-Line O(N log N + R)
            Mask tmpKf;
            Mask tmpOcc;
            Mask tmpCulled;
            Mask tmpVarying;
            const Mask& kfCandidates = cachedKfDynAll;
            const bool hasAnyKf      = kfCandidates.any();
            const bool hasAnyDynCull = dynCullCandidatesBB.any();
            const bool hasAnyBlocker = layer1BlockersBB.any();

            u32 edgeIdx = 0u;
            u16 prevBgSlot = static_cast<u16>(BG_SENTINEL);
            u64 prevActiveHash = 0ULL;
            u64 prevAccumOpaque = 0ULL;
            u32 curTopoId = 0u;
            u32 prevStyleSeg = INVALID_U32;
            Mask prevCulled;

            for (u32 r = 1u; r <= spanCount; ++r) {
                const TimePoint tStart = events[r - 1u];
                const TimePoint tEnd   = events[r];
                RegimeEntry& e = temporalTable.entry(r);
                e = RegimeEntry{};
                e.tStart      = tStart;
                e.tEnd        = tEnd;
                e.styleSegIdx = find_style_segment(tStart);

                // Cập nhật active-set vi sai O(delta edges) thay cho scan_active_slots O(N)!
                bool activeChanged = (r == 1u);
                while (edgeIdx < edgeCount && edges[edgeIdx].t <= tStart) {
                    const u32 sf = edges[edgeIdx++].slotFlag;
                    const u32 s  = sf >> 1u;
                    const bool isVis = visualSlotsBB.test_bit(s);
                    if ((sf & 1u) != 0u) {
                        tmpActive.set_bit(s);
                        ++runningActiveCount;
                        if (isVis) {
                            ++runningVisualCount;
                            runningBaseZobrist ^= staticLayout[s].staticZobristKey;
                        }
                    } else {
                        tmpActive.clear_bit(s);
                        --runningActiveCount;
                        if (isVis) {
                            --runningVisualCount;
                            runningBaseZobrist ^= staticLayout[s].staticZobristKey;
                        }
                    }
                    activeChanged = true;
                }

                temporalTable.active_bb(r) = tmpActive;
                e.activeCount       = static_cast<u16>(runningActiveCount);
                e.baseZobrist       = runningBaseZobrist;
                e.activeVisualCount = static_cast<u16>(runningVisualCount);

                // Chỉ tính lại BG / Hash / Layer-1 Occlusion khi active-set thực sự biến đổi!
                if (activeChanged) {
                    prevBgSlot     = static_cast<u16>(eval_active_bg_from_bb(tmpActive));
                    prevActiveHash = hash_regime_mask(tmpActive);

                    // LAYER 1: Composite 64-bit Tile Occlusion (O(1) skip khi 0 blocker, O(1) zPrefixBelow_ bulk OR khi full-opaque!)
                    tmpOcc = tmpActive & staticOccludedSlotsBB;
                    u64 accumOpaque = 0ULL;
                    if (hasAnyBlocker && (tmpActive & layer1BlockersBB).any()) {
                        i32 topBlockerLevel = -1;
                        (tmpActive & layer1BlockersBB).for_each_active([this, &topBlockerLevel](u32 s) {
                            const i32 lv = static_cast<i32>(slotZLevel_[s]);
                            if (lv > topBlockerLevel) topBlockerLevel = lv;
                        });
                        for (i32 level = topBlockerLevel; level >= 0; --level) {
                            if (accumOpaque == ~0ULL) {
                                tmpOcc |= ((tmpActive & (zBuckets[static_cast<u32>(level)] | zPrefixBelow_[static_cast<u32>(level)])) - nonOccluderSlotsBB_);
                                break;
                            }
                            u64 pendingZBandOpaque = 0ULL;
                            if (accumOpaque == 0ULL) {
                                (zBuckets[static_cast<u32>(level)] & tmpActive & layer1BlockersBB).for_each_active([&](u32 slot) {
                                    pendingZBandOpaque |= staticLayout[slot].innerFootprint.value;
                                });
                            } else {
                                ((zBuckets[static_cast<u32>(level)] & tmpActive) - nonOccluderSlotsBB_).for_each_active([&](u32 slot) {
                                    const auto& sl = staticLayout[slot];
                                    if (sl.mode == TrackMode::Static &&
                                        sl.tileFootprint.value != 0ULL &&
                                        (sl.tileFootprint.value & ~accumOpaque) == 0ULL) {
                                        tmpOcc.set_bit(slot);
                                        return;
                                    }
                                    if (layer1BlockersBB.test_bit(slot)) {
                                        pendingZBandOpaque |= sl.innerFootprint.value;
                                    }
                                });
                            }
                            accumOpaque |= pendingZBandOpaque;
                        }
                    }
                    prevAccumOpaque = accumOpaque;
                }
                e.activeBgSlot = prevBgSlot;
                e.activeHash   = prevActiveHash;
                e.opaqueTiles  = Bitboard(prevAccumOpaque);
                temporalTable.occ_bb(r) = tmpOcc;

                tmpKf.clear();
                if (hasAnyKf) {
                    (tmpActive & kfCandidates).for_each_active([this, tStart, tEnd, &tmpKf](u32 s) {
                        if (is_slot_keyframe_varying_in_window(s, tStart, tEnd)) {
                            tmpKf.set_bit(s);
                        }
                    });
                }
                temporalTable.kf_bb(r) = tmpKf;

                // LAYER 2 & 3: O(1) SIMD static cull (Offscreen | Alpha-Zero) + chỉ thăm dynCullCandidatesBB!
                tmpCulled = tmpOcc | (tmpActive & staticCullBB);
                if (hasAnyDynCull) {
                    ((tmpActive & dynCullCandidatesBB) - tmpCulled).for_each_active([&](u32 s) {
                        if (is_slot_culled_in_window(s, tStart, tEnd)) {
                            tmpCulled.set_bit(s);
                        }
                    });
                }
                temporalTable.culled_bb(r) = tmpCulled;

                // Nướng sẵn lớp tương đương topoId của (activeBB, occBB, culledBB, styleSegIdx)
                const bool culledChanged = activeChanged || (hasAnyDynCull && (tmpCulled != prevCulled));
                if (activeChanged || e.styleSegIdx != prevStyleSeg || culledChanged) {
                    ++curTopoId;
                    prevStyleSeg = e.styleSegIdx;
                    if (hasAnyDynCull) prevCulled = tmpCulled;
                }
                e.topoId = curTopoId;

                // Tập visual slot động còn sống (Audio không phá Static Horizon, đã loại sạch culled slots)
                const auto liveVisualExpr = (tmpActive & visualSlotsBB) - tmpCulled;
                tmpVarying = liveVisualExpr &
                             (byDynamicAxisBB[static_cast<u32>(DynamicAxis::IntrinsicVisual)] | tmpKf);
                temporalTable.varying_live_bb(r) = tmpVarying;

                // Nướng sẵn lịch thực thi (TrackMode, MediaType) vào bitmask 32-bit trong cacheline RegimeEntry!
                u32 pairMask = 0u;
                (tmpVarying - mediaOnlySlotsBB_).for_each_active([this, &pairMask](u32 s) {
                    const u32 m = static_cast<u32>(staticLayout[s].mode);
                    const u32 t = static_cast<u32>(items[s].type);
                    assert(m < TRACK_MODE_NB && t < MEDIA_TYPE_NB);
                    pairMask |= (1u << ((m << 3u) | t));
                });
                e.varyingPairMask  = pairMask;
                e.varyingPairCount = static_cast<u8>(__builtin_popcount(pairMask));

                const u32 liveVis = tmpCulled.empty() ? runningVisualCount : liveVisualExpr.popcount();
                e.liveVisualCount = static_cast<u16>(liveVis);
                u8 flags = REGIME_FLAG_NONE;
                if (tmpVarying.any())         flags |= REGIME_FLAG_VARYING_LIVE;
                if (prevAccumOpaque == ~0ULL) flags |= REGIME_FLAG_FULL_OPAQUE;
                if (liveVis > 0u)             flags |= REGIME_FLAG_HAS_LIVE_VIS;
                if (prevAccumOpaque != ~0ULL && (tmpVarying & byTypeBB[static_cast<u32>(MediaType::Background)]).any()) {
                    flags |= REGIME_FLAG_HAS_DYN_OPAQUE_BG;
                }
                if (e.styleSegIdx != INVALID_U32) {
                    flags |= REGIME_FLAG_HAS_STYLE;
                }
                if ((tmpVarying & mediaOnlySlotsBB_).any()) {
                    flags |= REGIME_FLAG_HAS_MEDIA_VARYING;
                }
                if (hasIntrinsicVisual_ &&
                    (tmpActive & byDynamicAxisBB[static_cast<u32>(DynamicAxis::IntrinsicVisual)]).any()) {
                    flags |= REGIME_FLAG_HAS_INTRINSIC;
                }
                e.flags = flags;
                if ((flags & REGIME_FLAG_VARYING_LIVE) == 0u) {
                    e.stepGen = static_cast<u8>(StepGen::STATIC_PURE);
                } else if ((flags & (REGIME_FLAG_HAS_DYN_OPAQUE_BG | REGIME_FLAG_HAS_STYLE)) != 0u) {
                    e.stepGen = static_cast<u8>(StepGen::VARYING_FULL);
                } else if ((flags & REGIME_FLAG_HAS_MEDIA_VARYING) != 0u) {
                    e.stepGen = static_cast<u8>(StepGen::VARYING_MEDIA);
                } else if (pairMask != 0u && (pairMask & (pairMask - 1u)) == 0u) {
                    e.stepGen = static_cast<u8>(StepGen::VARYING_SINGLE_PAIR);
                    e.singlePairIdx = static_cast<u8>(BitOps<u32>::lsb(pairMask));
                } else {
                    e.stepGen = static_cast<u8>(StepGen::VARYING_MULTI_CLEAN);
                }
            }

            // Regime tailId: Post-end sentinel [finalEndMs, TIME_MAX)
            {
                RegimeEntry& et = temporalTable.entry(tailId);
                et = RegimeEntry{};
                et.tStart = finalEndMs;
                et.tEnd   = TIME_MAX_SENTINEL_I64;
                et.topoId = curTopoId + 1u;
                et.activeBgSlot = static_cast<u16>(BG_SENTINEL);
            }

            // Xây Direct Directory O(B + R) hai con trỏ (bao trọn 2 đầu sentinel -> 0 if t<0 / t>=max!)
            const TimePoint bucketSpan = 1LL << shift;
            u32 curR = 1u;
            for (u32 b = 0u; b < bucketCount; ++b) {
                const TimePoint bStart = static_cast<TimePoint>(b) << shift;
                const TimePoint bEnd   = bStart + bucketSpan;
                while (curR <= spanCount && temporalTable.entry(curR).tEnd <= bStart) ++curR;
                const u32 firstR = (curR <= spanCount) ? curR : tailId;
                u32 lastR = firstR;
                while (lastR < spanCount && temporalTable.entry(lastR + 1u).tStart < bEnd) ++lastR;
                temporalTable.dir[b] = { firstR, lastR };
            }
            temporalTable.dir[0u].firstRegime               = 0u;
            temporalTable.dir[bucketCount - 1u].lastRegime  = tailId;

            temporalTable.dirty = false;
            lastRegimeId_ = 0u;
            lastTopoId_   = INVALID_U32;
            invalidate_horizon();
        }

        // Branchless active-slot scanner used during temporal regime index compilation
        [[nodiscard]] inline Mask scan_active_slots(TimePoint timeMs) const noexcept {
            Mask active{};
            populated_slots().for_each_active([this, timeMs, &active](u32 slot) {
                const TimelineItem& it = items[slot];
                const bool inRange = (it.startMs <= timeMs) & (timeMs < it.endMs);
                active.set_bit(slot, inRange);
            });
            return active;
        }

        // Direct regime query into outActive (0 overflow, 0 fallback!)
        inline u32 query_regime_into(TimePoint timeMs, Mask& outActive)
        {
            if (__builtin_expect(temporalTable.dirty, 0)) {
                rebuild_temporal_index();
            }
            const u32 rId = temporalTable.find_regime(timeMs, lastRegimeId_);
            lastRegimeId_ = rId;
            outActive = temporalTable.active_bb(rId);
            return rId;
        }

        inline void query_active_bb_into(TimePoint timeMs, Mask& outActive)
        {
            (void)query_regime_into(timeMs, outActive);
        }
       inline Mask query_active_bb(TimePoint timeMs)
       {
           Mask res{};
           query_active_bb_into(timeMs, res);
           return res;
       }
       // Shared visual exact Zobrist key builder (Compile-Time Style Specialization + Pre-Baked Regime Intrinsic Flag!)
       template <bool HasStyle = true>
       [[gnu::always_inline]] inline void finalize_state_zobrist_keys(
           StateInfo<Mask> &newSt, Key composedKey, const Mask& currActive, TimePoint nextTimeMs, u8 regFlags) const noexcept
       {
           const Key k = HasStyle ? (composedKey ^ activeStyleEnv.styleZobristToken) : composedKey;
           newSt.key = (k != 0ULL) ? k : 1ULL;
           const bool hasActiveRamp = ((regFlags & REGIME_FLAG_HAS_INTRINSIC) != 0u) ||
                                      (currActive & rampingSlotsBB).any();
           newSt.visualExactKey = newSt.key ^ (hasActiveRamp ? (static_cast<u64>(nextTimeMs) * HASH_GOLDEN_64 ^ ZOBRIST_MUL_A) : 0ULL);
       }
       // ========================================================================
       // STOCKFISH template<StepGen> INTERLEAVED HORIZON ENGINE + OWNED RING
       // Position sở hữu vòng lịch sử historyRing_[8] (3.5KB L1D-hot):
       //   - next_state_slot() luôn cấp slot mới (&next != st BẤT BIẾN KIẾN TRÚC -> 0 if!)
       //   - advance(t) bước thẳng vào historyRing_ (0 copy, 0 hỏi &newSt != prevSt!)
       //   - undo_step() lùi chính xác theo historyCursor_ / historyDepth_ (next <-> back!)
       //   - step_to(t, outSt) chép snapshot an toàn cho caller cần bản sao độc lập
       // ========================================================================
       [[nodiscard]] [[gnu::always_inline]] inline StateInfo<Mask>& next_state_slot() noexcept
       {
           return historyRing_[historyCursor_++ & (HISTORY_RING_SIZE - 1u)];
       }

       [[nodiscard]] [[gnu::always_inline]] inline StateInfo<Mask>& advance(TimePoint nextTimeMs)
       {
           if (__builtin_expect(is_current(nextTimeMs), 0)) {
               return *st;
           }
           StateInfo<Mask>& nextSt = next_state_slot();
           step_next(nextTimeMs, nextSt);
           return nextSt;
       }

       inline void step_to(TimePoint nextTimeMs, StateInfo<Mask> &outSt)
       {
           outSt = advance(nextTimeMs);
       }

       [[gnu::always_inline]] inline void step_next(TimePoint nextTimeMs, StateInfo<Mask> &newSt)
       {
           assert(&newSt != st && "step_next contract: newSt is allocated from historyRing_ distinct from st");
           if (historyDepth_ < HISTORY_RING_SIZE) ++historyDepth_;
           if (__builtin_expect(nextTimeMs >= horizonStart_ && nextTimeMs < horizonEnd_, 1))
           {
               const StateInfo<Mask>* prevSt = st;
               const u32 rId = lastRegimeId_;
               const RegimeEntry& reg = temporalTable.entry(rId);

               newSt.timeMs            = nextTimeMs;
               newSt.previous          = st;
               newSt.regimeId          = rId;
               newSt.occludedBB        = reg.opaqueTiles;
               newSt.activeVisualCount = reg.activeVisualCount;
               newSt.activeCount       = reg.activeCount;
               newSt.generation        = prevSt->generation + 1u;
               newSt.stateFlags        = (reg.flags & REGIME_FLAG_FULL_OPAQUE) ? STATE_FLAG_FULL_OPAQUE : STATE_FLAG_NONE;
               newSt.activeBB          = prevSt->activeBB;
               newSt.occludedSlotsBB   = prevSt->occludedSlotsBB;
               newSt.culledSlotsBB     = prevSt->culledSlotsBB;
               currentTimeMs = nextTimeMs;
               st = &newSt;

               const StepGen gen = static_cast<StepGen>(reg.stepGen);
               if (__builtin_expect(gen == StepGen::STATIC_PURE, 1)) {
                   newSt.dirtyBB.clear();
                   newSt.dirtyTransformBB.clear();
                   newSt.dirtyOpacityBB.clear();
                   newSt.dirtyContentBB.clear();
                   newSt.key            = staticFrameKey_;
                   newSt.visualExactKey = staticFrameKey_;
                   return;
               }
               // Compile-time template dispatch -> direct WASM br_table / call (0 call_indirect trampoline!)
               if (__builtin_expect(gen == StepGen::VARYING_SINGLE_PAIR, 1)) {
                   step_horizon_T<StepGen::VARYING_SINGLE_PAIR>(nextTimeMs, prevSt->timeMs, rId, reg, newSt);
               } else if (gen == StepGen::VARYING_MULTI_CLEAN) {
                   step_horizon_T<StepGen::VARYING_MULTI_CLEAN>(nextTimeMs, prevSt->timeMs, rId, reg, newSt);
               } else if (gen == StepGen::VARYING_MEDIA) {
                   step_horizon_T<StepGen::VARYING_MEDIA>(nextTimeMs, prevSt->timeMs, rId, reg, newSt);
               } else {
                   step_horizon_T<StepGen::VARYING_FULL>(nextTimeMs, prevSt->timeMs, rId, reg, newSt);
               }
               return;
           }
           step_transition_cold(nextTimeMs, newSt);
       }

       template <StepGen Gen>
       [[gnu::noinline]] void step_horizon_T(
           TimePoint nextTimeMs, TimePoint prevTimeMs, u32 rId, const RegimeEntry& reg, StateInfo<Mask>& newSt)
       {
           static_assert(Gen != StepGen::STATIC_PURE, "STATIC_PURE is handled inline in step_next");
           constexpr bool kHasMedia = (Gen == StepGen::VARYING_MEDIA || Gen == StepGen::VARYING_FULL);
           constexpr bool kIsFull   = (Gen == StepGen::VARYING_FULL);

           const auto varyingView = temporalTable.varying_live_bb(rId);

           // 1. Load dirtyBB (subtract mediaOnlySlotsBB_ ONLY when StepGen can carry media-varying slots)
           if constexpr (!kHasMedia)
           {
               newSt.dirtyBB = varyingView;
           }
           else if (reg.varyingPairMask != 0u)
           {
               newSt.dirtyBB = varyingView - mediaOnlySlotsBB_;
           }
           else
           {
               newSt.dirtyBB.clear();
           }

           // 2. Evaluate active varying slots (nested StepGen compile-time dispatch!)
           if constexpr (Gen == StepGen::VARYING_SINGLE_PAIR)
           {
               constexpr u32 kKinematicImagePair =
                   (static_cast<u32>(TrackMode::Kinematic) << 3u) | static_cast<u32>(MediaType::Image);
               if (__builtin_expect(reg.singlePairIdx == kKinematicImagePair, 1)) {
                   evaluate_varying_bucket_T<TrackMode::Kinematic, MediaType::Image, false>(newSt.dirtyBB, nextTimeMs, newSt);
                   // Contract: every bit in dirtyBB is (Kinematic, Image) -> subset of TransformDyn & OpacityDyn!
                   newSt.dirtyTransformBB = newSt.dirtyBB;
                   newSt.dirtyOpacityBB   = newSt.dirtyBB;
                   if (__builtin_expect(!diffAccumulator.has_dirty(), 1)) {
                       newSt.dirtyContentBB.clear();
                   } else {
                       newSt.dirtyContentBB = newSt.dirtyBB & diffAccumulator.contentSlots;
                   }
                   if (newSt.dirtyBB.any()) newSt.stateFlags |= STATE_FLAG_HAS_DIRTY;
                   finalize_state_zobrist_keys<false>(
                       newSt, reg.baseZobrist ^ runningDynamicZobrist, newSt.activeBB, nextTimeMs, reg.flags);
                   return;
               }
               evaluate_varying_in_horizon<true>(reg.singlePairIdx, nextTimeMs, newSt, hasAnyBass_);
           }
           else
           {
               const bool needVaryingEval = (!kHasMedia) || (reg.varyingPairMask != 0u);
               if (needVaryingEval) {
                   bool handledDynOpaqueBg = false;
                   if constexpr (kIsFull) {
                       if (__builtin_expect((reg.flags & REGIME_FLAG_HAS_DYN_OPAQUE_BG) != 0u &&
                                            (newSt.occludedBB.value != ~0ULL), 0)) {
                           evaluate_runtime_slots(newSt, false);
                           Key dynXor = 0ULL;
                           newSt.dirtyBB.for_each_active([this, nextTimeMs, &newSt, &dynXor](u32 slot) {
                               auto& sl = staticLayout[slot];
                               const Key newDelta = compute_slot_dynamic_key(slot, nextTimeMs);
                               if (newDelta != sl.dynamicZobristKey) {
                                   dynXor ^= (sl.dynamicZobristKey ^ newDelta);
                                   sl.dynamicZobristKey = newDelta;
                               } else {
                                   newSt.dirtyBB.clear_bit(slot);
                               }
                           });
                           runningDynamicZobrist ^= dynXor;
                           handledDynOpaqueBg = true;
                       }
                   }
                   if (!handledDynOpaqueBg) {
                       evaluate_varying_in_horizon<false>(reg.varyingPairMask, nextTimeMs, newSt, hasAnyBass_);
                   }
               }
           }

           // 3. 16-Phase Media Clock (compiled ONLY into VARYING_MEDIA & VARYING_FULL!)
           if constexpr (kHasMedia)
           {
               if ((reg.flags & REGIME_FLAG_HAS_MEDIA_VARYING) != 0u) {
                   const auto activeMedia = varyingView & mediaOnlySlotsBB_;
                   const i64 dt = nextTimeMs - prevTimeMs;
                   Key mediaXor = 0ULL;
                   auto touchMediaSlot = [this, nextTimeMs, &newSt, &mediaXor](u32 slot) noexcept {
                       auto& sl = staticLayout[slot];
                       assert(sl.varyingProps == VARY_MEDIA_BIT);
                       const TimelineItem& it = items[slot];
                       const u64 relFrame = static_cast<u64>(nextTimeMs > it.startMs ? (nextTimeMs - it.startMs) : 0) >> 4u;
                       const u64 lo = (relFrame << 32) | static_cast<u64>(it.resourceId);
                       const u64 hi = (relFrame & INVALID_U16) << 48;
                       const Key newDelta = hzobrist_bijective128_to_64(slot, lo, hi);
                       if (newDelta != sl.dynamicZobristKey) {
                           mediaXor ^= (sl.dynamicZobristKey ^ newDelta);
                           sl.dynamicZobristKey = newDelta;
                           newSt.dirtyBB.set_bit(slot);
                       }
                   };
                   if (__builtin_expect(dt == 1LL, 1)) {
                       (activeMedia & mediaPhaseBB_[static_cast<u32>(nextTimeMs) & 15u]).for_each_active(touchMediaSlot);
                   } else if (dt > 1LL && dt < 16LL) {
                       for (TimePoint t = prevTimeMs + 1LL; t <= nextTimeMs; ++t) {
                           (activeMedia & mediaPhaseBB_[static_cast<u32>(t) & 15u]).for_each_active(touchMediaSlot);
                       }
                   } else if (dt != 0LL) {
                       activeMedia.for_each_active(touchMediaSlot);
                   }
                   runningDynamicZobrist ^= mediaXor;
               }
           }

           // 4. Dirty Field Masks & Zobrist Finalize (shared across all Gen != STATIC_PURE!)
           if (__builtin_expect(!diffAccumulator.has_dirty(), 1)) {
               newSt.dirtyTransformBB = newSt.dirtyBB & cachedTransformDynBB;
               newSt.dirtyOpacityBB   = newSt.dirtyBB & cachedOpacityDynBB;
               if (hasContentDyn_) newSt.dirtyContentBB = newSt.dirtyBB & cachedContentDynBB;
               else                newSt.dirtyContentBB.clear();
           } else {
               newSt.dirtyTransformBB = newSt.dirtyBB & (diffAccumulator.transformSlots | cachedTransformDynBB);
               newSt.dirtyOpacityBB   = newSt.dirtyBB & (diffAccumulator.opacitySlots   | cachedOpacityDynBB);
               newSt.dirtyContentBB   = newSt.dirtyBB & (diffAccumulator.contentSlots   | cachedContentDynBB);
           }
           if (newSt.dirtyBB.any()) newSt.stateFlags |= STATE_FLAG_HAS_DIRTY;
           finalize_state_zobrist_keys<kIsFull>(
               newSt, reg.baseZobrist ^ runningDynamicZobrist, newSt.activeBB, nextTimeMs, reg.flags);
       }

       // ========================================================================
       // STOCKFISH template<bool SameTopo> UNIFIED TRANSITION PIPELINE (0 DUPLICATION!)
       //   - SameTopo == true : keyframe-settle / same-topology wrap ->
       //       0 apply_style_segment, 0 ++regimeToken_, 0 maskBank copies,
       //       0 entered/exited/reentered/newlyCulled/bgEdge/HK_ENTER/HK_EXIT/exited-Zobrist!
       //   - SameTopo == false: full topological regime transition + ++regimeToken_
       //   - Phase B (eval + dynamic Zobrist) & Phase C (dirty fields + finalize) are
       //     written ONCE and specialized via nested if constexpr (SameTopo + MediaType)!
       // ========================================================================
       template <bool SameTopo>
       [[gnu::noinline]] void step_transition_T(
           TimePoint nextTimeMs, u32 rId, u32 prevRegimeId, RegimeEntry& reg, StateInfo<Mask>& newSt)
       {
           const StateInfo<Mask>* prevSt = st;
           const TimePoint prevTimeMs    = prevSt->timeMs;
           lastRegimeId_ = rId;

           newSt.timeMs            = nextTimeMs;
           newSt.previous          = st;
           newSt.regimeId          = rId;
           newSt.occludedBB        = reg.opaqueTiles;
           newSt.activeVisualCount = reg.activeVisualCount;
           newSt.activeCount       = reg.activeCount;
           newSt.generation        = prevSt->generation + 1u;
           newSt.stateFlags        = (reg.flags & REGIME_FLAG_FULL_OPAQUE) ? STATE_FLAG_FULL_OPAQUE : STATE_FLAG_NONE;

           const auto currKfView = temporalTable.kf_bb(rId);
           currentTimeMs = nextTimeMs;
           stepEpoch     = epoch;
           st            = &newSt;
           rampingSlotsBB &= (cachedIntrinsicDynAll | currKfView);

           bool hasWarm      = false;
           bool forceStatic  = false;

           // Phase A: Topology-specific setup
           if constexpr (SameTopo)
           {
               newSt.activeBB        = prevSt->activeBB;
               newSt.occludedSlotsBB = prevSt->occludedSlotsBB;
               newSt.culledSlotsBB   = prevSt->culledSlotsBB;
               const bool adjacent = (rId == prevRegimeId + 1u);
               newSt.dirtyBB = temporalTable.varying_live_bb(rId) |
                               ((newSt.activeBB & (adjacent ? prevChunkKfActiveBB : cachedKfDynAll)) - newSt.culledSlotsBB);
               prevChunkKfActiveBB = currKfView;

               if (!newSt.dirtyBB.any()) {
                   newSt.dirtyTransformBB.clear();
                   newSt.dirtyOpacityBB.clear();
                   newSt.dirtyContentBB.clear();
                   const Key composed = reg.baseZobrist ^ runningDynamicZobrist;
                   const Key k = (styleSegmentCount > 0u) ? (composed ^ activeStyleEnv.styleZobristToken) : composed;
                   newSt.key            = (k != 0ULL) ? k : 1ULL;
                   newSt.visualExactKey = newSt.key;
                   horizonStart_        = reg.tStart;
                   horizonEnd_          = reg.tEnd;
                   staticFrameKey_      = newSt.key;
                   return;
               }
           }
           else
           {
               const bool styleChanged = (styleSegmentCount > 0u) ? apply_style_segment(reg.styleSegIdx) : false;
               ++regimeToken_;
               lastTopoId_ = reg.topoId;

               newSt.activeBB        = temporalTable.active_bb(rId);
               newSt.occludedSlotsBB = temporalTable.occ_bb(rId);
               newSt.culledSlotsBB   = temporalTable.culled_bb(rId);

               const Mask& currActive = newSt.activeBB;
               const Mask& prevActive = prevSt->activeBB;
               hasWarm = hasWarmDirty_;

               const auto enteredExpr   = currActive - prevActive;
               const auto exitedExpr    = prevActive - currActive;
               const auto reenteredExpr = (prevSt->culledSlotsBB - newSt.culledSlotsBB) & currActive;
               const auto newlyCulled   = (newSt.culledSlotsBB - prevSt->culledSlotsBB) & prevActive;
               const bool bgEdge = ((presentTypesMask & (1u << static_cast<u32>(MediaType::Background))) != 0u) &&
                                   ((enteredExpr | exitedExpr) & byTypeBB[static_cast<u32>(MediaType::Background)]).any();

               newSt.dirtyBB = enteredExpr | exitedExpr | reenteredExpr |
                               temporalTable.varying_live_bb(rId) |
                               ((currActive & prevChunkKfActiveBB) - newSt.culledSlotsBB);
               prevChunkKfActiveBB = currKfView;
               if (__builtin_expect(hasWarm, 0)) {
                   newSt.dirtyBB |= warmDirtySlotsBB;
                   warmDirtySlotsBB.clear();
                   hasWarmDirty_ = false;
               }
               if (bgEdge | styleChanged) {
                   newSt.dirtyBB |= currActive & drawableVisualBB;
               }

               if (__builtin_expect(hookedSlotsBB.any(), 0)) {
                   (exitedExpr & hookedSlotsBB).for_each_active([this, nextTimeMs](u32 s) {
                       fire_hook(s, HK_EXIT, static_cast<double>(nextTimeMs));
                   });
                   (enteredExpr & hookedSlotsBB).for_each_active([this, nextTimeMs](u32 s) {
                       fire_hook(s, HK_ENTER, static_cast<double>(nextTimeMs));
                   });
               }

               if (hasVaryingVisual_) {
                   ((exitedExpr | newlyCulled) & cachedAllVaryingVisual).for_each_active([this](u32 s) {
                       runningDynamicZobrist ^= staticLayout[s].dynamicZobristKey;
                       staticLayout[s].dynamicZobristKey = 0ULL;
                   });
               }
               forceStatic = (prevSt == &rootState_) | styleChanged | bgEdge | hasWarm;
           }

           // Phase B (SHARED): Evaluate dirty runtime slots + update varying visual dynamic Zobrist
           const Mask& currActive = newSt.activeBB;
           evaluate_runtime_slots(newSt, forceStatic);

           if (hasVaryingVisual_) {
               const auto dynVisMask = (currActive - newSt.culledSlotsBB) & newSt.dirtyBB & cachedAllVaryingVisual;
               if (dynVisMask.any()) {
                   Key dynXor = 0ULL;
                   for_each_present_visual_type([&](auto tag) noexcept {
                       constexpr MediaType T = decltype(tag)::value;
                       const auto tMask = dynVisMask & byTypeBB[static_cast<u32>(T)];
                       if (!tMask.any()) return;
                       tMask.for_each_active([this, nextTimeMs, prevTimeMs, hasWarm, &dynXor](u32 s) noexcept {
                           auto& sl = staticLayout[s];
                           if constexpr (MediaTraits<T>::kIsVideo) {
                               const bool allowBucketSkip = SameTopo ? true : !hasWarm;
                               if (allowBucketSkip && sl.varyingProps == VARY_MEDIA_BIT && sl.dynamicZobristKey != 0ULL) {
                                   const TimePoint startMs = items[s].startMs;
                                   const u64 curBucket  = static_cast<u64>(nextTimeMs > startMs ? (nextTimeMs - startMs) : 0) >> 4u;
                                   const u64 prevBucket = static_cast<u64>(prevTimeMs > startMs ? (prevTimeMs - startMs) : 0) >> 4u;
                                   if (curBucket == prevBucket) return;
                               }
                           }
                           const Key d = compute_slot_dynamic_key_T<T>(s, nextTimeMs);
                           if (d != sl.dynamicZobristKey) {
                               dynXor ^= (sl.dynamicZobristKey ^ d);
                               sl.dynamicZobristKey = d;
                           }
                       });
                   });
                   runningDynamicZobrist ^= dynXor;
               }
           }

           if constexpr (!SameTopo) {
               if (hasWarm) {
                   Key baseSum = 0ULL;
                   (currActive & visualSlotsBB).for_each_active([this, &baseSum](u32 s) {
                       baseSum ^= staticLayout[s].staticZobristKey;
                   });
                   reg.baseZobrist = baseSum;
               }
           }

           // Phase C (SHARED): Dirty field masks + Zobrist finalize (nested SameTopo + diffAccumulator!)
           const bool noDiff = __builtin_expect(!diffAccumulator.has_dirty(), 1);
           if constexpr (SameTopo) {
               if (noDiff) {
                   newSt.dirtyTransformBB = newSt.dirtyBB & cachedTransformDynBB;
                   newSt.dirtyOpacityBB   = newSt.dirtyBB & cachedOpacityDynBB;
                   if (hasContentDyn_) newSt.dirtyContentBB = newSt.dirtyBB & cachedContentDynBB;
                   else                newSt.dirtyContentBB.clear();
               } else {
                   newSt.dirtyTransformBB = newSt.dirtyBB & (diffAccumulator.transformSlots | cachedTransformDynBB);
                   newSt.dirtyOpacityBB   = newSt.dirtyBB & (diffAccumulator.opacitySlots   | cachedOpacityDynBB);
                   newSt.dirtyContentBB   = newSt.dirtyBB & (diffAccumulator.contentSlots   | cachedContentDynBB);
               }
               newSt.stateFlags |= STATE_FLAG_HAS_DIRTY; // Contract: SameTopo returned early above if !dirtyBB.any()
           } else {
               const Mask& prevActive = prevSt->activeBB;
               const auto enteredOrReentered = (currActive - prevActive) |
                                               ((prevSt->culledSlotsBB - newSt.culledSlotsBB) & currActive);
               const auto exitedExpr = prevActive - currActive;
               if (noDiff) {
                   newSt.dirtyTransformBB = (newSt.dirtyBB & cachedTransformDynBB) | enteredOrReentered;
                   newSt.dirtyOpacityBB   = (newSt.dirtyBB & cachedOpacityDynBB)   | enteredOrReentered;
                   if (hasContentDyn_) {
                       newSt.dirtyContentBB = (newSt.dirtyBB & cachedContentDynBB) | enteredOrReentered | exitedExpr;
                   } else {
                       newSt.dirtyContentBB = enteredOrReentered | exitedExpr;
                   }
               } else {
                   newSt.dirtyTransformBB = (newSt.dirtyBB & (diffAccumulator.transformSlots | cachedTransformDynBB)) | enteredOrReentered;
                   newSt.dirtyOpacityBB   = (newSt.dirtyBB & (diffAccumulator.opacitySlots   | cachedOpacityDynBB))   | enteredOrReentered;
                   newSt.dirtyContentBB   = (newSt.dirtyBB & (diffAccumulator.contentSlots   | cachedContentDynBB))   | enteredOrReentered | exitedExpr;
               }
               if (newSt.dirtyBB.any()) newSt.stateFlags |= STATE_FLAG_HAS_DIRTY;
           }

           if (styleSegmentCount > 0u) {
               finalize_state_zobrist_keys<true>(newSt, reg.baseZobrist ^ runningDynamicZobrist, currActive, nextTimeMs, reg.flags);
           } else {
               finalize_state_zobrist_keys<false>(newSt, reg.baseZobrist ^ runningDynamicZobrist, currActive, nextTimeMs, reg.flags);
           }

           // Lock Unified Invariant Horizon [tStart, tEnd)
           horizonStart_    = reg.tStart;
           horizonEnd_      = reg.tEnd;
           staticFrameKey_  = newSt.key;
       }

       [[gnu::noinline]] void step_transition_cold(TimePoint nextTimeMs, StateInfo<Mask>& newSt)
       {
           if (__builtin_expect(temporalTable.dirty, 0)) {
               rebuild_temporal_index();
           }
           const u32 prevRegimeId = lastRegimeId_;
           const u32 rId = temporalTable.find_regime(nextTimeMs, prevRegimeId);
           RegimeEntry& reg = temporalTable.entry(rId);
           // Invariant: whenever st == &rootState_, lastTopoId_ == INVALID_U32 != reg.topoId!
           if (!hasWarmDirty_ && (reg.topoId == lastTopoId_)) {
               step_transition_T<true>(nextTimeMs, rId, prevRegimeId, reg, newSt);
           } else {
               step_transition_T<false>(nextTimeMs, rId, prevRegimeId, reg, newSt);
           }
       }
        // Restores the previous state in Position's owned historyRing_ (next <-> back contract!).
       inline bool undo_step()
       {
           if (historyDepth_ <= 1u)
               return false;
           --historyDepth_;
           --historyCursor_;
           st = st->previous;
           currentTimeMs = st->timeMs;
           lastRegimeId_ = st->regimeId;
           invalidate_horizon();
           evaluate_runtime_slots(*st, true);
           return true;
       }
        // true nếu state hiện hành đã đúng thời điểm t và dữ liệu chưa đổi kể từ lần step_to
       // Checks timestamp and configuration epoch for idempotent state reuse.
       inline bool is_current(TimePoint t) const
       {
           return st != &rootState_ && currentTimeMs == t && stepEpoch == epoch;
       }
       // Xóa sạch lịch sử bước nhảy khi seek hoặc loop để buộc tính toán vi sai lại từ đầu
       inline void invalidate_history() noexcept
       {
           st = &rootState_;
           historyCursor_ = 0u;
           historyDepth_ = 0u;
           currentTimeMs = -1;
           stepEpoch = INVALID_U32;
           lastRegimeId_ = 0u;
           invalidate_horizon();
           prevChunkKfActiveBB.clear();
           cachedAllVaryingVisual.for_each_active([this](u32 s) {
               staticLayout[s].dynamicZobristKey = 0ULL;
           });
           runningDynamicZobrist = 0ULL;
           evalVisibleBB.clear();
           evalInitializedBB.clear();
           warmDirtySlotsBB.clear();
           hasWarmDirty_ = false;
       }
        // Invalidates current-state reuse after a timeline configuration update.
       inline void rebuild_dynamic_caches() noexcept
       {
           visualSlotsBB    = byTypeBB[ALL_ITEMS] - byTypeBB[static_cast<u32>(MediaType::Audio)];
           drawableVisualBB = byTypeBB[static_cast<u32>(MediaType::Background)] |
                              byTypeBB[static_cast<u32>(MediaType::Video)] |
                              byTypeBB[static_cast<u32>(MediaType::Image)] |
                              byTypeBB[static_cast<u32>(MediaType::Path)] |
                              byTypeBB[static_cast<u32>(MediaType::Text)];
           textSlotsBB      = byTypeBB[static_cast<u32>(MediaType::Text)];
           continuousDynBB = byTypeBB[static_cast<u32>(MediaType::Video)] | byTypeBB[static_cast<u32>(MediaType::Audio)];
           cachedIntrinsicDynAll = byDynamicAxisBB[static_cast<u32>(DynamicAxis::Intrinsic)];
           cachedKfDynAll        = byDynamicAxisBB[static_cast<u32>(DynamicAxis::Keyframe)];
           cachedAllDyn          = cachedIntrinsicDynAll | cachedKfDynAll;
           cachedContinuousTracksBB = byDynamicAxisBB[static_cast<u32>(DynamicAxis::IntrinsicVisual)] |
                                      byDynamicAxisBB[static_cast<u32>(DynamicAxis::KeyframeVisual)];
           cachedAllVaryingVisual = visualSlotsBB & cachedContinuousTracksBB;
           cachedTransformDynBB = byModeBB[static_cast<u32>(TrackMode::Harmonic)] |
                                  byModeBB[static_cast<u32>(TrackMode::Kinematic)];
           cachedOpacityDynBB   = byModeBB[static_cast<u32>(TrackMode::Kinematic)];
           cachedContentDynBB   = textSlotsBB |
                                  byModeBB[static_cast<u32>(TrackMode::Procedural)] |
                                  byTypeBB[static_cast<u32>(MediaType::Video)] |
                                  byTypeBB[static_cast<u32>(MediaType::Background)];
           hasIntrinsicVisual_  = byDynamicAxisBB[static_cast<u32>(DynamicAxis::IntrinsicVisual)].any();
           hasContentDyn_       = cachedContentDynBB.any();
           hasVaryingVisual_    = cachedAllVaryingVisual.any();
           presentModesMask_    = 0u;
           for (u32 m = 0u; m < TRACK_MODE_NB; ++m) {
               if (byModeBB[m].any()) presentModesMask_ |= static_cast<u8>(1u << m);
           }
           mediaOnlySlotsBB_.clear();
           for (u32 p = 0u; p < 16u; ++p) mediaPhaseBB_[p].clear();
           (byTypeBB[static_cast<u32>(MediaType::Video)] & byModeBB[static_cast<u32>(TrackMode::Static)])
               .for_each_active([this](u32 s) {
                   if (staticLayout[s].varyingProps == VARY_MEDIA_BIT) {
                       mediaOnlySlotsBB_.set_bit(s);
                       mediaPhaseBB_[static_cast<u32>(items[s].startMs) & 15u].set_bit(s);
                   }
               });
           pureBoxSlotsBB_.clear();
           ((byTypeBB[static_cast<u32>(MediaType::Image)] | byTypeBB[static_cast<u32>(MediaType::Video)]) &
            byModeBB[static_cast<u32>(TrackMode::Kinematic)])
               .for_each_active([this](u32 s) {
                   const Track& hdr = tracks[s];
                   const auto& sl = staticLayout[s];
                   if ((sl.varyingProps == VARY_GEOM_BIT) &&
                       ((hdr.animRegMaskLo & ~0x0Fu) == 0u) &&
                       (hdr.colorCh == 0u) &&
                       (hdr.stepOff == INVALID_U32) &&
                       !hookedSlotsBB.test_bit(s) &&
                       !evalCustomPivotBB.test_bit(s) &&
                       (items[s].rotateDeg == 0.0f) &&
                       (items[s].spinSpeed == 0.0f) &&
                       !surfaces_.has(s)) {
                       pureBoxSlotsBB_.set_bit(s);
                   }
               });
           recompute_static_offscreen_bb();
       }

       inline void recompute_static_offscreen_bb() noexcept
       {
           staticOffscreenBB.clear();
           const Mask staticOrHarmonic = ((byModeBB[static_cast<u32>(TrackMode::Static)] |
                                           byModeBB[static_cast<u32>(TrackMode::Harmonic)]) &
                                          visualSlotsBB) -
                                         byTypeBB[static_cast<u32>(MediaType::Background)];
           if (!staticOrHarmonic)
               return;

           constexpr float PADDING_HALO = 32.0f;
           staticOrHarmonic.for_each_active([this, PADDING_HALO](u32 s) {
               if (const Spec* sp = specs_.at(s); sp && sp->has_project()) return;
               const auto &sl = staticLayout[s];
               const TimelineItem &it = items[s];
               const Rect<float> &b = sl.aabb;
               const float w = b.x1 - b.x0;
               const float h = b.y1 - b.y0;

               const bool rotates = (sl.mode == TrackMode::Harmonic) ||
                                    (it.rotateDeg != 0.0f) ||
                                    (sl.rotateFlags != 0) ||
                                    (it.spinSpeed != 0.0f);

               if (!rotates)
               {
                   if ((b.x1 + PADDING_HALO <= 0.0f) || (b.x0 - PADDING_HALO >= stageW) ||
                       (b.y1 + PADDING_HALO <= 0.0f) || (b.y0 - PADDING_HALO >= stageH))
                   {
                       staticOffscreenBB.set_bit(s);
                   }
               }
               else
               {
                   const bool isCust = evalCustomPivotBB.test_bit(s);
                   const Vec4f& xf = evalXform4_[s];
                   const float px = isCust ? xf.z : (b.x0 + 0.5f * w);
                   const float py = isCust ? xf.w : (b.y0 + 0.5f * h);
                   const float maxDx = stockcut::max(std::abs(b.x0 - px), std::abs(b.x1 - px));
                   const float maxDy = stockcut::max(std::abs(b.y0 - py), std::abs(b.y1 - py));
                   const float radius = sqrt_f32(maxDx * maxDx + maxDy * maxDy) + PADDING_HALO;

                   if ((px + radius <= 0.0f) || (px - radius >= stageW) ||
                       (py + radius <= 0.0f) || (py - radius >= stageH))
                   {
                       staticOffscreenBB.set_bit(s);
                   }
               }
           });
       }
       inline const Mask& static_offscreen_bb() const noexcept { return staticOffscreenBB; }
       inline void begin_batch() noexcept
       {
           ++batchDepth_;
       }
       inline void end_batch() noexcept
       {
           if (batchDepth_ == 0u) return;
           if (--batchDepth_ == 0u)
           {
               if (zBucketsDirty_)
               {
                   rebuild_z_buckets();
               }
               if (batchDirty_)
               {
                   batchDirty_ = false;
                   rebuild_dynamic_caches();
               }
           }
       }
       inline void touch()
       {
           temporalTable.dirty = true;
           st = &rootState_;
           runningDynamicZobrist = 0ULL;
           prevChunkKfActiveBB.clear();
           lastRegimeId_ = 0u;
           invalidate_horizon();
           ++epoch;
           ++topologyEpoch;
           if (batchDepth_ != 0u)
           {
               batchDirty_ = true;
               return;
           }
           rebuild_dynamic_caches();
       }
       // Returns the configuration epoch guarding cached frame state.
       inline u32 configuration_epoch() const { return epoch; }
       inline u32 topology_epoch() const noexcept { return topologyEpoch; }
        // Evaluates unified Text: FlowArena visual hash when multi-run/per-char, else pure StepArena index.
       inline void evaluate_text_state(u32 slot, TimePoint nowMs, u16 &outFlags, u16 &outFilterSlot) const
       {
           const TimelineItem &it = items[slot];
           const auto &fa = flows_;
           if (fa.is_flow(slot))
           {
               const u64 h = fa.compute_state_hash(slot, static_cast<double>(nowMs), activeSlotBlocks[slot]);
               outFlags      = static_cast<u16>(((h >> 16) ^ (h >> 48)) & 0xFFFFu);
               outFilterSlot = static_cast<u16>((h ^ (h >> 32)) & 0xFFFFu);
               return;
           }
           const i32 relMs = static_cast<i32>(nowMs - it.startMs);
           const i32 step  = steps_.resolve_active_step(slot, relMs);
           outFlags        = 0u;
           outFilterSlot   = static_cast<u16>(step + 1);
       }
        // Interpolates a sparse Track directly into a TextBlock (Zero-Compare pre-populated defaults).
       inline void interpolate_kinematic(u32 slot, TimePoint nowMs, Rect<float> &outBox, float &outOpacity, float &outRotate) const
       {
           const u32 s = clamp_slot(slot);
           TextBlock tmp = baseSlotBlocks[s];
           bool isRamping = false;
           const i32 relMs = static_cast<i32>(nowMs - items[s].startMs);
           const bool evaluated = eval_slot_track(s, relMs, tmp, isRamping);
           outBox     = Rect<float>{tmp.reg[0], tmp.reg[1], tmp.reg[2], tmp.reg[3]};
           outOpacity = tmp.reg[text_reg::OPACITY];
           outRotate  = tmp.reg[text_reg::ROTATE_DEG];
           rampingSlotsBB.set_bit(s, evaluated & isRamping);
       }

       template <MediaType Type = MediaType::None>
       inline void interpolate_kinematic_T(u32 slot, TimePoint nowMs, Rect<float> &outBox, float &outOpacity, float &outRotate) const
       {
           interpolate_kinematic(slot, nowMs, outBox, outOpacity, outRotate);
       }

       // Returns the preclassified runtime motion mode for one slot.
        inline TrackMode mode_of(u32 slot) const noexcept { return staticLayout[slot].mode; }
        inline Bitboard static_inner_footprint_bb(u32 slot) const noexcept { return staticLayout[clamp_slot(slot)].innerFootprint; }
       template <TrackMode Mode>
       inline const Mask& by_mode_bb() const noexcept { return byModeBB[static_cast<u32>(Mode)]; }
       template <MediaType Type>
       inline const Mask& by_type_bb() const noexcept { return byTypeBB[static_cast<u32>(Type)]; }
       template <MediaTier Tier>
       inline const Mask& by_tier_bb() const noexcept { return byTierBB[static_cast<u32>(Tier)]; }
       template <DynamicNature Nature>
       inline const Mask& by_nature_bb() const noexcept { return byNatureBB[static_cast<u32>(Nature)]; }
       template <DynamicAxis Axis>
       inline const Mask& by_dynamic_axis_bb() const noexcept { return byDynamicAxisBB[static_cast<u32>(Axis)]; }
       inline const ByModeMask<Mask>& by_mode_bb_array() const noexcept { return byModeBB; }
       inline const ByTypeMask<Mask>& by_type_bb_array() const noexcept { return byTypeBB; }
       inline const ByTierMask<Mask>& by_tier_bb_array() const noexcept { return byTierBB; }
       inline const ByDynamicNatureMask<Mask>& by_nature_bb_array() const noexcept { return byNatureBB; }
       inline const ByDynamicAxisMask<Mask>& by_dynamic_axis_bb_array() const noexcept { return byDynamicAxisBB; }
       inline u32 varying_props_mask(u32 slot) const noexcept { return static_cast<u32>(staticLayout[clamp_slot(slot)].varyingProps); }
       [[nodiscard]] [[gnu::always_inline]] inline u8 anim_plane_mask(u32 slot) const noexcept { return slotAnimPlaneMask_[clamp_slot(slot)]; }
       [[nodiscard]] [[gnu::always_inline]] inline auto chunk_kf_active_bb() const noexcept {
           return temporalTable.kf_bb(lastRegimeId_);
       }
       [[nodiscard]] [[gnu::always_inline]] inline Key chunk_base_zobrist() const noexcept {
           return temporalTable.entry(lastRegimeId_).baseZobrist;
       }
       inline Key running_dynamic_zobrist() const noexcept { return runningDynamicZobrist; }
        // Hashes quantized interpolated geometry/opacity/rotation for kinematic cache validation.
       inline u64 kinematic_state_key(u32 slot, TimePoint nowMs) const
       {
           constexpr float KINEMATIC_GEOM_QUANT    = 16.0f;
           constexpr float KINEMATIC_OPACITY_QUANT = 1024.0f;
           Rect<float> box;
           float op = 1.0f, rot = 0.0f;
           interpolate_kinematic(slot, nowMs, box, op, rot);
           const auto q = [](float v, float s) noexcept -> u64
           { return static_cast<u64>(static_cast<i64>(v * s)); };
           u64 h = HASH_GOLDEN_64;
           h = (h ^ q(box.x0, KINEMATIC_GEOM_QUANT)) * SPLITMIX_MUL1;
           h = (h ^ q(box.y0, KINEMATIC_GEOM_QUANT)) * SPLITMIX_MUL1;
           h = (h ^ q(box.x1, KINEMATIC_GEOM_QUANT)) * SPLITMIX_MUL1;
           h = (h ^ q(box.y1, KINEMATIC_GEOM_QUANT)) * SPLITMIX_MUL1;
           h = (h ^ q(op, KINEMATIC_OPACITY_QUANT)) * SPLITMIX_MUL1;
           h = (h ^ q(rot, KINEMATIC_GEOM_QUANT)) * SPLITMIX_MUL1;
           return h ^ (h >> 31);
       }
       // Returns a read-only reference to the stored item record.
       inline const TimelineItem &item(u32 slot) const noexcept { return items[slot]; }
       // Returns cached static bounds for the slot.
       inline const Rect<float> &static_aabb(u32 slot) const noexcept { return staticLayout[slot].aabb; }
       inline void set_slot_top_level(u32 slot, u16 topLevel, bool isGroupChild) noexcept
       {
           ensure_slot_capacity(slot + 1u);
           const u32 s = clamp_slot(slot);
           staticLayout[s].topLevelIndex = static_cast<u16>(topLevel);
           staticLayout[s].isGroupChild = isGroupChild ? 1u : 0u;
       }
       inline u16 slot_top_level(u32 slot) const noexcept
       {
           return staticLayout[clamp_slot(slot)].topLevelIndex;
       }
       inline bool slot_is_group_child(u32 slot) const noexcept
       {
           return staticLayout[clamp_slot(slot)].isGroupChild != 0u;
       }
       inline void set_top_level_count(u32 count) noexcept { topLevelCount = count; }
       inline u32 get_top_level_count() const noexcept { return topLevelCount; }


        // Stockfish-Style Compile-Time Slot Evaluator (Nested Mode x MediaType x HasBass):
        // - HasBass == true strictly means (hasAnyBass_ && (kIsBackground || kIsText)) -> 0 runtime if (hasAnyBass_)!
        // - Zero double loads of tracks[slot], activeSlotBlocks[slot], evalInitializedBB, or hookedSlotsBB!
       template <TrackMode Mode, MediaType Type, bool HasBass = false>
       inline void evaluate_slot_T(u32 slot, TimePoint nowMs)
       {
           assert(slot < capacity_slots());
           using Traits = MediaTraits<Type>;
           static_assert(!HasBass || Traits::kIsBackground || Traits::kIsText,
                         "HasBass specialization is only valid for Background or Text slots");
           constexpr u16 PERMILLE_MAX_U16 = static_cast<u16>(PERMILLE_MAX);
           if constexpr (!Traits::kIsVisual)
           {
               evalMeta_[slot].filter = 0u;
               evalVisibleBB.clear_bit(slot);
               return;
           }

           const TimelineItem &it = items[slot];
           const bool isHooked = hookedSlotsBB.test_bit(slot);
           bool alreadyInit = false;
           u8 dirtyPlanes = Plane::All;

           if constexpr (Mode == TrackMode::Kinematic)
           {
               alreadyInit = evalInitializedBB.test_bit(slot);
               const Track &hdr = tracks[slot];
               if (__builtin_expect(alreadyInit && !isHooked, 1))
               {
                   // 1. ULTRA-FAST 16B PURE-AABB KINEMATIC PATH (4 slots/cacheline! 0 evalXform4_/evalMeta_ touch!)
                   if constexpr (Traits::kIsImage || Traits::kIsVideo)
                   {
                       if (__builtin_expect(
                               pureBoxSlotsBB_.test_bit(slot) ||
                               (((hdr.animRegMaskLo & ~0x0Fu) == 0u) && (hdr.colorCh == 0u) && !surfAnimBB_.test_bit(slot)), 1))
                       {
                           bool isRamping = false;
                           const i32 relMs = static_cast<i32>(nowMs - it.startMs);
                           if (__builtin_expect(
                                   hdr.eval_aabb4_direct(
                                       keyframeArena, relMs, baseSlotBlocks[slot].reg.data(),
                                       slotPoly4[slot], epoch, evalBox4_[slot].data(), isRamping), 1))
                           {
                               evalVisibleBB.set_bit(slot);
                               rampingSlotsBB.set_bit(slot, isRamping);
                               return;
                           }
                       }
                   }
                   // 2. ULTRA-FAST SCALAR OPACITY-ONLY KINEMATIC PATH (1 FMA, 0 evalBox4_/evalMeta_ touch!)
                   const bool noTextSteps = Traits::kIsText ? (hdr.stepOff == INVALID_U32) : true;
                   if (__builtin_expect(
                           slotAnimPlaneMask_[slot] == Plane::Opacity &&
                           noTextSteps &&
                           !activeSlotBlocks[slot].template get_value<bool, text_bit::CSS_HIDDEN, 1>(), 0))
                   {
                       bool isRamping = false;
                       float opScalar = baseSlotBlocks[slot].reg[text_reg::OPACITY];
                       const i32 relMs = static_cast<i32>(nowMs - it.startMs);
                       if (__builtin_expect(
                               hdr.template eval_aabb4_direct<text_reg::OPACITY>(
                                   keyframeArena, relMs, baseSlotBlocks[slot].reg.data(),
                                   slotPoly4[slot], epoch, &opScalar, isRamping), 1))
                       {
                           const float op = opScalar * activeStyleEnv.opacityMul[Traits::kTypeIdx];
                           rampingSlotsBB.set_bit(slot, isRamping);
                           if (__builtin_expect(op <= OPACITY_EPSILON, 0)) {
                               evalXform4_[slot].y = 0.0f;
                               evalVisibleBB.clear_bit(slot);
                               evalInitializedBB.clear_bit(slot);
                           } else {
                               evalXform4_[slot].y = op;
                               evalVisibleBB.set_bit(slot);
                           }
                           return;
                       }
                   }
               }

               dirtyPlanes = alreadyInit ? slotAnimPlaneMask_[slot] : Plane::All;
               evalDynamicModeBB.set_bit(slot);
               Vec4f &bx    = evalBox4_[slot];
               Vec4f &xf    = evalXform4_[slot];
               EvalMeta &mt = evalMeta_[slot];
               const auto &sl = staticLayout[slot];
               TextBlock &ab  = activeSlotBlocks[slot];

               const bool hasFrames = hdr.has_frames();
               bool isRamping = false;
               bool evaluated = false;
               if (hasFrames)
               {
                   const i32 relMs = static_cast<i32>(nowMs - it.startMs);
                   evaluated = hdr.eval_into(
                       keyframeArena, relMs, ab, slotHorner[slot], slotHornerKey[slot],
                       epoch, static_cast<u16>(slot), isRamping, nullptr);
               }
               rampingSlotsBB.set_bit(slot, evaluated & isRamping);

               const bool cssVis = !ab.template get_value<bool, text_bit::CSS_HIDDEN, 1>();
               const float op = hasFrames
                   ? (ab.reg[text_reg::OPACITY] * activeStyleEnv.opacityMul[Traits::kTypeIdx])
                   : sl.resolvedOpacity;
               if (__builtin_expect((!cssVis || op <= OPACITY_EPSILON) && !isHooked, 0)) {
                   xf.y = cssVis ? 0.0f : op;
                   evalVisibleBB.clear_bit(slot);
                   evalInitializedBB.clear_bit(slot);
                   return;
               }
               if (!alreadyInit || (dirtyPlanes & Plane::Box) != 0u) {
                   bx = hasFrames
                       ? Vec4f{ab.reg[0], ab.reg[1], ab.reg[2], ab.reg[3]}
                       : Vec4f{sl.aabb.x0, sl.aabb.y0, sl.aabb.x1, sl.aabb.y1};
               }
               if (!alreadyInit || (dirtyPlanes & Plane::Opacity) != 0u) {
                   xf.y = op;
               }
               const float rot = hasFrames ? ab.reg[text_reg::ROTATE_DEG] : it.rotateDeg;
               if (!alreadyInit || (dirtyPlanes & Plane::Rot) != 0u) {
                   xf.x = rot;
                   evalNonZeroRotBB.set_bit(slot, rot != 0.0f);
               }
               if (!alreadyInit || (dirtyPlanes & (Plane::Meta | Plane::Rot)) != 0u) {
                   mt.opCode     = Traits::kOpCode;
                   mt.resourceId = sl.resolvedResource;
                   if constexpr (Traits::kIsText || Traits::kIsBackground || Traits::kIsPath)
                   {
                       if (__builtin_expect(evaluated && ((hdr.animRegMaskLo & (1u << text_reg::COLOR)) != 0u), 0))
                       {
                           mt.resourceId = ab.template get_value<u32, text_reg::COLOR>();
                       }
                       else if constexpr (HasBass)
                       {
                           if constexpr (Traits::kIsText)       mt.resourceId = resolve_text_color_or_res(slot, nowMs);
                           else if constexpr (Traits::kIsBackground) mt.resourceId = resolve_bass_bg_color(slot, nowMs);
                       }
                   }
                   if constexpr (Traits::kIsText)
                   {
                       mt.shadowBlur = ab.reg[text_reg::SHADOW_BLUR];
                       u16 progressPermille = PERMILLE_MAX_U16;
                       u16 filterPacked = 0u;
                       evaluate_text_state(slot, nowMs, progressPermille, filterPacked);
                       mt.flags  = progressPermille;
                       mt.filter = filterPacked;
                   }
                   else
                   {
                       mt.flags = hasFrames
                           ? static_cast<u16>(static_cast<i32>(fast_fmod360(rot)))
                           : (Traits::kIsBackground ? 1u : sl.rotateFlags);
                       if (!alreadyInit || (dirtyPlanes & Plane::Meta) != 0u) mt.filter = 0u;
                   }
               }
               bool vis = cssVis;
               if (vis && (!alreadyInit || (dirtyPlanes & Plane::Style) != 0u))
               {
                   eval_surface_at(slot, static_cast<i32>(nowMs - it.startMs));
               }
               evalVisibleBB.set_bit(slot, vis);
               if (__builtin_expect(isHooked, 0))
               {
                   eval_ctrl_hook(slot, nowMs);
                   vis = evalVisibleBB.test_bit(slot) && (xf.y > OPACITY_EPSILON);
                   evalVisibleBB.set_bit(slot, vis);
               }
               else if (vis)
               {
                   evalInitializedBB.set_bit(slot);
               }
               return;
           }

           // Non-Kinematic unified path: Static / Harmonic / Procedural
           // Zero tracks[slot] load; zero dirtyPlanes/alreadyInit load for Static!
           Vec4f &bx      = evalBox4_[slot];
           Vec4f &xf      = evalXform4_[slot];
           EvalMeta &mt   = evalMeta_[slot];
           const auto &sl = staticLayout[slot];
           const bool staticCssVis = !activeSlotBlocks[slot].template get_value<bool, text_bit::CSS_HIDDEN, 1>();

           if constexpr (Mode == TrackMode::Static) {
               evalDynamicModeBB.clear_bit(slot);
           } else {
               alreadyInit = evalInitializedBB.test_bit(slot);
               dirtyPlanes = alreadyInit ? slotAnimPlaneMask_[slot] : Plane::All;
               evalDynamicModeBB.set_bit(slot);
           }

           bx            = Vec4f{sl.aabb.x0, sl.aabb.y0, sl.aabb.x1, sl.aabb.y1};
           xf.y          = sl.resolvedOpacity;
           mt.opCode     = Traits::kOpCode;
           mt.resourceId = sl.resolvedResource;

           if constexpr (Mode == TrackMode::Harmonic)
           {
               const float relMs = (nowMs > it.startMs) ? static_cast<float>(nowMs - it.startMs) : 0.0f;
               const float spinAngle = fast_fmod360(relMs * (it.spinSpeed * INV_MS_PER_SEC_F32));
               const float totalRot  = fast_fmod360(spinAngle + it.rotateDeg);
               xf.x = totalRot;
               evalNonZeroRotBB.set_bit(slot, totalRot != 0.0f);
               if constexpr (Traits::kIsText) {
                   if constexpr (HasBass) mt.resourceId = resolve_text_color_or_res(slot, nowMs);
                   mt.flags = PERMILLE_MAX_U16;
               } else {
                   mt.flags = static_cast<u16>(static_cast<i32>(totalRot));
               }
               mt.filter = 0u;
           }
           else // Static or Procedural (shared rotation / bass / text-step nesting!)
           {
               if constexpr (Mode == TrackMode::Procedural && Traits::kIsBackground) {
                   xf.x = 0.0f;
                   evalNonZeroRotBB.clear_bit(slot);
               } else {
                   xf.x = it.rotateDeg;
                   evalNonZeroRotBB.set_bit(slot, it.rotateDeg != 0.0f);
               }
               if constexpr (Traits::kIsBackground)
               {
                   if constexpr (HasBass) mt.resourceId = resolve_bass_bg_color(slot, nowMs);
                   mt.flags  = 1u;
                   mt.filter = 0u;
               }
               else if constexpr (Traits::kIsText)
               {
                   if constexpr (HasBass) mt.resourceId = resolve_text_color_or_res(slot, nowMs);
                   if constexpr (Mode == TrackMode::Procedural) {
                       u16 progressPermille = PERMILLE_MAX_U16;
                       u16 filterPacked = 0u;
                       evaluate_text_state(slot, nowMs, progressPermille, filterPacked);
                       mt.flags  = progressPermille;
                       mt.filter = filterPacked;
                   } else {
                       mt.flags  = PERMILLE_MAX_U16;
                       mt.filter = 0u;
                   }
               }
               else
               {
                   mt.flags  = sl.rotateFlags;
                   mt.filter = 0u;
               }
           }

           bool vis = staticCssVis && (xf.y > OPACITY_EPSILON);
           if constexpr (Mode != TrackMode::Static)
           {
               if (vis && (!alreadyInit || (dirtyPlanes & Plane::Style) != 0u))
               {
                   eval_surface_at(slot, static_cast<i32>(nowMs - it.startMs));
               }
           }
           evalVisibleBB.set_bit(slot, vis);
           if (__builtin_expect(isHooked, 0))
           {
               eval_ctrl_hook(slot, nowMs);
               vis = evalVisibleBB.test_bit(slot) && (xf.y > OPACITY_EPSILON);
               evalVisibleBB.set_bit(slot, vis);
           }
           else if (vis)
           {
               evalInitializedBB.set_bit(slot);
           }
       }
        // Out-of-line Kinematic slow-path fallback shared across ALL MaskSrc types (Mask vs BitExpr):
        // keeps hot 16B Pure-AABB Vector-Plane inline while eliminating duplicate 3.6 KB lambda copies!
        template <MediaType Type, bool HasBass>
        [[gnu::noinline]] void evaluate_varying_slot_kinematic_slow_T(
            u32 slot, TimePoint nowMs, StateInfo<Mask>& newSt, Key& dynXor) noexcept
        {
            constexpr bool kBass = HasBass && (MediaTraits<Type>::kIsBackground || MediaTraits<Type>::kIsText);
            evaluate_slot_T<TrackMode::Kinematic, Type, kBass>(slot, nowMs);
            auto& sl = staticLayout[slot];
            const Key newDelta = compute_slot_dynamic_key_T<Type>(slot, nowMs);
            if (newDelta != sl.dynamicZobristKey) {
                dynXor ^= (sl.dynamicZobristKey ^ newDelta);
                sl.dynamicZobristKey = newDelta;
            } else {
                newSt.dirtyBB.clear_bit(slot);
            }
        }
        template <TrackMode Mode, MediaType Type, bool HasBass = false, typename MaskSrc>
        inline void evaluate_varying_bucket_T(const MaskSrc& mask, TimePoint nowMs, StateInfo<Mask>& newSt) noexcept
        {
            constexpr bool kBass = HasBass && (MediaTraits<Type>::kIsBackground || MediaTraits<Type>::kIsText);
            Key dynXor = 0ULL;
            mask.for_each_active([this, nowMs, &newSt, &dynXor](u32 slot) noexcept {
                // Fused 16B Pure-AABB Vector-Plane Fast Path (4 slots/CL, 0 evalXform4_/evalMeta_ touch, 1 cold-baked bitboard check!)
                if constexpr (Mode == TrackMode::Kinematic) {
                    if constexpr (MediaTraits<Type>::kIsImage || MediaTraits<Type>::kIsVideo) {
                        if (__builtin_expect(pureBoxSlotsBB_.test_bit(slot) && evalInitializedBB.test_bit(slot), 1)) {
                            const Track& hdr = tracks[slot];
                            auto& sl = staticLayout[slot];
                            bool isRamping = false;
                            Vec4f& bx = evalBox4_[slot];
                            const i32 relMs = static_cast<i32>(nowMs - items[slot].startMs);
                            if (__builtin_expect(
                                    hdr.eval_aabb4_direct(
                                        keyframeArena, relMs, baseSlotBlocks[slot].reg.data(),
                                        slotPoly4[slot], epoch, bx.data(), isRamping), 1)) {
                                evalVisibleBB.set_bit(slot);
                                rampingSlotsBB.set_bit(slot, isRamping);
#if defined(__wasm_simd128__)
                                const u64 packed = hzobrist_pack_geom64_v128(wasm_v128_load(bx.data()));
#else
                                const u64 packed = hzobrist_pack_geom64(bx.x, bx.y, bx.z, bx.w);
#endif
                                const Key newDelta = hzobrist_bijective_zero_hi(slot, packed);
                                if (newDelta != sl.dynamicZobristKey) {
                                    dynXor ^= (sl.dynamicZobristKey ^ newDelta);
                                    sl.dynamicZobristKey = newDelta;
                                } else {
                                    newSt.dirtyBB.clear_bit(slot);
                                }
                                return;
                            }
                        }
                    }
                    evaluate_varying_slot_kinematic_slow_T<Type, kBass>(slot, nowMs, newSt, dynXor);
                    return;
                }
                if constexpr (Mode == TrackMode::Static) {
                    if (!evalVisibleBB.test_bit(slot)) {
                        evaluate_slot_T<TrackMode::Static, Type, kBass>(slot, nowMs);
                    }
                } else {
                    evaluate_slot_T<Mode, Type, kBass>(slot, nowMs);
                }
                auto& sl = staticLayout[slot];
                const Key newDelta = compute_slot_dynamic_key_T<Type>(slot, nowMs);
                if (newDelta != sl.dynamicZobristKey) {
                    dynXor ^= (sl.dynamicZobristKey ^ newDelta);
                    sl.dynamicZobristKey = newDelta;
                } else {
                    newSt.dirtyBB.clear_bit(slot);
                }
            });
            runningDynamicZobrist ^= dynXor;
        }
        template <bool SinglePair = false>
        [[gnu::noinline]] void evaluate_varying_in_horizon(
            u32 pairMaskOrIdx, TimePoint nowMs, StateInfo<Mask>& newSt, bool hasBass) noexcept
        {
            auto evalBucket = [this, nowMs, &newSt, hasBass]<TrackMode M, MediaType T>(const auto& maskExpr) noexcept {
                if constexpr (MediaTraits<T>::kIsBackground || MediaTraits<T>::kIsText) {
                    if (__builtin_expect(hasBass, 0)) {
                        evaluate_varying_bucket_T<M, T, true>(maskExpr, nowMs, newSt);
                    } else {
                        evaluate_varying_bucket_T<M, T, false>(maskExpr, nowMs, newSt);
                    }
                } else {
                    evaluate_varying_bucket_T<M, T, false>(maskExpr, nowMs, newSt);
                }
            };
            if constexpr (SinglePair) {
                // Single-pair dense WASM br_table dispatch: 1-instruction direct jump to exact (Mode, Type)!
                auto dispatchOne = [&evalBucket, &newSt]<TrackMode M, MediaType T>() noexcept {
                    evalBucket.template operator()<M, T>(newSt.dirtyBB);
                };
                switch (pairMaskOrIdx) {
                    case (static_cast<u32>(TrackMode::Static)     << 3u) | static_cast<u32>(MediaType::Background): dispatchOne.template operator()<TrackMode::Static,     MediaType::Background>(); break;
                    case (static_cast<u32>(TrackMode::Static)     << 3u) | static_cast<u32>(MediaType::Video):      dispatchOne.template operator()<TrackMode::Static,     MediaType::Video>();      break;
                    case (static_cast<u32>(TrackMode::Static)     << 3u) | static_cast<u32>(MediaType::Image):      dispatchOne.template operator()<TrackMode::Static,     MediaType::Image>();      break;
                    case (static_cast<u32>(TrackMode::Static)     << 3u) | static_cast<u32>(MediaType::Path):       dispatchOne.template operator()<TrackMode::Static,     MediaType::Path>();       break;
                    case (static_cast<u32>(TrackMode::Static)     << 3u) | static_cast<u32>(MediaType::Text):       dispatchOne.template operator()<TrackMode::Static,     MediaType::Text>();       break;
                    case (static_cast<u32>(TrackMode::Harmonic)   << 3u) | static_cast<u32>(MediaType::Background): dispatchOne.template operator()<TrackMode::Harmonic,   MediaType::Background>(); break;
                    case (static_cast<u32>(TrackMode::Harmonic)   << 3u) | static_cast<u32>(MediaType::Video):      dispatchOne.template operator()<TrackMode::Harmonic,   MediaType::Video>();      break;
                    case (static_cast<u32>(TrackMode::Harmonic)   << 3u) | static_cast<u32>(MediaType::Image):      dispatchOne.template operator()<TrackMode::Harmonic,   MediaType::Image>();      break;
                    case (static_cast<u32>(TrackMode::Harmonic)   << 3u) | static_cast<u32>(MediaType::Path):       dispatchOne.template operator()<TrackMode::Harmonic,   MediaType::Path>();       break;
                    case (static_cast<u32>(TrackMode::Harmonic)   << 3u) | static_cast<u32>(MediaType::Text):       dispatchOne.template operator()<TrackMode::Harmonic,   MediaType::Text>();       break;
                    case (static_cast<u32>(TrackMode::Kinematic)  << 3u) | static_cast<u32>(MediaType::Background): dispatchOne.template operator()<TrackMode::Kinematic,  MediaType::Background>(); break;
                    case (static_cast<u32>(TrackMode::Kinematic)  << 3u) | static_cast<u32>(MediaType::Video):      dispatchOne.template operator()<TrackMode::Kinematic,  MediaType::Video>();      break;
                    case (static_cast<u32>(TrackMode::Kinematic)  << 3u) | static_cast<u32>(MediaType::Image):      dispatchOne.template operator()<TrackMode::Kinematic,  MediaType::Image>();      break;
                    case (static_cast<u32>(TrackMode::Kinematic)  << 3u) | static_cast<u32>(MediaType::Path):       dispatchOne.template operator()<TrackMode::Kinematic,  MediaType::Path>();       break;
                    case (static_cast<u32>(TrackMode::Kinematic)  << 3u) | static_cast<u32>(MediaType::Text):       dispatchOne.template operator()<TrackMode::Kinematic,  MediaType::Text>();       break;
                    case (static_cast<u32>(TrackMode::Procedural) << 3u) | static_cast<u32>(MediaType::Background): dispatchOne.template operator()<TrackMode::Procedural, MediaType::Background>(); break;
                    case (static_cast<u32>(TrackMode::Procedural) << 3u) | static_cast<u32>(MediaType::Video):      dispatchOne.template operator()<TrackMode::Procedural, MediaType::Video>();      break;
                    case (static_cast<u32>(TrackMode::Procedural) << 3u) | static_cast<u32>(MediaType::Image):      dispatchOne.template operator()<TrackMode::Procedural, MediaType::Image>();      break;
                    case (static_cast<u32>(TrackMode::Procedural) << 3u) | static_cast<u32>(MediaType::Path):       dispatchOne.template operator()<TrackMode::Procedural, MediaType::Path>();       break;
                    case (static_cast<u32>(TrackMode::Procedural) << 3u) | static_cast<u32>(MediaType::Text):       dispatchOne.template operator()<TrackMode::Procedural, MediaType::Text>();       break;
                    default: break;
                }
                return;
            }
            // Multi-pair 2-level compile-time bitmask fold over TrackMode x MediaType:
            // ZERO call_indirect, ZERO MaskT stack spill -> 100% specialized direct calls!
            auto evalMode = [this, &evalBucket, pairMaskOrIdx, &newSt]<TrackMode M>() noexcept {
                constexpr u32 mIdx = static_cast<u32>(M);
                const u32 mBits = (pairMaskOrIdx >> (mIdx * 8u)) & 0x3Eu;
                if (!mBits) return;
                auto evalType = [this, &evalBucket, mBits, &newSt]<MediaType T>() noexcept {
                    if (mBits & (1u << static_cast<u32>(T))) {
                        evalBucket.template operator()<M, T>(newSt.dirtyBB & byModeBB[mIdx] & byTypeBB[static_cast<u32>(T)]);
                    }
                };
                evalType.template operator()<MediaType::Background>();
                evalType.template operator()<MediaType::Video>();
                evalType.template operator()<MediaType::Image>();
                evalType.template operator()<MediaType::Path>();
                evalType.template operator()<MediaType::Text>();
            };
            evalMode.template operator()<TrackMode::Static>();
            evalMode.template operator()<TrackMode::Harmonic>();
            evalMode.template operator()<TrackMode::Kinematic>();
            evalMode.template operator()<TrackMode::Procedural>();
        }
        template <TrackMode Mode, MediaType Type, bool HasBass = false, typename MaskSrc>
       inline void evaluate_bucket_T(const MaskSrc& mask, TimePoint nowMs)
       {
           mask.for_each_active([this, nowMs](u32 slot) {
               evaluate_slot_T<Mode, Type, HasBass>(slot, nowMs);
           });
       }
        template <MediaType Type, bool HasBass, typename MaskSrc>
        inline void evaluate_media_modes_T(const MaskSrc& typeMask, TimePoint nowMs)
        {
            const u8 modes = presentModesMask_;
            if (modes & (1u << static_cast<u32>(TrackMode::Static)))
                evaluate_bucket_T<TrackMode::Static,     Type, HasBass>(typeMask & byModeBB[static_cast<u32>(TrackMode::Static)], nowMs);
            if (modes & (1u << static_cast<u32>(TrackMode::Harmonic)))
                evaluate_bucket_T<TrackMode::Harmonic,   Type, HasBass>(typeMask & byModeBB[static_cast<u32>(TrackMode::Harmonic)], nowMs);
            if (modes & (1u << static_cast<u32>(TrackMode::Kinematic)))
                evaluate_bucket_T<TrackMode::Kinematic,  Type, HasBass>(typeMask & byModeBB[static_cast<u32>(TrackMode::Kinematic)], nowMs);
            if (modes & (1u << static_cast<u32>(TrackMode::Procedural)))
                evaluate_bucket_T<TrackMode::Procedural, Type, HasBass>(typeMask & byModeBB[static_cast<u32>(TrackMode::Procedural)], nowMs);
        }
        template <MediaType Type, typename MaskSrc>
        inline void evaluate_media_bucket_direct(const MaskSrc& typeMask, TimePoint nowMs)
        {
            if constexpr (MediaTraits<Type>::kIsBackground || MediaTraits<Type>::kIsText) {
                if (__builtin_expect(hasAnyBass_, 0)) {
                    evaluate_media_modes_T<Type, true>(typeMask, nowMs);
                } else {
                    evaluate_media_modes_T<Type, false>(typeMask, nowMs);
                }
            } else {
                evaluate_media_modes_T<Type, false>(typeMask, nowMs);
            }
        }
        // Compile-Time Visual MediaType Fold (0 switch, 0 call_indirect, 0 runtime enum compare:
        // tests presentTypesMask bit directly and emits inlined specialized machine code per present type!)
        template <typename Fn>
        [[gnu::always_inline]] inline void for_each_present_visual_type(Fn&& fn) const noexcept
        {
            const u16 pt = presentTypesMask;
            auto visit = [pt, &fn]<MediaType T>() noexcept {
                if (pt & (1u << static_cast<u32>(T))) {
                    fn(std::integral_constant<MediaType, T>{});
                }
            };
            visit.template operator()<MediaType::Background>();
            visit.template operator()<MediaType::Video>();
            visit.template operator()<MediaType::Image>();
            visit.template operator()<MediaType::Path>();
            visit.template operator()<MediaType::Text>();
        }
        // Stockfish-Style Runtime Evaluation: Pre-evaluates active visual slots into Evaluated cachelines
        // 100% Zero-Copy Lazy BitExpr (0 local Mask constructions/destructors per frame)
        inline void evaluate_runtime_slots(StateInfo<Mask>& targetSt, bool forceStaticEval = true)
        {
            const TimePoint nowMs = targetSt.timeMs;
            // Pure Bit-Plane Clear: 1 bitwise ANDNOT clears visibility for ALL exited/culled slots (0 loop!)
            const auto hiddenSlots = (targetSt.dirtyBB - targetSt.activeBB) | (targetSt.dirtyBB & targetSt.culledSlotsBB);
            if (__builtin_expect(hiddenSlots.any(), 0))
            {
                evalVisibleBB -= hiddenSlots;
            }
            const auto runEval = [this, nowMs](const auto& slotsToEvaluate) {
                if (!slotsToEvaluate.any())
                    return;

                for_each_present_visual_type([this, nowMs, &slotsToEvaluate](auto tag) noexcept {
                    constexpr MediaType T = decltype(tag)::value;
                    const auto typeMask = slotsToEvaluate & byTypeBB[static_cast<u32>(T)];
                    if (typeMask.any()) {
                        evaluate_media_bucket_direct<T>(typeMask, nowMs);
                    }
                });
            };
            // Front-to-Back Alpha-Beta Cutoff cho Dynamic Opaque Blockers (0 bitboard ops khi không có Background!)
            bool evaluatedDynOpaqueBg = false;
            if (__builtin_expect(
                    (presentTypesMask & (1u << static_cast<u32>(MediaType::Background))) != 0u &&
                    targetSt.occludedBB.value != ~0ULL, 0))
            {
                const auto dynOpaqueBg = (targetSt.dirtyBB & targetSt.activeBB &
                                          byTypeBB[static_cast<u32>(MediaType::Background)] &
                                          cachedContinuousTracksBB) - targetSt.culledSlotsBB;
                if (dynOpaqueBg.any()) {
                    evaluate_media_bucket_direct<MediaType::Background>(dynOpaqueBg, nowMs);
                    evaluatedDynOpaqueBg = true;
                    for (i32 level = static_cast<i32>(zBucketCount) - 1; level >= 0; --level) {
                        bool cutoffHit = false;
                        (zBuckets[static_cast<u32>(level)] & dynOpaqueBg).for_each_active([&](u32 slot) {
                            if (cutoffHit || nonOccluderSlotsBB_.test_bit(slot)) return;
                            const Vec4f& bx = evalBox4_[slot];
                            const Vec4f& xf = evalXform4_[slot];
                            if (evalVisibleBB.test_bit(slot) && xf.y >= OPACITY_OPAQUE_MIN &&
                                xf.x == 0.0f && evalMeta_[slot].filter == 0u &&
                                ((evalMeta_[slot].resourceId >> 24) == INVALID_U8) &&
                                bx.x <= 0.0f && bx.y <= 0.0f &&
                                bx.z >= stageW && bx.w >= stageH) {
                                targetSt.occludedBB = Bitboard(~0ULL);
                                const auto shadow = z_shadow_view(slot);
                                targetSt.occludedSlotsBB |= (targetSt.activeBB & shadow);
                                targetSt.culledSlotsBB   |= (targetSt.activeBB & shadow);
                                cutoffHit = true;
                            }
                        });
                        if (cutoffHit) break;
                    }
                }
            }
            const auto rawBaseEval = (targetSt.dirtyBB & targetSt.activeBB & visualSlotsBB) - targetSt.culledSlotsBB;
            auto dispatchBaseEval = [&](const auto& baseEval) {
                if (forceStaticEval) {
                    runEval(baseEval);
                } else {
                    // O(1) Bitboard OR Re-entry cho Static slots đã init (1 register op, 0 loop!)
                    if (__builtin_expect(!hasAnyBass_, 1)) {
                        const auto staticReenter = (baseEval & byModeBB[static_cast<u32>(TrackMode::Static)] & evalInitializedBB) - evalVisibleBB;
                        if (staticReenter.any()) {
                            evalVisibleBB |= staticReenter;
                        }
                    }
                    runEval(baseEval - (byModeBB[static_cast<u32>(TrackMode::Static)] & evalVisibleBB));
                }
            };
            if (__builtin_expect(evaluatedDynOpaqueBg, 0)) {
                dispatchBaseEval(rawBaseEval - (byTypeBB[static_cast<u32>(MediaType::Background)] & cachedContinuousTracksBB));
            } else {
                dispatchBaseEval(rawBaseEval);
            }
        }
        // Pure Vector-Plane SoA Accessors (SSOT — ZERO AoS Evaluated[] array!)
       [[nodiscard]] [[gnu::always_inline]] inline const Vec4f*    eval_box4_ptr() const noexcept   { return evalBox4_.data(); }
       [[nodiscard]] [[gnu::always_inline]] inline const Vec4f*    eval_xform4_ptr() const noexcept { return evalXform4_.data(); }
       [[nodiscard]] [[gnu::always_inline]] inline const EvalMeta* eval_meta_ptr() const noexcept   { return evalMeta_.data(); }
       [[nodiscard]] [[gnu::always_inline]] inline const Vec4f&    eval_box4(u32 slot) const noexcept   { return evalBox4_[clamp_slot(slot)]; }
       [[nodiscard]] [[gnu::always_inline]] inline const Vec4f&    eval_xform4(u32 slot) const noexcept { return evalXform4_[clamp_slot(slot)]; }
       [[nodiscard]] [[gnu::always_inline]] inline const EvalMeta& eval_meta(u32 slot) const noexcept   { return evalMeta_[clamp_slot(slot)]; }
       [[nodiscard]] [[gnu::always_inline]] inline bool            is_slot_visible(u32 slot) const noexcept { return evalVisibleBB.test_bit(clamp_slot(slot)); }
       [[nodiscard]] inline EvalPlanesView eval_planes() const noexcept {
           return EvalPlanesView{ evalBox4_.data(), evalXform4_.data(), evalMeta_.data(), slotCap_ };
       }
       [[nodiscard]] inline const EvalPlanesAbi* eval_planes_abi() const noexcept {
           ensure_z_shadows();
           evalPlanesAbi_.box4Ptr     = static_cast<u32>(reinterpret_cast<usize>(evalBox4_.data()));
           evalPlanesAbi_.xform4Ptr   = static_cast<u32>(reinterpret_cast<usize>(evalXform4_.data()));
           evalPlanesAbi_.metaPtr     = static_cast<u32>(reinterpret_cast<usize>(evalMeta_.data()));
           evalPlanesAbi_.slotCap     = slotCap_;
           evalPlanesAbi_.visWordsPtr = static_cast<u32>(reinterpret_cast<usize>(evalVisibleBB.fixed_data()));
           evalPlanesAbi_.dynWordsPtr = static_cast<u32>(reinterpret_cast<usize>(evalDynamicModeBB.fixed_data()));
           evalPlanesAbi_.zRankPtr    = static_cast<u32>(reinterpret_cast<usize>(slotToZRank_.data()));
           evalPlanesAbi_.visDepth    = static_cast<u32>(evalVisibleBB.word_count());
           return &evalPlanesAbi_;
       }
       // Truy xuất trực tiếp toán tử Monoid MathOp của slot trong O(1) từ SoA planes
       inline MathOp slot_math_op(u32 slot) const noexcept
       {
           const u32 s = clamp_slot(slot);
           const Vec4f& bx = evalBox4_[s];
           const Vec4f& xf = evalXform4_[s];
           const EvalMeta& mt = evalMeta_[s];
           const float alpha = evalVisibleBB.test_bit(s) ? xf.y : 0.0f;
           float r = 1.0f, g = 1.0f, b = 1.0f;
           if (mt.opCode == CMD_DRAW_RECT && (mt.resourceId >> 24) != 0u) {
               r = static_cast<float>((mt.resourceId >> 16) & INVALID_U8) * INV_255_F32;
               g = static_cast<float>((mt.resourceId >> 8) & INVALID_U8) * INV_255_F32;
               b = static_cast<float>(mt.resourceId & INVALID_U8) * INV_255_F32;
           }
           return MathOp::make_layer(
               bx.x, bx.y, bx.z, bx.w,
               r, g, b, alpha,
               1.0f, 1.0f, 1.0f,
               1.0f, xf.x * DEG_TO_RAD_F32, 0.0f, 0.0f
           );
       }

       [[nodiscard]] inline const SlotDiff<CAPACITY>& diff_accumulator() const noexcept { return diffAccumulator; }
       [[nodiscard]] inline SlotDiff<CAPACITY>& diff_accumulator() noexcept { return diffAccumulator; }
    private:
       [[nodiscard]] inline u32 lower_bound_z_bucket(i32 zIndex) const noexcept
       {
           u32 low = 0;
           u32 high = zBucketCount;
           while (low < high)
           {
               const u32 middle = low + (high - low) / 2u;
               if (zBucketLevels[middle] < zIndex) low = middle + 1u;
               else high = middle;
           }
           return low;
       }
       inline void rebuild_z_buckets() noexcept
       {
           zBucketCount = 0u;
           const u32 visCount = visualSlotsBB.popcount();
           if (visCount == 0u)
           {
               zBucketsDirty_ = false;
               zShadowsDirty_ = true;
               return;
           }
           struct Entry { i32 key; u32 slot; };
           AlignedPtr<Entry[]> tmp = make_unique_aligned_uninit<Entry[]>(visCount);
           u32 n = 0u;
           visualSlotsBB.for_each_active([this, &tmp, &n](u32 s) noexcept {
               tmp[n++] = Entry{ effective_order_key(s), s };
           });
           std::sort(tmp.get(), tmp.get() + n, [](const Entry& a, const Entry& b) noexcept {
               return (a.key != b.key) ? (a.key < b.key) : (a.slot < b.slot);
           });
           u32 b = 0u;
           const u32 cap = capacity_slots();
           for (u32 i = 0u; i < n && b < cap; )
           {
               const i32 k = tmp[i].key;
               zBucketLevels[b] = k;
               zBuckets[b].clear();
               while (i < n && tmp[i].key == k)
               {
                   zBuckets[b].set_bit(tmp[i].slot);
                   ++i;
               }
               ++b;
           }
           zBucketCount = b;
           zBucketsDirty_ = false;
           zShadowsDirty_ = true;
       }
       inline void remove_z_order_slot(u32 slot)
       {
           if (!visualSlotsBB.test_bit(slot)) return;
           if (batchDepth_ != 0u)
           {
               zBucketsDirty_ = true;
               zShadowsDirty_ = true;
               return;
           }
           const i32 zIndex = effective_order_key(slot);
           const u32 low = lower_bound_z_bucket(zIndex);
           if (low == zBucketCount || zBucketLevels[low] != zIndex) return;
           zBuckets[low].clear_bit(slot);
           if (zBuckets[low]) return;
           for (u32 next = low + 1u; next < zBucketCount; ++next)
           {
               zBucketLevels[next - 1u] = zBucketLevels[next];
               zBuckets[next - 1u] = std::move(zBuckets[next]);
           }
           --zBucketCount;
           zShadowsDirty_ = true;
       }
        inline void insert_z_order_slot(u32 slot)
       {
           if (!visualSlotsBB.test_bit(slot)) return;
           if (batchDepth_ != 0u)
           {
               zBucketsDirty_ = true;
               zShadowsDirty_ = true;
               return;
           }
           const i32 zIndex = effective_order_key(slot);
           const u32 low = lower_bound_z_bucket(zIndex);
           if (low < zBucketCount && zBucketLevels[low] == zIndex)
           {
               zBuckets[low].set_bit(slot);
               zShadowsDirty_ = true;
               return;
           }
           if (zBucketCount >= capacity_slots()) return;
           for (u32 index = zBucketCount; index > low; --index)
           {
               zBucketLevels[index] = zBucketLevels[index - 1u];
               zBuckets[index] = std::move(zBuckets[index - 1u]);
           }
           zBucketLevels[low] = zIndex;
           zBuckets[low] = Mask::from_slot(slot);
           ++zBucketCount;
           zShadowsDirty_ = true;
       }
       u32 slotCap_ = static_cast<u32>(CAPACITY);
       SlotStorage<TimelineItem> items;
       SlotStorage<CtrlNode> ctrls;
       CtrlNode rootCtrl_;
       Mask hookedSlotsBB;
       Mask timeHookBB;
       Mask audioHookBB;
       SlotStorage<i32> zBucketLevels;
       stockcut::Mask<u64[]>::Bank zBuckets;
       stockcut::Mask<u64[]>::Bank zPrefixBelow_;
       SlotStorage<u16> slotZLevel_;
       SlotStorage<i32> slotOrderKey_;
       Mask explicitOrderKeyBB_;
       Mask nonOccluderSlotsBB_;
       SlotStorage<Bitboard> slotVisibleTiles;
       SlotStorage<Rect<float>> slotScissorBoxes;
       SlotStorage<SlotIdx> zRankToSlot_;
       SlotStorage<SlotIdx> slotToZRank_;
       SlotIdx zRankCount_ = 0;
       SlotIdx baseBgInsertRank_ = 0;
       mutable bool zShadowsDirty_ = false;
       Mask staticOccludedSlotsBB;
       Mask staticOffscreenBB;
       Mask staticFullscreenBlockersBB;
       Mask mediaOnlySlotsBB_;
       MultiArray<Mask, 16> mediaPhaseBB_;
       u32 zBucketCount = 0;

       SlotStorage<Slot> staticLayout;
       SlotStorage<Track> tracks;
       SlotStorage<prop::Bits> slotDefProps;
       SlotStorage<prop::Bits> slotKfProps;
       SlotStorage<prop::Bits> slotImportantProps;
       SlotStorage<u32> slotImportantReg_;
       SlotStorage<u64> slotImportantBits_;
       SlotStorage<u8> slotAnimPlaneMask_;
       Sparse<Surface> surfaces_{};
       Sparse<Track>   surfTracks_{};
       Mask            surfAnimBB_;
       surf::Slab      maskSlab_{};
       css::Planes<limits::Timeline::MAX_HIER_SLOTS> planes_{};
       SlotStorage<BassCfg> bassParams;
       ByTypeMask<Mask> byTypeBB;
       u16 presentTypesMask = 0;
       ByTierMask<Mask> byTierBB;
       ByModeMask<Mask> byModeBB;
       ByDynamicNatureMask<Mask> byNatureBB;
       ByDynamicAxisMask<Mask> byDynamicAxisBB;
       Mask visualSlotsBB;
       Mask drawableVisualBB;
       Mask textSlotsBB;
       Mask continuousDynBB;
       Mask cachedIntrinsicDynAll;
       Mask cachedKfDynAll;
       Mask cachedAllDyn;
       Mask cachedContinuousTracksBB;
       Mask cachedAllVaryingVisual;
       Mask cachedTransformDynBB;
       Mask cachedOpacityDynBB;
       Mask cachedContentDynBB;
       Mask evalVisibleBB;
       Mask evalInitializedBB;
       Mask evalCustomPivotBB;
       Mask evalNonZeroRotBB;
       Mask evalDynamicModeBB;
       Mask pureBoxSlotsBB_;
       Mask bassActiveBB_;
       static constexpr u32 HISTORY_RING_SIZE = 8u;
       static_assert((HISTORY_RING_SIZE & (HISTORY_RING_SIZE - 1u)) == 0u, "HISTORY_RING_SIZE must be power of two");
       alignas(64) StateInfo<Mask> rootState_;
       alignas(64) MultiArray<StateInfo<Mask>, HISTORY_RING_SIZE> historyRing_;
       u32 historyCursor_ = 0u;
       u32 historyDepth_  = 0u;
       SlotStorage<Vec4f> evalBox4_;
       SlotStorage<Vec4f> evalXform4_;
       SlotStorage<EvalMeta> evalMeta_;
       mutable EvalPlanesAbi evalPlanesAbi_{};
       SlotDiff<CAPACITY> diffAccumulator;
       SlotStorage<TextBlock> baseSlotBlocks;
       SlotStorage<TextBlock> activeSlotBlocks;
       alignas(64) TextBlock baseRootBlock;
       alignas(64) TextBlock activeRootBlock;
       Key runningDynamicZobrist = 0ULL;
       Mask prevChunkKfActiveBB;
       mutable Mask rampingSlotsBB;
       mutable SlotStorage<Horner<8>> slotHorner;
       mutable SlotStorage<u64> slotHornerKey;
       mutable SlotStorage<QuadPoly4> slotPoly4;
       KfArena keyframeArena;
       u32 topLevelCount = 0;
       alignas(64) TemporalRegimeTable<Mask> temporalTable;
       alignas(64) StateInfo<Mask> *st;
       TimePoint currentTimeMs;
       TimePoint projectDurationMs;
       TimePoint horizonStart_ = 1;
       TimePoint horizonEnd_   = 0;
       Key       staticFrameKey_ = 1ULL;
       u64       regimeToken_    = 1ULL;
       u32       lastRegimeId_   = 0u;
       u32       lastTopoId_     = INVALID_U32;
       float     stageW;
       float     stageH;
       u32       epoch = 0;
       u32       topologyEpoch = 0;
       u32       stepEpoch = INVALID_U32;
       u8        presentModesMask_   = 0u;
       bool      hasIntrinsicVisual_ = false;
       bool      hasContentDyn_      = false;
       bool      hasVaryingVisual_   = false;
       bool      hasAnyBass_         = false;
       bool      hasWarmDirty_       = false;
       bool      batchDirty_         = false;
       bool      zBucketsDirty_      = false;
       u32       batchDepth_         = 0u;
       Mask warmDirtySlotsBB;
       // Instance-owned per-video scene arenas (ZERO mutable globals -> multi-video concurrent isolation!)
       Specs                              specs_{};
       unit::Arena                        units_{};
       txt::FlowArena                     flows_{};
       txt::StepArena                     steps_{};
       effect_catalog::FxArena  fxArena_{};
       BassHitArena                       bassHits_{};
       AudioMap                           musicScript_{};
       timeline::ScopeArena<Mask>         scopes_{};
       path::PathArena                    paths_{};
   };
   // Returns the default native WASM-shell position instance by non-null reference (Single Contract).
   Position<> &timeline_position() noexcept;
   // Clears the default shell position and resets its preallocated history ring.
   void timeline_position_reset();
   u32 timeline_position_reset_epoch() noexcept;
   // Returns the next reusable record from the fixed state-history ring.
   StateInfo<> *timeline_position_alloc_state();
   // Advances the singleton state, reusing it when timestamp and epoch are unchanged.
   StateInfo<> *timeline_position_advance(TimePoint t);
} // namespace stockcut
