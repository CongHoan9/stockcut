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
// CoreEngine - Branchless GPU Transfer Queue (OpenGL ES 3.0 Direct SubData)
// ----------------------------------------------------------------------------
// Hàng đợi truyền dữ liệu vi sai (Partial State Transfer) từ CPU RAM -> GPU VBO
// Không qua trung gian JavaScript.
// ============================================================================
#include "timeline/bitboard.h"
#include "fields.h"
#if defined(__has_include)
    #if __has_include(<GLES3/gl3.h>)
        #include <GLES3/gl3.h>
    #else
        using GLuint = stockcut::u32;
    #endif
#elif defined(__EMSCRIPTEN__)
    #include <GLES3/gl3.h>
#else
    using GLuint = stockcut::u32;
#endif
namespace stockcut {
constexpr u32 GPU_UNROLLED_LUT_SIZE = 9u;

struct alignas(8) TransferCmd {
    GLuint vboId;
    u32 offset;
    u32 size;
    const void* dataPtr;

    TransferCmd() noexcept = default;
    constexpr TransferCmd(GLuint vbo, u32 off, u32 sz, const void* ptr) noexcept
        : vboId(vbo), offset(off), size(sz), dataPtr(ptr) {}
};
static_assert(sizeof(TransferCmd) == (sizeof(void*) == 8 ? 24 : 16),
              "TransferCmd must be compact (16B wasm32 / 24B x64, zero fake fields)");
struct TransferQueue : public DynamicBatch<TransferCmd, 256u> {
    using Base = DynamicBatch<TransferCmd, 256u>;
    static constexpr u32 CAPACITY = 256u;
    u32 totalBytesQueued = 0u;

    TransferQueue() noexcept = default;

    [[gnu::always_inline]] inline void push_branchless(
        GLuint vbo, u32 offset, u32 size, const void* data
    ) noexcept {
        Base::ensure_slot();
        commands[count] = TransferCmd{vbo, offset, size, data};
        const u32 valid = static_cast<u32>(size != 0u);
        count += valid;
        const u32 mask = static_cast<u32>((static_cast<i32>(valid) << 31) >> 31);
        totalBytesQueued += (size & mask);
    }
    inline void clear() noexcept {
        Base::clear_batch();
        totalBytesQueued = 0u;
    }
    void flush(bool hasContext) noexcept;
};

// ----------------------------------------------------------------------------
// Stockfish Zero-Loop Differential VBO Quad Updating Subsystem
// ----------------------------------------------------------------------------
struct DirtyMutation {
    u32 raw;
    // [31]: isRemoved | [30]: isAdded | [29..20]: slotIndex (10 bits -> up to 1024 slots) | [19..0]: paramMask (20 bits)
    template <bool Add, bool Remove>
    static constexpr DirtyMutation make(u16 slot, u32 params) noexcept {
        return DirtyMutation{
            (static_cast<u32>(Remove) << 31) |
            (static_cast<u32>(Add) << 30) |
            ((static_cast<u32>(slot) & 0x3FFu) << 20) |
            (params & 0x000FFFFFu)
        };
    }
};

// ============================================================================
// SceneBuf: QUẢN LÝ VÙNG NHỚ SSBO THƯỜNG TRỰC TRÊN GPU (Mở rộng theo MAX_TIMELINE_SLOTS)
// ============================================================================
struct alignas(64) SceneBuf {
    static constexpr usize CAPACITY_SLOTS = (MAX_TIMELINE_SLOTS >= 256u) ? MAX_TIMELINE_SLOTS : 256u;
    static constexpr usize TOTAL_BYTES    = CAPACITY_SLOTS * 64u;

    GLuint ssboId = 0u;
    u32 totalUploadsCount = 0u;
    u64 totalBytesUploaded = 0ULL;
    spatial::RangePacker<32u> packer{};

    inline void init(GLuint id) noexcept {
        ssboId = id;
        totalUploadsCount = 0u;
        totalBytesUploaded = 0ULL;
        packer.clear();
    }

    // Ghi các dải bẩn vào SSBO trực tiếp từ mọi BitSource (0 pointer decay, 0 defensive null check!)
    template <detail::BitSource DirtySrc, typename EvaluatedT>
    inline u32 upload_delta(
        TransferQueue& queue,
        const DirtySrc& dirtyBB,
        const EvaluatedT* sourceSlots
    ) noexcept {
        assert(sourceSlots != nullptr);
        if (!dirtyBB.any()) return 0u;

        packer.pack_mask(dirtyBB);

        for (u32 i = 0; i < packer.rangeCount; ++i) {
            const auto& r = packer.ranges[i];
            const void* ptr = reinterpret_cast<const void*>(&sourceSlots[r.slotStart]);
            queue.push_branchless(ssboId, r.byteOffset, r.byteSize, ptr);
            totalBytesUploaded += r.byteSize;
            ++totalUploadsCount;
        }

        return packer.rangeCount;
    }

    template <typename EvaluatedT>
    inline u32 upload_delta(
        TransferQueue& queue,
        u64 dirtyBB,
        const EvaluatedT* sourceSlots
    ) noexcept {
        assert(sourceSlots != nullptr);
        if (dirtyBB == 0ULL) return 0u;

        packer.clear();
        packer.pack_u64(dirtyBB, 0u);

        for (u32 i = 0; i < packer.rangeCount; ++i) {
            const auto& r = packer.ranges[i];
            const void* ptr = reinterpret_cast<const void*>(&sourceSlots[r.slotStart]);
            queue.push_branchless(ssboId, r.byteOffset, r.byteSize, ptr);
            totalBytesUploaded += r.byteSize;
            ++totalUploadsCount;
        }

        return packer.rangeCount;
    }

    // Direct Pure SoA Sub-Data GPU Upload: pushes exact dirty bytes straight from SoA planes (box4/xform4/meta)!
    template <typename EvalPlanesViewT, typename DiffAccumulatorT>
    inline u32 upload_differential(
        TransferQueue& queue,
        const DiffAccumulatorT& accum,
        const EvalPlanesViewT& planes
    ) noexcept {
        assert(planes.box4 != nullptr && planes.xform4 != nullptr && planes.meta != nullptr);
        const u32 capBytes16 = planes.capacity * 16u;
        u32 queuedRanges = 0u;
        accum.entities.for_each_active([&](u32 slot) {
            const u16 mask = accum.get_fields(slot) & 0x7Fu;
            if (mask == 0u) return;
            if (mask & DirtyField::TransformAABB) {
                queue.push_branchless(ssboId, slot * 16u, 16u, &planes.box4[slot]);
                totalBytesUploaded += 16u;
                ++queuedRanges;
            }
            const u16 xMask = mask & (DirtyField::TransformRot | DirtyField::Opacity | DirtyField::Uniforms);
            if (xMask != 0u) {
                const u32 baseOff = capBytes16 + slot * 16u;
                const u8* xPtr = reinterpret_cast<const u8*>(&planes.xform4[slot]);
                if (xMask == DirtyField::Opacity) {
                    queue.push_branchless(ssboId, baseOff + 4u, 4u, xPtr + 4u);
                    totalBytesUploaded += 4u;
                    ++queuedRanges;
                } else if (xMask == DirtyField::TransformRot) {
                    queue.push_branchless(ssboId, baseOff, 4u, xPtr);
                    totalBytesUploaded += 4u;
                    ++queuedRanges;
                } else if (xMask == (DirtyField::TransformRot | DirtyField::Opacity)) {
                    queue.push_branchless(ssboId, baseOff, 8u, xPtr);
                    totalBytesUploaded += 8u;
                    ++queuedRanges;
                } else {
                    queue.push_branchless(ssboId, baseOff, 16u, xPtr);
                    totalBytesUploaded += 16u;
                    ++queuedRanges;
                }
            }
            const u16 mMask = mask & (DirtyField::Resource | DirtyField::TextLayout);
            if (mMask != 0u) {
                const u32 baseOff = (capBytes16 * 2u) + slot * 16u;
                const u8* mPtr = reinterpret_cast<const u8*>(&planes.meta[slot]);
                if (mMask == DirtyField::Resource) {
                    queue.push_branchless(ssboId, baseOff, 4u, mPtr);
                    totalBytesUploaded += 4u;
                    ++queuedRanges;
                } else if (mMask == DirtyField::TextLayout) {
                    queue.push_branchless(ssboId, baseOff + 4u, 12u, mPtr + 4u);
                    totalBytesUploaded += 12u;
                    ++queuedRanges;
                } else {
                    queue.push_branchless(ssboId, baseOff, 16u, mPtr);
                    totalBytesUploaded += 16u;
                    ++queuedRanges;
                }
            }
        });

        totalUploadsCount += queuedRanges;
        return queuedRanges;
    }
};

} // namespace stockcut
