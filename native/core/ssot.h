// ============================================================================
// native/core/limits.h — SINGLE SOURCE OF TRUTH (SSOT) FOR ALL ENGINE LIMITS
// ----------------------------------------------------------------------------
// Mọi hằng số kích thước, ngân sách bộ nhớ, ngưỡng thời gian, và hợp đồng ABI
// C++ <-> JS bắt buộc xuất phát duy nhất từ đây. ABI JSON được đọc một lần
// lúc khởi động; JS không đọc layout native theo offset viết tay.
// ============================================================================
#pragma once

#include <cstdint>
#include <cstddef>
#include <type_traits>

namespace stockcut {
namespace limits {

struct Stage {
    static constexpr double   DEFAULT_W_F64         = 1920.0;
    static constexpr double   DEFAULT_H_F64         = 1080.0;
    static constexpr float    DEFAULT_W_F32         = 1920.0f;
    static constexpr float    DEFAULT_H_F32         = 1080.0f;
    static constexpr uint32_t DEFAULT_W             = 1920u;
    static constexpr uint32_t DEFAULT_H             = 1080u;
    static constexpr uint32_t MAX_EXPORT_W          = 7680u; // 8K UHD capable
    static constexpr uint32_t MAX_EXPORT_H          = 4320u;
    static constexpr uint64_t GPU_TT_MAX_FRAME_BYTES = 16ULL * 1024ULL * 1024ULL; // Cap full-frame TT <= 16 MiB
};

struct Timeline {
    static constexpr uint32_t MAX_SLOTS             = 256u;
    static constexpr uint32_t MAX_HIER_SLOTS        = 4096u; // 2-Level Mask<4096> ultra-heavy CSS ceiling
    static constexpr uint32_t MAX_DISPLAY_COMMANDS  = MAX_SLOTS + 64u;
    static constexpr uint32_t MAX_KEYFRAMES_PER_SLOT = 32u;
    static constexpr uint32_t TIME_CHUNK_SHIFT      = 8u;   // 256 ms per temporal chunk
    static constexpr int64_t  TIME_CHUNK_SPAN_MS    = (1LL << TIME_CHUNK_SHIFT);
    static constexpr double   SEEK_DELTA_MS         = 250.0;
};

struct Spatial {
    static constexpr uint32_t TILE_GRID_SHIFT       = 3u;   // 8x8 tile bitboard
    static constexpr uint32_t TILE_GRID_COLS        = 1u << TILE_GRID_SHIFT;
    static constexpr uint32_t TILE_GRID_ROWS        = 1u << TILE_GRID_SHIFT;
    static constexpr uint32_t TILE_GRID_COUNT       = TILE_GRID_COLS * TILE_GRID_ROWS;
    static constexpr int32_t  DIRTY_TILE_FULL_COUNT = 56;   // 7/8 of 64 tiles
    static constexpr uint32_t CHUNK_GPU_L2_BYTES    = 1536u * 1024u; // 1.5 MiB GPU L2 budget
    static constexpr uint32_t CHUNK_CPU_L2_BYTES    = 256u * 1024u;  // 256 KiB CPU L2 budget
    static constexpr uint32_t SLAB_HEADER_BYTES     = 64u;
};

struct Gpu {
    static constexpr uint32_t MAX_TEX_UNITS         = 8u;
    static constexpr uint32_t RING_DEPTH_UBO        = 3u;
    static constexpr uint32_t RING_DEPTH_PBO        = 5u;
};

struct Text {
    static constexpr uint32_t MAX_FONT_BYTES        = 8u * 1024u * 1024u;
    static constexpr uint32_t MAX_DECOMP_FONT_BYTES = 16u * 1024u * 1024u;
    static constexpr uint32_t MAX_UTF8_BYTES        = 65536u;
    static constexpr uint32_t MAX_SHAPED_GLYPHS     = 4096u;
    static constexpr uint32_t MAX_LAYOUT_GLYPHS     = 2048u;
    static constexpr uint32_t MAX_RENDER_GLYPHS     = 1024u;
    static constexpr uint32_t MAX_RENDER_LINES      = 32u;
    static constexpr uint32_t ATLAS_DIM             = 2048u;
    static constexpr uint32_t GLYPH_CACHE_SLOTS     = Timeline::MAX_SLOTS;
};

struct SharedChannel {
    static constexpr uint32_t CMD_SLOT_BASE         = 16u;
    static constexpr uint32_t CMD_SLOT_STRIDE       = 8u;
};

struct Eps {
    static constexpr float    POS                   = 1.0e-2f;
    static constexpr float    ANGLE                 = 1.0e-3f;
    static constexpr float    ALPHA                 = 1.0e-3f;
    static constexpr float    IDENTITY              = 1.0e-4f;
    static constexpr float    DELTA                 = 2.0e-3f;
    static constexpr float    MATH                  = 1.0e-5f;
};

} // namespace limits

// ============================================================================
// Values serialized into the versioned ABI JSON during startup.
// ============================================================================
struct AbiContractValues {
    uint32_t abiVersion;
    uint32_t defaultStageW;
    uint32_t defaultStageH;
    uint32_t maxExportW;
    uint32_t maxExportH;
    uint32_t maxTimelineSlots;
    uint32_t maxDisplayCommands;
    uint32_t maxKeyframesPerSlot;
    uint32_t maxGlyphCacheSlots;
    uint32_t maxRenderGlyphs;
    uint32_t glyphAtlasDim;
    uint32_t timeChunkShift;
    uint32_t tileGridCols;
    uint32_t dirtyTileFullCount;
    uint32_t maxTexUnits;
    uint32_t chunkGpuL2Bytes;
    uint32_t chunkCpuL2Bytes;
    uint32_t slabHeaderBytes;
    uint32_t gpuTtMaxFrameMiB;
    uint32_t seekDeltaThresholdMs;
    uint16_t slabOffFrameSeq;
    uint16_t slabOffChunkId;
    uint16_t slabOffCoreW;
    uint16_t slabOffCoreH;
    uint16_t slabOffDstX;
    uint16_t slabOffDstY;
    uint16_t slabOffHaloL;
    uint16_t slabOffHaloT;
    uint16_t slabOffHaloW;
    uint16_t slabOffHaloH;
    uint16_t slabOffFullW;
    uint16_t slabOffFullH;
    uint16_t slabOffStride;
    uint16_t slabOffPayload;
    uint16_t slabOffFlags;
    uint16_t sharedCmdSlotBase;
    uint16_t sharedCmdSlotStride;
    uint16_t quadMetaBytes;
    uint32_t stateInfoBytes;
    uint32_t maxFusedStages;
    uint32_t maxFusedEpochs;
};
static_assert(std::is_standard_layout_v<AbiContractValues>);

} // namespace stockcut
