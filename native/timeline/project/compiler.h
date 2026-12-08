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
#include "duration.h"
#include "core/memory.h"
#include "core/concepts.h"

namespace stockcut {
template <law::Bitset Mask> class Position;
class TemplateArena;
class EngineManager;
class Render;
namespace timeline::runtime {
enum RuntimeLoadStatus : u32;
template <typename Mask> class Timeline;
}
}

namespace stockcut::timeline::project {
enum ProjectCompileStatus : u32 {
    PROJECT_COMPILE_OK = 0,
    PROJECT_COMPILE_INVALID_JSON = 1,
    PROJECT_COMPILE_MISSING_TIMELINE = 2,
    PROJECT_COMPILE_INVALID_TIMELINE = 3,
    PROJECT_COMPILE_SCENE_CAPACITY_EXCEEDED = 4,
    PROJECT_COMPILE_OUTPUT_CAPACITY_EXCEEDED = 5,
    PROJECT_COMPILE_TEMPLATE_CAPACITY_EXCEEDED = 6,
    PROJECT_COMPILE_FIELD_CAPACITY_EXCEEDED = 7,
    PROJECT_COMPILE_INVALID_TIMELINE_TIME = 8,
    PROJECT_COMPILE_INPUT_CAPACITY_EXCEEDED = 9,
    PROJECT_COMPILE_INVALID_SYNTAX = 10
};
constexpr u32 PROJECT_COMPILE_MAX_SCENE_LEAVES = 8192;
constexpr u32 PROJECT_COMPILE_MAX_TEMPLATES = 128;
constexpr u32 PROJECT_COMPILE_OUTPUT_CAPACITY = 12u * 1024u * 1024u;
struct CompileResult {
    DurationResult duration;
    u32 status;
    u32 topLevelItemCount;
    u32 sceneLeafCount;
    u32 templateCount;
};
struct CompileOptions {
    double stageWidth;
    double stageHeight;
};
struct CompNode {
    u32 sourceStart;
    u32 sourceEnd;
    u32 topLevelIndex;
    u32 sequence;
    u16 depth;
};
static_assert(sizeof(CompileResult) == 32);
static_assert(sizeof(CompNode) == 20);
struct PatchInfo {
    DefaultSlotMask changedSlotsBB{};
    DefaultSlotMask removedSlotsBB{};
    DefaultSlotMask textShapeDirtyBB{};
    u32 skippedSlotCount = 0u;
    u32 updatedSlotCount = 0u;
    u8  fullRebuild      = 0u;
};

// Self-contained per-video JSON -> Position/Timeline compiler (0 file-scope mutable globals).
class ProjectCompiler {
public:
    ProjectCompiler() noexcept;
    ~ProjectCompiler() noexcept;
    ProjectCompiler(ProjectCompiler&&) noexcept;
    ProjectCompiler& operator=(ProjectCompiler&&) noexcept;
    ProjectCompiler(const ProjectCompiler&) = delete;
    ProjectCompiler& operator=(const ProjectCompiler&) = delete;

    CompileResult compile(
        const char* json,
        u32 length,
        const CompileOptions& options = {DEFAULT_STAGE_WIDTH, DEFAULT_STAGE_HEIGHT}
    );
    const CompNode* scene_nodes() const noexcept;
    const char* items_json() const noexcept;
    u32 items_json_length() const noexcept;
    void configure_audio_tracks(double projectDurationMs) const;
    void reset_merkle() noexcept;
    void apply(
        Position<DefaultSlotMask>& pos,
        runtime::Timeline<DefaultSlotMask>& rt,
        EngineManager& mgr,
        Render& render,
        double stageWidth,
        double stageHeight,
        runtime::RuntimeLoadStatus* outStatus = nullptr
    );
    PatchInfo patch(
        Position<DefaultSlotMask>& pos,
        runtime::Timeline<DefaultSlotMask>& rt,
        EngineManager& mgr,
        Render& render,
        double stageWidth,
        double stageHeight,
        runtime::RuntimeLoadStatus* outStatus = nullptr
    );
    TemplateArena& templates() noexcept;

private:
    struct Impl;
    Impl& ensure_impl() noexcept;
    Impl* impl_ = nullptr;
};

ProjectCompiler& defaultCompiler() noexcept;

// Single-project shell entry points delegating to defaultCompiler()
CompileResult compileProject(
    const char* json,
    u32 length,
    const CompileOptions& options = {DEFAULT_STAGE_WIDTH, DEFAULT_STAGE_HEIGHT}
);
const CompNode* compiledSceneNodes();
const char* compiledItemsJson();
u32 compiledItemsJsonLength();
void configureCompiledAudioTracks(double projectDurationMs);
void resetMerkle() noexcept;
void applyTimeline(double stageWidth, double stageHeight);
PatchInfo patchTimeline(double stageWidth, double stageHeight);
} // namespace stockcut::timeline::project
