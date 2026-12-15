// ============================================================================
// STOCKFISH-STYLE DO_EDIT_MOVE(..., DIRTY) & NNUE_CUT PROJECT BRAIN
// ============================================================================
#pragma once
#include "types.h"
#include "position.h"
#include "art.hpp"
#include "ctx.hpp"
#include "agent.hpp"
#include "ds.h"

namespace stockcut {

constexpr u32   NNUE_PERSPECTIVES      = 2u;
constexpr usize NNUE_USER_INTENT_CAP   = 512;
constexpr usize NNUE_REPORT_JSON_CAP   = 4096;
constexpr usize NNUE_MEMORY_CHUNK_CAP  = 384;
constexpr usize NNUE_FEATURE_DIFF_CAP  = 128;

enum EditMoveType : u8 {
    EDIT_MOVE_NONE          = 0,
    EDIT_MOVE_FULL_SYNC     = 1,
    EDIT_MOVE_ADD_SLOT      = 2,
    EDIT_MOVE_REMOVE_SLOT   = 3,
    EDIT_MOVE_MUTATE_SLOT   = 4,
    EDIT_MOVE_MUTATE_KF     = 5,
    EDIT_MOVE_MUTATE_STYLE  = 6,
    EDIT_MOVE_MUTATE_TIMING = 7
};

enum SlotPropDirtyBits : u32 {
    PROP_DIRTY_NONE      = 0u,
    PROP_DIRTY_TYPE      = 1u << 0,
    PROP_DIRTY_TIMING    = 1u << 1,
    PROP_DIRTY_GEOMETRY  = 1u << 2,
    PROP_DIRTY_ZINDEX    = 1u << 3,
    PROP_DIRTY_RESOURCE  = 1u << 4,
    PROP_DIRTY_ROT_SPIN  = 1u << 5,
    PROP_DIRTY_KEYFRAMES = 1u << 6,
    PROP_DIRTY_TEXT      = 1u << 7,
    PROP_DIRTY_BASS      = 1u << 8,
    PROP_DIRTY_ALL_MASK  = 0x1FFu
};

enum SlotMutationAction : u8 {
    SLOT_ACTION_NONE    = 0,
    SLOT_ACTION_ADDED   = 1,
    SLOT_ACTION_REMOVED = 2,
    SLOT_ACTION_MUTATED = 3
};

// Anonymous 16B edit move:
// [0]=(u64(propMask)<<32)|(u64(type)<<16)|u64(slot) | [1]=valueHash
using EditMove = MultiArray<u64, 2>;
static_assert(sizeof(EditMove) == 16, "EditMove must be 16 bytes");

[[nodiscard]] [[gnu::always_inline]] constexpr EditMove make_edit_move(
    EditMoveType t, u16 s, u32 props, u64 h = 0ULL
) noexcept {
    return {{
        (static_cast<u64>(props) << 32) | (static_cast<u64>(static_cast<u8>(t)) << 16) | static_cast<u64>(s),
        h
    }};
}
[[nodiscard]] [[gnu::always_inline]] constexpr u16          em_slot(const EditMove& m)  noexcept { return static_cast<u16>(m[0] & 0xFFFFu); }
[[nodiscard]] [[gnu::always_inline]] constexpr EditMoveType em_type(const EditMove& m)  noexcept { return static_cast<EditMoveType>((m[0] >> 16) & 0xFFu); }
[[nodiscard]] [[gnu::always_inline]] constexpr u32          em_props(const EditMove& m) noexcept { return static_cast<u32>(m[0] >> 32); }
[[nodiscard]] [[gnu::always_inline]] constexpr u64          em_hash(const EditMove& m)  noexcept { return m[1]; }

// Anonymous 24B slot mutation delta:
// [0]=(u64(changedPropsMask)<<32)|(u64(action)<<24)|(u64(newType&0xFu)<<20)|(u64(oldType&0xFu)<<16)|u64(slot)
// [1]=oldSlotHash | [2]=newSlotHash
using SlotMutation = MultiArray<u64, 3>;
static_assert(sizeof(SlotMutation) == 24, "SlotMutation must be 24 bytes");
static_assert(static_cast<u32>(MEDIA_TYPE_NB) <= 16u, "MediaType must fit in 4-bit packed nibble");

[[nodiscard]] [[gnu::always_inline]] constexpr SlotMutation make_slot_mutation(
    u16 slot, u8 oldType, u8 newType, u8 action, u32 changedPropsMask, u64 oldHash, u64 newHash
) noexcept {
    return {{
        (static_cast<u64>(changedPropsMask) << 32) |
        (static_cast<u64>(action) << 24) |
        (static_cast<u64>(newType & 0xFu) << 20) |
        (static_cast<u64>(oldType & 0xFu) << 16) |
        static_cast<u64>(slot),
        oldHash,
        newHash
    }};
}

// Anonymous 16B compact Stockfish-style incremental slot delta (supports full 65,535 slots):
// [0]=key (64-bit slot digest)
// [1]=(u64(slot)<<48)|(u64(type&0xFu)<<44)|(u64(featureIdx&0x0FFFu)<<32)|u64(subCheck)
using SlotMut = MultiArray<u64, 2>;
static_assert(sizeof(SlotMut) == 16, "SlotMut must fit in 16 bytes");

[[nodiscard]] [[gnu::always_inline]] constexpr SlotMut make_slot_mut(
    u64 key, u32 subCheck, u16 featureIdx, u16 slot, u8 type
) noexcept {
    return {{
        key,
        (static_cast<u64>(slot) << 48) |
        (static_cast<u64>(type & 0xFu) << 44) |
        (static_cast<u64>(featureIdx & 0x0FFFu) << 32) |
        static_cast<u64>(subCheck)
    }};
}
[[nodiscard]] [[gnu::always_inline]] constexpr u64 sm_key(const SlotMut& d)  noexcept { return d[0]; }
[[nodiscard]] [[gnu::always_inline]] constexpr u32 sm_sub(const SlotMut& d)  noexcept { return static_cast<u32>(d[1] & 0xFFFFFFFFu); }
[[nodiscard]] [[gnu::always_inline]] constexpr u16 sm_feat(const SlotMut& d) noexcept { return static_cast<u16>((d[1] >> 32) & 0x0FFFu); }
[[nodiscard]] [[gnu::always_inline]] constexpr u8  sm_type(const SlotMut& d) noexcept { return static_cast<u8>((d[1] >> 44) & 0xFu); }
[[nodiscard]] [[gnu::always_inline]] constexpr u16 sm_slot(const SlotMut& d) noexcept { return static_cast<u16>(d[1] >> 48); }

// STRICT COLD PATH ENFORCEMENT (GEMINI.md Rule 7 & 9)
struct HistDirty {
    Mask<u64[], 4> addedSlotsBB;
    Mask<u64[], 4> removedSlotsBB;
    Mask<u64[], 4> mutatedSlotsBB;
    u32 configDirtyMask = 0;
    ValueList<SlotMutation[], MAX_TIMELINE_SLOTS> mutations;
    ValueList<u32[], NNUE_FEATURE_DIFF_CAP> addedFeatures;
    ValueList<u32[], NNUE_FEATURE_DIFF_CAP> removedFeatures;
    inline void clear() noexcept {
        addedSlotsBB.clear();
        removedSlotsBB.clear();
        mutatedSlotsBB.clear();
        configDirtyMask = 0;
        mutations.clear();
        addedFeatures.clear();
        removedFeatures.clear();
    }
    inline Mask<u64[], 4> all_dirty_bb() const noexcept {
        return Mask<u64[], 4>(addedSlotsBB | removedSlotsBB | mutatedSlotsBB);
    }
};

struct EditInfo {
    Key projectKey = 0ULL;
    u32 editPly = 0;
    EditMove lastMove;          // KHONG CO {}
    HistDirty dirty;       // KHONG CO {}
    float nnueScore = 0.0f;
    float artisticScore = 0.0f;
    EditInfo* previous = nullptr;
};

// Anonymous 20B aesthetic score vector:
// [0]=overall | [1]=rhythmSync | [2]=composition | [3]=temporalPacing | [4]=typography
using ArtScore = MultiArray<float, 5>;
static_assert(sizeof(ArtScore) == 20, "ArtScore must be 20 bytes");

class NnueBrain {
public:
    static constexpr u32 ACCUMULATOR_DIM   = 256;
    static constexpr u32 FEATURE_BUCKETS   = 1024;
    static_assert(FEATURE_BUCKETS <= 4096u, "FEATURE_BUCKETS must fit inside 12-bit SlotMut featureIdx lane");
    static constexpr u32 EDIT_HISTORY_RING = 64;

    NnueBrain() noexcept { init(); }
    static NnueBrain& instance() noexcept;
    void init() noexcept;
    void on_project_loaded(const Position<>& pos) noexcept;
    void on_delta_move(const Position<>& pos) noexcept;
    void invalidate_pending() noexcept { pendingSync_ = PendingSync::None; }
    void set_user_intent(const char* intentUtf8, u32 len) noexcept;

    [[nodiscard]] float nnue_score() const noexcept { ensure_synced(); ensure_lazy_scores(); return currentState_ ? currentState_->nnueScore : 0.0f; }
    [[nodiscard]] float artistic_score() const noexcept { ensure_synced(); ensure_lazy_scores(); return currentState_ ? currentState_->artisticScore : 0.0f; }
    [[nodiscard]] u32 edit_ply() const noexcept { ensure_synced(); return currentState_ ? currentState_->editPly : 0; }
    [[nodiscard]] Key project_key() const noexcept { ensure_synced(); return currentState_ ? currentState_->projectKey : 0ULL; }
    [[nodiscard]] Mask<u64[], 4> last_dirty_bb() const noexcept { ensure_synced(); return currentState_ ? currentState_->dirty.all_dirty_bb() : Mask<u64[], 4>{}; }
    [[nodiscard]] u32 last_mutation_count() const noexcept { ensure_synced(); return currentState_ ? static_cast<u32>(currentState_->dirty.mutations.size()) : 0u; }
    [[nodiscard]] bool is_lazy_scores_dirty() const noexcept { return scoresDirty_ || has_pending_sync(); }
    [[nodiscard]] bool is_lazy_report_dirty() const noexcept { return reportDirty_ || has_pending_sync(); }
    [[nodiscard]] const char* report_json_ptr() const noexcept { ensure_synced(); ensure_lazy_report(); return reportJson_.data(); }
    [[nodiscard]] u32 report_json_length() const noexcept { ensure_synced(); ensure_lazy_report(); return reportJsonLen_; }
    [[nodiscard]] const ArtScore& aesthetic_breakdown() const noexcept { ensure_synced(); ensure_lazy_scores(); return lastBreakdown_; }
    bitctx::ContextMemory& context_memory() noexcept { return memory_; }
    bitagent::VideoAgentPlan& agent_plan() noexcept { return agentPlan_; }
    EditInfo* alloc_edit_state() noexcept;

private:
    void ensure_synced() const noexcept;

    template <bool InitialLoad>
    void sync_project_state(const Position<>& pos) noexcept;

    [[nodiscard]] Key compose_project_key(const Position<>& pos) const noexcept;
    void update_accumulator_incremental(const HistDirty& dirty) noexcept;
    [[nodiscard]] float evaluate_accumulator() const noexcept;
    void ensure_lazy_scores() const noexcept;
    void ensure_lazy_report() const noexcept;

    // Anonymous 14B artistic inventory counters:
    // [0]=totalItems | [1]=videoImage | [2]=text | [3]=audio | [4]=effect | [5]=keyframed | [6]=bassReactive
    using ArtCounts = MultiArray<u16, 7>;
    static_assert(sizeof(ArtCounts) == 14, "ArtCounts must be 14 bytes");

    [[nodiscard]] bool has_pending_sync() const noexcept {
        return pendingSync_ != PendingSync::None && pendingResetEpoch_ == timeline_position_reset_epoch();
    }

    enum class PendingSync : u8 { None = 0u, Delta = 1u, FullLoad = 2u };

    bool initialized_ = false;
    mutable bool scoresDirty_ = false;
    mutable bool reportDirty_ = false;
    mutable PendingSync pendingSync_ = PendingSync::None;
    mutable u32 pendingResetEpoch_ = 0u;
    alignas(64) MultiArray<i16, NNUE_PERSPECTIVES, ACCUMULATOR_DIM> accumulator_;
    alignas(64) MultiArray<i16, NNUE_PERSPECTIVES, ACCUMULATOR_DIM> outputWeights_;
    MultiArray<EditInfo, EDIT_HISTORY_RING> stateRing_;
    MultiArray<SlotMut[], MAX_TIMELINE_SLOTS> committedDeltas_;
    Mask<u64[], 4> committedOccBB_;
    TimePoint committedDurationMs_ = 0;
    float committedStageW_ = DEFAULT_STAGE_WIDTH_F32;
    float committedStageH_ = DEFAULT_STAGE_HEIGHT_F32;
    u32 stateCursor_ = 0;
    mutable EditInfo* currentState_ = nullptr;
    ArtCounts cachedArtCounts_; // KHONG CO {}
    mutable bitart::ArtisticIntelligence artistic_; // KHONG CO {}
    mutable ArtScore lastBreakdown_;      // KHONG CO {}
    mutable bitctx::ContextMemory memory_;          // KHONG CO {}
    bitagent::VideoAgentPlan agentPlan_;            // KHONG CO {}
    MultiArray<char, NNUE_USER_INTENT_CAP> userIntent_;
    mutable MultiArray<char, NNUE_REPORT_JSON_CAP> reportJson_;
    mutable u32 reportJsonLen_ = 0;
};

} // namespace stockcut
