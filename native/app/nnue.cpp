// ============================================================================
// STOCKFISH-STYLE DO_EDIT_MOVE(..., DIRTY) & NNUE_CUT PROJECT BRAIN
// ============================================================================
#include "nnue.h"
#include "hash.h"
#include "parse.h"
#include "audio/script.h"
#include "effect/arena.h"
#include <cstdio>
#include <cstring>

namespace stockcut {
namespace {

constexpr i16   NNUE_ACCUM_BIAS      = 32;
constexpr i32   NNUE_CRELU_MAX       = 127;
constexpr float NNUE_SCORE_BASE      = 50.0f;
constexpr float NNUE_SCORE_INV_SCALE = 1.0f / 512.0f;
constexpr float NNUE_BLEND_ACCUM     = 0.55f;
constexpr float NNUE_BLEND_ARTISTIC  = 0.45f;
constexpr float DELTA_STAGE_EPS      = 0.5f;

inline u64 qf(float v) noexcept {
    return static_cast<u64>(static_cast<i64>(__builtin_llround(static_cast<double>(v) * 16.0)));
}

inline i16 feature_weight(u32 perspective, u32 featureIdx, u32 dim) noexcept {
    u64 seed = (static_cast<u64>(perspective + 1u) * HASH_GOLDEN_64) ^
               (static_cast<u64>(featureIdx + 1u) * SPLITMIX_MUL1) ^
               (static_cast<u64>(dim + 1u) * SPLITMIX_MUL2);
    seed ^= seed >> 33;
    seed *= MURMUR64_MUL1;
    seed ^= seed >> 33;
    return static_cast<i16>(static_cast<i32>(seed & 0x7Fu) - 60);
}

template <i32 Sign>
inline void apply_feature_delta(
    MultiArray<i16, NNUE_PERSPECTIVES, NnueBrain::ACCUMULATOR_DIM>& accum,
    u32 featureIdx
) noexcept {
    for (u32 p = 0; p < NNUE_PERSPECTIVES; ++p) {
        i16* row = accum[p].data();
        for (u32 d = 0; d < NnueBrain::ACCUMULATOR_DIM; ++d) {
            row[d] = static_cast<i16>(row[d] + Sign * feature_weight(p, featureIdx, d));
        }
    }
}

[[nodiscard]] inline SlotMut make_slot_delta(const Position<>& pos, u32 slot) noexcept {
    const TimelineItem& it = pos.item(slot);
    if (it.type == MediaType::None) {
        return make_slot_mut(0ULL, 0u, 0u, static_cast<u16>(slot), 0u);
    }
    u64 key = 0ULL;
    u32 subCheck = 0u;
    pos.compute_slot_commit_digest(slot, key, subCheck);
    const u16 feat = static_cast<u16>(
        (key ^ (static_cast<u64>(slot) * (ZOBRIST_MUL_A >> 32))) &
        (NnueBrain::FEATURE_BUCKETS - 1u));
    return make_slot_mut(key, subCheck, feat, static_cast<u16>(slot), static_cast<u8>(it.type));
}

} // namespace

NnueBrain& NnueBrain::instance() noexcept {
    static NnueBrain brain;
    return brain;
}

void NnueBrain::init() noexcept {
    if (initialized_) return;
    initialized_ = true;
    scoresDirty_ = false;
    reportDirty_ = false;
    pendingSync_ = PendingSync::None;
    pendingResetEpoch_ = 0u;
    committedDeltas_.ensure_zeroed(MAX_TIMELINE_SLOTS);
    committedDeltas_.fill(SlotMut{});
    cachedArtCounts_ = ArtCounts{};
    lastBreakdown_ = ArtScore{};
    artistic_.reset_preferences();
    artistic_.set_intent("cinematic dynamic rhythmic typography");
    memory_.clear();
    memory_.set_scope(1ULL, 1ULL);
    agentPlan_.clear();
    for (u32 p = 0; p < NNUE_PERSPECTIVES; ++p) {
        for (u32 d = 0; d < ACCUMULATOR_DIM; ++d) {
            outputWeights_[p][d] = static_cast<i16>((p == 0 ? 18 : 14) + static_cast<i32>((d * 7u) % 13u) - 6);
        }
    }
    copy_cstr_bounded(userIntent_.data(), NNUE_USER_INTENT_CAP, "StockCut Autonomous C++ Timeline & Artistic Sync");
    reportJson_[0] = '\0';
    reportJsonLen_ = 0u;
}

EditInfo* NnueBrain::alloc_edit_state() noexcept {
    EditInfo& st = stateRing_[stateCursor_ & (EDIT_HISTORY_RING - 1u)];
    ++stateCursor_;
    st.projectKey = 0ULL;
    st.editPly = 0u;
    st.lastMove = EditMove{};
    st.dirty.clear();
    st.nnueScore = 0.0f;
    st.artisticScore = 0.0f;
    st.previous = nullptr;
    return &st;
}

Key NnueBrain::compose_project_key(const Position<>& pos) const noexcept {
    u64 pKey = hash_mix64(static_cast<u64>(pos.duration()), (qf(pos.stage_w()) << 32) ^ qf(pos.stage_h()));
    committedOccBB_.for_each_active([&](u32 s) {
        pKey = hash_mix64(pKey, sm_key(committedDeltas_[s]) ^ (static_cast<u64>(s + 1u) * HASH_GOLDEN_64));
    });
    return pKey ? pKey : 1ULL;
}

void NnueBrain::update_accumulator_incremental(const HistDirty& dirty) noexcept {
    for (const u32* f = dirty.removedFeatures.begin(), *const e = dirty.removedFeatures.end(); f < e; ++f) {
        apply_feature_delta<-1>(accumulator_, *f);
    }
    for (const u32* f = dirty.addedFeatures.begin(), *const e = dirty.addedFeatures.end(); f < e; ++f) {
        apply_feature_delta<+1>(accumulator_, *f);
    }
}

float NnueBrain::evaluate_accumulator() const noexcept {
    i32 sum = 0;
    for (u32 p = 0; p < NNUE_PERSPECTIVES; ++p) {
        for (u32 d = 0; d < ACCUMULATOR_DIM; ++d) {
            const i32 crelu = clamp(static_cast<i32>(accumulator_[p][d]), 0, NNUE_CRELU_MAX);
            sum += crelu * static_cast<i32>(outputWeights_[p][d]);
        }
    }
    return clamp(NNUE_SCORE_BASE + static_cast<float>(sum) * NNUE_SCORE_INV_SCALE, 0.0f, 100.0f);
}

void NnueBrain::ensure_lazy_scores() const noexcept {
    if (!scoresDirty_ || !currentState_) return;
    scoresDirty_ = false;

    bitart::ArtisticIntelligence::Features f; // KHONG CO {}
    const ArtCounts& c = cachedArtCounts_; // [0]=total,[1]=vidImg,[2]=text,[3]=audio,[4]=fx,[5]=kf,[6]=bass
    const float itemNorm = clamp(static_cast<float>(c[0]) / 16.0f, 0.1f, 1.0f);

    f[0]  = 0.55f;
    f[1]  = 0.72f;
    f[2]  = 0.56f;
    f[3]  = 0.52f;
    f[4]  = 0.76f;
    f[5]  = 0.45f;
    f[6]  = clamp(0.68f + 0.20f * itemNorm, 0.0f, 1.0f);
    f[7]  = (c[1] > 0) ? 0.82f : 0.72f;
    f[8]  = 0.62f;
    f[9]  = 0.18f;
    f[10] = 0.42f;
    f[11] = c[5] > 0 ? 0.86f : 0.72f;
    f[12] = c[4] > 0 ? 0.80f : 0.55f;
    f[13] = 0.58f;
    f[14] = c[6] > 0 ? 0.90f : 0.68f;
    f[15] = c[3] > 0 ? 0.78f : 0.52f;
    f[16] = 0.64f;
    f[17] = c[4] > 0 ? 0.48f : 0.22f;
    f[18] = 0.86f;
    f[19] = c[2] > 0 ? 0.92f : 0.80f;
    f[20] = 0.85f;
    f[21] = 0.68f;
    f[22] = 0.46f;
    f[23] = 0.90f;

    const float overall = artistic_.score(f);
    artistic_.set_candidate(0, edit_ply() + 1u, f.data(), bitart::kFeatureDims);
    lastBreakdown_ = ArtScore{{
        overall * 100.0f,
        (0.5f * f[14] + 0.5f * f[15]) * 100.0f,
        (0.5f * f[6] + 0.5f * f[7]) * 100.0f,
        (0.5f * f[11] + 0.5f * f[18]) * 100.0f,
        f[19] * 100.0f
    }};

    currentState_->artisticScore = lastBreakdown_[0];
    currentState_->nnueScore = NNUE_BLEND_ACCUM * evaluate_accumulator() + NNUE_BLEND_ARTISTIC * currentState_->artisticScore;
}

void NnueBrain::ensure_lazy_report() const noexcept {
    if (!reportDirty_) return;
    reportDirty_ = false;
    if (!currentState_) {
        reportJson_[0] = '\0';
        reportJsonLen_ = 0u;
        return;
    }
    ensure_lazy_scores();

    const HistDirty& d = currentState_->dirty;
    MultiArray<char, NNUE_MEMORY_CHUNK_CAP> chunkBuf; // KHONG CO {}
    const int n = std::snprintf(
        chunkBuf.data(), NNUE_MEMORY_CHUNK_CAP,
        "do_edit_move ply=%u type=%u slot=%u dirtyBB=0x%llx added=%u removed=%u mutated=%u score=%.1f intent=%s",
        currentState_->editPly,
        static_cast<u32>(em_type(currentState_->lastMove)),
        static_cast<u32>(em_slot(currentState_->lastMove)),
        d.all_dirty_bb().word(0),
        d.addedSlotsBB.popcount(),
        d.removedSlotsBB.popcount(),
        d.mutatedSlotsBB.popcount(),
        currentState_->nnueScore,
        userIntent_.data());
    if (n > 0) {
        memory_.add(chunkBuf.data(), static_cast<usize>(n), 1, 200, currentState_->editPly);
    }

    const int written = std::snprintf(
        reportJson_.data(), NNUE_REPORT_JSON_CAP,
        "{\"projectKey\":\"0x%016llx\",\"editPly\":%u,\"nnueScore\":%.2f,\"artisticScore\":%.2f,"
        "\"rhythmSync\":%.2f,\"composition\":%.2f,\"pacing\":%.2f,\"typography\":%.2f,"
        "\"dirtyMask\":\"0x%016llx\",\"addedSlots\":%u,\"removedSlots\":%u,\"mutatedSlots\":%u,"
        "\"memoryEntries\":%u,\"durationMs\":%lld}",
        static_cast<u64>(currentState_->projectKey),
        currentState_->editPly,
        currentState_->nnueScore,
        currentState_->artisticScore,
        lastBreakdown_[1],
        lastBreakdown_[2],
        lastBreakdown_[3],
        lastBreakdown_[4],
        d.all_dirty_bb().word(0),
        d.addedSlotsBB.popcount(),
        d.removedSlotsBB.popcount(),
        d.mutatedSlotsBB.popcount(),
        static_cast<u32>(memory_.size()),
        static_cast<i64>(committedDurationMs_));
    reportJsonLen_ = (written > 0 && static_cast<usize>(written) < NNUE_REPORT_JSON_CAP)
                         ? static_cast<u32>(written)
                         : 0u;
}

template <bool InitialLoad>
void NnueBrain::sync_project_state(const Position<>& pos) noexcept {
    init();
    if (committedDeltas_.capacity() < pos.capacity_slots()) [[unlikely]] {
        committedDeltas_.ensure_zeroed(pos.capacity_slots());
    }
    EditInfo* st = alloc_edit_state();

    const DefaultSlotMask& newOcc = pos.populated_slots();
    if constexpr (InitialLoad) {
        st->previous = nullptr;
        st->editPly = 1;
        committedDeltas_.fill(SlotMut{});
        accumulator_.fill(NNUE_ACCUM_BIAS);
        committedOccBB_ = newOcc;
        st->dirty.addedSlotsBB = newOcc;

        newOcc.for_each_active([&](u32 s) {
            const SlotMut d = make_slot_delta(pos, s);
            committedDeltas_[s] = d;
            apply_feature_delta<+1>(accumulator_, sm_feat(d));
        });
        st->lastMove = make_edit_move(EDIT_MOVE_FULL_SYNC, 0, PROP_DIRTY_ALL_MASK, 0ULL);
    } else {
        st->previous = currentState_;
        st->editPly = currentState_ ? (currentState_->editPly + 1u) : 1u;

        st->dirty.configDirtyMask =
            static_cast<u32>(committedDurationMs_ != pos.duration()) |
            (static_cast<u32>(abs_val(committedStageW_ - pos.stage_w()) > DELTA_STAGE_EPS ||
                              abs_val(committedStageH_ - pos.stage_h()) > DELTA_STAGE_EPS) << 1);

        u16 primarySlot = 0;
        EditMoveType primaryType = EDIT_MOVE_NONE;
        u32 combinedProps = 0;
        u64 combinedHash = 0ULL;

        st->dirty.addedSlotsBB = newOcc - committedOccBB_;
        st->dirty.addedSlotsBB.for_each_active([&](u32 s) {
            const SlotMut d = make_slot_delta(pos, s);
            committedDeltas_[s] = d;
            st->dirty.mutations.push_back(make_slot_mutation(
                static_cast<u16>(s), 0, sm_type(d), SLOT_ACTION_ADDED, PROP_DIRTY_ALL_MASK, 0ULL, sm_key(d)));
            st->dirty.addedFeatures.push_back(sm_feat(d));
            if (primaryType == EDIT_MOVE_NONE) {
                primarySlot = static_cast<u16>(s);
                primaryType = EDIT_MOVE_ADD_SLOT;
            }
            combinedProps |= PROP_DIRTY_ALL_MASK;
            combinedHash = hash_mix64(combinedHash, sm_key(d));
        });

        st->dirty.removedSlotsBB = committedOccBB_ - newOcc;
        st->dirty.removedSlotsBB.for_each_active([&](u32 s) {
            const SlotMut oldD = committedDeltas_[s];
            committedDeltas_[s] = make_slot_mut(0ULL, 0u, 0u, static_cast<u16>(s), 0u);
            st->dirty.mutations.push_back(make_slot_mutation(
                static_cast<u16>(s), sm_type(oldD), 0, SLOT_ACTION_REMOVED, PROP_DIRTY_ALL_MASK, sm_key(oldD), 0ULL));
            st->dirty.removedFeatures.push_back(sm_feat(oldD));
            if (primaryType == EDIT_MOVE_NONE) {
                primarySlot = static_cast<u16>(s);
                primaryType = EDIT_MOVE_REMOVE_SLOT;
            }
            combinedProps |= PROP_DIRTY_ALL_MASK;
            combinedHash = hash_mix64(combinedHash, sm_key(oldD));
        });

        (committedOccBB_ & newOcc).for_each_active([&](u32 s) {
            const SlotMut oldD = committedDeltas_[s];
            const SlotMut newD = make_slot_delta(pos, s);
            if (sm_key(oldD) == sm_key(newD)) return;

            const u32 subDiff = sm_sub(oldD) ^ sm_sub(newD);
            u32 propMask =
                (-static_cast<u32>(sm_type(oldD) != sm_type(newD)) & PROP_DIRTY_TYPE) |
                (-static_cast<u32>((subDiff & 0x000000FFu) != 0u) & PROP_DIRTY_TIMING) |
                (-static_cast<u32>((subDiff & 0x0000FF00u) != 0u) & PROP_DIRTY_KEYFRAMES) |
                (-static_cast<u32>((subDiff & 0x00FF0000u) != 0u) & (PROP_DIRTY_GEOMETRY | PROP_DIRTY_ROT_SPIN | PROP_DIRTY_ZINDEX)) |
                (-static_cast<u32>((subDiff & 0xFF000000u) != 0u) & (PROP_DIRTY_TEXT | PROP_DIRTY_BASS | PROP_DIRTY_RESOURCE));
            propMask |= (-static_cast<u32>(propMask == PROP_DIRTY_NONE) & PROP_DIRTY_TEXT);

            committedDeltas_[s] = newD;
            st->dirty.mutatedSlotsBB.set_bit(s);
            st->dirty.mutations.push_back(make_slot_mutation(
                static_cast<u16>(s), sm_type(oldD), sm_type(newD), SLOT_ACTION_MUTATED, propMask, sm_key(oldD), sm_key(newD)));
            st->dirty.removedFeatures.push_back(sm_feat(oldD));
            st->dirty.addedFeatures.push_back(sm_feat(newD));

            if (primaryType == EDIT_MOVE_NONE) {
                primarySlot = static_cast<u16>(s);
                if (propMask & PROP_DIRTY_KEYFRAMES) primaryType = EDIT_MOVE_MUTATE_KF;
                else if (propMask & PROP_DIRTY_TIMING) primaryType = EDIT_MOVE_MUTATE_TIMING;
                else if (propMask & PROP_DIRTY_TEXT) primaryType = EDIT_MOVE_MUTATE_STYLE;
                else primaryType = EDIT_MOVE_MUTATE_SLOT;
            }
            combinedProps |= propMask;
            combinedHash = hash_mix64(combinedHash, sm_key(newD));
        });

        if (primaryType == EDIT_MOVE_NONE && st->dirty.configDirtyMask != 0u) {
            primaryType = EDIT_MOVE_FULL_SYNC;
        }
        committedOccBB_ = newOcc;
        update_accumulator_incremental(st->dirty);
        st->lastMove = make_edit_move(primaryType, primarySlot, combinedProps, combinedHash);
    }

    committedDurationMs_ = pos.duration();
    committedStageW_ = pos.stage_w();
    committedStageH_ = pos.stage_h();

    // Capture lightweight scalar counts for Lazy Artistic/Report evaluation (0 pointers, 0 snprintf in edit hot path)
    u16 bassReactiveCount = 0;
    pos.populated_slots().for_each_active([&](u32 s) {
        bassReactiveCount += static_cast<u16>(pos.get_bass_params(s).isBassActive != 0);
    });
    const auto& script = pos.music_script();
    if (script.totalSamples > 0) bassReactiveCount |= 1u;

    cachedArtCounts_ = ArtCounts{{
        static_cast<u16>(pos.populated_slots().popcount()),
        static_cast<u16>((pos.by_type_bb<MediaType::Video>() | pos.by_type_bb<MediaType::Image>()).popcount()),
        static_cast<u16>(pos.by_type_bb<MediaType::Text>().popcount()),
        static_cast<u16>(pos.by_type_bb<MediaType::Audio>().popcount()),
        static_cast<u16>(pos.fx_arena().instanceCount),
        static_cast<u16>(pos.by_dynamic_axis_bb<DynamicAxis::Keyframe>().popcount()),
        bassReactiveCount
    }};

    st->projectKey = compose_project_key(pos);
    currentState_ = st;
    scoresDirty_ = true;
    reportDirty_ = true;
}

void NnueBrain::ensure_synced() const noexcept {
    if (pendingSync_ == PendingSync::None) return;
    const PendingSync mode = pendingSync_;
    const u32 epoch = pendingResetEpoch_;
    pendingSync_ = PendingSync::None;
    if (epoch != timeline_position_reset_epoch()) return;
    const Position<>& pos = timeline_position();
    auto* self = const_cast<NnueBrain*>(this);
    if (mode == PendingSync::FullLoad) self->sync_project_state<true>(pos);
    else self->sync_project_state<false>(pos);
}

void NnueBrain::on_project_loaded(const Position<>& pos) noexcept {
    if (&pos == &timeline_position()) {
        pendingSync_ = PendingSync::FullLoad;
        pendingResetEpoch_ = timeline_position_reset_epoch();
    } else {
        pendingSync_ = PendingSync::None;
        sync_project_state<true>(pos);
    }
}

void NnueBrain::on_delta_move(const Position<>& pos) noexcept {
    if (&pos == &timeline_position()) {
        const u32 curEpoch = timeline_position_reset_epoch();
        if (pendingSync_ != PendingSync::FullLoad || pendingResetEpoch_ != curEpoch) {
            pendingSync_ = PendingSync::Delta;
            pendingResetEpoch_ = curEpoch;
        }
    } else {
        pendingSync_ = PendingSync::None;
        sync_project_state<false>(pos);
    }
}

void NnueBrain::set_user_intent(const char* intentUtf8, u32 len) noexcept {
    if (!intentUtf8 || len == 0) return;
    const u32 copyLen = len < (NNUE_USER_INTENT_CAP - 1) ? len : static_cast<u32>(NNUE_USER_INTENT_CAP - 1);
    std::memcpy(userIntent_.data(), intentUtf8, copyLen);
    userIntent_[copyLen] = '\0';
    artistic_.set_intent(StringSpan{userIntent_.data(), copyLen});
}

// ============================================================================
// WASM C-ABI EXPORTS FOR NNUE_CUT & AGENT BRAIN
// ============================================================================
WASM_EXPORT(wasm_nnue_cut_get_score) float wasm_nnue_cut_get_score() {
    return NnueBrain::instance().nnue_score();
}
WASM_EXPORT(wasm_nnue_cut_get_artistic_score) float wasm_nnue_cut_get_artistic_score() {
    return NnueBrain::instance().artistic_score();
}
WASM_EXPORT(wasm_nnue_cut_get_edit_ply) u32 wasm_nnue_cut_get_edit_ply() {
    return NnueBrain::instance().edit_ply();
}
WASM_EXPORT(wasm_nnue_cut_get_mutation_count) u32 wasm_nnue_cut_get_mutation_count() {
    return NnueBrain::instance().last_mutation_count();
}
WASM_EXPORT(wasm_nnue_cut_get_dirty_mask_low) u32 wasm_nnue_cut_get_dirty_mask_low() {
    return static_cast<u32>(NnueBrain::instance().last_dirty_bb().word(0));
}
WASM_EXPORT(wasm_nnue_cut_get_dirty_mask_high) u32 wasm_nnue_cut_get_dirty_mask_high() {
    return static_cast<u32>(NnueBrain::instance().last_dirty_bb().word(0) >> 32);
}
WASM_EXPORT(wasm_nnue_cut_get_report_json_ptr) u32 wasm_nnue_cut_get_report_json_ptr() {
    return static_cast<u32>(reinterpret_cast<usize>(NnueBrain::instance().report_json_ptr()));
}
WASM_EXPORT(wasm_nnue_cut_get_report_json_length) u32 wasm_nnue_cut_get_report_json_length() {
    return NnueBrain::instance().report_json_length();
}
WASM_EXPORT(wasm_nnue_cut_set_intent) void wasm_nnue_cut_set_intent(const char* ptr, u32 len) {
    NnueBrain::instance().set_user_intent(ptr, len);
}

} // namespace stockcut
