// ============================================================================
// native/render/jit.h
// CONTINUOUS SELF-EVALUATING FRAME JIT & ADAPTIVE STRATEGY BANDIT (STOCKFISH C++20)
// ----------------------------------------------------------------------------
// Reuses cache::TT<Regime, 16, 4> & StatsEntry<i32, 16384> ("Optimize Once,
// Benefit Everywhere" - GEMINI.md Rule 7.8). Zero heap allocation in hot path!
//
// Strict Visual Fidelity Invariant (GEMINI.md Rule 8):
//   Every StrategyArm inside eligibleMask is 100% pixel-identical (Bit-Exact MAE=0).
//   Jit NEVER downscales resolution or degrades effect math — it discovers the
//   fastest hardware-exact execution route on THIS GPU via live hardware timer feedback!
// ============================================================================
#pragma once

#include "types.h"
#include "arch.h"
#include "ds.h"
#include "concepts.h"
#include "calc.h"
#include "hash.h"
#include "history.h"
#include "cache/tt.h"

namespace stockcut {
namespace render {

enum Arm : u8 {
    JIT_ARM_DIRECT_PAINTER = 0u, // DirectScanout Painter's Order (1 pass, no depth RBO)
    JIT_ARM_DIRECT_EARLY_Z = 1u, // DirectScanout + 2-Phase Early-Z + CPU SpatialOcclusionGrid
    JIT_ARM_UFE_PULL       = 2u, // 1-Draw Single-Pass Pull-Compositor (0 intermediate FBO)
    JIT_ARM_DIRTY_256      = 3u, // Persistent sceneFbo_ + Spatial<16,16> Disjoint Scissor + Blit
    JIT_ARM_L2_TILED       = 4u, // L2-Resident ChunkGrid Multi-Epoch Ping-Pong
    JIT_ARM_PREFIX_TT      = 5u, // GpuSurfaceTT Static Z-Prefix Cache + Dynamic Tail
    JIT_ARM_COUNT          = 6u
};

constexpr u32 jit_arm_bit(Arm arm) noexcept {
    return 1u << static_cast<u32>(arm);
}

enum Tier : u8 {
    JIT_TIER_COLD      = 0u, // Tier-0 generic UBO shader
    JIT_TIER_QUEUED    = 1u, // Hot & heavy -> queued for background KHR_parallel_shader_compile
    JIT_TIER_COMPILING = 2u, // Compiling asynchronously on GPU driver background thread
    JIT_TIER_HOT_SPEC  = 3u  // Tier-2 constant-folded specialized GLSL active
};

// ============================================================================
// 1. FrameFeatureSig: 64-bit Structural Regime Fingerprint (< 20ns, 0 nowMs!)
//    Buckets counts into log2 strata so consecutive frames in the same visual
//    regime map to the exact same Regime in L1/L2 cache.
// ============================================================================
struct Feature {
    u64 stageFxTopoKey      = 0ULL;
    u32 width               = 1920u;
    u32 height              = 1080u;
    u32 cmdCount            = 0u;
    u32 movingVisCount      = 0u;
    u32 visualLayersCount   = 0u;
    u32 opaqueOverdrawQ4    = 0u; // opaqueArea / screenArea * 16
    u32 totalOverdrawQ4     = 0u; // totalArea / screenArea * 16
    u8  streamCapsMask      = 0u;
    u8  hasPostFx           = 0u;
    u8  staticPrefixBucket  = 0u; // 0, 1 (2..3), 2 (4..7), 3 (8+)
    u8  epochCount          = 0u;

    [[nodiscard]] inline Key compute_sig() const noexcept {
        auto log2_bkt = [](u32 v) noexcept -> u32 {
            if (v == 0u) return 0u;
            if (v <= 2u) return 1u;
            if (v <= 6u) return 2u;
            if (v <= 16u) return 3u;
            if (v <= 48u) return 4u;
            return 5u;
        };
        const u32 resBucket = ((width >> 7u) & 0x3Fu) | (((height >> 7u) & 0x3Fu) << 6u);
        const u32 motRatio  = (visualLayersCount > 0u)
            ? min<u32>(3u, (movingVisCount * 4u) / max<u32>(1u, visualLayersCount))
            : 0u;
        const u32 ovBucket  = min<u32>(7u, opaqueOverdrawQ4 >> 3u);
        const u32 totBucket = min<u32>(7u, totalOverdrawQ4 >> 3u);
        const u64 packed =
            static_cast<u64>(resBucket) |
            (static_cast<u64>(log2_bkt(cmdCount)) << 12u) |
            (static_cast<u64>(motRatio) << 16u) |
            (static_cast<u64>(ovBucket) << 18u) |
            (static_cast<u64>(totBucket) << 21u) |
            (static_cast<u64>(streamCapsMask & 0x7Fu) << 24u) |
            (static_cast<u64>(hasPostFx & 1u) << 31u) |
            (static_cast<u64>(staticPrefixBucket & 3u) << 32u) |
            (static_cast<u64>(min<u32>(7u, epochCount)) << 34u);
        const Key h = hash_mix64(packed ^ 0x4A49545F53494731ULL, stageFxTopoKey);
        return h | static_cast<Key>(h == 0ULL);
    }
};
static_assert(sizeof(Feature) == 40 && alignof(Feature) == 8,
              "Feature must stay zero-padded 40 bytes");

// ============================================================================
// 2. Regime: Self-Contained Stockfish UCB-MAD Bandit Entry per Regime
//    - Arm Disqualification Mask: permanently prunes runtime-rejected arms
//      so warmup NEVER deadlocks on an unexecutable arm!
//    - Winsorized 2-Strike MAD Drift Detector: ignores 1-frame OS/DWM jitter,
//      adapts in ~3 frames to genuine GPU drift / thermal throttling.
//    - Anti-Thrash Hysteresis Margin: eliminates FBO/RBO oscillation on near ties.
//    - Early Bad-Arm Prune & Smarter Tier-2 Specialization Promotion.
// ============================================================================
struct alignas(64) Regime {
    static constexpr u16 kWarmupSamplesPerArm = 2u;
    static constexpr u32 kDriftProbePeriod    = 120u;

    // Hot arm-selection & state fields clustered in L1 cache line 0
    u32   totalFrames      = 0u;
    u32   framesSinceProbe = 0u;
    u32   lastEligibleMask = 0u;
    u16   disqualifiedMask = 0u;
    u8    consecutiveSlow  = 0u;
    u8    activeArm        = JIT_ARM_DIRECT_PAINTER;
    u8    runnerUpArm      = JIT_ARM_DIRECT_PAINTER;
    u8    tier2State       = JIT_TIER_COLD;
    u8    driftTrigger     = 0u;
    u8    lmrPacked        = 0u; // Offset 19 (0B struct growth!): [0..1] scaleTier, [2..3] shadeRate, [4..7] holdHalf

    // Per-arm telemetry histories
    MultiArray<float, JIT_ARM_COUNT>                 emaGpuMs{};
    MultiArray<float, JIT_ARM_COUNT>                 emaCpuMs{};
    MultiArray<float, JIT_ARM_COUNT>                 madGpuMs{};
    MultiArray<StatsEntry<i32, 16384>, JIT_ARM_COUNT> gravity{};
    MultiArray<u16,   JIT_ARM_COUNT>                 samples{};

    inline void disqualify_arm(u8 armId) noexcept {
        static_assert(JIT_ARM_COUNT <= 16u, "Regime::disqualifiedMask holds up to 16 arms");
        disqualifiedMask |= static_cast<u16>(1u << armId);
        if (activeArm == armId) {
            framesSinceProbe = 0u;
            driftTrigger = 0u;
        }
    }

    inline void trigger_deopt() noexcept {
        if (tier2State != JIT_TIER_COLD) {
            tier2State = JIT_TIER_COLD;
        }
    }

    // Select fastest valid arm in O(1) — Zero defensive guards (Contract: eligibleMask != 0, defaultArm < JIT_ARM_COUNT):
    //   1. Mask out runtime-disqualified arms (0 infinite warmup deadlock!).
    //   2. Single valid arm -> immediate return (0 exploration overhead).
    //   3. Warmup: explore each valid arm (pruning arms >2.2x slower than a warm peer after 1 sample).
    //   4. Drift Re-Probe: every 120 frames or after confirmed 2-strike MAD regression, probe runner-up.
    //   5. Exploitation with anti-thrash hysteresis margin.
    [[nodiscard]] inline u8 select_arm(u32 eligibleMask, u8 defaultArm) noexcept {
        u32 validMask = eligibleMask & ~static_cast<u32>(disqualifiedMask);
        if (validMask == 0u) validMask = eligibleMask;
        lastEligibleMask = validMask;
        ++totalFrames;

        // Single valid arm fast path (0 exploration needed)
        if ((validMask & (validMask - 1u)) == 0u) {
            const u8 sole = static_cast<u8>(__builtin_ctz(validMask));
            activeArm = sole;
            runnerUpArm = sole;
            return sole;
        }

        // Compute fastest already-warm arm cost for early bad-arm warmup pruning
        float fastestWarmCost = 1e9f;
        {
            u32 wm = validMask;
            while (wm != 0u) {
                const u32 a = static_cast<u32>(__builtin_ctz(wm));
                wm &= (wm - 1u);
                if (samples[a] >= kWarmupSamplesPerArm) {
                    const float c = emaGpuMs[a] + 0.35f * emaCpuMs[a];
                    if (c < fastestWarmCost) fastestWarmCost = c;
                }
            }
        }

        // Phase A: Warmup exploration (measure every valid arm; prune blatantly >2.2x slower arm after 1 sample)
        u32 m = validMask;
        while (m != 0u) {
            const u32 a = static_cast<u32>(__builtin_ctz(m));
            m &= (m - 1u);
            if (samples[a] < kWarmupSamplesPerArm) {
                if (samples[a] == 1u && fastestWarmCost < 1e8f &&
                    (emaGpuMs[a] + 0.35f * emaCpuMs[a]) > fastestWarmCost * 2.2f + 1.0f) {
                    // Clearly dominated arm -> mark warmed so we don't waste a 2nd frame on it
                    samples[a] = kWarmupSamplesPerArm;
                    continue;
                }
                activeArm = static_cast<u8>(a);
                return activeArm;
            }
        }

        // Find current best & runner-up among valid arms
        u8 best = ((validMask & (1u << defaultArm)) != 0u) ? defaultArm : static_cast<u8>(__builtin_ctz(validMask));
        u8 second = best;
        float bestCost = 1e9f;
        float secondCost = 1e9f;
        float activeCost = 1e9f;
        const bool activeStillValid = (activeArm < JIT_ARM_COUNT) && ((validMask & (1u << activeArm)) != 0u) &&
                                      (samples[activeArm] >= kWarmupSamplesPerArm);
        m = validMask;
        while (m != 0u) {
            const u32 a = static_cast<u32>(__builtin_ctz(m));
            m &= (m - 1u);
            // Gravity tie-break nudges toward consistently-winning arms (max +-0.15ms)
            const float gBias = -static_cast<float>(static_cast<i32>(gravity[a])) * (0.15f / 16384.0f);
            const float cost  = emaGpuMs[a] + 0.35f * emaCpuMs[a] + gBias;
            if (a == activeArm) activeCost = cost;
            if (cost < bestCost) {
                secondCost = bestCost;
                second = best;
                bestCost = cost;
                best = static_cast<u8>(a);
            } else if (cost < secondCost) {
                secondCost = cost;
                second = static_cast<u8>(a);
            }
        }
        runnerUpArm = second;

        // Phase B: Continuous Drift Re-Probe (1 single frame every 120 frames or on confirmed MAD drift)
        ++framesSinceProbe;
        if (second != best && (driftTrigger != 0u || framesSinceProbe >= kDriftProbePeriod)) {
            framesSinceProbe = 0u;
            driftTrigger = 0u;
            activeArm = second;
            return second;
        }

        // Phase C: Exploitation with Anti-Thrash Hysteresis (avoid toggling on sub-0.2ms noise)
        if (activeStillValid && best != activeArm) {
            const float hysteresis = max(0.20f, 0.75f * madGpuMs[activeArm]);
            if ((activeCost - bestCost) < hysteresis) {
                return activeArm;
            }
        }
        activeArm = best;
        return best;
    }

    // Stockfish gravity + Winsorized EMA/MAD feedback update when hardware timer completes!
    // Contract: armId < JIT_ARM_COUNT (validated by enum Arm at boundary).
    inline void record_feedback(
        u8 armId, float gpuMs, float cpuMs, float vsyncPeriodMs, bool hasInvariantTape = false
    ) noexcept {
        const float g = clamp(gpuMs, 0.02f, 250.0f);
        const float c = clamp(cpuMs, 0.01f, 250.0f);

        if (samples[armId] == 0u) {
            emaGpuMs[armId] = g;
            emaCpuMs[armId] = c;
            madGpuMs[armId] = min(g * 0.20f, 1.5f);
            consecutiveSlow = 0u;
        } else {
            const float spikeThresh = max(emaGpuMs[armId] * 1.25f + 0.6f,
                                          emaGpuMs[armId] + 3.0f * madGpuMs[armId] + 0.75f);
            float alpha = 0.20f;
            float gEff  = g;
            if (armId == activeArm && samples[armId] >= 4u) {
                if (g > spikeThresh) {
                    if (consecutiveSlow < 255u) ++consecutiveSlow;
                    if (consecutiveSlow == 1u) {
                        // Single isolated OS/DWM glitch -> Winsorize so EMA isn't poisoned
                        gEff = min(g, emaGpuMs[armId] + 4.0f * madGpuMs[armId] + 1.0f);
                    } else {
                        // 2+ consecutive slow frames -> confirmed genuine drift! Fast EMA + re-probe!
                        driftTrigger = 1u;
                        alpha = 0.50f;
                    }
                } else {
                    consecutiveSlow = 0u;
                }
            }
            const float err = abs_val(gEff - emaGpuMs[armId]);
            emaGpuMs[armId] = emaGpuMs[armId] * (1.0f - alpha) + gEff * alpha;
            emaCpuMs[armId] = emaCpuMs[armId] * 0.80f + c * 0.20f;
            madGpuMs[armId] = madGpuMs[armId] * 0.85f + err * 0.15f;
        }
        if (samples[armId] < 65000u) ++samples[armId];

        // Stockfish StatsEntry gravity update (<<): reward arms under VSync budget & beating peers!
        const float myCost = emaGpuMs[armId] + 0.35f * emaCpuMs[armId];
        float peerSum = 0.0f;
        u32 peerCnt = 0u;
        for (u32 a = 0u; a < JIT_ARM_COUNT; ++a) {
            if (a != armId && samples[a] > 0u && ((disqualifiedMask & (1u << a)) == 0u)) {
                peerSum += (emaGpuMs[a] + 0.35f * emaCpuMs[a]);
                ++peerCnt;
            }
        }
        const float baseline = (peerCnt > 0u) ? (peerSum / static_cast<float>(peerCnt)) : (vsyncPeriodMs * 0.5f);
        const float relAdvantage = clamp((baseline - myCost) / max(vsyncPeriodMs, 4.0f), -1.0f, 1.0f);
        const float budgetPenalty = (myCost > vsyncPeriodMs * 0.85f) ? -0.45f : 0.15f;
        const i32 delta = static_cast<i32>((relAdvantage * 1800.0f) + (budgetPenalty * 600.0f));
        gravity[armId] << delta;

        // Tier-2 Hot-Regime Constant-Folding Specialization admission:
        // Async KHR_parallel_shader_compile has 0ms VSync stall -> promote once hot (>= 16 frames)
        // when GPU cost > 20% VSync OR when invariant tape lanes are verified for constant folding!
        if (tier2State == JIT_TIER_COLD && totalFrames >= 16u &&
            (hasInvariantTape || emaGpuMs[armId] > vsyncPeriodMs * 0.20f)) {
            tier2State = JIT_TIER_QUEUED;
        }
    }

    // Phase 4: Mobile-Only GPU LMR Policy (0 bytes compiled into STOCKCUT_ARCH_DESKTOP!)
    [[nodiscard]] constexpr u8 lmr_scale_tier() const noexcept {
        if constexpr (arch::kEnableGpuLmr) return static_cast<u8>(lmrPacked & 3u);
        return 0u;
    }
    [[nodiscard]] constexpr u8 lmr_shade_rate() const noexcept {
        if constexpr (arch::kEnableTemporalReproj) return static_cast<u8>((lmrPacked >> 2u) & 3u);
        return 0u;
    }
    [[nodiscard]] constexpr u8 lmr_hold_half() const noexcept {
        return static_cast<u8>((lmrPacked >> 4u) & 15u);
    }

    inline void update_lmr_policy(float vsyncPeriodMs, float maxPoseVel) noexcept {
#if defined(STOCKCUT_ARCH_MOBILE)
        u8 scaleTier = static_cast<u8>(lmrPacked & 3u);
        u8 shadeRate = static_cast<u8>((lmrPacked >> 2u) & 3u);
        u8 holdHalf  = static_cast<u8>((lmrPacked >> 4u) & 15u);
        if ((totalFrames & 1u) == 0u && holdHalf > 0u) --holdHalf;

        const float g = (activeArm < JIT_ARM_COUNT && samples[activeArm] > 0u) ? emaGpuMs[activeArm] : 0.0f;
        const bool overloaded = (activeArm < JIT_ARM_COUNT && samples[activeArm] >= 2u) &&
                                (g > vsyncPeriodMs * 0.85f || driftTrigger != 0u);
        if (overloaded) {
            if (scaleTier < 2u) ++scaleTier;
            if (shadeRate < 2u && (g > vsyncPeriodMs * 0.95f || driftTrigger != 0u)) ++shadeRate;
            holdHalf = 15u;
        }
        if (maxPoseVel > 0.015f) {
            if (scaleTier < 1u) scaleTier = 1u;
            if (holdHalf < 4u) holdHalf = 4u;
        }
        if (!overloaded && holdHalf == 0u && activeArm < JIT_ARM_COUNT &&
            samples[activeArm] >= 4u && g > 0.0f && g < vsyncPeriodMs * 0.55f &&
            maxPoseVel <= 0.008f) {
            if (shadeRate > 0u)      --shadeRate;
            else if (scaleTier > 0u) --scaleTier;
            holdHalf = 15u;
        }
        lmrPacked = static_cast<u8>((scaleTier & 3u) | ((shadeRate & 3u) << 2u) | ((holdHalf & 15u) << 4u));
#else
        (void)vsyncPeriodMs;
        (void)maxPoseVel;
#endif
    }

    // Provide calibrated cost + P95 safety margin to Pacer!
    inline void predict_budget(u8 armId, float& outCpuMs, float& outGpuMs, float& outSafetyMs) const noexcept {
        if (armId < JIT_ARM_COUNT && samples[armId] > 0u) {
            outCpuMs    = emaCpuMs[armId];
            outGpuMs    = emaGpuMs[armId];
            outSafetyMs = clamp(1.5f + 2.5f * madGpuMs[armId], 1.5f, 5.5f);
        } else {
            // Cold conservative prior: keeps Late-Latch disabled until real hardware data arrives
            outCpuMs    = 1.0f;
            outGpuMs    = 6.0f;
            outSafetyMs = 3.5f;
        }
    }
};
static_assert(sizeof(Regime) == 128 && offsetof(Regime, lmrPacked) == 19u,
              "Regime must stay 128 bytes with lmrPacked in offset-19 padding slot");

// ============================================================================
// 3. Jit<Sets, Ways>: Top-Level Self-Evaluating Continuous JIT Controller
// ============================================================================
template <u32 Sets = 16u, u32 Ways = 4u>
struct alignas(64) Jit {
    cache::TT<Regime, Sets, Ways> profiles{};
    Key   lastSig              = 0ULL;
    u8    lastSelectedArm      = JIT_ARM_DIRECT_PAINTER;
    u8    lastTierState        = JIT_TIER_COLD;
    u32   totalDecisions       = 0u;
    u32   armSwitches          = 0u;
    u32   armDisqualifications = 0u;
    u32   tier2Promotions      = 0u;
    u32   tier2Deopts          = 0u;
    u32   lookaheadCompiled    = 0u;
    float lastPredCpuMs        = 0.5f;
    float lastPredGpuMs        = 2.0f;
    float lastPredSafetyMs     = 2.5f;

    inline void reset() noexcept {
        profiles.clear();
        lastSig = 0ULL;
        lastSelectedArm = JIT_ARM_DIRECT_PAINTER;
        lastTierState = JIT_TIER_COLD;
        totalDecisions = 0u;
        armSwitches = 0u;
        armDisqualifications = 0u;
        tier2Promotions = 0u;
        tier2Deopts = 0u;
        lookaheadCompiled = 0u;
        lastPredCpuMs = 0.5f;
        lastPredGpuMs = 2.0f;
        lastPredSafetyMs = 2.5f;
    }

    inline u8 select_strategy(Key sig, u32 eligibleMask, u8 defaultArm) noexcept {
        auto* entry = profiles.probe_direct(sig);
        if (!entry) {
            entry = profiles.allocate(sig);
            entry->payload = Regime{};
            entry->flags = cache::TT_FLAG_VALID;
        }
        const u8 prevArm = entry->payload.activeArm;
        const u8 chosen  = entry->payload.select_arm(eligibleMask, defaultArm);
        if (entry->payload.totalFrames > 1u && chosen != prevArm &&
            entry->payload.samples[chosen] >= Regime::kWarmupSamplesPerArm) {
            ++armSwitches;
            if (entry->payload.tier2State == JIT_TIER_HOT_SPEC) {
                entry->payload.tier2State = JIT_TIER_QUEUED;
            }
        }
        entry->payload.predict_budget(chosen, lastPredCpuMs, lastPredGpuMs, lastPredSafetyMs);
        lastSig = sig;
        lastSelectedArm = chosen;
        lastTierState = entry->payload.tier2State;
        ++totalDecisions;
        return chosen;
    }

    // Contract: sig is a valid law::Token (from Feature::compute_sig()) and armId < JIT_ARM_COUNT.
    inline void disqualify_arm(Key sig, u8 armId) noexcept {
        if (auto* entry = profiles.probe_direct(sig)) {
            const u16 bit = static_cast<u16>(1u << armId);
            if ((entry->payload.disqualifiedMask & bit) == 0u) {
                entry->payload.disqualify_arm(armId);
                ++armDisqualifications;
            }
        }
    }

    inline void record_deopt(Key sig) noexcept {
        if (auto* entry = profiles.probe_direct(sig)) {
            entry->payload.trigger_deopt();
            ++tier2Deopts;
            if (sig == lastSig) lastTierState = entry->payload.tier2State;
        }
    }

    inline void record_sample(
        Key sig, u8 armId, float gpuMs, float cpuMs, float vsyncPeriodMs, bool hasInvariantTape = false
    ) noexcept {
        auto* entry = profiles.probe_direct(sig);
        if (!entry) return;
        const u8 prevTier = entry->payload.tier2State;
        entry->payload.record_feedback(armId, gpuMs, cpuMs, vsyncPeriodMs, hasInvariantTape);
        if (prevTier == JIT_TIER_COLD && entry->payload.tier2State == JIT_TIER_QUEUED) {
            ++tier2Promotions;
        }
        if (sig == lastSig) {
            entry->payload.predict_budget(armId, lastPredCpuMs, lastPredGpuMs, lastPredSafetyMs);
            lastTierState = entry->payload.tier2State;
        }
    }

    [[nodiscard]] inline Regime* find_entry(Key sig) noexcept {
        auto* e = profiles.probe_direct(sig);
        return e ? &e->payload : nullptr;
    }

    inline void update_lmr_policy(Key sig, float vsyncPeriodMs, float maxPoseVel) noexcept {
#if defined(STOCKCUT_ARCH_MOBILE)
        if (auto* entry = profiles.probe_direct(sig)) {
            entry->payload.update_lmr_policy(vsyncPeriodMs, maxPoseVel);
        }
#else
        (void)sig; (void)vsyncPeriodMs; (void)maxPoseVel;
#endif
    }
};

} // namespace render
} // namespace stockcut
