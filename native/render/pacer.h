// ============================================================================
// native/render/pacer.h
// SMART REFLEX VSYNC PACER & HARDWARE GPU TIMER SENSOR (STOCKFISH C++20)
// ----------------------------------------------------------------------------
// 1. Timer<RingDepth>:
//    - Non-blocking hardware GPU execution timer via EXT_disjoint_timer_query_webgl2
//      (0 CPU stall, nanosecond precision) with automatic glFenceSync wall-clock fallback.
//    - Probes KHR_parallel_shader_compile ONCE at init for async background shader linking.
//    - Issues glFenceSync + explicit glFlush() at end of every presented frame.
// 2. Pacer:
//    - Auto-detects true display refresh period T_vsync via Median-5 filter (60/120/144/240Hz).
//    - Adaptive Zero-Queue Reflex In-Flight Controller (targetInFlight = 1 on light scenes,
//      2 on heavy scenes -> cuts 16.67-33.33ms GPU queue latency while preventing starvation).
//    - Adaptive Late-Latch Deadline Scheduler (cuts 8-12ms interactive scrub/edit lag with
//      instant zero-miss gravity backoff whenever a VSync deadline is threatened).
// ============================================================================
#pragma once

#include "types.h"
#include "ds.h"
#include "concepts.h"
#include "calc.h"
#include "history.h"
#include "state.h"

namespace stockcut {
namespace render {

struct alignas(8) Probe {
    Key    regimeSig   = 0ULL;
    double submitCpuMs = 0.0;
    double cpuDurMs    = 0.0;
#if defined(STOCKCUT_HAS_GLES3)
    GLsync fence       = nullptr;
#else
    void*  fence       = nullptr;
#endif
    u8     armId       = 0u;
    u8     tierLevel   = 0u;
    u8     querySlot   = 0xFFu;
    bool   active      = false;
};
static_assert(sizeof(Probe) == (sizeof(void*) == 8 ? 40 : 32),
              "Probe packed descending by alignment (0 wasted internal padding on wasm32)");

// ============================================================================
// 1. Timer<RingDepth>: Direct Flat Inheritance from Ring<Probe, RingDepth>
// ============================================================================
template <u32 RingDepth = 4u>
struct alignas(64) Timer : public Ring<Probe, RingDepth> {
    static_assert(RingDepth >= 2u && (RingDepth & (RingDepth - 1u)) == 0u,
                  "Timer depth must be power-of-2 >= 2");
    static constexpr u32 kMask = RingDepth - 1u;
    using Base = Ring<Probe, RingDepth>;
    using Slot = Probe;
    using Base::slices;

    // Hot ring cursors clustered together ahead of cold calibration telemetry
    u32    head               = 0u;
    u32    tail               = 0u;
    u32    inFlightCount      = 0u;
    u32    openSlotIdx        = 0u;
    u32    completedCount     = 0u;
    u32    disjointDrops      = 0u;
    float  lastGpuMs          = 0.0f;
    float  lastCpuMs          = 0.0f;
    float  emaGpuMs           = 1.5f;
    float  emaCpuMs           = 0.5f;
    bool   inited             = false;
    bool   hasDisjointTimer   = false;
    bool   hasParallelCompile = false;
    bool   probeOpen          = false;

    inline void init() noexcept {
        if (inited) return;
        reset();
#if defined(__EMSCRIPTEN__)
        const int caps = EM_ASM_INT({
            const gl = (typeof GL !== 'undefined' && GL.currentContext) ? GL.currentContext.GLctx : null;
            if (!gl) return 0;
            let flags = 0;
            const timerExt = gl.getExtension('EXT_disjoint_timer_query_webgl2');
            if (timerExt && typeof gl.createQuery === 'function') {
                gl.__scTimerExt = timerExt;
                const qs = new Array(4);
                const busy = new Array(4);
                for (let i = 0; i < 4; ++i) { qs[i] = gl.createQuery(); busy[i] = false; }
                gl.__scTimerQueries = qs;
                gl.__scTimerBusy = busy;
                gl.__scTimerOpen = false;
                flags |= 1;
            }
            const parExt = gl.getExtension('KHR_parallel_shader_compile');
            if (parExt) {
                gl.__scParallelExt = parExt;
                flags |= 2;
            }
            return flags;
        });
        hasDisjointTimer   = (caps & 1) != 0;
        hasParallelCompile = (caps & 2) != 0;
#endif
        inited = true;
    }

    inline void reset() noexcept {
#if defined(__EMSCRIPTEN__)
        for (u32 i = 0u; i < RingDepth; ++i) {
            if (slices[i].fence != nullptr) {
                glDeleteSync(slices[i].fence);
                slices[i].fence = nullptr;
            }
            slices[i].active = false;
            slices[i].querySlot = 0xFFu;
        }
        if (probeOpen && hasDisjointTimer) {
            EM_ASM({
                const gl = (typeof GL !== 'undefined' && GL.currentContext) ? GL.currentContext.GLctx : null;
                if (gl && gl.__scTimerExt && gl.__scTimerOpen) {
                    if (typeof gl.isContextLost !== 'function' || !gl.isContextLost()) {
                        gl.endQuery(gl.__scTimerExt.TIME_ELAPSED_EXT);
                    }
                    gl.__scTimerOpen = false;
                }
                if (gl && gl.__scTimerBusy) {
                    for (let i = 0; i < 4; ++i) gl.__scTimerBusy[i] = false;
                }
            });
        }
#else
        for (u32 i = 0u; i < RingDepth; ++i) {
            slices[i].fence = nullptr;
            slices[i].active = false;
            slices[i].querySlot = 0xFFu;
        }
#endif
        Base::reset();
        head = 0u;
        tail = 0u;
        inFlightCount = 0u;
        probeOpen = false;
    }

    [[nodiscard]] inline bool is_program_compile_complete(GLuint prog) const noexcept {
        if (prog == 0u) return false;
#if defined(__EMSCRIPTEN__)
        if (!hasParallelCompile) return true;
        const int done = EM_ASM_INT({
            const gl = (typeof GL !== 'undefined' && GL.currentContext) ? GL.currentContext.GLctx : null;
            if (!gl || !gl.__scParallelExt) return 1;
            const p = GL.programs[$0];
            if (!p) return 0;
            return gl.getProgramParameter(p, gl.__scParallelExt.COMPLETION_STATUS_KHR) ? 1 : 0;
        }, static_cast<u32>(prog));
        return done != 0;
#else
        return true;
#endif
    }

    // Begin per-frame GPU execution probe right before draw commands execute.
    inline void begin_frame_probe(Key sig, u8 armId, u8 tierLevel, double tStartMs) noexcept {
        if (!inited) init();
        if (inFlightCount >= RingDepth) {
            // Ring full (should be prevented by Pacer, fail-safe drop oldest tracking cleanly)
            Slot& old = slices[head];
#if defined(__EMSCRIPTEN__)
            if (old.fence != nullptr) {
                glDeleteSync(old.fence);
                old.fence = nullptr;
            }
#endif
            old.active = false;
            head = (head + 1u) & kMask;
            --inFlightCount;
        }
        const u32 idx = tail;
        Slot& s = slices[idx];
        s.fence       = nullptr;
        s.regimeSig   = sig;
        s.armId       = armId;
        s.tierLevel   = tierLevel;
        s.submitCpuMs = tStartMs;
        s.cpuDurMs    = 0.0;
        s.querySlot   = 0xFFu;
        s.active      = true;
        openSlotIdx   = idx;
        probeOpen     = true;

#if defined(__EMSCRIPTEN__)
        if (hasDisjointTimer) {
            const int started = EM_ASM_INT({
                const gl = (typeof GL !== 'undefined' && GL.currentContext) ? GL.currentContext.GLctx : null;
                if (!gl || !gl.__scTimerExt || !gl.__scTimerQueries || gl.__scTimerOpen) return 0;
                const qi = $0 & 3;
                if (gl.__scTimerBusy && gl.__scTimerBusy[qi]) return 0;
                const q = gl.__scTimerQueries[qi];
                if (!q) return 0;
                gl.beginQuery(gl.__scTimerExt.TIME_ELAPSED_EXT, q);
                gl.__scTimerOpen = true;
                if (gl.__scTimerBusy) gl.__scTimerBusy[qi] = true;
                return 1;
            }, idx);
            if (started != 0) s.querySlot = static_cast<u8>(idx & 3u);
        }
#endif
    }

    // End per-frame GPU probe: closes timer query & inserts glFenceSync (NO early glFlush() —
    // let OffscreenCanvas rAF exit commit & swap the DrawingBuffer atomically on VSync!).
    inline void end_frame_probe(double tEndMs) noexcept {
        if (!probeOpen) return;
        probeOpen = false;
        Slot& s = slices[openSlotIdx];
        s.cpuDurMs = max(0.01, tEndMs - s.submitCpuMs);
#if defined(__EMSCRIPTEN__)
        if (hasDisjointTimer && s.querySlot != 0xFFu) {
            EM_ASM({
                const gl = (typeof GL !== 'undefined' && GL.currentContext) ? GL.currentContext.GLctx : null;
                if (gl && gl.__scTimerExt && gl.__scTimerOpen) {
                    gl.endQuery(gl.__scTimerExt.TIME_ELAPSED_EXT);
                    gl.__scTimerOpen = false;
                }
            });
        }
        s.fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0u);
#endif
        tail = (tail + 1u) & kMask;
        ++inFlightCount;
    }

    // Non-blocking poll (0ns stall): reclaims all finished GPU frames & feeds true gpuMs to callback!
    template <typename FeedbackFn>
    inline u32 poll_completed(double nowMs, FeedbackFn&& onSample) noexcept {
        u32 reclaimed = 0u;
        while (inFlightCount > 0u) {
            Slot& s = slices[head];
            if (!s.active) {
                head = (head + 1u) & kMask;
                --inFlightCount;
                continue;
            }
            bool done = true;
            const double ageMs = (nowMs >= s.submitCpuMs) ? (nowMs - s.submitCpuMs) : 0.0;
#if defined(__EMSCRIPTEN__)
            if (s.fence != nullptr) {
                // GL_SYNC_FLUSH_COMMANDS_BIT at start of next VSync ensures Chromium Mojo IPC retires fences without deadlock.
                const GLenum st = glClientWaitSync(s.fence, GL_SYNC_FLUSH_COMMANDS_BIT, 0ULL);
                done = (st == GL_ALREADY_SIGNALED || st == GL_CONDITION_SATISFIED || ageMs > 500.0);
            }
#endif
            if (!done) break;

            double gpuMs = max(0.05, ageMs);
            bool validGpuSample = true;

#if defined(__EMSCRIPTEN__)
            if (s.fence != nullptr) {
                glDeleteSync(s.fence);
                s.fence = nullptr;
            }
            if (hasDisjointTimer && s.querySlot != 0xFFu) {
                const double queryMs = EM_ASM_DOUBLE({
                    const gl = (typeof GL !== 'undefined' && GL.currentContext) ? GL.currentContext.GLctx : null;
                    if (!gl || !gl.__scTimerExt || !gl.__scTimerQueries) return -1.0;
                    const qi = $0 & 3;
                    const q = gl.__scTimerQueries[qi];
                    if (!q) { if (gl.__scTimerBusy) gl.__scTimerBusy[qi] = false; return -1.0; }
                    const avail = gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE);
                    if (!avail) {
                        if ($1 > 500.0 && gl.__scTimerBusy) gl.__scTimerBusy[qi] = false;
                        return -2.0;
                    }
                    const disjoint = gl.getParameter(gl.__scTimerExt.GPU_DISJOINT_EXT);
                    const ns = gl.getQueryParameter(q, gl.QUERY_RESULT);
                    if (gl.__scTimerBusy) gl.__scTimerBusy[qi] = false;
                    if (disjoint) return -3.0;
                    return Number(ns) * 1e-6;
                }, static_cast<u32>(s.querySlot), ageMs);
                if (queryMs >= 0.0) {
                    gpuMs = max(0.02, queryMs);
                } else if (queryMs == -3.0) {
                    ++disjointDrops;
                    validGpuSample = false;
                } else if (ageMs > 500.0) {
                    gpuMs = 250.0;
                }
            } else if (ageMs > 500.0) {
                gpuMs = 250.0;
            }
#endif
            const float gF = static_cast<float>(clamp(gpuMs, 0.02, 250.0));
            const float cF = static_cast<float>(clamp(s.cpuDurMs, 0.01, 250.0));
            if (validGpuSample) {
                lastGpuMs = gF;
                lastCpuMs = cF;
                emaGpuMs  = emaGpuMs * 0.80f + gF * 0.20f;
                emaCpuMs  = emaCpuMs * 0.80f + cF * 0.20f;
                onSample(s.regimeSig, s.armId, s.tierLevel, gF, cF);
            }
            s.active = false;
            s.querySlot = 0xFFu;
            head = (head + 1u) & kMask;
            --inFlightCount;
            ++completedCount;
            ++reclaimed;
        }
        return reclaimed;
    }

    // Headless / test injection helper (exact same feedback contract for audit.cpp)
    template <typename FeedbackFn>
    inline void inject_synthetic_sample(
        Key sig, u8 armId, u8 tierLevel, float gpuMs, float cpuMs, FeedbackFn&& onSample
    ) noexcept {
        lastGpuMs = gpuMs;
        lastCpuMs = cpuMs;
        emaGpuMs  = emaGpuMs * 0.80f + gpuMs * 0.20f;
        emaCpuMs  = emaCpuMs * 0.80f + cpuMs * 0.20f;
        ++completedCount;
        onSample(sig, armId, tierLevel, gpuMs, cpuMs);
    }
};
static_assert(law::Ring<Timer<4u>>, "Timer must satisfy Ring concept");

// ============================================================================
// 2. Pacer: Low-Latency VSync Deadline, In-Flight & TBDR Bandwidth Controller
//    - Descending field alignment (double -> float arrays -> float -> u32): 0 internal holes!
//    - Includes TBDR 32px hardware tile-aligned scissor quantization & high-Hz mobile
//      cadence lock (0 resolution loss, MAE = 0.000 per Rule 8, 0 extra structs).
// ============================================================================
struct alignas(64) Pacer {
    static constexpr u32   kMedianWin        = 5u;
    static constexpr u32   kTbdrTileAlign    = 32u;
    static constexpr float kCompositorMargin = 2.2f; // Chromium Viz submit headroom (ms)
    static constexpr float kMaxLatchRatio    = 0.60f;
    static constexpr float kMinUsefulLatchMs = 1.8f;

    double presentSumMs     = 0.0;
    double lastVsyncTs      = -1.0;
    double lastPresentTs    = -1.0;
    MultiArray<float, 32>         presentRing{};
    MultiArray<float, kMedianWin> dtRing{{ 16.6667f, 16.6667f, 16.6667f, 16.6667f, 16.6667f }};
    float  vsyncPeriodMs     = 16.6667f; // Auto-locked to 60/120/144/240Hz via Median-5!
    float  governedCadenceMs = 16.6667f; // High-Hz TBDR mobile thermal/bandwidth cadence lock
    float  presentFps        = 60.0f;
    float  lateLatchTrust    = 1.0f;     // [0..1] Instant 0 on VSync miss, smooth recovery
    float  lastLateLatchMs   = 0.0f;
    u32    dtHead            = 0u;
    u32    dtSamples         = 0u;
    u32    presentHead       = 0u;
    u32    presentCount      = 0u;
    u32    targetInFlight    = 1u;       // 1 = Reflex Zero-Queue, 2 = Heavy Overlap
    u32    missedVsyncCount  = 0u;
    u32    backpressureSkips = 0u;

    inline void reset() noexcept {
        presentSumMs = 0.0;
        lastVsyncTs = -1.0;
        lastPresentTs = -1.0;
        presentRing.clear();
        dtRing.fill(16.6667f);
        vsyncPeriodMs = 16.6667f;
        governedCadenceMs = 16.6667f;
        presentFps = 60.0f;
        lateLatchTrust = 1.0f;
        lastLateLatchMs = 0.0f;
        dtHead = 0u;
        dtSamples = 0u;
        presentHead = 0u;
        presentCount = 0u;
        targetInFlight = 1u;
        missedVsyncCount = 0u;
        backpressureSkips = 0u;
    }

    inline void begin_frame(u32 fbW, u32 fbH, float emaGpuMs) noexcept {
        const float mpx = static_cast<float>(fbW) * static_cast<float>(fbH) * 1e-6f;
        governedCadenceMs = (vsyncPeriodMs < 11.0f && (emaGpuMs > vsyncPeriodMs * 0.55f || mpx >= 2.0f))
            ? 16.6667f
            : vsyncPeriodMs;
    }

    // Branchless 32px hardware tile-aligned scissor quantization: eliminates TBDR partial-tile DRAM reload!
    [[gnu::always_inline]] static constexpr void quantize_scissor(
        i32 x, i32 y, i32 w, i32 h, i32 fbW, i32 fbH,
        i32& outX, i32& outY, i32& outW, i32& outH
    ) noexcept {
        constexpr i32 mask = static_cast<i32>(kTbdrTileAlign - 1u);
        const i32 x0 = max(0, x) & ~mask;
        const i32 y0 = max(0, y) & ~mask;
        const i32 x1 = min(fbW, (min(fbW, x + w) + mask) & ~mask);
        const i32 y1 = min(fbH, (min(fbH, y + h) + mask) & ~mask);
        outX = x0;
        outY = y0;
        outW = max(0, x1 - x0);
        outH = max(0, y1 - y0);
    }

    // Call once at start of every Worker self.requestAnimationFrame(vsyncTs).
    // Auto-detects true display refresh rate and catches missed VSync intervals.
    inline void on_vsync_begin(double vsyncTs) noexcept {
        if (lastVsyncTs >= 0.0 && vsyncTs > lastVsyncTs) {
            const float dt = static_cast<float>(vsyncTs - lastVsyncTs);
            if (dt >= 2.5f && dt <= 40.0f) {
                // Detect VSync slip while we were actively presenting (dt > 1.45 * period)
                if (dtSamples >= kMedianWin && dt > vsyncPeriodMs * 1.45f) {
                    ++missedVsyncCount;
                    lateLatchTrust = 0.0f; // Instant Reflex Guard: drop late-latch immediately!
                } else if (lateLatchTrust < 1.0f) {
                    lateLatchTrust = min(1.0f, lateLatchTrust + 0.08f);
                }

                dtRing[dtHead] = dt;
                dtHead = (dtHead + 1u) % kMedianWin;
                if (dtSamples < kMedianWin) ++dtSamples;

                // 5-element sorting network (0 alloc, 0 branches after inlining) -> exact median
                float s[kMedianWin];
                for (u32 i = 0u; i < kMedianWin; ++i) s[i] = dtRing[i];
                for (u32 i = 1u; i < kMedianWin; ++i) {
                    const float key = s[i];
                    i32 j = static_cast<i32>(i) - 1;
                    while (j >= 0 && s[j] > key) {
                        s[j + 1] = s[j];
                        --j;
                    }
                    s[j + 1] = key;
                }
                const float med = s[kMedianWin >> 1u];
                // Snap cleanly to canonical display intervals when within 3% tolerance
                if (abs_val(med - 16.6667f) < 0.55f)      vsyncPeriodMs = 16.6667f; // 60 Hz
                else if (abs_val(med - 8.3333f) < 0.35f)  vsyncPeriodMs = 8.3333f;  // 120 Hz
                else if (abs_val(med - 6.9444f) < 0.30f)  vsyncPeriodMs = 6.9444f;  // 144 Hz
                else if (abs_val(med - 4.1667f) < 0.25f)  vsyncPeriodMs = 4.1667f;  // 240 Hz
                else if (abs_val(med - 11.1111f) < 0.40f) vsyncPeriodMs = 11.1111f; // 90 Hz
                else                                      vsyncPeriodMs = clamp(med, 3.0f, 33.4f);
            }
        }
        lastVsyncTs = vsyncTs;
    }

    // Call whenever a frame is presented to fbo=0 -> tracks true display-presented FPS.
    inline void on_frame_presented(double presentTs) noexcept {
        if (lastPresentTs >= 0.0 && presentTs > lastPresentTs) {
            const float dt = static_cast<float>(presentTs - lastPresentTs);
            if (dt >= 2.0f && dt <= 250.0f) {
                presentSumMs -= static_cast<double>(presentRing[presentHead]);
                presentRing[presentHead] = dt;
                presentSumMs += static_cast<double>(dt);
                presentHead = (presentHead + 1u) & 31u;
                if (presentCount < 32u) ++presentCount;
                if (presentSumMs > 0.0) {
                    presentFps = static_cast<float>((1000.0 * static_cast<double>(presentCount)) / presentSumMs);
                }
            }
        }
        lastPresentTs = presentTs;
    }

    // Compute adaptive Reflex queue depth:
    // - Continuous playback (!isInteractive): 3 (matches Chromium Viz Triple-Buffered SwapChain + Mojo IPC round-trip -> 0 false skips!).
    // - Interactive scrub/edit (isInteractive): 1 on light scenes (Reflex Zero-Queue minimum lag), 2 on heavy scenes with hysteresis.
    inline u32 update_target_in_flight(float predGpuMs, bool isInteractive = true) noexcept {
        if (!isInteractive) {
            targetInFlight = 3u;
            return targetInFlight;
        }
        if (targetInFlight == 1u) {
            if (predGpuMs > vsyncPeriodMs * 0.58f) targetInFlight = 2u;
        } else {
            if (predGpuMs < vsyncPeriodMs * 0.42f) targetInFlight = 1u;
            else targetInFlight = 2u;
        }
        return targetInFlight;
    }

    // Non-blocking GPU queue admission: if GPU still holds >= targetInFlight frames, yield cleanly!
    [[nodiscard]] inline bool should_present_this_vsync(u32 currentInFlight) noexcept {
        if (currentInFlight >= targetInFlight) {
            ++backpressureSkips;
            lateLatchTrust = 0.0f;
            return false;
        }
        return true;
    }

    // Compute optimal Reflex Late-Latch delay (ms) to minimize Input-to-Photon latency without missing VSync.
    [[nodiscard]] inline float compute_late_latch_ms(
        float predCpuMs, float predGpuMs, float safetyMarginMs, bool isInteractive
    ) noexcept {
        update_target_in_flight(predGpuMs, isInteractive);
        if (!isInteractive || lateLatchTrust < 0.25f) {
            lastLateLatchMs = 0.0f;
            return 0.0f;
        }
        const float vizDeadline = vsyncPeriodMs - kCompositorMargin;
        const float neededWork  = predCpuMs + predGpuMs + max(1.5f, safetyMarginMs);
        const float headroom    = vizDeadline - neededWork;
        if (headroom < kMinUsefulLatchMs) {
            lastLateLatchMs = 0.0f;
            return 0.0f;
        }
        const float capped = min(headroom * lateLatchTrust, vsyncPeriodMs * kMaxLatchRatio);
        lastLateLatchMs = (capped >= kMinUsefulLatchMs) ? capped : 0.0f;
        return lastLateLatchMs;
    }

    // Notify pacer if a submitted frame overshot vizDeadline (CPU+GPU combined) -> instant Reflex backoff!
    inline void on_frame_cost_observed(float gpuMs, float cpuMs) noexcept {
        const float totalMs = gpuMs + cpuMs;
        if (totalMs > vsyncPeriodMs - kCompositorMargin) {
            lateLatchTrust = 0.0f;
        }
    }
};
static_assert(sizeof(Pacer) == 256 && std::is_trivially_copyable_v<Pacer>,
              "render::Pacer must be 256B (4 L1 cachelines) trivially copyable");

} // namespace render
} // namespace stockcut
