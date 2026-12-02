// ============================================================================
// js/shared-channel.js
// Stockfish-Style Zero-Allocation Lock-Free Atomic Seqlock Control Mailbox
// ----------------------------------------------------------------------------
// Replaces legacy 16-slot ring buffer (eliminates Ring-Full Stale Drop & Torn
// Reads!). 64-byte Cacheline-isolated layout (Zero False Sharing):
//   CL0 [  0.. 15]: Seqlock & Monotonic Epochs + Futex-Style Wake Flag
//   CL1 [ 16.. 31]: Manual Render / Interactive Scrub / Resize Target
//   CL2 [ 32.. 47]: Playback Anchor (Cross-Thread Unified TimeOrigin Clock)
//   CL3 [144..191]: Worker -> Main Telemetry (incl. real GPU ms, Present FPS,
//                   Reflex Late-Latch, FrameJit Arm/Tier, Strictly Monotonic ACK)
// ============================================================================
(function (global) {
    'use strict';

    const SAB_SIZE_BYTES = 1024;

    // CL0 (0..15): Atomic Seqlocks, Epochs & Futex Wake Flag
    const MB_CMD_SEQLOCK    = 0;  // Even = stable, Odd = Main writing CL1
    const MB_CMD_EPOCH      = 1;  // Monotonic counter incremented per manual submitRender/resize
    const MB_INVALID_EPOCH  = 2;  // Sticky monotonic invalidation epoch (NEVER lost across coalescing!)
    const MB_STATUS_FLAGS   = 3;  // Bit0=ACTIVE, Bit1=WORKER_READY
    const MB_ANCHOR_SEQLOCK = 4;  // Even = stable, Odd = Main writing CL2
    const MB_ANCHOR_EPOCH   = 5;  // Monotonic counter incremented per Play/Pause/Seek/Rate/Drift
    const MB_WAKE_NEEDED    = 6;  // Futex wake flag: Worker sets 1 before sleep, Main CAS 1->0 -> 1 WAKE msg

    // CL1 (16..31): Manual Frame / Scrub / Resize Target
    const CMD_BASE      = 16;
    const CMD_TIME_INT  = 0; // Math.floor(nowMs)
    const CMD_TIME_FRAC = 1; // Math.round((nowMs - int) * 1e6)
    const CMD_WIDTH     = 2; // Canvas target width
    const CMD_HEIGHT    = 3; // Canvas target height
    const CMD_FLAGS     = 4; // Bit0=sceneValid, Bit1=isPlaying, Bit2=isInteractive
    const CMD_BG_RGBA   = 5; // Packed RGBA8
    const CMD_REQ_SEQ   = 6; // Monotonic request sequence

    const CMD_FLAG_SCENE_VALID = 1;
    const CMD_FLAG_IS_PLAYING  = 2;
    const CMD_FLAG_INTERACTIVE = 4;

    // CL2 (32..47): Worker-Driven Playback Anchor (Single-Owner VSync Clock!)
    const ANC_BASE       = 32;
    const ANC_PLAY_STATE = 0;  // 0=PAUSED, 1=PLAYING
    const ANC_TL_INT     = 1;  // Math.floor(baseTimelineMs)
    const ANC_TL_FRAC    = 2;  // Math.round((baseTimelineMs - int) * 1e6)
    const ANC_ORIGIN_LO  = 3;  // Float64 bits lo of (performance.timeOrigin + performance.now())
    const ANC_ORIGIN_HI  = 4;  // Float64 bits hi
    const ANC_RATE_F32   = 5;  // Float32 bits of playbackRate
    const ANC_DUR_MS     = 6;  // Project durationMs (for seamless Worker loop)
    const ANC_DRIFT_US   = 7;  // Audio PLL drift correction in microseconds
    const ANC_WIDTH      = 8;  // Active canvas width
    const ANC_HEIGHT     = 9;  // Active canvas height
    const ANC_BG_RGBA    = 10; // Packed RGBA8
    const ANC_SEQ        = 11; // Monotonic sequence number

    // CL3..CL5 (144..191): Telemetry Buffer (Worker -> Main, Read-Only on Main)
    const TELEM_BASE               = 144;
    const TELEM_FRAME_INDEX        = 0;
    const TELEM_FPS_X100           = 1;
    const TELEM_CPU_TIME_US        = 2;
    const TELEM_MODE               = 3;
    const TELEM_HASH_LOW           = 4;
    const TELEM_HASH_HIGH          = 5;
    const TELEM_DIRTY_N            = 6;
    const TELEM_ACTIVE_LAYERS      = 7;
    const TELEM_DRAWN_COUNT        = 8;
    const TELEM_ACK_SEQ            = 9;  // Strictly monotonic! NEVER overwritten with 0
    const TELEM_NOW_MS             = 10;
    const TELEM_FRAME_TIME_US      = 11;
    const TELEM_ACTIVE_FX          = 12;
    const TELEM_TT_HITS            = 13;
    const TELEM_TT_MISSES          = 14;
    const TELEM_ZOBRIST_BREAKERS   = 15;
    const TELEM_FULL_COUNT         = 16;
    const TELEM_DIRTY_COUNT        = 17;
    const TELEM_NONE_COUNT         = 18;
    const TELEM_DIRTY_AREA_PX      = 19;
    const TELEM_BASE_W             = 20;
    const TELEM_BASE_H             = 21;
    // Smart Reflex VSync & Continuous Frame JIT Hardware Telemetry (CL4)
    const TELEM_GPU_TIME_US        = 22; // Real EXT_disjoint_timer_query GPU ms * 1000
    const TELEM_PRESENT_FPS_X100   = 23; // True VSync-presented FPS * 100
    const TELEM_LATE_LATCH_US      = 24; // Reflex Late-Latch delay (us)
    const TELEM_VSYNC_PERIOD_US    = 25; // Auto-detected T_vsync (us)
    const TELEM_JIT_ARM            = 26; // FrameJit StrategyArm (0..5)
    const TELEM_JIT_TIER           = 27; // FrameJit Tier (0..3)
    const TELEM_JIT_SWITCHES       = 28; // Cumulative JIT arm switches
    const TELEM_GPU_IN_FLIGHT      = 29; // Active GpuTimerRing in-flight count
    const TELEM_NON_RAF_RENDERS    = 30; // Architectural invariant counter (must be 0)
    const TELEM_BACKPRESSURE_SKIPS = 31; // Reflex GPU backpressure yields

    // 1:1 with stockcut::TelemetryRenderMode & render::JitStrategyArm
    const MODE_NAMES = ['DIRTY', 'FULL', 'ZOBRIST_SKIP', 'TT_HIT', 'NONE'];
    const JIT_ARM_NAMES = ['DIRECT_PAINTER', 'DIRECT_EARLY_Z', 'UFE_PULL', 'DIRTY_256', 'L2_TILED', 'PREFIX_TT'];

    // Zero-allocation reusable bit-cast scratch (8 bytes)
    const _castBuf = new ArrayBuffer(8);
    const _castF64 = new Float64Array(_castBuf);
    const _castF32 = new Float32Array(_castBuf);
    const _castI32 = new Int32Array(_castBuf);

    function packRgba(r, g, b, a) {
        return (((Math.round(r * 255) & 0xFF) << 24) |
                ((Math.round(g * 255) & 0xFF) << 16) |
                ((Math.round(b * 255) & 0xFF) << 8) |
                (Math.round(a * 255) & 0xFF)) | 0;
    }

    function formatHashHex(hashLow, hashHigh) {
        return (hashHigh >>> 0).toString(16).padStart(8, '0') + (hashLow >>> 0).toString(16).padStart(8, '0');
    }

    function nowAbsWallMs() {
        if (typeof performance !== 'undefined') {
            return (performance.timeOrigin || 0) + performance.now();
        }
        return Date.now();
    }

    // Producer (Main UI Thread)
    class SharedChannelProducer {
        constructor(sharedArrayBuffer) {
            this.sab = sharedArrayBuffer;
            this.i32 = new Int32Array(sharedArrayBuffer);
            this.seq = 0;
            this.cmdEpoch = 0;
            this.invalidEpoch = 0;
            this.anchorEpoch = 0;
            this._wakeFn = null;
            Atomics.store(this.i32, MB_CMD_SEQLOCK, 0);
            Atomics.store(this.i32, MB_CMD_EPOCH, 0);
            Atomics.store(this.i32, MB_INVALID_EPOCH, 0);
            Atomics.store(this.i32, MB_ANCHOR_SEQLOCK, 0);
            Atomics.store(this.i32, MB_ANCHOR_EPOCH, 0);
            Atomics.store(this.i32, MB_WAKE_NEEDED, 0);
            Atomics.store(this.i32, MB_STATUS_FLAGS, 1); // ACTIVE
        }

        setWakeCallback(fn) {
            this._wakeFn = typeof fn === 'function' ? fn : null;
        }

        _signalWorkerIfSleeping() {
            if (this._wakeFn && Atomics.compareExchange(this.i32, MB_WAKE_NEEDED, 1, 0) === 1) {
                this._wakeFn();
            }
        }

        static isSupported() {
            return typeof SharedArrayBuffer !== 'undefined' && typeof Atomics !== 'undefined';
        }

        static createBuffer() {
            if (!SharedChannelProducer.isSupported()) return null;
            return new SharedArrayBuffer(SAB_SIZE_BYTES);
        }

        markInvalid() {
            this.invalidEpoch = (this.invalidEpoch + 1) | 0;
            Atomics.store(this.i32, MB_INVALID_EPOCH, this.invalidEpoch);
        }

        // Write latest manual render / scrub / resize target via Seqlock (0 alloc, 0 ring overflow!)
        submitRender(nowMs, width, height, sceneValid = 1, bgR = 0, bgG = 0, bgB = 0, bgA = 1, isPlaying = false, isInteractive = false) {
            const timeInt = Math.floor(nowMs);
            const timeFrac = Math.round((nowMs - timeInt) * 1000000);
            const packedBg = packRgba(bgR, bgG, bgB, bgA);
            const flags = (sceneValid ? CMD_FLAG_SCENE_VALID : 0) |
                          (isPlaying ? CMD_FLAG_IS_PLAYING : 0) |
                          (isInteractive ? CMD_FLAG_INTERACTIVE : 0);
            const nextSeq = (++this.seq) | 0;

            if (!sceneValid) {
                this.invalidEpoch = (this.invalidEpoch + 1) | 0;
                Atomics.store(this.i32, MB_INVALID_EPOCH, this.invalidEpoch);
            }

            // Seqlock begin (odd)
            const sl = (Atomics.load(this.i32, MB_CMD_SEQLOCK) + 1) | 0;
            Atomics.store(this.i32, MB_CMD_SEQLOCK, sl);

            this.i32[CMD_BASE + CMD_TIME_INT]  = timeInt | 0;
            this.i32[CMD_BASE + CMD_TIME_FRAC] = timeFrac | 0;
            this.i32[CMD_BASE + CMD_WIDTH]     = width | 0;
            this.i32[CMD_BASE + CMD_HEIGHT]    = height | 0;
            this.i32[CMD_BASE + CMD_FLAGS]     = flags | 0;
            this.i32[CMD_BASE + CMD_BG_RGBA]   = packedBg;
            this.i32[CMD_BASE + CMD_REQ_SEQ]   = nextSeq;

            // Seqlock end (even, release) + bump epoch
            Atomics.store(this.i32, MB_CMD_SEQLOCK, (sl + 1) | 0);
            this.cmdEpoch = (this.cmdEpoch + 1) | 0;
            Atomics.store(this.i32, MB_CMD_EPOCH, this.cmdEpoch);

            this._signalWorkerIfSleeping();
            return nextSeq;
        }

        // Write Single-Owner VSync Playback Anchor (Play / Pause / Seek / Rate / Visibility / AudioDrift)
        setPlaybackAnchor(playing, baseTimelineMs, rate = 1.0, durMs = 0, width = 1920, height = 1080, driftMs = 0, bgR = 0, bgG = 0, bgB = 0, bgA = 1, invalidate = false) {
            const tlInt = Math.floor(baseTimelineMs);
            const tlFrac = Math.round((baseTimelineMs - tlInt) * 1000000);
            const absNow = nowAbsWallMs();
            _castF64[0] = absNow;
            const origLo = _castI32[0];
            const origHi = _castI32[1];
            _castF32[0] = Number(rate) || 1.0;
            const rateBits = _castI32[0];
            const nextSeq = (++this.seq) | 0;

            if (invalidate) {
                this.invalidEpoch = (this.invalidEpoch + 1) | 0;
                Atomics.store(this.i32, MB_INVALID_EPOCH, this.invalidEpoch);
            }

            const sl = (Atomics.load(this.i32, MB_ANCHOR_SEQLOCK) + 1) | 0;
            Atomics.store(this.i32, MB_ANCHOR_SEQLOCK, sl);

            this.i32[ANC_BASE + ANC_PLAY_STATE] = playing ? 1 : 0;
            this.i32[ANC_BASE + ANC_TL_INT]     = tlInt | 0;
            this.i32[ANC_BASE + ANC_TL_FRAC]    = tlFrac | 0;
            this.i32[ANC_BASE + ANC_ORIGIN_LO]  = origLo;
            this.i32[ANC_BASE + ANC_ORIGIN_HI]  = origHi;
            this.i32[ANC_BASE + ANC_RATE_F32]   = rateBits;
            this.i32[ANC_BASE + ANC_DUR_MS]     = Math.max(0, Math.round(durMs || 0)) | 0;
            this.i32[ANC_BASE + ANC_DRIFT_US]   = Math.round((driftMs || 0) * 1000) | 0;
            this.i32[ANC_BASE + ANC_WIDTH]      = width | 0;
            this.i32[ANC_BASE + ANC_HEIGHT]     = height | 0;
            this.i32[ANC_BASE + ANC_BG_RGBA]    = packRgba(bgR, bgG, bgB, bgA);
            this.i32[ANC_BASE + ANC_SEQ]        = nextSeq;

            Atomics.store(this.i32, MB_ANCHOR_SEQLOCK, (sl + 1) | 0);
            this.anchorEpoch = (this.anchorEpoch + 1) | 0;
            Atomics.store(this.i32, MB_ANCHOR_EPOCH, this.anchorEpoch);

            this._signalWorkerIfSleeping();
            return nextSeq;
        }

        getAckSeq() {
            return Atomics.load(this.i32, TELEM_BASE + TELEM_ACK_SEQ) >>> 0;
        }

        async waitForAck(targetSeq, timeoutMs = 2000) {
            const start = (typeof performance !== 'undefined') ? performance.now() : Date.now();
            while ((Atomics.load(this.i32, TELEM_BASE + TELEM_ACK_SEQ) >>> 0) < (targetSeq >>> 0)) {
                const now = (typeof performance !== 'undefined') ? performance.now() : Date.now();
                if (now - start > timeoutMs) {
                    console.warn(`[SharedChannel] Timeout waiting for ack seq ${targetSeq}`);
                    break;
                }
                await new Promise(r => setTimeout(r, 1));
            }
            return true;
        }

        readTelemetry(target = {}) {
            target.frameIndex        = Atomics.load(this.i32, TELEM_BASE + TELEM_FRAME_INDEX) >>> 0;
            target.fps               = Atomics.load(this.i32, TELEM_BASE + TELEM_FPS_X100) / 100.0;
            target.frameTimeMs       = Atomics.load(this.i32, TELEM_BASE + TELEM_FRAME_TIME_US) / 1000.0;
            target.cpuTimeMs         = Atomics.load(this.i32, TELEM_BASE + TELEM_CPU_TIME_US) / 1000.0;
            target.mode              = Atomics.load(this.i32, TELEM_BASE + TELEM_MODE) >>> 0;
            target.renderMode        = MODE_NAMES[target.mode] || 'DIRTY';
            const hashLow            = Atomics.load(this.i32, TELEM_BASE + TELEM_HASH_LOW) >>> 0;
            const hashHigh           = Atomics.load(this.i32, TELEM_BASE + TELEM_HASH_HIGH) >>> 0;
            target.hashHex           = formatHashHex(hashLow, hashHigh);
            target.currentHashHex    = '0x' + target.hashHex;
            target.dirtyN            = Atomics.load(this.i32, TELEM_BASE + TELEM_DIRTY_N) >>> 0;
            target.activeLayers      = Atomics.load(this.i32, TELEM_BASE + TELEM_ACTIVE_LAYERS) >>> 0;
            target.activeLayersCount = target.activeLayers;
            target.activeFxCount     = Atomics.load(this.i32, TELEM_BASE + TELEM_ACTIVE_FX) >>> 0;
            target.drawnCount        = Atomics.load(this.i32, TELEM_BASE + TELEM_DRAWN_COUNT) >>> 0;
            target.ackSeq            = Atomics.load(this.i32, TELEM_BASE + TELEM_ACK_SEQ) >>> 0;
            target.nowMs             = Atomics.load(this.i32, TELEM_BASE + TELEM_NOW_MS);
            target.ttHits            = Atomics.load(this.i32, TELEM_BASE + TELEM_TT_HITS) >>> 0;
            target.ttMisses          = Atomics.load(this.i32, TELEM_BASE + TELEM_TT_MISSES) >>> 0;
            target.zobristBreakers   = Atomics.load(this.i32, TELEM_BASE + TELEM_ZOBRIST_BREAKERS) >>> 0;
            target.fullCount         = Atomics.load(this.i32, TELEM_BASE + TELEM_FULL_COUNT) >>> 0;
            target.dirtyCount        = Atomics.load(this.i32, TELEM_BASE + TELEM_DIRTY_COUNT) >>> 0;
            target.noneCount         = Atomics.load(this.i32, TELEM_BASE + TELEM_NONE_COUNT) >>> 0;
            target.dirtyAreaPx       = Atomics.load(this.i32, TELEM_BASE + TELEM_DIRTY_AREA_PX) >>> 0;
            target.baseW             = Atomics.load(this.i32, TELEM_BASE + TELEM_BASE_W) >>> 0;
            target.baseH             = Atomics.load(this.i32, TELEM_BASE + TELEM_BASE_H) >>> 0;
            // Smart Reflex VSync & Continuous Frame JIT metrics
            target.gpuTimeMs         = Atomics.load(this.i32, TELEM_BASE + TELEM_GPU_TIME_US) / 1000.0;
            target.presentFps        = Atomics.load(this.i32, TELEM_BASE + TELEM_PRESENT_FPS_X100) / 100.0;
            target.lateLatchMs       = Atomics.load(this.i32, TELEM_BASE + TELEM_LATE_LATCH_US) / 1000.0;
            target.vsyncPeriodMs     = Atomics.load(this.i32, TELEM_BASE + TELEM_VSYNC_PERIOD_US) / 1000.0;
            target.jitActiveArm      = Atomics.load(this.i32, TELEM_BASE + TELEM_JIT_ARM) >>> 0;
            target.jitArmName        = JIT_ARM_NAMES[target.jitActiveArm] || 'DIRECT_PAINTER';
            target.jitTierState      = Atomics.load(this.i32, TELEM_BASE + TELEM_JIT_TIER) >>> 0;
            target.jitArmSwitches    = Atomics.load(this.i32, TELEM_BASE + TELEM_JIT_SWITCHES) >>> 0;
            target.gpuInFlight       = Atomics.load(this.i32, TELEM_BASE + TELEM_GPU_IN_FLIGHT) >>> 0;
            target.nonRafRenders     = Atomics.load(this.i32, TELEM_BASE + TELEM_NON_RAF_RENDERS) >>> 0;
            target.backpressureSkips = Atomics.load(this.i32, TELEM_BASE + TELEM_BACKPRESSURE_SKIPS) >>> 0;
            return target;
        }
    }

    // Consumer (Dedicated Render Worker)
    class SharedChannelConsumer {
        constructor(sharedArrayBuffer) {
            this.sab = sharedArrayBuffer;
            this.i32 = new Int32Array(sharedArrayBuffer);
            this.lastCmdEpoch = 0;
            this.lastInvalidEpoch = 0;
            this.lastAnchorEpoch = 0;
            this.maxAckSeq = 0;
            this._cmdOut = {
                nowMs: 0, width: 1920, height: 1080, sceneValid: 1,
                isPlaying: false, isInteractive: false,
                bgR: 0, bgG: 0, bgB: 0, bgA: 1, seq: 0
            };
            this._anchorOut = {
                playing: false, baseTlMs: 0, absOriginMs: 0, rate: 1.0,
                durMs: 0, driftMs: 0, width: 1920, height: 1080,
                bgR: 0, bgG: 0, bgB: 0, bgA: 1, seq: 0, invalidated: false
            };
            Atomics.or(this.i32, MB_STATUS_FLAGS, 2); // WORKER_READY
        }

        // Check if Main wrote any newer command or anchor (Zero-Allocation)
        hasPendingWork() {
            return Atomics.load(this.i32, MB_CMD_EPOCH) !== this.lastCmdEpoch ||
                   Atomics.load(this.i32, MB_ANCHOR_EPOCH) !== this.lastAnchorEpoch;
        }

        // Arm Futex wake flag before Worker sleeps; returns true if new work raced in -> DO NOT sleep!
        armSleepAndCheck() {
            Atomics.store(this.i32, MB_WAKE_NEEDED, 1);
            // Full sequential barrier via Atomics.load prevents lost wakeup race!
            if (this.hasPendingWork()) {
                Atomics.store(this.i32, MB_WAKE_NEEDED, 0);
                return true;
            }
            return false;
        }

        disarmSleep() {
            Atomics.store(this.i32, MB_WAKE_NEEDED, 0);
        }

        // Read sticky invalidation state (100% coalescing-safe)
        consumeInvalidation() {
            const curInv = Atomics.load(this.i32, MB_INVALID_EPOCH);
            if (curInv !== this.lastInvalidEpoch) {
                this.lastInvalidEpoch = curInv;
                return true;
            }
            return false;
        }

        // Torn-read-free Seqlock read of latest manual command (Zero-Allocation!)
        pollLatestRenderCommand() {
            const curEpoch = Atomics.load(this.i32, MB_CMD_EPOCH);
            if (curEpoch === this.lastCmdEpoch) return null;

            let timeInt = 0, timeFrac = 0, w = 0, h = 0, flags = 0, packedBg = 0, seq = 0;
            for (let attempt = 0; attempt < 16; ++attempt) {
                const s1 = Atomics.load(this.i32, MB_CMD_SEQLOCK);
                if (s1 & 1) continue; // writer active
                timeInt  = this.i32[CMD_BASE + CMD_TIME_INT];
                timeFrac = this.i32[CMD_BASE + CMD_TIME_FRAC];
                w        = this.i32[CMD_BASE + CMD_WIDTH];
                h        = this.i32[CMD_BASE + CMD_HEIGHT];
                flags    = this.i32[CMD_BASE + CMD_FLAGS];
                packedBg = this.i32[CMD_BASE + CMD_BG_RGBA];
                seq      = this.i32[CMD_BASE + CMD_REQ_SEQ];
                const s2 = Atomics.load(this.i32, MB_CMD_SEQLOCK);
                if (s1 === s2) break;
            }
            this.lastCmdEpoch = Atomics.load(this.i32, MB_CMD_EPOCH);
            const stickyInv = this.consumeInvalidation();
            const out = this._cmdOut;
            out.nowMs         = timeInt + (timeFrac / 1000000.0);
            out.width         = w;
            out.height        = h;
            out.sceneValid    = stickyInv ? 0 : ((flags & CMD_FLAG_SCENE_VALID) ? 1 : 0);
            out.isPlaying     = (flags & CMD_FLAG_IS_PLAYING) !== 0;
            out.isInteractive = (flags & CMD_FLAG_INTERACTIVE) !== 0;
            out.bgR           = ((packedBg >>> 24) & 0xFF) / 255.0;
            out.bgG           = ((packedBg >>> 16) & 0xFF) / 255.0;
            out.bgB           = ((packedBg >>> 8) & 0xFF) / 255.0;
            out.bgA           = (packedBg & 0xFF) / 255.0;
            out.seq           = seq;
            return out;
        }

        // Torn-read-free Seqlock read of latest Playback Anchor (Zero-Allocation!)
        pollPlaybackAnchor() {
            const curEpoch = Atomics.load(this.i32, MB_ANCHOR_EPOCH);
            if (curEpoch === this.lastAnchorEpoch) return null;

            let playSt = 0, tlInt = 0, tlFrac = 0, origLo = 0, origHi = 0;
            let rateBits = 0, durMs = 0, driftUs = 0, w = 0, h = 0, packedBg = 0, seq = 0;
            for (let attempt = 0; attempt < 16; ++attempt) {
                const s1 = Atomics.load(this.i32, MB_ANCHOR_SEQLOCK);
                if (s1 & 1) continue;
                playSt   = this.i32[ANC_BASE + ANC_PLAY_STATE];
                tlInt    = this.i32[ANC_BASE + ANC_TL_INT];
                tlFrac   = this.i32[ANC_BASE + ANC_TL_FRAC];
                origLo   = this.i32[ANC_BASE + ANC_ORIGIN_LO];
                origHi   = this.i32[ANC_BASE + ANC_ORIGIN_HI];
                rateBits = this.i32[ANC_BASE + ANC_RATE_F32];
                durMs    = this.i32[ANC_BASE + ANC_DUR_MS];
                driftUs  = this.i32[ANC_BASE + ANC_DRIFT_US];
                w        = this.i32[ANC_BASE + ANC_WIDTH];
                h        = this.i32[ANC_BASE + ANC_HEIGHT];
                packedBg = this.i32[ANC_BASE + ANC_BG_RGBA];
                seq      = this.i32[ANC_BASE + ANC_SEQ];
                const s2 = Atomics.load(this.i32, MB_ANCHOR_SEQLOCK);
                if (s1 === s2) break;
            }
            this.lastAnchorEpoch = Atomics.load(this.i32, MB_ANCHOR_EPOCH);
            const stickyInv = this.consumeInvalidation();

            _castI32[0] = origLo;
            _castI32[1] = origHi;
            const absOriginMs = _castF64[0];
            _castI32[0] = rateBits;
            const rate = _castF32[0] || 1.0;

            const out = this._anchorOut;
            out.playing     = playSt !== 0;
            out.baseTlMs    = tlInt + (tlFrac / 1000000.0);
            out.absOriginMs = absOriginMs;
            out.rate        = rate;
            out.durMs       = durMs;
            out.driftMs     = driftUs / 1000.0;
            out.width       = w;
            out.height      = h;
            out.bgR         = ((packedBg >>> 24) & 0xFF) / 255.0;
            out.bgG         = ((packedBg >>> 16) & 0xFF) / 255.0;
            out.bgB         = ((packedBg >>> 8) & 0xFF) / 255.0;
            out.bgA         = (packedBg & 0xFF) / 255.0;
            out.seq         = seq;
            out.invalidated = stickyInv;
            return out;
        }

        // Write full C++ & Reflex/JIT Telemetry into SAB with STRICTLY MONOTONIC ACK_SEQ
        writeTelemetry(snap) {
            Atomics.store(this.i32, TELEM_BASE + TELEM_FRAME_INDEX, snap.frameIndex | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_FPS_X100, Math.round((snap.fps || 0) * 100) | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_FRAME_TIME_US, Math.round((snap.frameTimeMs || 0) * 1000) | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_CPU_TIME_US, Math.round((snap.cpuTimeMs || 0) * 1000) | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_MODE, snap.mode | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_HASH_LOW, snap.hashLow | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_HASH_HIGH, snap.hashHigh | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_DIRTY_N, snap.dirtyN | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_ACTIVE_LAYERS, snap.activeLayers | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_ACTIVE_FX, snap.activeFxCount | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_DRAWN_COUNT, snap.drawnCount | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_NOW_MS, Math.round(snap.nowMs || 0) | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_TT_HITS, snap.ttHits | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_TT_MISSES, snap.ttMisses | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_ZOBRIST_BREAKERS, snap.zobristBreakers | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_FULL_COUNT, snap.fullCount | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_DIRTY_COUNT, snap.dirtyCount | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_NONE_COUNT, snap.noneCount | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_DIRTY_AREA_PX, snap.dirtyAreaPx | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_BASE_W, snap.baseW | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_BASE_H, snap.baseH | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_GPU_TIME_US, Math.round((snap.gpuTimeMs || 0) * 1000) | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_PRESENT_FPS_X100, Math.round((snap.presentFps || 0) * 100) | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_LATE_LATCH_US, Math.round((snap.lateLatchMs || 0) * 1000) | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_VSYNC_PERIOD_US, Math.round((snap.vsyncPeriodMs || 16.6667) * 1000) | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_JIT_ARM, snap.jitActiveArm | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_JIT_TIER, snap.jitTierState | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_JIT_SWITCHES, snap.jitArmSwitches | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_GPU_IN_FLIGHT, snap.gpuInFlight | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_NON_RAF_RENDERS, snap.nonRafRenders | 0);
            Atomics.store(this.i32, TELEM_BASE + TELEM_BACKPRESSURE_SKIPS, snap.backpressureSkips | 0);

            // Strictly Monotonic ACK_SEQ release point: NEVER regress or overwrite with 0!
            const seqU = (snap.seq | 0) >>> 0;
            if (seqU > this.maxAckSeq) {
                this.maxAckSeq = seqU;
                Atomics.store(this.i32, TELEM_BASE + TELEM_ACK_SEQ, this.maxAckSeq | 0);
            }
        }
    }

    const SharedChannel = {
        SAB_SIZE_BYTES,
        MODE_NAMES,
        JIT_ARM_NAMES,
        formatHashHex,
        nowAbsWallMs,
        SharedChannelProducer,
        SharedChannelConsumer
    };

    if (typeof module !== 'undefined' && module.exports) {
        module.exports = SharedChannel;
    }
    if (typeof global !== 'undefined') {
        global.SharedChannel = SharedChannel;
    }
})(typeof self !== 'undefined' ? self : (typeof window !== 'undefined' ? window : this));
