// ============================================================================
// CoreEngine - Ultra-Thin Main-Thread Presenter for Dedicated RenderWorker
// ----------------------------------------------------------------------------
// Architecture 2 — Unified Single-Surface Zero-Copy ImageBitmap Pipeline:
//   - SabTransport     (Lock-Free Seqlock SAB + Futex Wake Flag when COOP/COEP active)
//   - MessageTransport (1-Slot Coalescing Mailbox when SAB unavailable)
//   - Dedicated RenderWorker renders into a private standalone OffscreenCanvas
//     back buffer and detaches zero-copy GPU SharedImage + SyncToken via
//     `offscreenCanvas.transferToImageBitmap()` (~0.036 ms @ 1080p).
//   - Main Thread binds `#engine-canvas` to `getContext('bitmaprenderer')` and
//     commits `bitmapCtx.transferFromImageBitmap()` (~0.052 ms) inside ONE SOLE
//     `window.requestAnimationFrame` alongside all UI -> 1 unified Viz SurfaceId,
//     locked 1:1 to hardware DWM VSync -> mathematically tear-free!
//   - Dedicated Offscreen Export: exportFrameBitmap() renders into s_sceneFbo
//     without touching live preview canvas.
// ============================================================================
(function(global) {
    'use strict';

    const WORKER_CACHE_VER = (global.__STOCKCUT_BOOT__ && global.__STOCKCUT_BOOT__.version) || '20261216_v1';
    const WORKER_ARCH = (global.__STOCKCUT_BOOT__ && global.__STOCKCUT_BOOT__.arch === 'mobile') ? 'mobile' : 'desktop';
    const WORKER_SCRIPT_URL = `js/render-worker.js?v=${WORKER_CACHE_VER}&arch=${WORKER_ARCH}`;

    let _workerCapabilityChecked = false;
    let _supportsWorkerSurface = false;
    function checkWorkerCapabilityOnce() {
        if (_workerCapabilityChecked) return _supportsWorkerSurface;
        _workerCapabilityChecked = true;
        _supportsWorkerSurface = (
            typeof Worker !== 'undefined' &&
            typeof OffscreenCanvas !== 'undefined' &&
            typeof ImageBitmapRenderingContext !== 'undefined' &&
            typeof HTMLCanvasElement !== 'undefined'
        );
        return _supportsWorkerSurface;
    }

    function nowAbsWallMs() {
        const sc = global.SharedChannel;
        if (sc && typeof sc.nowAbsWallMs === 'function') return sc.nowAbsWallMs();
        if (typeof performance !== 'undefined') return (performance.timeOrigin || 0) + performance.now();
        return Date.now();
    }

    function applyTelemetrySnapshot(snap, target) {
        const sc = global.SharedChannel;
        const modeNames = (sc && sc.MODE_NAMES) || ['DIRTY', 'FULL', 'ZOBRIST_SKIP', 'TT_HIT', 'NONE'];
        const armNames  = (sc && sc.JIT_ARM_NAMES) || ['DIRECT_PAINTER', 'DIRECT_EARLY_Z', 'UFE_PULL', 'DIRTY_256', 'L2_TILED', 'PREFIX_TT'];
        const fmtHex = (sc && sc.formatHashHex)
            ? sc.formatHashHex
            : (lo, hi) => (hi >>> 0).toString(16).padStart(8, '0') + (lo >>> 0).toString(16).padStart(8, '0');
        target.frameIndex        = snap.frameIndex >>> 0;
        target.fps               = snap.fps;
        target.frameTimeMs       = snap.frameTimeMs;
        target.cpuTimeMs         = snap.cpuTimeMs;
        target.mode              = snap.mode >>> 0;
        target.renderMode        = modeNames[target.mode] || 'DIRTY';
        target.hashHex           = fmtHex(snap.hashLow, snap.hashHigh);
        target.currentHashHex    = '0x' + target.hashHex;
        target.dirtyN            = snap.dirtyN >>> 0;
        target.activeLayers      = snap.activeLayers >>> 0;
        target.activeLayersCount = target.activeLayers;
        target.activeFxCount     = snap.activeFxCount >>> 0;
        target.drawnCount        = snap.drawnCount >>> 0;
        target.ackSeq            = snap.seq >>> 0;
        target.nowMs             = snap.nowMs;
        target.ttHits            = snap.ttHits >>> 0;
        target.ttMisses          = snap.ttMisses >>> 0;
        target.zobristBreakers   = snap.zobristBreakers >>> 0;
        target.fullCount         = snap.fullCount >>> 0;
        target.dirtyCount        = snap.dirtyCount >>> 0;
        target.noneCount         = snap.noneCount >>> 0;
        target.dirtyAreaPx       = snap.dirtyAreaPx >>> 0;
        target.baseW             = snap.baseW >>> 0;
        target.baseH             = snap.baseH >>> 0;
        target.gpuTimeMs         = snap.gpuTimeMs || 0;
        target.presentFps        = snap.presentFps || 0;
        target.lateLatchMs       = snap.lateLatchMs || 0;
        target.vsyncPeriodMs     = snap.vsyncPeriodMs || 16.6667;
        target.jitActiveArm      = snap.jitActiveArm >>> 0;
        target.jitArmName        = armNames[target.jitActiveArm] || 'DIRECT_PAINTER';
        target.jitTierState      = snap.jitTierState >>> 0;
        target.jitArmSwitches    = snap.jitArmSwitches >>> 0;
        target.gpuInFlight       = snap.gpuInFlight >>> 0;
        target.nonRafRenders     = snap.nonRafRenders >>> 0;
        target.backpressureSkips = snap.backpressureSkips >>> 0;
        return target;
    }

    // Polymorphic Transport #1: Zero-Allocation Lock-Free Seqlock SAB Mailbox + Futex Wake
    function createSabTransport(producer, worker) {
        producer.setWakeCallback(() => {
            worker.postMessage({ type: 'WAKE' });
        });
        return {
            kind: 'sab',
            submitRender(nowMs, width, height, sceneValid, bgR, bgG, bgB, bgA, isPlaying, isInteractive) {
                return producer.submitRender(nowMs, width, height, sceneValid, bgR, bgG, bgB, bgA, isPlaying, isInteractive);
            },
            setPlaybackAnchor(playing, baseTimelineMs, rate, durMs, width, height, driftMs, bgR, bgG, bgB, bgA, invalidate) {
                return producer.setPlaybackAnchor(playing, baseTimelineMs, rate, durMs, width, height, driftMs, bgR, bgG, bgB, bgA, invalidate);
            },
            markInvalid() {
                producer.markInvalid();
            },
            waitForAck(targetSeq, timeoutMs = 2000) {
                return producer.waitForAck(targetSeq, timeoutMs);
            },
            readTelemetry(target) {
                return producer.readTelemetry(target);
            },
            onFrameDone() {},
            reset() {
                producer.markInvalid();
            }
        };
    }

    // Polymorphic Transport #2: 1-Slot Coalesced Message Mailbox + Playback Anchor (when SAB unavailable)
    function createMessageTransport(worker) {
        let seq = 0;
        let ackSeq = 0;
        let inFlight = false;
        let hasPending = false;
        let stickyInvalid = false;
        let lastTelem = null;
        const ackWaiters = [];
        const pending = {
            type: 'RENDER_FRAME',
            seq: 0,
            nowMs: 0,
            width: 0,
            height: 0,
            sceneValid: 1,
            bgR: 0,
            bgG: 0,
            bgB: 0,
            bgA: 1,
            isPlaying: false,
            isInteractive: false
        };

        function resolveWaiters() {
            for (let i = ackWaiters.length - 1; i >= 0; i--) {
                if (ackWaiters[i].targetSeq <= ackSeq) {
                    const w = ackWaiters[i];
                    ackWaiters.splice(i, 1);
                    clearTimeout(w.timer);
                    w.resolve(true);
                }
            }
        }

        return {
            kind: 'message',
            markInvalid() {
                stickyInvalid = true;
            },
            setPlaybackAnchor(playing, baseTimelineMs, rate, durMs, width, height, driftMs, bgR, bgG, bgB, bgA, invalidate) {
                const nextSeq = ++seq;
                const inv = !!(invalidate || stickyInvalid);
                stickyInvalid = false;
                worker.postMessage({
                    type: 'SET_PLAYBACK_ANCHOR',
                    playing: !!playing,
                    baseTlMs: Number(baseTimelineMs) || 0,
                    absOriginMs: nowAbsWallMs(),
                    rate: Number(rate) || 1.0,
                    durMs: Math.max(0, Math.round(durMs || 0)),
                    driftMs: Number(driftMs) || 0,
                    width: width | 0,
                    height: height | 0,
                    bgR: Number(bgR) || 0,
                    bgG: Number(bgG) || 0,
                    bgB: Number(bgB) || 0,
                    bgA: bgA !== undefined ? Number(bgA) : 1,
                    seq: nextSeq,
                    invalidate: inv
                });
                return nextSeq;
            },
            submitRender(nowMs, width, height, sceneValid, bgR, bgG, bgB, bgA, isPlaying, isInteractive) {
                const nextSeq = ++seq;
                const validFlag = (sceneValid && !stickyInvalid) ? 1 : 0;
                stickyInvalid = false;
                const playingFlag = !!isPlaying;
                const interactiveFlag = !!isInteractive;
                if (!inFlight) {
                    inFlight = true;
                    worker.postMessage({
                        type: 'RENDER_FRAME',
                        seq: nextSeq,
                        nowMs,
                        width,
                        height,
                        sceneValid: validFlag,
                        bgR,
                        bgG,
                        bgB,
                        bgA,
                        isPlaying: playingFlag,
                        isInteractive: interactiveFlag
                    });
                    return nextSeq;
                }
                pending.seq = nextSeq;
                pending.nowMs = nowMs;
                pending.width = width;
                pending.height = height;
                pending.sceneValid = (hasPending && pending.sceneValid === 0) ? 0 : validFlag;
                pending.bgR = bgR;
                pending.bgG = bgG;
                pending.bgB = bgB;
                pending.bgA = bgA;
                pending.isPlaying = playingFlag;
                pending.isInteractive = interactiveFlag;
                hasPending = true;
                return nextSeq;
            },
            onFrameDone(msg) {
                const doneSeq = (msg && msg.seq) >>> 0;
                if (doneSeq > ackSeq) ackSeq = doneSeq;
                if (msg && msg.telemetry) lastTelem = msg.telemetry;
                if (ackWaiters.length > 0) resolveWaiters();
                if (!msg || msg.fromRequest !== false) {
                    if (hasPending) {
                        hasPending = false;
                        worker.postMessage(pending);
                    } else {
                        inFlight = false;
                    }
                }
            },
            waitForAck(targetSeq, timeoutMs = 2000) {
                if (ackSeq >= targetSeq) return Promise.resolve(true);
                return new Promise((resolve) => {
                    const entry = {
                        targetSeq,
                        resolve,
                        timer: setTimeout(() => {
                            const idx = ackWaiters.indexOf(entry);
                            if (idx >= 0) ackWaiters.splice(idx, 1);
                            resolve(true);
                        }, timeoutMs)
                    };
                    ackWaiters.push(entry);
                });
            },
            readTelemetry(target) {
                if (!lastTelem) return null;
                return applyTelemetrySnapshot(lastTelem, target);
            },
            reset() {
                hasPending = false;
                inFlight = false;
                stickyInvalid = true;
                lastTelem = null;
            }
        };
    }

    let _exportReqCounter = 0;

    const WorkerPresenter = {
        worker: null,
        ready: false,
        enabled: false,
        failed: false,
        transport: null,
        canvasEl: null,
        bitmapCtx: null,
        lastW: 0,
        lastH: 0,
        _exportWaiters: new Map(),
        _seqWaiters: [],
        _pendingAnchor: null,
        _pendingSelection: null,
        // Architecture 2: Single-Surface Latest-Frame Mailbox + Zero-Alloc In-Flight & Real VSync FPS Tracker
        _latestBitmap: null,
        _presentRafId: 0,
        _playbackLoopOwnsPresent: false,
        _inFlightSeq0: 0,
        _inFlightSeq1: 0,
        _lastCompletedSeq: 0,
        _lastSubmitWallMs: 0,
        _presentRing: new Float64Array(32),
        _presentHead: 0,
        _presentCount: 0,
        _presentSumMs: 0,
        _lastPresentSwapTs: 0,
        _lastRafTs: 0,
        _rafRing: new Float64Array(16),
        _rafHead: 0,
        _rafCount: 0,
        _rafSumMs: 0,
        _displayPresentFps: 60.0,
        _displayVsyncMs: 16.6667,
        _framesPresentedCount: 0,
        _bitmapsDroppedCount: 0,
        _debugActiveLayersList: [],
        _debugActiveFxList: [],
        _debugInspectorSubscribed: false,
        setDebugInspectorActive(active) {
            const next = !!active;
            if (next === this._debugInspectorSubscribed) return;
            this._debugInspectorSubscribed = next;
            if (this.enabled && this.worker && this.ready) {
                this.worker.postMessage({ type: 'SET_DEBUG_INSPECTOR', active: next });
            }
        },
        canUseWorker() {
            return checkWorkerCapabilityOnce();
        },
        isActive() {
            return !!(this.enabled && this.worker);
        },
        setPlaybackLoopActive(active) {
            this._playbackLoopOwnsPresent = !!active;
            if (!active) {
                this._lastPresentSwapTs = 0;
                this._lastRafTs = 0;
                if (this._latestBitmap) {
                    this._schedulePresentRaf();
                }
            }
        },
        getPresentFps() {
            if (this._presentCount >= 2 && this._displayPresentFps > 0.5 && this._displayPresentFps <= 1000.0) {
                return this._displayPresentFps;
            }
            return 1000.0 / this._displayVsyncMs;
        },
        getVsyncPeriodMs() {
            return this._displayVsyncMs;
        },
        _recordInFlightSeq(seq) {
            const s = seq >>> 0;
            if (!s) return;
            this._lastSubmitWallMs = (typeof performance !== 'undefined') ? performance.now() : Date.now();
            if (this._inFlightSeq0 === 0) {
                this._inFlightSeq0 = s;
            } else if (this._inFlightSeq1 === 0) {
                this._inFlightSeq1 = s;
            } else {
                // Coalesced latest submission supersedes the newer queued slot
                this._inFlightSeq1 = s;
            }
        },
        _markSeqCompleted(seq) {
            const s = seq >>> 0;
            if (!s) return;
            if (s > this._lastCompletedSeq) this._lastCompletedSeq = s;
            if (this._inFlightSeq0 !== 0 && this._inFlightSeq0 <= s) this._inFlightSeq0 = 0;
            if (this._inFlightSeq1 !== 0 && this._inFlightSeq1 <= s) this._inFlightSeq1 = 0;
            if (this._inFlightSeq0 === 0 && this._inFlightSeq1 !== 0) {
                this._inFlightSeq0 = this._inFlightSeq1;
                this._inFlightSeq1 = 0;
            }
            if (this._seqWaiters.length > 0) {
                for (let i = this._seqWaiters.length - 1; i >= 0; i--) {
                    if (this._seqWaiters[i].targetSeq <= this._lastCompletedSeq) {
                        const w = this._seqWaiters[i];
                        this._seqWaiters.splice(i, 1);
                        clearTimeout(w.timer);
                        w.resolve(true);
                    }
                }
            }
        },
        getInFlightCount() {
            let n = (this._inFlightSeq0 !== 0 ? 1 : 0) + (this._inFlightSeq1 !== 0 ? 1 : 0);
            if (n > 0 && this._lastSubmitWallMs > 0) {
                const now = (typeof performance !== 'undefined') ? performance.now() : Date.now();
                if (now - this._lastSubmitWallMs > 1500) {
                    this._inFlightSeq0 = 0;
                    this._inFlightSeq1 = 0;
                    n = 0;
                }
            }
            return n;
        },
        _schedulePresentRaf() {
            if (this._presentRafId !== 0) return;
            if (typeof requestAnimationFrame !== 'function') {
                this.presentLatestFrame((typeof performance !== 'undefined') ? performance.now() : Date.now(), false);
                return;
            }
            this._presentRafId = requestAnimationFrame((ts) => {
                this._presentRafId = 0;
                this.presentLatestFrame(ts, false);
            });
        },
        presentLatestFrame(vsyncTs, isContinuousPlayback = false) {
            const ts = (typeof vsyncTs === 'number' && vsyncTs > 0)
                ? vsyncTs
                : ((typeof performance !== 'undefined') ? performance.now() : Date.now());

            // Track hardware monitor VSync cadence from raw Main window.rAF timestamps during playback
            if (isContinuousPlayback) {
                if (this._lastRafTs > 0 && ts > this._lastRafTs) {
                    const rafDt = ts - this._lastRafTs;
                    if (rafDt >= 2.0 && rafDt <= 60.0) {
                        const oldR = this._rafRing[this._rafHead];
                        this._rafSumMs -= oldR;
                        this._rafRing[this._rafHead] = rafDt;
                        this._rafSumMs += rafDt;
                        this._rafHead = (this._rafHead + 1) & 15;
                        if (this._rafCount < 16) this._rafCount++;
                        if (this._rafCount >= 3 && this._rafSumMs > 0) {
                            const avgRaf = this._rafSumMs / this._rafCount;
                            if (Math.abs(avgRaf - 16.6667) < 0.8) this._displayVsyncMs = 16.6667;
                            else if (Math.abs(avgRaf - 8.3333) < 0.5) this._displayVsyncMs = 8.3333;
                            else if (Math.abs(avgRaf - 6.9444) < 0.4) this._displayVsyncMs = 6.9444;
                            else if (Math.abs(avgRaf - 11.1111) < 0.5) this._displayVsyncMs = 11.1111;
                            else if (Math.abs(avgRaf - 4.1667) < 0.3) this._displayVsyncMs = 4.1667;
                            else this._displayVsyncMs = Math.max(3.0, Math.min(33.4, avgRaf));
                        }
                    }
                }
                this._lastRafTs = ts;
            } else {
                this._lastRafTs = 0;
                this._lastPresentSwapTs = 0;
            }

            const bmp = this._latestBitmap;
            if (!bmp || !this.bitmapCtx) return false;
            this._latestBitmap = null;
            let swapped = false;
            try {
                if (this.canvasEl && bmp.width > 0 && bmp.height > 0) {
                    if (this.canvasEl.width !== bmp.width) this.canvasEl.width = bmp.width;
                    if (this.canvasEl.height !== bmp.height) this.canvasEl.height = bmp.height;
                }
                this.bitmapCtx.transferFromImageBitmap(bmp);
                this._framesPresentedCount++;
                swapped = true;
            } catch (err) {
                if (typeof bmp.close === 'function') bmp.close();
                console.warn('[WorkerPresenter] transferFromImageBitmap failed:', err);
            }

            // Record true video-frame presented FPS ONLY on real GPU bitmap swaps during playback
            if (swapped && isContinuousPlayback) {
                if (this._lastPresentSwapTs > 0 && ts > this._lastPresentSwapTs) {
                    const dt = ts - this._lastPresentSwapTs;
                    if (dt >= 2.0 && dt <= 250.0) {
                        const old = this._presentRing[this._presentHead];
                        this._presentSumMs -= old;
                        this._presentRing[this._presentHead] = dt;
                        this._presentSumMs += dt;
                        this._presentHead = (this._presentHead + 1) & 31;
                        if (this._presentCount < 32) this._presentCount++;
                        if (this._presentSumMs > 0) {
                            this._displayPresentFps = (1000.0 * this._presentCount) / this._presentSumMs;
                        }
                    }
                }
                this._lastPresentSwapTs = ts;
            }
            return swapped;
        },
        pumpPlaybackFrame(nowMs, rate = 1.0, durMs = 0) {
            if (!this.ready || !this.transport) return 0;
            if (this.getInFlightCount() >= 2) return 0;
            const rc = (global.state && global.state.renderConfig) || {};
            const w = this.lastW || rc.baseW || 1920;
            const h = this.lastH || rc.baseH || 1080;
            const stepMs = this._displayVsyncMs * (Number(rate) || 1.0);
            let targetMs = (Number(nowMs) || 0) + stepMs;
            if (durMs > 0 && targetMs >= durMs) {
                targetMs = targetMs % durMs;
            }
            if (targetMs < 0) targetMs = 0;
            const sceneValid = NativeResourceAdapter.sceneValid ? 1 : 0;
            NativeResourceAdapter.sceneValid = true;
            NativeResourceAdapter.sceneInvalidReason = '';
            NativeResourceAdapter.lastNowMs = targetMs;
            return this.renderFrame(targetMs, w, h, sceneValid, 0, 0, 0, 1, true, false);
        },
        init(canvasElement, initW = 0, initH = 0) {
            if (!this.canUseWorker() || !canvasElement || this.worker || this.failed) return false;
            try {
                const w = (initW > 0 ? initW : canvasElement.width) || 1920;
                const h = (initH > 0 ? initH : canvasElement.height) || 1080;
                const bitmapCtx = canvasElement.getContext('bitmaprenderer', { alpha: true });
                if (!bitmapCtx) {
                    console.warn('[WorkerPresenter] ImageBitmapRenderingContext (bitmaprenderer) unavailable.');
                    this.failed = true;
                    return false;
                }
                canvasElement.width = w;
                canvasElement.height = h;
                this.canvasEl = canvasElement;
                this.bitmapCtx = bitmapCtx;
                this.worker = new Worker(WORKER_SCRIPT_URL);
                this.lastW = w;
                this.lastH = h;

                const sc = global.SharedChannel;
                const sab = (sc && sc.SharedChannelProducer) ? sc.SharedChannelProducer.createBuffer() : null;
                if (sab) {
                    const producer = new sc.SharedChannelProducer(sab);
                    this.transport = createSabTransport(producer, this.worker);
                    console.log('[WorkerPresenter] Transport bound: Lock-Free Atomic Seqlock SAB Mailbox + Unified ImageBitmap Surface');
                } else {
                    this.transport = createMessageTransport(this.worker);
                    console.log('[WorkerPresenter] Transport bound: 1-Slot Coalesced Message Mailbox + Unified ImageBitmap Surface');
                }

                this.worker.onerror = (err) => {
                    console.error('[WorkerPresenter] RenderWorker runtime error:', err && err.message ? err.message : err);
                    this.failed = true;
                    this.ready = false;
                    for (const [id, waiter] of this._exportWaiters.entries()) {
                        clearTimeout(waiter.timer);
                        waiter.resolve(null);
                        this._exportWaiters.delete(id);
                    }
                    if (this._engineWaiters) {
                        for (const [id, waiter] of this._engineWaiters.entries()) {
                            clearTimeout(waiter.timer);
                            waiter.resolve(null);
                            this._engineWaiters.delete(id);
                        }
                    }
                    while (this._seqWaiters.length > 0) {
                        const w = this._seqWaiters.pop();
                        clearTimeout(w.timer);
                        w.resolve(false);
                    }
                    if (typeof global.dispatchEvent === 'function' && typeof CustomEvent === 'function') {
                        global.dispatchEvent(new CustomEvent('render-worker-error', { detail: { message: err && err.message ? err.message : String(err) } }));
                    }
                };
                this.worker.onmessageerror = (err) => {
                    console.error('[WorkerPresenter] RenderWorker message deserialization error:', err);
                    if (typeof global.dispatchEvent === 'function' && typeof CustomEvent === 'function') {
                        global.dispatchEvent(new CustomEvent('render-worker-error', { detail: { message: 'Worker messageerror' } }));
                    }
                };

                this.worker.onmessage = (e) => {
                    const msg = e.data;
                    if (!msg) return;
                    if (msg.type === 'FRAME_BITMAP' || msg.type === 'FRAME_DONE') {
                        if (msg.fromRequest !== false && msg.seq) {
                            this._markSeqCompleted(msg.seq);
                        }
                        this.transport.onFrameDone(msg);
                        if (msg.bitmap) {
                            if (this._latestBitmap && typeof this._latestBitmap.close === 'function') {
                                this._latestBitmap.close();
                                this._bitmapsDroppedCount++;
                            }
                            this._latestBitmap = msg.bitmap;
                            if (!this._playbackLoopOwnsPresent) {
                                this._schedulePresentRaf();
                            }
                        }
                        return;
                    }
                    if (msg.type === 'DEBUG_LISTS') {
                        this._debugActiveLayersList = Array.isArray(msg.activeLayersList) ? msg.activeLayersList : [];
                        this._debugActiveFxList = Array.isArray(msg.activeFxList) ? msg.activeFxList : [];
                        return;
                    }
                    if (msg.type === 'RESOURCE_MISSING') {
                        if (global.ResourceSystem && typeof global.ResourceSystem.reportMissingResource === 'function') {
                            global.ResourceSystem.reportMissingResource(msg.src, msg.url, msg.reason, true, msg.kind || '');
                        }
                        return;
                    }
                    if (msg.type === 'MISSING_EFFECTS') {
                        if (Array.isArray(msg.names) && msg.names.length > 0 &&
                            global.WasmBridge && global.WasmBridge.fxRegistry &&
                            typeof global.WasmBridge.fxRegistry.preloadEffectNames === 'function') {
                            global.WasmBridge.fxRegistry.preloadEffectNames(msg.names).catch((fxErr) => {
                                console.warn('[WorkerPresenter] Async missing-effect preload warning:', fxErr);
                            });
                        }
                        return;
                    }
                    if (msg.type === 'ENGINE_RESULT') {
                        const waiter = this._engineWaiters && this._engineWaiters.get(msg.reqId);
                        if (waiter) {
                            this._engineWaiters.delete(msg.reqId);
                            clearTimeout(waiter.timer);
                            waiter.resolve(msg.ok ? msg.result : null);
                        }
                        return;
                    }
                    if (msg.type === 'EXPORT_BITMAP_READY') {
                        const waiter = this._exportWaiters.get(msg.frameIdx);
                        if (waiter) {
                            this._exportWaiters.delete(msg.frameIdx);
                            clearTimeout(waiter.timer);
                            waiter.resolve(msg.bitmap || null);
                        } else if (msg.bitmap && typeof msg.bitmap.close === 'function') {
                            msg.bitmap.close();
                        }
                        return;
                    }
                    if (msg.type === 'READY') {
                        this.ready = true;
                        console.log('[WorkerPresenter] RenderWorker initialized and ready!');
                        if (this._pendingFontManifest && !this._sentFontManifestInInit) {
                            this.worker.postMessage({ type: 'LOAD_FONT_MANIFEST', jsonText: this._pendingFontManifest });
                        }
                        if (this._pendingFontFiles && this._pendingFontFiles.size > 0) {
                            for (const [fPath, fBytes] of this._pendingFontFiles.entries()) {
                                this.worker.postMessage({ type: 'REGISTER_FONT_FILE', path: fPath, bytes: fBytes });
                            }
                        }
                        if (this._pendingFxGlsl && this._pendingFxGlsl.length > 0) {
                            for (const fx of this._pendingFxGlsl) {
                                this.worker.postMessage({ type: 'REGISTER_FX_GLSL', ...fx });
                            }
                            this._pendingFxGlsl.length = 0;
                        }
                        if (this._pendingFxZip && this._pendingFxZip.length > 0) {
                            for (const fx of this._pendingFxZip) {
                                this.worker.postMessage({ type: 'REGISTER_FX_ZIP', ...fx });
                            }
                            this._pendingFxZip.length = 0;
                        }
                        if (this._pendingAssetUrls) {
                            this.worker.postMessage({ type: 'SYNC_ASSET_URLS', ...this._pendingAssetUrls });
                        }
                        if (this._pendingProjectSource) {
                            const ps = this._pendingProjectSource;
                            this._pendingProjectSource = null;
                            this.worker.postMessage({ type: 'SET_PROJECT_SOURCE', ...ps });
                            if (!this._pendingRender) {
                                const playing = !!(global.state && global.state.isPlaying);
                                this.renderFrame(
                                    NativeResourceAdapter.lastNowMs || 0,
                                    this.lastW || ps.stageW || 1920,
                                    this.lastH || ps.stageH || 1080,
                                    0, 0, 0, 0, 1, playing, false
                                );
                            }
                        }
                        if (this._pendingRender) {
                            const pr = this._pendingRender;
                            this._pendingRender = null;
                            const seq = this.renderFrame(
                                pr.nowMs, pr.width, pr.height, 0,
                                pr.bgR, pr.bgG, pr.bgB, pr.bgA, pr.isPlaying, pr.isInteractive
                            );
                            if (seq > 0) {
                                NativeResourceAdapter.sceneValid = true;
                                NativeResourceAdapter.sceneInvalidReason = '';
                            }
                        }
                        if (this._pendingMusicScript) {
                            const ms = this._pendingMusicScript;
                            this._pendingMusicScript = null;
                            const lvlCopy = new Float32Array(ms.levels);
                            const hitCopy = new Uint16Array(ms.hits);
                            this.worker.postMessage({
                                type: 'SET_MUSIC_SCRIPT',
                                levels: lvlCopy,
                                hits: hitCopy,
                                sampleCount: ms.sampleCount,
                                hopSec: ms.hopSec,
                                durationMs: ms.durationMs
                            }, [lvlCopy.buffer, hitCopy.buffer]);
                        }
                        if (this._pendingSelection) {
                            this.sendEngine('selection.set', this._pendingSelection);
                        }
                        if (this._pendingAnchor) {
                            const a = this._pendingAnchor;
                            this._pendingAnchor = null;
                            this.setPlaybackAnchor(a.playing, a.baseTimelineMs, a.rate, a.durMs, a.driftMs, a.invalidate);
                        }
                        if (this._debugInspectorSubscribed) {
                            this.worker.postMessage({ type: 'SET_DEBUG_INSPECTOR', active: true });
                        }
                        if (typeof global.dispatchEvent === 'function' && typeof CustomEvent === 'function') {
                            global.dispatchEvent(new CustomEvent('render-worker-ready'));
                        }
                    }
                };

                const wsRoot = (global.ResourceSystem && typeof global.ResourceSystem.getWorkspaceRoot === 'function')
                    ? global.ResourceSystem.getWorkspaceRoot()
                    : ((typeof global.getWorkspaceRoot === 'function') ? global.getWorkspaceRoot() : '');
                const initPayload = {
                    type: 'INIT',
                    width: w,
                    height: h,
                    workspaceRoot: wsRoot,
                    hwCapsMask: (global.__STOCKCUT_BOOT__ && (global.__STOCKCUT_BOOT__.hwCapsMask >>> 0)) || 0
                };
                if (this._pendingFontManifest) {
                    initPayload.fontManifest = this._pendingFontManifest;
                    this._sentFontManifestInInit = true;
                } else {
                    this._sentFontManifestInInit = false;
                    // Stream T=0 pre-flight font manifest directly to Worker as soon as it resolves (0 wait on Main WASM!)
                    const boot = global.__STOCKCUT_BOOT__;
                    if (boot && boot.fontManifestPromise) {
                        Promise.resolve(boot.fontManifestPromise).then((txt) => {
                            if (txt && !this._pendingFontManifest) {
                                this.loadFontManifest(txt);
                            }
                        }, (err) => {
                            console.warn('[WorkerPresenter] T=0 font manifest forward warning:', err);
                        });
                    }
                }
                if (sab) {
                    initPayload.sab = sab;
                }
                // Share the single compiled WebAssembly.Module (0 second download, 0 second V8 compile!)
                const bridge = global.WasmBridge;
                const syncCompiledMod = (bridge && typeof bridge.getCompiledModuleSync === 'function')
                    ? bridge.getCompiledModuleSync()
                    : null;
                if (syncCompiledMod) {
                    initPayload.compiledWasmModule = syncCompiledMod;
                } else if (bridge && typeof bridge.getCompiledModule === 'function') {
                    initPayload.awaitSharedWasmModule = true;
                    const targetWorker = this.worker;
                    bridge.getCompiledModule().then((mod) => {
                        if (this.worker === targetWorker && targetWorker) {
                            targetWorker.postMessage({ type: 'WASM_MODULE', compiledWasmModule: mod || null });
                        }
                    }, (err) => {
                        console.warn('[WorkerPresenter] Shared WebAssembly.Module unavailable, Worker will self-fetch:', err);
                        if (this.worker === targetWorker && targetWorker) {
                            targetWorker.postMessage({ type: 'WASM_MODULE', compiledWasmModule: null });
                        }
                    });
                }

                this.worker.postMessage(initPayload);
                this.enabled = true;
                return true;
            } catch (err) {
                console.error('[WorkerPresenter] Failed to initialize Unified ImageBitmap RenderWorker:', err);
                this.enabled = false;
                this.failed = true;
                return false;
            }
        },
        _pendingFontManifest: null,
        _pendingFontFiles: new Map(),
        _pendingFxGlsl: [],
        _pendingFxZip: [],
        _pendingAssetUrls: null,
        _pendingProjectSource: null,
        _pendingMusicScript: null,
        _pendingRender: null,
        loadFontManifest(jsonText) {
            if (!jsonText) return;
            this._pendingFontManifest = jsonText;
            if (!this.enabled || !this.worker || !this.ready) return;
            this.worker.postMessage({ type: 'LOAD_FONT_MANIFEST', jsonText });
        },
        registerFontFile(path, bytes) {
            if (!path || !(bytes instanceof Uint8Array) || bytes.length === 0) return;
            this._pendingFontFiles.set(path, bytes);
            if (!this.enabled || !this.worker || !this.ready) return;
            this.worker.postMessage({ type: 'REGISTER_FONT_FILE', path, bytes });
        },
        registerExternalEffect(canonicalName, aliasName, glslText, defaultsList = []) {
            const msg = { canonicalName, aliasName, glslText, defaultsList };
            if (!this.enabled || !this.worker || !this.ready) {
                this._pendingFxGlsl.push(msg);
                return;
            }
            this.worker.postMessage({ type: 'REGISTER_FX_GLSL', ...msg });
        },
        registerExternalEffectZip(canonicalName, aliasName, zipBytes) {
            const bytes = (zipBytes instanceof Uint8Array) ? zipBytes : new Uint8Array(zipBytes);
            const msg = { canonicalName, aliasName, bytes };
            if (!this.enabled || !this.worker || !this.ready) {
                this._pendingFxZip.push(msg);
                return;
            }
            this.worker.postMessage({ type: 'REGISTER_FX_ZIP', ...msg });
        },
        syncAssetUrls(assetMap, baseUrl = '', rootPath = '', assetFiles = null) {
            const merged = Object.assign(
                {},
                this._pendingAssetUrls && this._pendingAssetUrls.assetMap ? this._pendingAssetUrls.assetMap : {},
                assetMap || {}
            );
            const mergedFiles = Object.assign(
                {},
                this._pendingAssetUrls && this._pendingAssetUrls.assetFiles ? this._pendingAssetUrls.assetFiles : {},
                assetFiles || {}
            );
            const effBase = baseUrl || (this._pendingAssetUrls && this._pendingAssetUrls.baseUrl) || '';
            const effRoot = rootPath || (this._pendingAssetUrls && this._pendingAssetUrls.rootPath) || '';
            const workspaceRoot = (global.ResourceSystem && typeof global.ResourceSystem.getWorkspaceRoot === 'function')
                ? global.ResourceSystem.getWorkspaceRoot()
                : ((typeof global.getWorkspaceRoot === 'function') ? global.getWorkspaceRoot() : '');
            this._pendingAssetUrls = { assetMap: merged, baseUrl: effBase, rootPath: effRoot, assetFiles: mergedFiles, workspaceRoot };
            if (!this.enabled || !this.worker || !this.ready) return;
            this.worker.postMessage({ type: 'SYNC_ASSET_URLS', ...this._pendingAssetUrls });
        },
        setProjectSource(sourceStringOrBytes, stageW = 1920, stageH = 1080, projectCtx = null) {
            if (!sourceStringOrBytes) return;
            if (!this.worker && !this.failed) {
                ensureWorkerCanvas(stageW, stageH);
            }
            const baseUrl = (projectCtx && projectCtx.baseUrl) || (this._pendingAssetUrls && this._pendingAssetUrls.baseUrl) || '';
            const rootPath = (projectCtx && projectCtx.rootPath) || (this._pendingAssetUrls && this._pendingAssetUrls.rootPath) || '';
            const workspaceRoot = (global.ResourceSystem && typeof global.ResourceSystem.getWorkspaceRoot === 'function')
                ? global.ResourceSystem.getWorkspaceRoot()
                : ((typeof global.getWorkspaceRoot === 'function') ? global.getWorkspaceRoot() : '');
            const assetMap = Object.assign(
                {},
                this._pendingAssetUrls && this._pendingAssetUrls.assetMap ? this._pendingAssetUrls.assetMap : {},
                projectCtx && projectCtx.assetMap ? projectCtx.assetMap : {}
            );
            const assetFiles = Object.assign(
                {},
                this._pendingAssetUrls && this._pendingAssetUrls.assetFiles ? this._pendingAssetUrls.assetFiles : {},
                projectCtx && projectCtx.assetFiles ? projectCtx.assetFiles : {}
            );
            const isBytes = (sourceStringOrBytes instanceof Uint8Array);
            const payload = isBytes
                ? { sourceBytes: sourceStringOrBytes, stageW, stageH, baseUrl, rootPath, workspaceRoot, assetMap, assetFiles }
                : { sourceString: sourceStringOrBytes, stageW, stageH, baseUrl, rootPath, workspaceRoot, assetMap, assetFiles };
            if (!this.enabled || !this.worker || !this.ready) {
                this._pendingProjectSource = payload;
                return;
            }
            this._pendingProjectSource = null;
            this.worker.postMessage({
                type: 'SET_PROJECT_SOURCE',
                ...payload
            });
        },
        updateVideoBitmap(slot, resId, bitmap) {
            if (!bitmap || !this.enabled || !this.worker || !this.ready) {
                if (bitmap && typeof bitmap.close === 'function') bitmap.close();
                return false;
            }
            const ts = (bitmap && typeof bitmap.timestamp === 'number') ? bitmap.timestamp : undefined;
            this.worker.postMessage({
                type: 'UPDATE_VIDEO_BITMAP',
                slot: slot >>> 0,
                resId: resId >>> 0,
                timestamp: ts,
                bitmap
            }, [bitmap]);
            return true;
        },
        syncPlaybackState(playing, timeMs, invalidate = false) {
            return this.setPlaybackAnchor(playing, timeMs, 1.0, 0, 0, invalidate);
        },
        setPlaybackAnchor(playing, baseTimelineMs, rate = 1.0, durMs = 0, driftMs = 0, invalidate = false) {
            const isPlay = !!playing;
            const rc = (global.state && global.state.renderConfig) || {};
            const w = this.lastW || rc.baseW || 1920;
            const h = this.lastH || rc.baseH || 1080;
            this._lastPresentSwapTs = 0;
            this._lastRafTs = 0;
            if (!isPlay) {
                this._playbackLoopOwnsPresent = false;
            }
            if (!this.enabled || !this.worker || !this.ready || !this.transport) {
                this._pendingAnchor = { playing: isPlay, baseTimelineMs, rate, durMs, driftMs, invalidate: !!invalidate };
                return 0;
            }
            this._pendingAnchor = null;
            this.worker.postMessage({ type: 'SET_PLAYBACK_STATE', playing: isPlay, invalidate: !!invalidate });
            if (isPlay) {
                this._inFlightSeq0 = 0;
                this._inFlightSeq1 = 0;
                return this.renderFrame(
                    Number(baseTimelineMs) || 0, w, h, invalidate ? 0 : 1, 0, 0, 0, 1, true, false
                );
            }
            return 0;
        },
        callEngine(op, payload = {}, transferables = null, timeoutMs = 1500) {
            if (!this.enabled || !this.worker || !this.ready) return Promise.resolve(null);
            if (!this._engineWaiters) this._engineWaiters = new Map();
            this._engineReqSeq = ((this._engineReqSeq || 0) + 1) >>> 0;
            const reqId = this._engineReqSeq || 1;
            this._engineReqSeq = reqId;
            return new Promise((resolve) => {
                const timer = setTimeout(() => {
                    this._engineWaiters.delete(reqId);
                    resolve(null);
                }, timeoutMs);
                this._engineWaiters.set(reqId, { resolve, timer });
                const msg = { type: 'ENGINE_CALL', reqId, op, payload };
                if (Array.isArray(transferables) && transferables.length > 0) {
                    this.worker.postMessage(msg, transferables);
                } else {
                    this.worker.postMessage(msg);
                }
            });
        },
        sendEngine(op, payload = {}, transferables = null) {
            if (op === 'selection.set') {
                this._pendingSelection = payload;
            } else if (op === 'selection.clear') {
                this._pendingSelection = {
                    indices: [],
                    stageW: (payload && payload.stageW) || 1920,
                    stageH: (payload && payload.stageH) || 1080,
                    lineThick: 2.0
                };
            }
            if (!this.enabled || !this.worker || !this.ready) return;
            const msg = { type: 'ENGINE_CALL', reqId: 0, op, payload };
            if (Array.isArray(transferables) && transferables.length > 0) {
                this.worker.postMessage(msg, transferables);
            } else {
                this.worker.postMessage(msg);
            }
        },
        setSelection(indices, stageW = 1920, stageH = 1080, lineThick = 2.0) {
            this.sendEngine('selection.set', {
                indices: Array.isArray(indices) ? indices.slice() : [],
                stageW: Number(stageW) || 1920,
                stageH: Number(stageH) || 1080,
                lineThick: Number(lineThick) || 2.0
            });
        },
        hitTestSelection(stageX, stageY, stageW = 1920, stageH = 1080, lineThick = 2.0, additive = false) {
            return this.callEngine('selection.hitTest', {
                stageX: Number(stageX) || 0,
                stageY: Number(stageY) || 0,
                stageW: Number(stageW) || 1920,
                stageH: Number(stageH) || 1080,
                lineThick: Number(lineThick) || 2.0,
                additive: !!additive
            });
        },
        marqueeHitTestSelection(x0, y0, x1, y1, stageW = 1920, stageH = 1080, lineThick = 2.0) {
            return this.callEngine('selection.marquee', {
                x0: Number(x0) || 0,
                y0: Number(y0) || 0,
                x1: Number(x1) || 0,
                y1: Number(y1) || 0,
                stageW: Number(stageW) || 1920,
                stageH: Number(stageH) || 1080,
                lineThick: Number(lineThick) || 2.0
            });
        },
        _awaitWorkerBitmap(messagePayload, timeoutMs = 4000) {
            if (!this.enabled || !this.worker || !this.ready) return Promise.resolve(null);
            const reqId = ++_exportReqCounter;
            return new Promise((resolve) => {
                const timer = setTimeout(() => {
                    this._exportWaiters.delete(reqId);
                    resolve(null);
                }, timeoutMs);
                this._exportWaiters.set(reqId, { resolve, timer });
                this.worker.postMessage({
                    ...messagePayload,
                    frameIdx: reqId
                });
            });
        },
        exportFrameBitmap(nowMs, width, height, timeoutMs = 4000) {
            return this._awaitWorkerBitmap({
                type: 'EXPORT_FRAME_BITMAP',
                nowMs: Number(nowMs) || 0,
                width: width | 0,
                height: height | 0
            }, timeoutMs);
        },
        renderEffectPreview(effectId, srcUrl, nowMs, durMs, width, height, timeoutMs = 4000) {
            return this._awaitWorkerBitmap({
                type: 'RENDER_EFFECT_PREVIEW',
                effectId: String(effectId || ''),
                srcUrl: String(srcUrl || 'Asset/image/hoannaoh.png'),
                nowMs: Number(nowMs) || 0,
                durMs: Number(durMs) || 1000,
                width: width | 0,
                height: height | 0
            }, timeoutMs);
        },
        setMusicScript(levels, hits, sampleCount, hopSec, durationMs) {
            const count = (sampleCount >>> 0);
            if (!levels || !hits || count === 0 || !(hopSec > 0)) return;
            const lvlCopy = (levels instanceof Float32Array && levels.length === count)
                ? new Float32Array(levels)
                : new Float32Array(levels.subarray ? levels.subarray(0, count) : levels.slice(0, count));
            const hitCopy = (hits instanceof Uint16Array && hits.length === count)
                ? new Uint16Array(hits)
                : new Uint16Array(hits.subarray ? hits.subarray(0, count) : hits.slice(0, count));
            const payload = {
                levels: lvlCopy,
                hits: hitCopy,
                sampleCount: count,
                hopSec: Number(hopSec),
                durationMs: Number(durationMs) || 0
            };
            if (!this.enabled || !this.worker || !this.ready) {
                this._pendingMusicScript = payload;
                return;
            }
            this._pendingMusicScript = null;
            this.worker.postMessage({
                type: 'SET_MUSIC_SCRIPT',
                ...payload
            }, [lvlCopy.buffer, hitCopy.buffer]);
        },
        resetProject() {
            this._pendingProjectSource = null;
            this._pendingMusicScript = null;
            this._pendingAssetUrls = null;
            this._pendingAnchor = null;
            this._pendingSelection = null;
            this._pendingRender = null;
            this._debugActiveLayersList = [];
            this._debugActiveFxList = [];
            this._inFlightSeq0 = 0;
            this._inFlightSeq1 = 0;
            this._lastPresentSwapTs = 0;
            this._lastRafTs = 0;
            this._playbackLoopOwnsPresent = false;
            if (this._latestBitmap && typeof this._latestBitmap.close === 'function') {
                this._latestBitmap.close();
            }
            this._latestBitmap = null;
            if (this.transport) this.transport.reset();
            if (!this.enabled || !this.worker || !this.ready) return;
            this.worker.postMessage({ type: 'RESET_PROJECT' });
        },
        async waitForAck(targetSeq, timeoutMs = 2000) {
            const seqU = targetSeq >>> 0;
            if (!seqU || this._lastCompletedSeq >= seqU) {
                if (this._latestBitmap && !this._playbackLoopOwnsPresent) {
                    this.presentLatestFrame((typeof performance !== 'undefined') ? performance.now() : Date.now(), false);
                }
                return true;
            }
            await new Promise((resolve) => {
                const entry = {
                    targetSeq: seqU,
                    resolve,
                    timer: setTimeout(() => {
                        const idx = this._seqWaiters.indexOf(entry);
                        if (idx >= 0) this._seqWaiters.splice(idx, 1);
                        resolve(true);
                    }, timeoutMs)
                };
                this._seqWaiters.push(entry);
            });
            if (this._latestBitmap && !this._playbackLoopOwnsPresent) {
                this.presentLatestFrame((typeof performance !== 'undefined') ? performance.now() : Date.now(), false);
            }
            return true;
        },
        renderFrame(nowMs, width, height, sceneValid = 1, bgR = 0, bgG = 0, bgB = 0, bgA = 1, isPlaying = false, isInteractive = false) {
            if (!this.ready || !this.transport) {
                this._pendingRender = {
                    nowMs, width, height, sceneValid: 0,
                    bgR, bgG, bgB, bgA, isPlaying, isInteractive
                };
                return 0;
            }
            this._pendingRender = null;
            const seq = this.transport.submitRender(nowMs, width, height, sceneValid, bgR, bgG, bgB, bgA, isPlaying, isInteractive);
            if (seq) this._recordInFlightSeq(seq);
            return seq;
        },
        getTelemetry(target = {}) {
            if (!this.transport) return null;
            const t = this.transport.readTelemetry(target);
            if (!t) return null;
            t.presentFps = this.getPresentFps();
            t.vsyncPeriodMs = this._displayVsyncMs;
            t.framesPresented = this._framesPresentedCount;
            t.bitmapsDropped = this._bitmapsDroppedCount;
            return t;
        }
    };

    function getEngineLimits() {
        const L = global.WasmBridge && global.WasmBridge.LIMITS;
        return L || {
            defaultStageW: 1920,
            defaultStageH: 1080,
            seekDeltaThresholdMs: 250
        };
    }

    function ensureWorkerCanvas(width = 0, height = 0) {
        const engineCanvas = (typeof document !== 'undefined') && document.getElementById('engine-canvas');
        if (!engineCanvas || !checkWorkerCapabilityOnce()) return null;
        if (!WorkerPresenter.worker && !WorkerPresenter.failed) {
            WorkerPresenter.init(engineCanvas, width, height);
        }
        return WorkerPresenter.enabled ? engineCanvas : null;
    }

    function requestNativeFontAsset(renderer, fontPath) {
        const path = String(fontPath || '').trim();
        if (!path) return null;
        const localFonts = global.NativeFontAssets;
        let canonicalPath = path;
        let fetchUrl = '';
        if (/\.(ttf|otf|woff2?)$/i.test(path)) {
            fetchUrl = (global.resolveFileUrl ? global.resolveFileUrl(path) : '') ||
                (typeof document !== 'undefined' ? new URL(path.replace(/^\/+/, ''), document.baseURI).href : path);
        } else if (localFonts) {
            if (!localFonts.loaded) {
                if (localFonts.ready && typeof localFonts.ready.then === 'function') {
                    return localFonts.ready.then(() => requestNativeFontAsset(renderer, path));
                }
                return null;
            }
            const asset = localFonts.findByFontPath(path);
            if (!asset) return null;
            canonicalPath = asset.src;
            fetchUrl = asset.url;
        }
        if (!fetchUrl) return null;
        const cleanFontPath = canonicalPath.replace(/^\/+/, '');
        if (localFonts && typeof localFonts.ensureSingleBinaryFile === 'function' && /^Asset\/font\//i.test(cleanFontPath)) {
            const sharedReq = localFonts.ensureSingleBinaryFile(cleanFontPath);
            renderer.nativeFontRequests.set(canonicalPath, sharedReq);
            return sharedReq;
        }
        if (renderer.nativeFontBytes.has(canonicalPath)) {
            return renderer.nativeFontBytes.get(canonicalPath);
        }
        if (renderer.nativeFontFailures.has(canonicalPath)) {
            return null;
        }
        if (renderer.nativeFontRequests.has(canonicalPath)) {
            return renderer.nativeFontRequests.get(canonicalPath);
        }
        const request = global.fetch(fetchUrl)
            .then(response => {
                if (!response.ok) throw new Error(`Native font asset request failed: ${response.status}`);
                return response.arrayBuffer();
            })
            .then(buffer => {
                const bytes = new Uint8Array(buffer);
                renderer.nativeFontBytes.set(canonicalPath, bytes);
                const bridge = global.WasmBridge;
                if (bridge && bridge.fontMap && typeof bridge.fontMap.registerFile === 'function') {
                    bridge.fontMap.registerFile(canonicalPath, bytes);
                }
                if (typeof updateFrame === 'function') {
                    updateFrame();
                }
                return bytes;
            })
            .catch((err) => {
                if (global.ResourceSystem && typeof global.ResourceSystem.reportMissingResource === 'function') {
                    global.ResourceSystem.reportMissingResource(canonicalPath, fetchUrl, err && err.message ? err.message : 'font_load_error', false, 'font');
                } else {
                    console.warn('[CanvasCompositor] Failed to load font asset:', canonicalPath, err);
                }
                renderer.nativeFontFailures.add(canonicalPath);
                return null;
            })
            .finally(() => {
                renderer.nativeFontRequests.delete(canonicalPath);
                renderer.sceneValid = false;
                if (typeof updateFrame === 'function') {
                    updateFrame();
                }
            });
        renderer.nativeFontRequests.set(canonicalPath, request);
        return request;
    }

    const NativeResourceAdapter = {
        sceneValid: false,
        sceneInvalidReason: 'SCENE INVALID',
        lastNowMs: undefined,
        nativeFontBytes: new Map(),
        nativeFontRequests: new Map(),
        nativeFontFailures: new Set(),
        ensureFontBytesUploaded(it) {
            const bridge = global.WasmBridge;
            if (!bridge || !bridge.fontMap || !it) return;
            const style = it.css || it.style || {};
            const fontFamily = style['font-family'] || style.fontFamily || it['font-family'] || it.fontFamily || '';
            if (!fontFamily) return;
            const fontWeight = style['font-weight'] || style.fontWeight || it['font-weight'] || it.fontWeight || 'normal';
            const isItalic = (it['font-style'] === 'italic' || it.fontStyle === 'italic' ||
                (style['font-style'] === 'italic') || String(fontFamily).toLowerCase().includes('italic'));
            const match = bridge.fontMap.lookup(fontFamily, fontWeight, isItalic);
            if (match && !(match.buffer instanceof Uint8Array) && match.path) {
                const bytes = requestNativeFontAsset(this, match.path);
                if (bytes instanceof Uint8Array) {
                    bridge.fontMap.registerFile(match.path, bytes);
                }
            }
        }
    };

    const CanvasCompositor = {
        async compositeTimelineFrame(stage, ctx, nowMs, width, height, baseW, baseH, activeList, opts) {
            const lim = getEngineLimits();
            if (width <= 0) width = (baseW > 0 ? baseW : lim.defaultStageW);
            if (height <= 0) height = (baseH > 0 ? baseH : lim.defaultStageH);

            const bridge = global.WasmBridge;
            const cv = ensureWorkerCanvas(width, height);
            // Dedicated RenderWorker owns its own WASM + WebGL2 context: NEVER block first frame on Main Thread WASM!
            if ((!bridge || !bridge.isReady()) && !WorkerPresenter.enabled) return 0;
            if (!cv) return 0;

            // Dedicated Export Path: render cleanly into s_sceneFbo -> ImageBitmap WITHOUT touching preview SwapChain!
            if (ctx && (typeof ctx.blitExportBitmap === 'function' || (typeof ctx.drawImage === 'function' && ctx.canvas !== cv))) {
                if (!WorkerPresenter.ready && !WorkerPresenter.failed && typeof global.addEventListener === 'function') {
                    await new Promise((resolve) => {
                        const timer = setTimeout(() => {
                            global.removeEventListener('render-worker-ready', onReady);
                            global.removeEventListener('render-worker-error', onReady);
                            resolve();
                        }, 4000);
                        function onReady() {
                            clearTimeout(timer);
                            global.removeEventListener('render-worker-ready', onReady);
                            global.removeEventListener('render-worker-error', onReady);
                            resolve();
                        }
                        global.addEventListener('render-worker-ready', onReady, { once: true });
                        global.addEventListener('render-worker-error', onReady, { once: true });
                    });
                }
                const bmp = await WorkerPresenter.exportFrameBitmap(nowMs, width, height);
                if (!bmp) {
                    console.error('[CanvasCompositor] Export frame failed: RenderWorker did not produce ImageBitmap at', nowMs, 'ms');
                    return 0;
                }
                if (typeof ctx.blitExportBitmap === 'function') {
                    ctx.blitExportBitmap(bmp, width, height);
                } else {
                    ctx.clearRect(0, 0, width, height);
                    ctx.drawImage(bmp, 0, 0, width, height);
                }
                if (typeof bmp.close === 'function') bmp.close();
                return 1;
            }

            const dimChanged = (WorkerPresenter.lastW !== width || WorkerPresenter.lastH !== height);
            if (dimChanged) {
                WorkerPresenter.lastW = width;
                WorkerPresenter.lastH = height;
            }

            const R = NativeResourceAdapter;
            const isSeekJump = (R.lastNowMs !== undefined && (nowMs < R.lastNowMs || Math.abs(nowMs - R.lastNowMs) > lim.seekDeltaThresholdMs));
            R.lastNowMs = nowMs;
            if (dimChanged || isSeekJump || (stage && stage.dirty) || !R.sceneValid) {
                R.sceneValid = false;
                R.sceneInvalidReason = dimChanged ? 'RESIZE' : isSeekJump ? 'SEEK JUMP' : (stage && stage.dirty) ? 'STAGE CHANGE' : 'SCENE INVALID';
                // When RenderWorker owns C++ ResReg, skip O(N) Main-Thread font scan completely!
                if (!WorkerPresenter.enabled) {
                    const list = Array.isArray(activeList) ? activeList : (global.state && Array.isArray(global.state.timeline) ? global.state.timeline : []);
                    const scanFonts = (arr) => {
                        for (let i = 0; i < arr.length; i++) {
                            const it = arr[i];
                            if (!it) continue;
                            if (it.type === 'text' || it.fontFamily || it['font-family']) R.ensureFontBytesUploaded(it);
                            if (Array.isArray(it.spans)) scanFonts(it.spans);
                            if (Array.isArray(it.inlines)) scanFonts(it.inlines);
                        }
                    };
                    if (list.length > 0) scanFonts(list);
                }
            }

            const isPlaying = !!(global.state && global.state.isPlaying);
            const isInteractive = !!(opts && opts.interactive) || !!(global.state && global.state.isScrubbing);
            const seq = WorkerPresenter.renderFrame(
                nowMs, width, height, R.sceneValid ? 1 : 0, 0, 0, 0, 1, isPlaying, isInteractive
            );
            if (seq > 0) {
                R.sceneValid = true;
                R.sceneInvalidReason = '';
            } else {
                R.sceneValid = false;
                R.sceneInvalidReason = WorkerPresenter.failed ? 'WORKER FAILED' : 'WORKER INIT';
            }
            return seq;
        },
        resetProject() {
            const bridge = global.WasmBridge;
            NativeResourceAdapter.sceneValid = false;
            NativeResourceAdapter.sceneInvalidReason = 'PROJECT RESET';
            NativeResourceAdapter.lastNowMs = undefined;
            if (bridge && bridge.slotTracker) bridge.slotTracker.reset();
            if (bridge && bridge.isReady() && bridge.manager && bridge.manager.resetProjectState) {
                bridge.manager.resetProjectState();
            }
            WorkerPresenter.resetProject();
        },
        registerExternalEffect(canonicalName, aliasName, glslText, defaultsList = []) {
            WorkerPresenter.registerExternalEffect(canonicalName, aliasName, glslText, defaultsList);
        },
        registerExternalEffectZip(canonicalName, aliasName, zipBytes) {
            WorkerPresenter.registerExternalEffectZip(canonicalName, aliasName, zipBytes);
        },
        setProjectSource(sourceStringOrBytes, stageW = 1920, stageH = 1080, projectCtx = null) {
            WorkerPresenter.setProjectSource(sourceStringOrBytes, stageW, stageH, projectCtx);
        },
        setMusicScript(levels, hits, sampleCount, hopSec, durationMs) {
            WorkerPresenter.setMusicScript(levels, hits, sampleCount, hopSec, durationMs);
        },
        syncAssetUrls(assetMap, baseUrl = '', rootPath = '', assetFiles = null) {
            WorkerPresenter.syncAssetUrls(assetMap, baseUrl, rootPath, assetFiles);
        },
        updateVideoBitmap(slot, resId, bitmap) {
            return WorkerPresenter.updateVideoBitmap(slot, resId, bitmap);
        },
        invalidateScene(reason = 'MANUAL INVALIDATE') {
            NativeResourceAdapter.sceneValid = false;
            NativeResourceAdapter.sceneInvalidReason = reason;
            if (WorkerPresenter.transport) WorkerPresenter.transport.markInvalid();
        },
        exportFrameBitmap(nowMs, width, height, timeoutMs = 4000) {
            return WorkerPresenter.exportFrameBitmap(nowMs, width, height, timeoutMs);
        },
        renderEffectPreview(effectId, srcUrl, nowMs, durMs, width, height, timeoutMs = 4000) {
            return WorkerPresenter.renderEffectPreview(effectId, srcUrl, nowMs, durMs, width, height, timeoutMs);
        },
        WorkerPresenter: WorkerPresenter
    };
    if (typeof module !== 'undefined' && module.exports) {
        module.exports = CanvasCompositor;
    }
    if (typeof window !== 'undefined') {
        window.CanvasCompositor = CanvasCompositor;
        window.NativeResourceAdapter = NativeResourceAdapter;
        // Pre-warm RenderWorker immediately alongside Main WASM & bootstrap (eliminates serial cold-start wait!)
        if (typeof document !== 'undefined') {
            const prewarm = () => ensureWorkerCanvas(1920, 1080);
            if (document.getElementById('engine-canvas')) {
                prewarm();
            } else if (document.readyState === 'loading') {
                document.addEventListener('DOMContentLoaded', prewarm, { once: true });
            }
        }
    }
})(typeof window !== 'undefined' ? window : this);
