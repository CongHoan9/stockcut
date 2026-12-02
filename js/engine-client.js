// ============================================================================
// js/engine-client.js
// Single Unified Engine Contract (WorkerTransport & InlineTransport)
// ----------------------------------------------------------------------------
// Architectural Invariant ("One Contract for All UI Modules"):
//   - UI modules (selection-tool, debug-inspector, timeline-engine, etc.) call
//     ONLY `EngineClient` and NEVER branch on WorkerPresenter vs WasmBridge.
//   - Both WorkerTransport and InlineTransport execute the EXACT same
//     `EngineKernel.dispatch(op, payload)` logic, guaranteeing 100% parity
//     between Worker execution and Main-Thread fallback / Node tests.
//   - 60 FPS telemetry reads remain zero-allocation (SAB seqlock on Worker,
//     cached TypedArray views on Main).
// ============================================================================
(function (global) {
    'use strict';

    const SELECTION_OPS = new Set([
        'selection.hitTest',
        'selection.marquee',
        'selection.set',
        'selection.clear'
    ]);

    function createWorkerTransport(getWorkerPresenter) {
        const getWp = (typeof getWorkerPresenter === 'function')
            ? getWorkerPresenter
            : () => getWorkerPresenter || null;

        return {
            mode: 'worker',
            isReady() {
                const wp = getWp();
                return Boolean(wp && wp.enabled && wp.ready);
            },
            call(op, payload = {}, transferables = null, timeoutMs = 1500) {
                const wp = getWp();
                if (!wp || typeof wp.callEngine !== 'function') {
                    return Promise.resolve(null);
                }
                return wp.callEngine(op, payload, transferables, timeoutMs);
            },
            send(op, payload = {}, transferables = null) {
                const wp = getWp();
                if (!wp || typeof wp.sendEngine !== 'function') return;
                wp.sendEngine(op, payload, transferables);
            },
            readTelemetry(out) {
                const wp = getWp();
                if (!wp || !wp.enabled || typeof wp.getTelemetry !== 'function') return null;
                return wp.getTelemetry(out);
            },
            getPresentMetrics() {
                const wp = getWp();
                if (!wp || !wp.enabled || !wp.ready) {
                    return { vsyncMs: 0, presentFps: 0 };
                }
                return {
                    vsyncMs: (typeof wp.getVsyncPeriodMs === 'function') ? wp.getVsyncPeriodMs() : 0,
                    presentFps: (typeof wp.getPresentFps === 'function') ? wp.getPresentFps() : 0
                };
            },
            setDebugListsSubscribed(active) {
                const wp = getWp();
                if (wp && typeof wp.setDebugInspectorActive === 'function') {
                    wp.setDebugInspectorActive(!!active);
                }
            },
            getDebugLists() {
                const wp = getWp();
                return {
                    activeLayersList: (wp && Array.isArray(wp._debugActiveLayersList)) ? wp._debugActiveLayersList : [],
                    activeFxList: (wp && Array.isArray(wp._debugActiveFxList)) ? wp._debugActiveFxList : []
                };
            },
            onFrameUpdated() {
                // Worker draws selection overlay atomically inside executeWorkerStep()
            }
        };
    }

    function createInlineTransport(opts = {}) {
        const getKernel = (typeof opts.getKernel === 'function')
            ? opts.getKernel
            : () => opts.kernel || null;
        const isKernelReady = (typeof opts.isReady === 'function')
            ? opts.isReady
            : () => Boolean(getKernel());
        const getCompiledItems = (typeof opts.getCompiledItems === 'function')
            ? opts.getCompiledItems
            : () => (global.state && Array.isArray(global.state.timeline) ? global.state.timeline : null);
        const getStageDimensions = (typeof opts.getStageDimensions === 'function')
            ? opts.getStageDimensions
            : () => {
                const rc = (global.state && global.state.renderConfig) || {};
                return { w: Number(rc.baseW) || 1920, h: Number(rc.baseH) || 1080 };
            };

        function executeOp(op, payload = {}) {
            const kernel = getKernel();
            if (!kernel || !isKernelReady()) return null;
            const res = kernel.dispatch(op, payload);
            if (SELECTION_OPS.has(op)) {
                const st = kernel.selection.getState();
                if (st.indices.length > 0) {
                    kernel.selection.drawOverlay(st.stageW, st.stageH, 0.0, 0.0, st.lineThick);
                } else {
                    kernel.selection.clearOverlay(
                        (payload && payload.stageW) || st.stageW,
                        (payload && payload.stageH) || st.stageH
                    );
                }
            }
            return res;
        }

        return {
            mode: 'main',
            isReady() {
                return Boolean(getKernel() && isKernelReady());
            },
            call(op, payload = {}) {
                try {
                    return Promise.resolve(executeOp(op, payload));
                } catch (err) {
                    return Promise.reject(err);
                }
            },
            send(op, payload = {}) {
                try {
                    executeOp(op, payload);
                } catch (_) {
                    // Best-effort fire-and-forget parity with WorkerTransport
                }
            },
            readTelemetry(out) {
                const kernel = getKernel();
                if (!kernel || !isKernelReady()) return null;
                return kernel.telemetry.readFull(out);
            },
            getPresentMetrics() {
                return { vsyncMs: 0, presentFps: 0 };
            },
            setDebugListsSubscribed(_active) {
                // Inline mode extracts live debug lists on demand at 10Hz
            },
            getDebugLists() {
                const kernel = getKernel();
                if (!kernel || !isKernelReady()) {
                    return { activeLayersList: [], activeFxList: [] };
                }
                const dims = getStageDimensions();
                return kernel.debug.extractLists(getCompiledItems(), dims.w, dims.h);
            },
            onFrameUpdated() {
                const kernel = getKernel();
                if (!kernel || !isKernelReady()) return;
                const st = kernel.selection.getState();
                if (st.indices.length > 0) {
                    kernel.selection.drawOverlay(st.stageW, st.stageH, 0.0, 0.0, st.lineThick);
                }
            }
        };
    }

    function createClient(opts = {}) {
        let _customTransport = opts.transport || null;

        const _defaultWorkerTransport = createWorkerTransport(() =>
            (global.CanvasCompositor && global.CanvasCompositor.WorkerPresenter) || null
        );
        const _defaultInlineTransport = createInlineTransport({
            getKernel: () => (global.WasmBridge && global.WasmBridge.kernel) || null,
            isReady: () => Boolean(global.WasmBridge && typeof global.WasmBridge.isReady === 'function' && global.WasmBridge.isReady())
        });

        function getTransport() {
            if (_customTransport) return _customTransport;
            const wp = global.CanvasCompositor && global.CanvasCompositor.WorkerPresenter;
            if (wp && typeof wp.isActive === 'function' && wp.isActive()) {
                return _defaultWorkerTransport;
            }
            return _defaultInlineTransport;
        }

        return {
            bindTransport(transport) {
                _customTransport = transport || null;
            },
            getTransport,
            mode() {
                const t = getTransport();
                return (t.mode === 'worker' && t.isReady()) ? 'worker' : 'main';
            },
            isReady() {
                return getTransport().isReady();
            },
            call(op, payload = {}, transferables = null, timeoutMs = 1500) {
                return getTransport().call(op, payload, transferables, timeoutMs);
            },
            send(op, payload = {}, transferables = null) {
                getTransport().send(op, payload, transferables);
            },
            selection: {
                hitTest(stageX, stageY, optsHit = {}) {
                    return getTransport().call('selection.hitTest', {
                        stageX: Number(stageX) || 0,
                        stageY: Number(stageY) || 0,
                        stageW: Number(optsHit.stageW) || 1920,
                        stageH: Number(optsHit.stageH) || 1080,
                        lineThick: Number(optsHit.lineThick) || 2.0,
                        additive: !!optsHit.additive
                    });
                },
                marqueeHitTest(x0, y0, x1, y1, optsMarquee = {}) {
                    return getTransport().call('selection.marquee', {
                        x0: Number(x0) || 0,
                        y0: Number(y0) || 0,
                        x1: Number(x1) || 0,
                        y1: Number(y1) || 0,
                        stageW: Number(optsMarquee.stageW) || 1920,
                        stageH: Number(optsMarquee.stageH) || 1080,
                        lineThick: Number(optsMarquee.lineThick) || 2.0
                    });
                },
                set(indices, optsSet = {}) {
                    getTransport().send('selection.set', {
                        indices: Array.isArray(indices) ? indices.slice() : [],
                        stageW: Number(optsSet.stageW) || 1920,
                        stageH: Number(optsSet.stageH) || 1080,
                        lineThick: Number(optsSet.lineThick) || 2.0
                    });
                },
                clear(stageW = 1920, stageH = 1080) {
                    getTransport().send('selection.clear', {
                        stageW: Number(stageW) || 1920,
                        stageH: Number(stageH) || 1080
                    });
                },
                onFrameUpdate() {
                    getTransport().onFrameUpdated();
                }
            },
            debug: {
                setSubscribed(active) {
                    getTransport().setDebugListsSubscribed(!!active);
                },
                getLists() {
                    return getTransport().getDebugLists();
                },
                getActiveLayers() {
                    const lists = getTransport().getDebugLists();
                    return (lists && Array.isArray(lists.activeLayersList)) ? lists.activeLayersList : [];
                },
                getActiveEffects() {
                    const lists = getTransport().getDebugLists();
                    return (lists && Array.isArray(lists.activeFxList)) ? lists.activeFxList : [];
                }
            },
            telemetry: {
                read(out) {
                    const t = getTransport();
                    const res = t.readTelemetry(out);
                    if (res) return res;
                    // Early boot grace: if WorkerTransport is active before first frame lands, allow Main fallback read
                    if (!_customTransport && t.mode === 'worker') {
                        return _defaultInlineTransport.readTelemetry(out);
                    }
                    return null;
                },
                getPresentMetrics() {
                    return getTransport().getPresentMetrics();
                },
                reset() {
                    getTransport().send('telemetry.reset', {});
                    // Keep Main-Thread fallback telemetry clean too when WorkerTransport is active
                    if (!_customTransport && getTransport().mode === 'worker' && _defaultInlineTransport.isReady()) {
                        _defaultInlineTransport.send('telemetry.reset', {});
                    }
                }
            }
        };
    }

    const EngineClient = createClient();
    EngineClient.createClient = createClient;
    EngineClient.createWorkerTransport = createWorkerTransport;
    EngineClient.createInlineTransport = createInlineTransport;

    if (typeof module !== 'undefined' && module.exports) {
        module.exports = EngineClient;
    }
    if (global && typeof global === 'object') {
        global.EngineClient = EngineClient;
    }
})(typeof window !== 'undefined' ? window : (typeof self !== 'undefined' ? self : globalThis));
