// ============================================================================
// js/wasm-bridge.js
// Cáº§u ná»‘i WebAssembly (Zero-Copy Shared Memory Bridge) & Transparent Fallback
// Tinh hoa Stockfish: CÄƒn chá»‰nh bá»™ nhá»› cacheline, 64-bit ALU, SIMD Vectorization
// ============================================================================
(function (global) {
    'use strict';
    // Polynomial string hash trÃ¹ng khá»›p 100% vá»›i timeline-engine.js
    function strHash(s) {
        if (!s) return 0;
        let h = 0;
        for (let i = 0; i < s.length; i++) {
            h = ((h << 5) - h + s.charCodeAt(i)) | 0;
        }
        return h;
    }
    // JS tier (0 neutral,1 static,2 finite,3 continuous) -> C++ MediaTier (0 Static,1 Finite,2 Continuous)
    const NATIVE_TIER = Uint8Array.of(0, 0, 1, 2);
    const ABI_BUILD_VERSION = '20261202_v2';
    let telemetryLayout, sharedLayout, audioEnvelopeLayout, audioPointLayout, audioSyncLayout;
    const effectZoomResult = new Float32Array(3);
    const effectShakeResult = new Float32Array(4);
    const STATE = {
        ready: false,
        instance: null,
        memory: null,
        views: {
            f64: null,
            f32: null,
            u32: null,
            u8: null,
            u64: null
        },
        exports: null,
        dirtyBufPtr: 0,
        areaPtr: 0,
        effectScratchPtr: 0,
        computationCacheInfoPtr: 0,
        magBufPtr: 0,
        sampleBufPtr: 0,
        itemKeysBufPtr: 0,
        itemKeysCapacity: 0,
        projectJsonPtr: 0,
        projectJsonCapacity: 0,
        projectJsonView: null,
        projectDurationResultPtr: 0,
        compositeEffectOrderInputPtr: 0,
        compositeEffectOrderOutputPtr: 0,
        compositeEffectOrderInputFloatView: null,
        compositeEffectOrderInputUintView: null,
        compositeEffectOrderOutputView: null,
        compositeCssColorBufferPtr: 0,
        compositeCssColorResultPtr: 0,
        compositeCssColorBufferView: null,
        compositeCssColorResultView: null,
        timelineSetupInputBufferPtr: 0,
        timelineSetupInputCapacity: 0,
        timelineSetupInputView: null,
        timelineGeometryResultPtr: 0,
        timelineGeometryResultView: null,
        timelineTextStyleResultPtr: 0,
        timelineTextStyleResultView: null,
        timelineTimeResultPtr: 0,
        timelineTimeResultView: null,
        telemetryPtr: 0,
        textInputBufPtr: 0,
        textGlyphsPtr: 0,
        textResultPtr: 0,
        nativeFontInputPtr: 0,
        nativeFontInputCapacity: 0,
        nativeFontUtf8Ptr: 0,
        nativeFontUtf8Capacity: 0,
        nativeFontGlyphsPtr: 0,
        nativeFontGlyphCapacity: 0,
        nativeFontAtlasPtr: 0,
        nativeFontDirtyRectPtr: 0,
        nativeFontKey: 0,
        nativeFontViews: null,
        audioVolumeEnvelopesPtr: 0,
        currentBuf: null,
        mode: 'WASM_SIMD'
    };
    function writeTimelineSetupText(value, offset) {
        if (value === undefined || value === null) return 0;
        const text = String(value);
        const length = text.length;
        if (offset + length > STATE.timelineSetupInputView.length) {
            throw new RangeError('[WasmBridge] Timeline geometry CSS input exceeds native buffer capacity.');
        }
        for (let i = 0; i < length; i++) {
            const code = text.charCodeAt(i);
            STATE.timelineSetupInputView[offset + i] =
                code <= 0x7F ? code : 0x3F;
        }
        return length;
    }
    // ========================================================================
    // ========================================================================
    // Load the matching runtime/WASM pair from one versioned asset path.
    let _initPromise = null;
    function initWasm(wasmUrl = `js/stockcut.wasm?v=${ABI_BUILD_VERSION}`) {
        if (_initPromise) return _initPromise;
        _initPromise = (async () => {
            try {
                let runtimeFactory = global.createStockcutModule;
                if (typeof runtimeFactory !== 'function') {
                    const runtimeUrls = [`js/stockcut_runtime.js?v=${ABI_BUILD_VERSION}`];
                    let runtimeLoadError = null;
                    for (const url of runtimeUrls) {
                        try {
                            await new Promise((resolve, reject) => {
                                const script = document.createElement('script');
                                script.src = url;
                                script.async = true;
                                script.onload = resolve;
                                script.onerror = () => reject(new Error(`Unable to load Emscripten runtime: ${url}`));
                                (document.head || document.documentElement).appendChild(script);
                            });
                            runtimeFactory = global.createStockcutModule;
                            if (typeof runtimeFactory === 'function') break;
                        } catch (error) {
                            runtimeLoadError = error;
                        }
                    }
                    if (typeof runtimeFactory !== 'function') {
                        const detail = runtimeLoadError ? ` ${runtimeLoadError.message}` : '';
                        throw new Error(`Emscripten runtime factory is unavailable.${detail}`);
                    }
                }
                const candidateUrls = [wasmUrl];
                const module = await runtimeFactory({
                    noInitialRun: true,
                    instantiateWasm(imports, successCallback) {
                        (async () => {
                            for (const url of candidateUrls) {
                                if (!url) continue;
                                try {
                                    const resp = await fetch(url);
                                    if (!resp || !resp.ok) continue;
                                    if (typeof WebAssembly.instantiateStreaming === 'function') {
                                        try {
                                            const streamed = await WebAssembly.instantiateStreaming(Promise.resolve(resp.clone()), imports);
                                            successCallback(streamed.instance, streamed.module);
                                            return;
                                        } catch (streamErr) {
                                            console.warn('[WasmBridge] instantiateStreaming fallback to ArrayBuffer:', url, streamErr);
                                        }
                                    }
                                    const buf = await resp.arrayBuffer();
                                    const inst = await WebAssembly.instantiate(buf, imports);
                                    successCallback(inst.instance, inst.module);
                                    return;
                                } catch (fetchErr) {
                                    console.error('[WasmBridge] Failed to load WASM binary from', url, fetchErr);
                                }
                            }
                            throw new Error('[WasmBridge FATAL] Missing stockcut.wasm binary');
                        })().catch(err => console.error('[WasmBridge] instantiateWasm error:', err));
                        return {};
                    }
                });
                if (!module || typeof module !== 'object') {
                    throw new Error('Emscripten runtime did not return a module instance.');
                }
                STATE.instance = module;
                STATE.exports = module;
                if (!module.wasmMemory && (!module.HEAPU8 || !module.HEAPU8.buffer)) {
                    throw new Error('Emscripten runtime did not expose linear memory.');
                }
                STATE.memory = module.wasmMemory || {
                    get buffer() {
                        return module.HEAPU8.buffer;
                    }
                };
                if (!STATE.memory) {
                    throw new Error('Module WebAssembly khÃ´ng cung cáº¥p linear memory.');
                }
                STATE.abi = global.StockcutAbi.bind(module);
                STATE.limits = STATE.abi.limits;
                telemetryLayout = STATE.abi.layouts.Telemetry.index;
                sharedLayout = STATE.abi.layouts.SharedState.index;
                audioEnvelopeLayout = STATE.abi.layouts.VolEnv;
                audioPointLayout = STATE.abi.layouts.VolPt;
                audioSyncLayout = STATE.abi.layouts.SyncInfo.index;
                updateMemoryViews();
                // Khá»Ÿi táº¡o Zobrist Tables & FFT Tables trong Wasm
                const initZobrist = getExport('wasm_zobrist_init');
                if (initZobrist) initZobrist(0x9e3779b97f4a7c15n);
                const initFft = getExport('wasm_fft_init');
                if (initFft) initFft();
                // Truy váº¥n cÃ¡c con trá» tÄ©nh Ä‘Ã£ cáº¥p phÃ¡t tá»« C++ Wasm
                STATE.dirtyBufPtr = callGetter('wasm_get_dirty_buf');
                STATE.areaPtr = callGetter('wasm_get_area_ptr');
                STATE.effectScratchPtr = callGetter('wasm_get_effect_scratch_ptr');
                STATE.computationCacheInfoPtr = callGetter('wasm_get_computation_cache_info_buf');
                STATE.magBufPtr = callGetter('wasm_get_mag_buf');
                STATE.sampleBufPtr = callGetter('wasm_get_sample_buf');
                STATE.itemKeysBufPtr = callGetter('wasm_get_item_keys_buf');
                STATE.itemKeysCapacity = callGetter('wasm_get_item_keys_capacity');
                STATE.telemetryPtr = callGetter('wasm_get_telemetry_ptr');
                STATE.textInputBufPtr = callGetter('wasm_text_get_input_buf');
                STATE.textGlyphsPtr = callGetter('wasm_text_get_glyphs_ptr');
                STATE.textResultPtr = callGetter('wasm_text_get_result_ptr');
                STATE.nativeFontInputPtr = callGetter('wasm_text_font_get_input_buffer_ptr');
                STATE.nativeFontInputCapacity = callGetter('wasm_text_font_get_input_capacity');
                STATE.nativeFontUtf8Ptr = callGetter('wasm_text_font_get_utf8_buffer_ptr');
                STATE.nativeFontUtf8Capacity = callGetter('wasm_text_font_get_utf8_capacity');
                STATE.nativeFontGlyphsPtr = callGetter('wasm_text_font_get_glyph_buffer_ptr');
                STATE.nativeFontGlyphCapacity = callGetter('wasm_text_font_get_glyph_capacity');
                STATE.nativeFontAtlasPtr = callGetter('wasm_text_font_get_atlas_ptr');
                STATE.nativeFontDirtyRectPtr =
                    callGetter('wasm_text_font_get_atlas_dirty_rect_ptr');
                STATE.audioSyncResultPtr = callGetter('wasm_audio_get_sync_result_ptr');
                STATE.audioVolumeEnvelopesPtr = callGetter('wasm_audio_get_volume_envelopes_ptr');
                STATE.sharedStatePtr = callGetter('wasm_get_shared_state_ptr');
                STATE.projectJsonPtr = callGetter('wasm_manager_get_project_json_ptr');
                STATE.projectJsonCapacity = callGetter('wasm_manager_get_project_json_capacity');
                STATE.projectDurationResultPtr = callGetter('wasm_manager_get_project_duration_result_ptr');
                STATE.compositeEffectOrderInputPtr =
                    callGetter('wasm_manager_get_composite_effect_order_input_buffer');
                STATE.compositeEffectOrderOutputPtr =
                    callGetter('wasm_manager_get_composite_effect_order_output_buffer');
                STATE.compositeCssColorBufferPtr =
                    callGetter('wasm_manager_get_composite_css_color_buffer');
                STATE.compositeCssColorResultPtr =
                    callGetter('wasm_manager_get_composite_css_color_result_buffer');
                STATE.timelineSetupInputBufferPtr =
                    callGetter('wasm_manager_get_timeline_setup_input_buffer');
                STATE.timelineSetupInputCapacity =
                    callGetter('wasm_manager_get_timeline_setup_input_capacity');
                STATE.timelineGeometryResultPtr =
                    callGetter('wasm_manager_get_timeline_geometry_result_buffer');
                STATE.timelineTextStyleResultPtr =
                    callGetter('wasm_manager_get_timeline_text_style_result_buffer');
                STATE.timelineTimeResultPtr =
                    callGetter('wasm_manager_get_timeline_time_result_buffer');
                updateMemoryViews();
                STATE.ready = true;
                STATE.mode = 'WASM_SIMD';
                console.log('[WasmBridge] [+] Khởi tạo thành công Stockfish WebAssembly Core Engine (WASM-SIMD128)!');
                if (global.NativeComputeCache) {
                    global.NativeComputeCache.requestPersistentStorage();
                }
                if (typeof window !== 'undefined' && typeof window.dispatchEvent === 'function') {
                    window.dispatchEvent(new CustomEvent('wasm-ready', { detail: { mode: STATE.mode } }));
                }
                return true;
            } catch (e) {
                console.error('[WasmBridge FATAL] Khởi tạo WebAssembly thất bại:', e.message);
                STATE.ready = false;
                STATE.mode = 'CRASHED';
                throw new Error('[WasmBridge FATAL] WebAssembly Core không thể khởi tạo: ' + e.message);
            }
        })();
        return _initPromise;
    }
    function getExport(name) {
        if (!STATE.exports) {
            throw new Error('[WasmBridge FATAL] WebAssembly Core chưa sẵn sàng. Hãy gọi await WasmBridge.whenReady() trước khi dùng API!');
        }
        const fn = STATE.exports[name] || STATE.exports['_' + name];
        if (!fn) {
            throw new Error('[WasmBridge FATAL] Thiếu hàm C++ Wasm: ' + name);
        }
        return fn;
    }
    function getOptionalExport(name) {
        if (!STATE.exports) return null;
        return STATE.exports[name] || STATE.exports['_' + name] || null;
    }
    function callGetter(name) {
        const fn = getExport(name);
        return fn ? fn() : 0;
    }
    // ========================================================================
    // SHARED LINEAR MEMORY TYPEDARRAY VIEWS (ZERO-COPY CORE-DOM)
    // ========================================================================
    const telemetryViews = {
        buffer: null,
        ptr: 0,
        f64: null,
        f32: null,
        u32: null,
        u8: null,
        u64: null
    };
    const textInputViews = { buffer: null, ptr: 0, u32: null };
    const textGlyphsViews = { buffer: null, ptr: 0, f32: null, u32: null };
    const textResultViews = { buffer: null, ptr: 0, f32: null, u32: null };
    const nativeFontViews = {
        buffer: null, input: null, utf8: null, glyphsF32: null, glyphsU32: null,
        atlas: null, dirtyRect: null
    };
    const sharedStateViews = {
        buffer: null,
        ptr: 0,
        dataView: null,
        f64: null,
        u32: null,
        f32: null
    };
    const RENDER_MODE_CODES = {
        DIRTY: 0,
        FULL: 1,
        ZOBRIST_SKIP: 2,
        TT_HIT: 3,
        NONE: 4
    };
    const RENDER_MODE_NAMES = ['DIRTY', 'FULL', 'ZOBRIST_SKIP', 'TT_HIT', 'NONE'];
    function isBufferDetached(buf) {
        if (!buf) return true;
        try {
            return buf.byteLength === 0;
        } catch (_) {
            return true;
        }
    }
    function ensureValidMemory() {
        if (!STATE.ready || !STATE.memory) {
            throw new Error('[WasmBridge FATAL] WebAssembly linear memory is not available!');
        }
        const currentBuf = STATE.memory.buffer;
        if (!STATE.currentBuf || STATE.currentBuf !== currentBuf || isBufferDetached(STATE.currentBuf)) {
            STATE.currentBuf = currentBuf;
            updateMemoryViews();
            return true;
        }
        return false;
    }
    // Queues validated native misses for asynchronous IndexedDB lookup/import.
    function forwardEffectCacheMiss() {
        const exports = STATE.exports || {};
        const infoFn = exports.wasm_computation_cache_last_info || exports._wasm_computation_cache_last_info;
        const payloadFn = exports.wasm_computation_cache_last_payload || exports._wasm_computation_cache_last_payload;
        const transferFn = exports.wasm_computation_cache_transfer_buffer || exports._wasm_computation_cache_transfer_buffer;
        const importFn = exports.wasm_computation_cache_import || exports._wasm_computation_cache_import;
        const persistResultFn = exports.wasm_computation_cache_persist_result ||
            exports._wasm_computation_cache_persist_result;
        const adapter = global.NativeComputeCache;
        if (!infoFn || !payloadFn || !transferFn || !importFn || !adapter ||
            !STATE.computationCacheInfoPtr) return;
        ensureValidMemory();
        infoFn(STATE.computationCacheInfoPtr);
        ensureValidMemory();
        const infoOffset = STATE.computationCacheInfoPtr >> 2;
        const info = STATE.views.u32;
        const keyLow = info[infoOffset] >>> 0;
        const keyHigh = info[infoOffset + 1] >>> 0;
        const domain = info[infoOffset + 2] >>> 0;
        const size = info[infoOffset + 3] >>> 0;
        const checksum = info[infoOffset + 4] >>> 0;
        const hit = info[infoOffset + 5] === 1;
        const persist = info[infoOffset + 6] === 1;
        if (!size || (hit && !persist)) return;
        const payloadPtr = payloadFn();
        ensureValidMemory();
        const payload = STATE.views.u8.subarray(payloadPtr, payloadPtr + size);
        adapter.handleNativeMiss(
            { keyLow, keyHigh, domain, size, checksum, hit, persist },
            payload,
            (low, high, recordDomain, recordSize, recordChecksum, bytes) => {
                ensureValidMemory();
                const transferPtr = transferFn();
                STATE.views.u8.set(bytes, transferPtr);
                return importFn(
                    low, high, recordDomain, recordSize, recordChecksum, transferPtr
                ) === 1;
            },
            (succeeded) => {
                if (!persistResultFn) return;
                ensureValidMemory();
                persistResultFn(keyLow, keyHigh, domain, succeeded ? 1 : 0);
            }
        );
    }
    function updateMemoryViews() {
        if (!STATE.memory) return;
        const buf = STATE.memory.buffer;
        STATE.currentBuf = buf;
        STATE.views.f64 = new Float64Array(buf);
        STATE.views.f32 = new Float32Array(buf);
        STATE.views.u32 = new Uint32Array(buf);
        STATE.views.u8 = new Uint8Array(buf);
        if (STATE.projectJsonPtr && STATE.projectJsonCapacity) {
            STATE.projectJsonView = new Uint8Array(
                buf,
                STATE.projectJsonPtr,
                STATE.projectJsonCapacity
            );
        }
        if (STATE.compositeEffectOrderInputPtr && STATE.compositeEffectOrderOutputPtr) {
            STATE.compositeEffectOrderInputFloatView = new Float64Array(
                buf, STATE.compositeEffectOrderInputPtr, 64 * 3
            );
            STATE.compositeEffectOrderInputUintView = new Uint32Array(
                buf, STATE.compositeEffectOrderInputPtr, 64 * 6
            );
            STATE.compositeEffectOrderOutputView = new Uint32Array(
                buf, STATE.compositeEffectOrderOutputPtr, 64
            );
        }
        if (STATE.compositeCssColorBufferPtr) {
            STATE.compositeCssColorBufferView = new Uint8Array(
                buf,
                STATE.compositeCssColorBufferPtr,
                256
            );
        }
        if (STATE.compositeCssColorResultPtr) {
            STATE.compositeCssColorResultView = new Float64Array(
                buf,
                STATE.compositeCssColorResultPtr,
                4
            );
        }
        if (STATE.timelineSetupInputBufferPtr) {
            STATE.timelineSetupInputView = new Uint8Array(
                buf,
                STATE.timelineSetupInputBufferPtr,
                STATE.timelineSetupInputCapacity
            );
        }
        if (STATE.timelineGeometryResultPtr) {
            STATE.timelineGeometryResultView = new Float64Array(
                buf,
                STATE.timelineGeometryResultPtr,
                6
            );
        }
        if (STATE.timelineTextStyleResultPtr) {
            STATE.timelineTextStyleResultView = new Uint32Array(
                buf,
                STATE.timelineTextStyleResultPtr,
                5
            );
        }
        if (STATE.timelineTimeResultPtr) {
            STATE.timelineTimeResultView = new Float64Array(
                buf,
                STATE.timelineTimeResultPtr,
                2
            );
        }
        if (typeof BigUint64Array !== 'undefined') {
            STATE.views.u64 = new BigUint64Array(buf);
        }
        if (STATE.telemetryPtr) {
            telemetryViews.buffer = buf;
            telemetryViews.ptr = STATE.telemetryPtr;
            telemetryViews.f64 = new Float64Array(buf, STATE.telemetryPtr, STATE.abi.layouts.Telemetry.size / 8);
            telemetryViews.f32 = new Float32Array(buf, STATE.telemetryPtr, STATE.abi.layouts.Telemetry.size / 4);
            telemetryViews.u32 = new Uint32Array(buf, STATE.telemetryPtr, STATE.abi.layouts.Telemetry.size / 4);
            telemetryViews.u8 = new Uint8Array(buf, STATE.telemetryPtr, STATE.abi.layouts.Telemetry.size);
            if (typeof BigUint64Array !== 'undefined') {
                telemetryViews.u64 = new BigUint64Array(buf, STATE.telemetryPtr, STATE.abi.layouts.Telemetry.size / 8);
            }
        }
        if (STATE.textInputBufPtr) {
            textInputViews.buffer = buf;
            textInputViews.ptr = STATE.textInputBufPtr;
            textInputViews.u32 = new Uint32Array(buf, STATE.textInputBufPtr, 4096);
        }
        if (STATE.textGlyphsPtr) {
            textGlyphsViews.buffer = buf;
            textGlyphsViews.ptr = STATE.textGlyphsPtr;
            textGlyphsViews.f32 = new Float32Array(buf, STATE.textGlyphsPtr, 2048 * 8);
            textGlyphsViews.u32 = new Uint32Array(buf, STATE.textGlyphsPtr, 2048 * 8);
        }
        if (STATE.textResultPtr) {
            textResultViews.buffer = buf;
            textResultViews.ptr = STATE.textResultPtr;
            textResultViews.f32 = new Float32Array(buf, STATE.textResultPtr, 16);
            textResultViews.u32 = new Uint32Array(buf, STATE.textResultPtr, 16);
        }
        if (STATE.sharedStatePtr) {
            sharedStateViews.buffer = buf;
            sharedStateViews.ptr = STATE.sharedStatePtr;
            sharedStateViews.dataView = new DataView(buf, STATE.sharedStatePtr, STATE.abi.layouts.SharedState.size);
            sharedStateViews.f64 = new Float64Array(buf, STATE.sharedStatePtr, STATE.abi.layouts.SharedState.size / 8);
            sharedStateViews.u32 = new Uint32Array(buf, STATE.sharedStatePtr, STATE.abi.layouts.SharedState.size / 4);
            sharedStateViews.f32 = new Float32Array(buf, STATE.sharedStatePtr, STATE.abi.layouts.SharedState.size / 4);
        }
        if (STATE.nativeFontInputPtr && STATE.nativeFontUtf8Ptr &&
            STATE.nativeFontGlyphsPtr && STATE.nativeFontAtlasPtr &&
            STATE.nativeFontDirtyRectPtr) {
            nativeFontViews.buffer = buf;
            nativeFontViews.input = new Uint8Array(
                buf, STATE.nativeFontInputPtr, STATE.nativeFontInputCapacity
            );
            nativeFontViews.utf8 = new Uint8Array(
                buf, STATE.nativeFontUtf8Ptr, STATE.nativeFontUtf8Capacity
            );
            nativeFontViews.glyphsF32 = new Float32Array(
                buf, STATE.nativeFontGlyphsPtr, STATE.nativeFontGlyphCapacity * 10
            );
            nativeFontViews.glyphsU32 = new Uint32Array(
                buf, STATE.nativeFontGlyphsPtr, STATE.nativeFontGlyphCapacity * 10
            );
            nativeFontViews.atlas = new Uint8Array(
                buf, STATE.nativeFontAtlasPtr, 2048 * 2048
            );
            nativeFontViews.dirtyRect = new Uint32Array(
                buf, STATE.nativeFontDirtyRectPtr, 4
            );
        }
    }
    function getSharedStateViews() {
        ensureValidMemory();
        if (!STATE.sharedStatePtr) throw new Error('[WasmBridge FATAL] sharedStatePtr null');
        return sharedStateViews;
    }
    function getTelemetryViews() {
        if (!STATE.ready || !STATE.memory) return null;
        ensureValidMemory();
        if (!STATE.telemetryPtr) return null;
        return telemetryViews;
    }
    function getTextInputView() {
        ensureValidMemory();
        if (!STATE.textInputBufPtr) throw new Error('[WasmBridge FATAL] textInputBufPtr null');
        return textInputViews.u32;
    }
    function getTextGlyphsViews() {
        ensureValidMemory();
        if (!STATE.textGlyphsPtr) throw new Error('[WasmBridge FATAL] textGlyphsPtr null');
        return textGlyphsViews;
    }
    function getTextResultViews() {
        ensureValidMemory();
        if (!STATE.textResultPtr) throw new Error('[WasmBridge FATAL] textResultPtr null');
        return textResultViews;
    }
    // ========================================================================
    // STOCKFISH BRIDGE INTERFACE
    // ========================================================================
    // Struct Ä‘á»‡m tÄ©nh dÃ¹ng láº¡i 100% (Zero-Allocation theo phong cÃ¡ch Stockfish)
    const _coalesceResult = { count: 0, area: 0 };
    const _projectDurationResult = {
        durationMs: 0,
        hasPercentTimes: false,
        runtimeStatus: 0,
        hasNativeRenderRuntime: false
    };
    const projectJsonEncoder = new TextEncoder();
    const projectItemsDecoder = new TextDecoder();
    const nativeFontEncoder = new TextEncoder();
    const WasmBridge = {
        init: initWasm,
        whenReady: () => _initPromise || initWasm(),
        isReady: () => STATE.ready,
        STATE: STATE,
        getMode: () => STATE.mode,
        config: {
            _getScratch() {
                const fn = getOptionalExport('wasm_config_get_scratch_ptr');
                return fn ? fn() : 0;
            },
            init() {
                ensureValidMemory();
                const fn = getOptionalExport('wasm_config_init');
                if (fn) fn();
            },
            getJson() {
                ensureValidMemory();
                const fn = getOptionalExport('wasm_config_get_json');
                if (!fn) return null;
                const bufPtr = this._getScratch();
                if (!bufPtr) return null;
                const written = fn(bufPtr, 4096);
                if (!written) return null;
                return projectItemsDecoder.decode(new Uint8Array(STATE.memory.buffer, bufPtr, written));
            },
            setJson(jsonStr) {
                if (!jsonStr) return false;
                ensureValidMemory();
                const fn = getOptionalExport('wasm_config_set_json');
                if (!fn) return false;
                const bufPtr = this._getScratch();
                if (!bufPtr) return false;
                const encoded = projectJsonEncoder.encodeInto(jsonStr, new Uint8Array(STATE.memory.buffer, bufPtr, 4096));
                new Uint8Array(STATE.memory.buffer)[bufPtr + encoded.written] = 0;
                return fn(bufPtr, encoded.written) !== 0;
            },
            getStr(key) {
                if (!key) return '';
                ensureValidMemory();
                const fn = getOptionalExport('wasm_config_get_str');
                if (!fn) return '';
                const scratchPtr = this._getScratch();
                if (!scratchPtr) return '';
                const keyPtr = scratchPtr;
                const keyEncoded = projectJsonEncoder.encodeInto(key, new Uint8Array(STATE.memory.buffer, keyPtr, 256));
                new Uint8Array(STATE.memory.buffer)[keyPtr + keyEncoded.written] = 0;
                const outPtr = scratchPtr + 256;
                const written = fn(keyPtr, outPtr, 512);
                if (!written) return '';
                return projectItemsDecoder.decode(new Uint8Array(STATE.memory.buffer, outPtr, written));
            },
            setStr(key, val) {
                if (!key || val === undefined) return false;
                ensureValidMemory();
                const fn = getOptionalExport('wasm_config_set_str');
                if (!fn) return false;
                const scratchPtr = this._getScratch();
                if (!scratchPtr) return false;
                const keyPtr = scratchPtr;
                const keyEncoded = projectJsonEncoder.encodeInto(key, new Uint8Array(STATE.memory.buffer, keyPtr, 256));
                new Uint8Array(STATE.memory.buffer)[keyPtr + keyEncoded.written] = 0;
                const valPtr = scratchPtr + 256;
                const valEncoded = projectJsonEncoder.encodeInto(String(val), new Uint8Array(STATE.memory.buffer, valPtr, 512));
                new Uint8Array(STATE.memory.buffer)[valPtr + valEncoded.written] = 0;
                return fn(keyPtr, valPtr) !== 0;
            },
            getDouble(key, defaultVal = 0) {
                if (!key) return defaultVal;
                ensureValidMemory();
                const fn = getOptionalExport('wasm_config_get_double');
                if (!fn) return defaultVal;
                const scratchPtr = this._getScratch();
                if (!scratchPtr) return defaultVal;
                const keyPtr = scratchPtr;
                const keyEncoded = projectJsonEncoder.encodeInto(key, new Uint8Array(STATE.memory.buffer, keyPtr, 256));
                new Uint8Array(STATE.memory.buffer)[keyPtr + keyEncoded.written] = 0;
                return fn(keyPtr, defaultVal);
            },
            setDouble(key, val) {
                if (!key || !Number.isFinite(Number(val))) return;
                ensureValidMemory();
                const fn = getOptionalExport('wasm_config_set_double');
                if (!fn) return;
                const scratchPtr = this._getScratch();
                if (!scratchPtr) return;
                const keyPtr = scratchPtr;
                const keyEncoded = projectJsonEncoder.encodeInto(key, new Uint8Array(STATE.memory.buffer, keyPtr, 256));
                new Uint8Array(STATE.memory.buffer)[keyPtr + keyEncoded.written] = 0;
                fn(keyPtr, Number(val));
            }
        },
        doEdit(actionType, jsonText) {
            if (typeof jsonText !== 'string' || !jsonText.length) {
                throw new TypeError('[WasmBridge] Edit payload text is required.');
            }
            ensureValidMemory();
            const bufPtr = STATE.projectJsonPtr;
            const maxLen = STATE.projectJsonCapacity;
            const encoded = projectJsonEncoder.encodeInto(jsonText, new Uint8Array(STATE.memory.buffer, bufPtr, maxLen));
            new Uint8Array(STATE.memory.buffer)[bufPtr + encoded.written] = 0;
            const fn = getOptionalExport('wasm_project_do_edit');
            if (!fn) return false;
            const ok = fn(actionType >>> 0, bufPtr, encoded.written);
            return ok !== 0;
        },
        undo() {
            ensureValidMemory();
            const fn = getOptionalExport('wasm_project_undo');
            return fn ? (fn() !== 0) : false;
        },
        redo() {
            ensureValidMemory();
            const fn = getOptionalExport('wasm_project_redo');
            return fn ? (fn() !== 0) : false;
        },
        canUndo() {
            ensureValidMemory();
            const fn = getOptionalExport('wasm_project_can_undo');
            return fn ? (fn() !== 0) : false;
        },
        canRedo() {
            ensureValidMemory();
            const fn = getOptionalExport('wasm_project_can_redo');
            return fn ? (fn() !== 0) : false;
        },
        getLastDirtyBB() {
            ensureValidMemory();
            const wordFn = getOptionalExport('wasm_project_get_last_dirty_bb_word');
            const blocksFn = getOptionalExport('wasm_pos_get_mask_blocks');
            if (wordFn && blocksFn) {
                const blocks = blocksFn() >>> 0;
                let mask = 0n;
                for (let b = 0; b < blocks; b++) {
                    mask |= BigInt.asUintN(64, wordFn(b)) << BigInt(b * 64);
                }
                return mask;
            }
            const fn = getOptionalExport('wasm_project_get_last_dirty_bb');
            return fn ? fn() : 0n;
        },
        fontMap: {
            loadManifest(jsonText) {
                ensureValidMemory();
                if (typeof window !== 'undefined' && window.CanvasCompositor &&
                    window.CanvasCompositor.WorkerPresenter &&
                    typeof window.CanvasCompositor.WorkerPresenter.loadFontManifest === 'function') {
                    window.CanvasCompositor.WorkerPresenter.loadFontManifest(jsonText);
                }
                const fn = getExport('wasm_font_map_load_manifest');
                if (!fn) return false;
                const encoded = new TextEncoder().encode(jsonText);
                const uploadPtr = getExport('wasm_font_map_get_upload_ptr')();
                const uploadCap = getExport('wasm_font_map_get_upload_capacity')();
                if (encoded.length > uploadCap) return false;
                new Uint8Array(STATE.memory.buffer).set(encoded, uploadPtr);
                return fn(uploadPtr, encoded.length) === 1;
            },
            registerFile(path, bytes) {
                ensureValidMemory();
                if (typeof window !== 'undefined' && window.CanvasCompositor &&
                    window.CanvasCompositor.WorkerPresenter &&
                    typeof window.CanvasCompositor.WorkerPresenter.registerFontFile === 'function') {
                    window.CanvasCompositor.WorkerPresenter.registerFontFile(path, bytes);
                }
                const commitFn = getExport('wasm_font_map_commit_file');
                const uploadPtrFn = getExport('wasm_font_map_get_upload_ptr');
                const uploadCapFn = getExport('wasm_font_map_get_upload_capacity');
                if (!commitFn || !uploadPtrFn || !uploadCapFn) return 0;
                const uploadCap = uploadCapFn();
                if (!(bytes instanceof Uint8Array) || bytes.length === 0 || bytes.length > uploadCap) return 0;
                const uploadPtr = uploadPtrFn();
                new Uint8Array(STATE.memory.buffer).set(bytes, uploadPtr);
                const pathBytes = new TextEncoder().encode(path);
                const pathPtr = uploadPtr + ((bytes.length + 15) & ~15);
                if (pathPtr + pathBytes.length + 1 > uploadPtr + uploadCap) return 0;
                new Uint8Array(STATE.memory.buffer).set(pathBytes, pathPtr);
                new Uint8Array(STATE.memory.buffer)[pathPtr + pathBytes.length] = 0;
                const fileId = commitFn(pathPtr, pathBytes.length, bytes.length);
                if (fileId) {
                    const invalidateTextCaches = getExport('wasm_renderer_invalidate_text_caches');
                    if (invalidateTextCaches) invalidateTextCaches();
                    if (window.CanvasCompositor && typeof window.CanvasCompositor.invalidateScene === 'function') {
                        window.CanvasCompositor.invalidateScene('FONT_LOADED');
                    }
                    if (typeof window.updateFrame === 'function') {
                        window.updateFrame();
                    }
                }
                return fileId;
            },
            resolveFile(family, weight = 400, isItalic = false) {
                ensureValidMemory();
                const fn = getExport('wasm_font_map_resolve_file');
                if (!fn) return 0;
                const famBytes = new TextEncoder().encode(family || '');
                const uploadPtr = getExport('wasm_font_map_get_upload_ptr')();
                new Uint8Array(STATE.memory.buffer).set(famBytes, uploadPtr);
                new Uint8Array(STATE.memory.buffer)[uploadPtr + famBytes.length] = 0;
                return fn(uploadPtr, famBytes.length, Number(weight) || 400, isItalic ? 1 : 0);
            },
            lookup(family, weight = 400, isItalic = false) {
                ensureValidMemory();
                const fileId = this.resolveFile(family, weight, isItalic);
                if (!fileId) return null;
                const uploadPtr = getExport('wasm_font_map_get_upload_ptr')();
                const getPathFn = getExport('wasm_font_map_get_file_path');
                const pathLen = getPathFn ? getPathFn(fileId, uploadPtr, 128) : 0;
                let pathStr = '';
                if (pathLen > 0) {
                    pathStr = new TextDecoder().decode(new Uint8Array(STATE.memory.buffer).subarray(uploadPtr, uploadPtr + pathLen));
                }
                const bufPtr = getExport('wasm_font_map_get_file_buffer_ptr')(fileId);
                const bufSize = getExport('wasm_font_map_get_file_buffer_size')(fileId);
                const fontKey = getExport('wasm_font_map_get_file_key')(fileId);
                return {
                    fileId,
                    path: pathStr,
                    bufferPtr: bufPtr,
                    bufferSize: bufSize,
                    fontKey,
                    buffer: (bufPtr && bufSize > 0) ? new Uint8Array(STATE.memory.buffer).subarray(bufPtr, bufPtr + bufSize) : null
                };
            },
            loadFontByFileId(fileId) {
                ensureValidMemory();
                const fn = getExport('wasm_text_font_load_by_file_id');
                return fn ? fn(fileId >>> 0) : 0;
            },
            getFamilyCount() {
                ensureValidMemory();
                const fn = getExport('wasm_font_map_get_family_count');
                return fn ? fn() : 0;
            },
            getFileCount() {
                ensureValidMemory();
                const fn = getExport('wasm_font_map_get_file_count');
                return fn ? fn() : 0;
            },
            loadManifestFile(path = 'Asset/font/fonts.json') {
                ensureValidMemory();
                const fn = getExport('wasm_font_map_load_manifest_file');
                if (!fn) return false;
                const pathBytes = new TextEncoder().encode(path);
                const uploadPtr = getExport('wasm_font_map_get_upload_ptr')();
                new Uint8Array(STATE.memory.buffer).set(pathBytes, uploadPtr);
                new Uint8Array(STATE.memory.buffer)[uploadPtr + pathBytes.length] = 0;
                return fn(uploadPtr) === 1;
            },
            loadFontFileDirect(path) {
                ensureValidMemory();
                const fn = getExport('wasm_font_map_load_file_direct');
                if (!fn || !path) return 0;
                const pathBytes = new TextEncoder().encode(path);
                const uploadPtr = getExport('wasm_font_map_get_upload_ptr')();
                new Uint8Array(STATE.memory.buffer).set(pathBytes, uploadPtr);
                new Uint8Array(STATE.memory.buffer)[uploadPtr + pathBytes.length] = 0;
                return fn(uploadPtr);
            },
            loadAllFonts() {
                ensureValidMemory();
                const fn = getExport('wasm_font_map_load_all_fonts');
                return fn ? fn() : 0;
            }
        },
        nativeFont: {
            load(fontBytes) {
                ensureValidMemory();
                if (!(fontBytes instanceof Uint8Array) || fontBytes.byteLength === 0) {
                    throw new TypeError('[WasmBridge] Native font input must be non-empty Uint8Array data.');
                }
                if (fontBytes.byteLength > STATE.nativeFontInputCapacity) {
                    throw new RangeError(
                        `[WasmBridge] Font exceeds native buffer capacity (${STATE.nativeFontInputCapacity} bytes).`
                    );
                }
                let key = 2166136261;
                for (let i = 0; i < fontBytes.length; i++) {
                    key = Math.imul(key ^ fontBytes[i], 16777619) >>> 0;
                }
                if (key === 0) key = 1;
                nativeFontViews.input.set(fontBytes);
                const loaded = getExport('wasm_text_font_load')(
                    key, fontBytes.byteLength
                );
                if (loaded !== 1) {
                    const status = getExport('wasm_text_font_get_status')();
                    throw new Error(`[WasmBridge] Native font loading failed (status ${status}).`);
                }
                STATE.nativeFontKey = key;
                return key;
            },
            shape(text, pixelSize) {
                ensureValidMemory();
                if (!STATE.nativeFontKey) {
                    throw new Error('[WasmBridge] Load a native font before shaping text.');
                }
                if (typeof text !== 'string' || !Number.isFinite(pixelSize) || pixelSize <= 0) {
                    throw new TypeError('[WasmBridge] Invalid native text shaping input.');
                }
                const encoded = nativeFontEncoder.encodeInto(text, nativeFontViews.utf8);
                if (encoded.read !== text.length) {
                    throw new RangeError(
                        `[WasmBridge] Text exceeds native UTF-8 buffer capacity (${STATE.nativeFontUtf8Capacity} bytes).`
                    );
                }
                const count = getExport('wasm_text_font_shape')(encoded.written, pixelSize);
                if (count === 0 && text.length !== 0) {
                    const status = getExport('wasm_text_font_get_status')();
                    throw new Error(`[WasmBridge] Native text shaping failed (status ${status}).`);
                }
                return { count, views: nativeFontViews };
            },
            resetAtlasDirtyRect() {
                ensureValidMemory();
                getExport('wasm_text_font_reset_atlas_dirty_rect')();
            },
            getBaselineOffset() {
                ensureValidMemory();
                const fn = getExport('wasm_text_font_get_baseline_offset');
                return fn ? fn() : 0;
            },
            getViews() {
                ensureValidMemory();
                return nativeFontViews;
            }
        },
        manager: {
            _executeNativeLoad(written, stageW = 1920, stageH = 1080) {
                const maxStageDimension = 3.402823466e38;
                const requestedStageW = Number(stageW);
                const requestedStageH = Number(stageH);
                const normalizedStageW = Number.isFinite(requestedStageW) &&
                    requestedStageW > 0 && requestedStageW <= maxStageDimension
                    ? requestedStageW
                    : 1920;
                const normalizedStageH = Number.isFinite(requestedStageH) &&
                    requestedStageH > 0 && requestedStageH <= maxStageDimension
                    ? requestedStageH
                    : 1080;
                getExport('wasm_manager_load_project_json')(
                    written,
                    normalizedStageW,
                    normalizedStageH
                );
                ensureValidMemory();
                const compileStatus =
                    getExport('wasm_manager_get_project_compile_status')();
                if (compileStatus !== 0) {
                    const compileStatusNames = {
                        1: 'invalid JSON',
                        2: 'missing timeline array',
                        3: 'invalid timeline',
                        4: 'scene capacity exceeded',
                        5: 'compiled output capacity exceeded',
                        6: 'template capacity exceeded',
                        7: 'field capacity exceeded',
                        8: 'invalid timeline time',
                        9: 'project JSON input capacity exceeded'
                    };
                    const reason = compileStatusNames[compileStatus] ||
                        `unknown native status ${compileStatus}`;
                    throw new Error(
                        `[WasmBridge] Native project compiler rejected project JSON: ${reason}.`
                    );
                }
                _projectDurationResult.runtimeStatus =
                    getExport('wasm_timeline_runtime_get_load_status')();
                _projectDurationResult.hasNativeRenderRuntime =
                    _projectDurationResult.runtimeStatus === 0;
                if (_projectDurationResult.runtimeStatus !== 0 &&
                    typeof console !== 'undefined' && console.warn) {
                    console.warn(
                        '[WasmBridge] Native timeline render runtime rejected this project; unsupported timeline effects have no JavaScript fallback.',
                        _projectDurationResult.runtimeStatus
                    );
                }
                const resultPtr = STATE.projectDurationResultPtr;
                const resultF64Index = resultPtr >> 3;
                const resultU32Index = resultPtr >> 2;
                const durationMs = STATE.views.f64[resultF64Index];
                if (!Number.isFinite(durationMs) || durationMs < 0) {
                    throw new Error(
                        `[WasmBridge] Native project manager failed to load project (status ${_projectDurationResult.runtimeStatus}).`
                    );
                }
                _projectDurationResult.durationMs = durationMs;
                _projectDurationResult.hasPercentTimes =
                    (STATE.views.u32[resultU32Index + 2] & 1) !== 0;
                const compiledPtr =
                    getExport('wasm_manager_get_compiled_items_json_ptr')() >>> 0;
                const compiledLength =
                    getExport('wasm_manager_get_compiled_items_json_length')() >>> 0;
                if (!compiledPtr || !compiledLength || compiledPtr + compiledLength >
                    STATE.views.u8.length) {
                    throw new Error('[WasmBridge] Native project compiler returned an invalid item buffer.');
                }
                _projectDurationResult.items = JSON.parse(
                    projectItemsDecoder.decode(STATE.views.u8.subarray(
                        compiledPtr,
                        compiledPtr + compiledLength
                    ))
                );
                _projectDurationResult.compileError = this.getCompileError();
                return _projectDurationResult;
            },
            getCompileError() {
                ensureValidMemory();
                const cntFn = getOptionalExport('wasm_manager_get_compile_error_count');
                const ptrFn = getOptionalExport('wasm_manager_get_compile_error_ptr');
                const lenFn = getOptionalExport('wasm_manager_get_compile_error_len');
                if (!cntFn || !ptrFn || !lenFn) return '';
                const cnt = cntFn() >>> 0;
                if (cnt === 0) return '';
                const ptr = ptrFn() >>> 0;
                const len = lenFn() >>> 0;
                if (!ptr || !len || ptr + len > STATE.views.u8.length) return '';
                return projectItemsDecoder.decode(STATE.views.u8.subarray(ptr, ptr + len));
            },
            // [BYPASS 1]: Zero-Copy direct buffer mapping from FileSystem into Wasm memory
            loadProjectBuffer(buffer, stageW = 1920, stageH = 1080) {
                ensureValidMemory();
                if (!STATE.ready || !STATE.projectJsonView) {
                    throw new Error('[WasmBridge] Native project manager is not ready.');
                }
                const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
                if (bytes.byteLength === 0) {
                    throw new Error('[WasmBridge] Project buffer is empty.');
                }
                if (bytes.byteLength > STATE.projectJsonCapacity) {
                    throw new RangeError(
                        `[WasmBridge] Project JSON exceeds native shared-buffer capacity (${STATE.projectJsonCapacity} bytes).`
                    );
                }
                STATE.projectJsonView.set(bytes);
                return this._executeNativeLoad(bytes.byteLength, stageW, stageH);
            },
            loadProjectJson(jsonText, stageW = 1920, stageH = 1080) {
                if (typeof jsonText !== 'string') {
                    throw new TypeError('[WasmBridge] Project manager input must be JSON text.');
                }
                ensureValidMemory();
                if (!STATE.ready || !STATE.projectJsonView) {
                    throw new Error('[WasmBridge] Native project manager is not ready.');
                }
                const encoded = projectJsonEncoder.encodeInto(jsonText, STATE.projectJsonView);
                if (encoded.read !== jsonText.length || encoded.written === 0) {
                    throw new RangeError(
                        `[WasmBridge] Project JSON exceeds native shared-buffer capacity (${STATE.projectJsonCapacity} bytes).`
                    );
                }
                return this._executeNativeLoad(encoded.written, stageW, stageH);
            },
            readNnueCutTelemetry() {
                ensureValidMemory();
                const scoreFn = getOptionalExport('wasm_nnue_cut_get_score');
                const artFn = getOptionalExport('wasm_nnue_cut_get_artistic_score');
                const plyFn = getOptionalExport('wasm_nnue_cut_get_edit_ply');
                const mutFn = getOptionalExport('wasm_nnue_cut_get_mutation_count');
                const ptrFn = getOptionalExport('wasm_nnue_cut_get_report_json_ptr');
                const lenFn = getOptionalExport('wasm_nnue_cut_get_report_json_length');
                let report = null;
                if (ptrFn && lenFn) {
                    const ptr = ptrFn() >>> 0;
                    const len = lenFn() >>> 0;
                    if (ptr && len && ptr + len <= STATE.views.u8.length) {
                        report = JSON.parse(projectItemsDecoder.decode(STATE.views.u8.subarray(ptr, ptr + len)));
                    }
                }
                return {
                    score: scoreFn ? scoreFn() : 0,
                    artisticScore: artFn ? artFn() : 0,
                    editPly: plyFn ? (plyFn() >>> 0) : 0,
                    mutationCount: mutFn ? (mutFn() >>> 0) : 0,
                    report
                };
            },
            doJsonMove(jsonText, stageW = 1920, stageH = 1080) {
                if (typeof jsonText !== 'string' || !jsonText.length) {
                    throw new TypeError('[WasmBridge] Project JSON text is required.');
                }
                ensureValidMemory();
                const encoded = projectJsonEncoder.encodeInto(jsonText, STATE.projectJsonView);
                if (encoded.read !== jsonText.length || encoded.written === 0) {
                    throw new RangeError(`[WasmBridge] Project JSON exceeds native capacity (${STATE.projectJsonCapacity} bytes).`);
                }
                const normalizedStageW = (Number.isFinite(Number(stageW)) && Number(stageW) > 0) ? Number(stageW) : 1920;
                const normalizedStageH = (Number.isFinite(Number(stageH)) && Number(stageH) > 0) ? Number(stageH) : 1080;
                const moveFn = getOptionalExport('wasm_manager_do_json_move') || getExport('wasm_manager_load_project_json');
                moveFn(encoded.written, normalizedStageW, normalizedStageH);
                ensureValidMemory();
                const compileStatus = getExport('wasm_manager_get_project_compile_status')();
                if (compileStatus !== 0) {
                    throw new Error(`[WasmBridge] Native project compiler rejected JSON move (status ${compileStatus}).`);
                }
                const resultPtr = STATE.projectDurationResultPtr;
                const resultF64Index = resultPtr >> 3;
                const resultU32Index = resultPtr >> 2;
                const durationMs = STATE.views.f64[resultF64Index];
                _projectDurationResult.durationMs = durationMs;
                _projectDurationResult.hasPercentTimes = (STATE.views.u32[resultU32Index + 2] & 1) !== 0;
                const compiledPtr = getExport('wasm_manager_get_compiled_items_json_ptr')() >>> 0;
                const compiledLength = getExport('wasm_manager_get_compiled_items_json_length')() >>> 0;
                if (compiledPtr && compiledLength && compiledPtr + compiledLength <= STATE.views.u8.length) {
                    _projectDurationResult.items = JSON.parse(
                        projectItemsDecoder.decode(STATE.views.u8.subarray(
                            compiledPtr,
                            compiledPtr + compiledLength
                        ))
                    );
                }
                _projectDurationResult.nnueCut = this.readNnueCutTelemetry();
                _projectDurationResult.compileError = this.getCompileError();
                return _projectDurationResult;
            },
            setNativeBassEnvelope(slot, bass) {
                ensureValidMemory();
                if (!bass || !bass.level || !bass.hit ||
                    bass.level.length !== bass.hit.length ||
                    !Number.isFinite(Number(bass.hop)) || bass.hop <= 0) {
                    throw new Error('[WasmBridge] Invalid native bass envelope.');
                }
                const count = bass.level.length >>> 0;
                const setChunk = getExport('wasm_timeline_runtime_set_bass_envelope');
                if (!STATE.textInputBufPtr) {
                    throw new Error('[WasmBridge] Native bass-envelope input buffer is unavailable.');
                }
                const input = new Float32Array(
                    STATE.memory.buffer, STATE.textInputBufPtr, 4096);
                const samplesPerChunk = input.length >>> 1;
                for (let offset = 0; offset < count; offset += samplesPerChunk) {
                    const length = Math.min(samplesPerChunk, count - offset);
                    for (let index = 0; index < length; index++) {
                        input[index * 2] = bass.level[offset + index];
                        input[index * 2 + 1] = bass.hit[offset + index];
                    }
                    if (!setChunk(
                        slot >>> 0, Number(bass.hop), count, offset, length,
                        STATE.textInputBufPtr
                    )) {
                        throw new Error(
                            '[WasmBridge] Native bass-envelope capacity or slot validation failed.');
                    }
                    ensureValidMemory();
                }
            },
            analyzeAndBakeAudio(pcmSamples, sampleRate, cutoff, sensitivity, threshold, release, durationMs) {
                ensureValidMemory();
                if (!pcmSamples || !pcmSamples.length || !(sampleRate > 0)) return 0;
                const allocFn = getExport('wasm_audio_alloc_pcm');
                const freeFn = getExport('wasm_audio_free_pcm');
                const analyzeFn = getExport('wasm_audio_analyze_and_bake');
                if (!allocFn || !freeFn || !analyzeFn) return 0;
                const sampleCount = pcmSamples.length >>> 0;
                const pcmPtr = allocFn(sampleCount);
                if (!pcmPtr) return 0;
                ensureValidMemory();
                const wasmF32 = new Float32Array(STATE.memory.buffer, pcmPtr, sampleCount);
                wasmF32.set(pcmSamples);
                const framesBaked = analyzeFn(
                    pcmPtr,
                    sampleCount,
                    sampleRate >>> 0,
                    Number(cutoff) || 150,
                    Number(sensitivity) || 1.0,
                    Number(threshold) || 0.2,
                    Number(release) || 180,
                    Number(durationMs) || 0
                ) >>> 0;
                freeFn(pcmPtr);
                ensureValidMemory();
                return framesBaked;
            },
            getMusicScriptEnvelope() {
                ensureValidMemory();
                const getLevelsPtr = getExport('wasm_music_script_get_levels_ptr');
                const getHitsPtr = getExport('wasm_music_script_get_hits_ptr');
                const getCap = getExport('wasm_music_script_get_capacity');
                if (!getLevelsPtr || !getHitsPtr || !getCap) return null;
                const levelsPtr = getLevelsPtr();
                const hitsPtr = getHitsPtr();
                const cap = getCap() >>> 0;
                if (!levelsPtr || !hitsPtr || !cap) return null;
                return {
                    hop: 0.010,
                    level: new Float32Array(STATE.memory.buffer, levelsPtr, cap),
                    hit: new Uint16Array(STATE.memory.buffer, hitsPtr, cap)
                };
            },
            bakeMusicScript(bass, durationMs) {
                ensureValidMemory();
                if (!bass || !bass.level || !bass.hit ||
                    !Number.isFinite(Number(bass.hop)) || bass.hop <= 0) {
                    return false;
                }
                const count = Math.min(bass.level.length, bass.hit.length) >>> 0;
                const getLevelsPtr = getExport('wasm_music_script_get_levels_ptr');
                const getHitsPtr = getExport('wasm_music_script_get_hits_ptr');
                const getCap = getExport('wasm_music_script_get_capacity');
                const bakeInplace = getExport('wasm_music_script_bake_inplace');
                const bakeFn = getExport('wasm_music_script_bake');
                if (getLevelsPtr && getHitsPtr && bakeInplace && getCap) {
                    const levelsPtr = getLevelsPtr();
                    const hitsPtr = getHitsPtr();
                    const capacity = getCap() >>> 0;
                    if (levelsPtr && hitsPtr && capacity > 0) {
                        const length = Math.min(count, capacity);
                        const f32 = new Float32Array(STATE.memory.buffer, levelsPtr, length);
                        const u16 = new Uint16Array(STATE.memory.buffer, hitsPtr, length);
                        for (let i = 0; i < length; i++) {
                            f32[i] = bass.level[i];
                            u16[i] = bass.hit[i] & 0xFFFF;
                        }
                        return bakeInplace(length, Number(bass.hop), Number(durationMs) || 0) === 1;
                    }
                }
                if (!bakeFn || !STATE.textInputBufPtr) return false;
                const maxChunk = 2048;
                const inputF32 = new Float32Array(STATE.memory.buffer, STATE.textInputBufPtr, maxChunk);
                const inputU16 = new Uint16Array(STATE.memory.buffer, STATE.textInputBufPtr + maxChunk * 4, maxChunk);
                const length = Math.min(count, maxChunk);
                for (let i = 0; i < length; i++) {
                    inputF32[i] = bass.level[i];
                    inputU16[i] = bass.hit[i] & 0xFFFF;
                }
                return bakeFn(
                    STATE.textInputBufPtr,
                    STATE.textInputBufPtr + maxChunk * 4,
                    length,
                    Number(bass.hop),
                    Number(durationMs) || 0
                ) === 1;
            },
            parseTimelineColor(color, fallback = 0xFFFFFFFF) {
                ensureValidMemory();
                const defaultColor = Number(fallback) >>> 0;
                if (!color) return defaultColor;
                if (!STATE.timelineSetupInputView) {
                    throw new Error('[WasmBridge] Native timeline color input buffer is unavailable.');
                }
                const text = String(color);
                const length = writeTimelineSetupText(text, 0);
                return getExport('wasm_manager_parse_timeline_color')(
                    length, defaultColor
                ) >>> 0;
            },
            resolveTimelineTime(value, reference, isKeyframeOffset = false) {
                ensureValidMemory();
                if (!isKeyframeOffset &&
                    (value === undefined || value === null || value === '')) {
                    return null;
                }
                if (!STATE.timelineSetupInputView || !STATE.timelineTimeResultView) {
                    throw new Error('[WasmBridge] Native timeline time buffers are unavailable.');
                }
                const isString = typeof value === 'string';
                const length = isString ? writeTimelineSetupText(value, 0) : 0;
                const numericValue = isString ? 0 : Number(value);
                const result = getExport('wasm_manager_resolve_timeline_time')(
                    length,
                    numericValue,
                    Number(reference),
                    isKeyframeOffset ? 1 : 0
                );
                if (!result) {
                    throw new Error('[WasmBridge] Native timeline time conversion rejected input.');
                }
                const values = STATE.timelineTimeResultView;
                if (isKeyframeOffset) {
                    return { ms: values[0], offset: values[1] };
                }
                if (!values[1]) return null;
                return values[0];
            },
            classifyTimelineItemTier(type, flags, keyframeCount, hasDynamicContent) {
                const mediaType = type === 'audio' ? 6 :
                    type === 'effect' ? 7 :
                        type === 'video' ? 2 : 0;
                const fn = getExport('wasm_manager_classify_timeline_item_tier');
                if (!fn) {
                    throw new Error('[WasmBridge] Native timeline tier classifier is unavailable.');
                }
                return fn(
                    mediaType,
                    flags >>> 0,
                    keyframeCount >>> 0,
                    hasDynamicContent ? 1 : 0
                );
            },
            selectCompositeFrameMode(sceneValid, dirtyArea, fullArea, dirtyCount) {
                return getExport('wasm_manager_select_composite_frame_mode')(
                    sceneValid ? 1 : 0,
                    dirtyArea,
                    fullArea,
                    dirtyCount >>> 0
                );
            },
            selectStaticCompositePrefix(count) {
                ensureValidMemory();
                if (!Number.isInteger(count) || count < 0 || count > 256) {
                    throw new RangeError('[WasmBridge] Invalid composite command count.');
                }
                return getExport('wasm_manager_select_static_composite_prefix')(count);
            },
            getCompositeRenderCulledCount() {
                return getExport('wasm_manager_get_composite_render_culled_count')();
            },
            orderCompositeEffects(effects) {
                ensureValidMemory();
                if (!Array.isArray(effects)) {
                    throw new TypeError('[WasmBridge] Composite effects must be an array.');
                }
                if (!STATE.compositeEffectOrderInputFloatView ||
                    !STATE.compositeEffectOrderInputUintView ||
                    !STATE.compositeEffectOrderOutputView) {
                    throw new Error('[WasmBridge] Native composite effect-order buffers are unavailable.');
                }
                let count = 0;
                const inputFloat = STATE.compositeEffectOrderInputFloatView;
                const inputUint = STATE.compositeEffectOrderInputUintView;
                for (let i = 0; i < effects.length; i++) {
                    const effect = effects[i];
                    if (!effect || effect.type !== 'effect') continue;
                    if (count >= 64) {
                        throw new RangeError('[WasmBridge] Composite effect count exceeds native capacity.');
                    }
                    const floatBase = count * 3;
                    const uintBase = count * 6;
                    inputFloat[floatBase] = Number(effect.z) || 0;
                    inputUint[uintBase + 2] = (Number(effect.seq) || 0) >>> 0;
                    inputUint[uintBase + 3] = i;
                    inputUint[uintBase + 4] =
                        effect.effect === 'intro' || effect.effect === 'outro' ? 1 : 0;
                    count++;
                }
                return getExport('wasm_manager_order_composite_effects')(count);
            },
            getCompositeEffectOrderView() {
                ensureValidMemory();
                if (!STATE.compositeEffectOrderOutputView) {
                    throw new Error('[WasmBridge] Native composite effect-order output is unavailable.');
                }
                return STATE.compositeEffectOrderOutputView;
            },
            computeCompositeStaticKey(count, red, green, blue, alpha) {
                ensureValidMemory();
                if (!Number.isInteger(count) || count < 0 || count > 256) {
                    throw new RangeError('[WasmBridge] Invalid static-composite command count.');
                }
                return getExport('wasm_manager_compute_composite_static_key')(
                    count, red, green, blue, alpha
                );
            },
            parseCompositeCssColor(color, opacity, out) {
                ensureValidMemory();
                if (typeof color !== 'string' || color.length > 256 ||
                    !Number.isFinite(opacity) || !STATE.compositeCssColorBufferView ||
                    !STATE.compositeCssColorResultView) {
                    throw new RangeError('[WasmBridge] Invalid CSS color input.');
                }
                const input = STATE.compositeCssColorBufferView;
                for (let i = 0; i < color.length; i++) {
                    const code = color.charCodeAt(i);
                    if (code > 0x7F) {
                        throw new RangeError('[WasmBridge] CSS color must contain ASCII characters.');
                    }
                    input[i] = code;
                }
                getExport('wasm_manager_parse_composite_css_color')(color.length, opacity);
                out[0] = STATE.compositeCssColorResultView[0];
                out[1] = STATE.compositeCssColorResultView[1];
                out[2] = STATE.compositeCssColorResultView[2];
                out[3] = STATE.compositeCssColorResultView[3];
                return out;
            },
            computeTimelineGeometry(input) {
                ensureValidMemory();
                if (!STATE.timelineSetupInputView || !STATE.timelineGeometryResultView ||
                    !input || typeof input !== 'object') {
                    throw new Error('[WasmBridge] Native timeline geometry buffers are unavailable.');
                }
                let offset = 0;
                const widthLength = writeTimelineSetupText(input.width, offset);
                offset += widthLength;
                const heightLength = writeTimelineSetupText(input.height, offset);
                offset += heightLength;
                const leftLength = writeTimelineSetupText(input.left, offset);
                offset += leftLength;
                const topLength = writeTimelineSetupText(input.top, offset);
                offset += topLength;
                const transformLength = writeTimelineSetupText(input.transform, offset);
                offset += transformLength;
                const translateLength = writeTimelineSetupText(input.translate, offset);
                const resultPtr = getExport('wasm_manager_compute_timeline_geometry')(
                    input.flags >>> 0,
                    Number(input.stageW),
                    Number(input.stageH),
                    Number(input.intrinsicW || input.stageW),
                    Number(input.intrinsicH || input.stageH),
                    widthLength,
                    heightLength,
                    leftLength,
                    topLength,
                    transformLength,
                    translateLength
                );
                if (!resultPtr) {
                    throw new Error('[WasmBridge] Native timeline geometry rejected CSS input.');
                }
                return STATE.timelineGeometryResultView;
            },
            computeTimelineKeyframeGeometry(input) {
                ensureValidMemory();
                if (!STATE.timelineSetupInputView || !STATE.timelineGeometryResultView ||
                    !input || typeof input !== 'object') {
                    throw new Error('[WasmBridge] Native timeline geometry buffers are unavailable.');
                }
                let offset = 0;
                const widthLength = writeTimelineSetupText(input.width, offset);
                offset += widthLength;
                const heightLength = writeTimelineSetupText(input.height, offset);
                offset += heightLength;
                const leftLength = writeTimelineSetupText(input.left, offset);
                offset += leftLength;
                const topLength = writeTimelineSetupText(input.top, offset);
                const resultPtr = getExport('wasm_manager_compute_timeline_keyframe_geometry')(
                    input.flags >>> 0,
                    Number(input.stageW),
                    Number(input.stageH),
                    Number(input.anchorX),
                    Number(input.anchorY),
                    Number(input.baseX),
                    Number(input.baseY),
                    Number(input.baseW),
                    Number(input.baseH),
                    widthLength,
                    heightLength,
                    leftLength,
                    topLength
                );
                if (!resultPtr) {
                    throw new Error('[WasmBridge] Native keyframe geometry rejected CSS input.');
                }
                return STATE.timelineGeometryResultView;
            },
            normalizeTimelineTextStyle(input) {
                ensureValidMemory();
                if (!STATE.timelineSetupInputView || !STATE.timelineTextStyleResultView ||
                    !input || typeof input !== 'object') {
                    throw new Error('[WasmBridge] Native text-style buffers are unavailable.');
                }
                let offset = 0;
                const fontLength = writeTimelineSetupText(input.fontFamily, offset);
                offset += fontLength;
                const weightLength = writeTimelineSetupText(input.fontWeight, offset);
                offset += weightLength;
                const alignLength = writeTimelineSetupText(input.textAlign, offset);
                offset += alignLength;
                const transformLength = writeTimelineSetupText(input.textTransform, offset);
                offset += transformLength;
                const easingLength = writeTimelineSetupText(input.easing, offset);
                const result = getExport('wasm_manager_normalize_timeline_text_style')(
                    fontLength,
                    weightLength,
                    alignLength,
                    transformLength,
                    easingLength
                );
                if (!result) {
                    throw new Error('[WasmBridge] Native text-style normalization rejected input.');
                }
                return STATE.timelineTextStyleResultView;
            },
            getProjectGeneration() {
                return getExport('wasm_manager_get_project_generation')();
            }
        },
        getTierEnum() {
            const v = getExport('wasm_get_tier_enum')();
            return [v & 0xFF, (v >>> 8) & 0xFF, (v >>> 16) & 0xFF];
        },
        // --------------------------------------------------------------------
        // 1. Gá»˜P VÃ™NG Báº¨N (DIRTY RECTANGLE COALESCENCE)
        // --------------------------------------------------------------------
        coalesceDirty(dirtyBuf, dirtyN, W, H, maxRects = 8) {
            ensureValidMemory();
            const f64Offset = STATE.dirtyBufPtr >> 3;
            const len = dirtyN << 2;
            STATE.views.f64.set(dirtyBuf.subarray(0, len), f64Offset);
            const fn = getExport('wasm_coalesce_dirty');
            const newN = fn(dirtyN, W, H);
            const areaIdx = STATE.areaPtr >> 3;
            const totalArea = STATE.views.f64[areaIdx];
            dirtyBuf.set(STATE.views.f64.subarray(f64Offset, f64Offset + (newN << 2)));
            _coalesceResult.count = newN;
            _coalesceResult.area = totalArea;
            return _coalesceResult;
        },
        // --------------------------------------------------------------------
        // 2. BÄ‚M KHUNG HÃŒNH (ZOBRIST 64-BIT FRAME HASH)
        // --------------------------------------------------------------------
        computeZobrist(W, H, styleEpoch, fontsVer, styleVer, mediaVer, bgHash, itemKeysBuf, count) {
            ensureValidMemory();
            const u64Offset = STATE.itemKeysBufPtr >> 3;
            const n = Math.min(count, STATE.itemKeysCapacity);
            STATE.views.u64.set(itemKeysBuf.subarray(0, n), u64Offset);
            const fn = getExport('wasm_compute_zobrist');
            const rawHash = fn(W, H, styleEpoch, fontsVer, styleVer, mediaVer, bgHash, n);
            return BigInt.asUintN(64, rawHash);
        },
        // --------------------------------------------------------------------
        // 3. FFT PHá»” BIáº¾N Äá»”I (FAST REAL FFT 2048)
        // --------------------------------------------------------------------
        fftTransform(samples, offset, totalSamples, outMag) {
            ensureValidMemory();
            const validCount = Math.max(0, Math.min(2048, totalSamples - offset));
            const sampleF32Idx = STATE.sampleBufPtr >> 2;
            if (validCount > 0) {
                STATE.views.f32.set(samples.subarray(offset, offset + validCount), sampleF32Idx);
            }
            if (validCount < 2048) {
                STATE.views.f32.fill(0, sampleF32Idx + validCount, sampleF32Idx + 2048);
            }
            const fn = getExport('wasm_fft_transform_frame');
            fn(validCount);
            const magF32Idx = STATE.magBufPtr >> 2;
            outMag.set(STATE.views.f32.subarray(magF32Idx, magF32Idx + 1025));
            return true;
        },
        // --------------------------------------------------------------------
        // 4. Báº¢NG HOÃN Vá»Š (TRANSPOSITION TABLE - STOCKFISH CLUSTER MODEL)
        // --------------------------------------------------------------------
        computeSuperflux(currBands, prevBands, numBands) {
            if (STATE.ready && STATE.sampleBufPtr && STATE.areaPtr) {
                ensureValidMemory();
                const n = Math.min(numBands, 512);
                const f32Idx = STATE.sampleBufPtr >> 2;
                STATE.views.f32.set(currBands.subarray(0, n), f32Idx);
                STATE.views.f32.set(prevBands.subarray(0, n), f32Idx + n);
                const fn = getExport('wasm_compute_superflux');
                if (fn) {
                    fn(STATE.sampleBufPtr, STATE.sampleBufPtr + (n << 2), n, STATE.areaPtr);
                    return STATE.views.f32[STATE.areaPtr >> 2];
                }
            }
            return null;
        },
        // --------------------------------------------------------------------
        // 6. LÆ¯á»šI BITBOARD 8x8 & KHÃ”NG GIAN (SPATIAL BITBOARD OCCLUSION)
        // --------------------------------------------------------------------
        spatialAabbMask(x0, y0, x1, y1, W, H) {
            const fn = getExport('wasm_spatial_aabb_mask');
            return BigInt.asUintN(64, fn(x0, y0, x1, y1, W, H));
        },
        // --------------------------------------------------------------------
        // 7. SHARED TELEMETRY MEMORY INTERFACE (CORE 60 FPS WRITE / DOM 10Hz READ)
        // DÃ¹ng chung 1 Ä‘á»‹a chá»‰ bá»™ nhá»› linear 256 bytes giá»¯a Render Core vÃ  DOM Inspector
        // --------------------------------------------------------------------
        getTelemetryViews: getTelemetryViews,
        get telemetry() {
            return this.readTelemetry();
        },
        readTelemetry(out) {
            if (!STATE.ready || !STATE.memory) return null;
            const v = getTelemetryViews();
            if (!v) return null;
            const t = out || {};
            t.fps = v.f64[telemetryLayout.fps];
            t.frameTimeMs = v.f64[telemetryLayout.frameTimeMs];
            t.cpuTimeMs = v.f64[telemetryLayout.cpuTimeMs];
            t.nowMs = v.f64[telemetryLayout.nowMs];
            if (v.u64) {
                t.currentHash = v.u64[telemetryLayout.currentHash];
            } else {
                t.currentHash = BigInt(v.u32[telemetryLayout.currentHashLo]) | (BigInt(v.u32[telemetryLayout.currentHashHi]) << 32n);
            }
            t.currentHashHex = '0x' + t.currentHash.toString(16).padStart(16, '0');
            t.frameIndex = v.u32[telemetryLayout.frameIndex];
            const mCode = v.u32[telemetryLayout.renderMode];
            t.renderMode = RENDER_MODE_NAMES[mCode] || 'DIRTY';
            t.dirtyN = v.u32[telemetryLayout.dirtyN];
            t.culledCount = v.u32[telemetryLayout.culledCount];
            t.activeFxCount = v.u32[telemetryLayout.activeFxCount];
            t.activeLayersCount = v.u32[telemetryLayout.activeLayersCount];
            t.styleEpoch = v.u32[telemetryLayout.styleEpoch];
            t.fontsVer = v.u32[telemetryLayout.fontsVer];
            t.mediaVer = v.u32[telemetryLayout.mediaVer];
            t.baseW = v.u32[telemetryLayout.baseW];
            t.baseH = v.u32[telemetryLayout.baseH];
            t.previewW = v.u32[telemetryLayout.previewW];
            t.previewH = v.u32[telemetryLayout.previewH];
            t.scale = v.f32[telemetryLayout.scale];
            t.dpr = v.f32[telemetryLayout.dpr];
            t.ttHits = v.u32[telemetryLayout.ttHits];
            t.ttMisses = v.u32[telemetryLayout.ttMisses];
            t.zobristBreakers = v.u32[telemetryLayout.zobristBreakers];
            t.dirtyAreaPx = v.u32[telemetryLayout.dirtyAreaPx];
            t.isPlaying = (v.u32[telemetryLayout.flags] & 1) !== 0;
            t.heartbeat = v.u32[telemetryLayout.heartbeat];
            t.fullCount = v.u32[telemetryLayout.fullCount];
            t.dirtyCount = v.u32[telemetryLayout.dirtyCount];
            t.noneCount = v.u32[telemetryLayout.noneCount];
            t.unifiedPullCount = v.u32[telemetryLayout.unifiedPullCount];
            t.stageFxFusedCount = v.u32[telemetryLayout.stageFxFusedCount];
            t.bloomOpCount = v.u32[telemetryLayout.bloomOpCount];
            t.cpuFoldedFxCount = v.u32[telemetryLayout.cpuFoldedFxCount];
            t.directScreenCount = v.u32[telemetryLayout.directScreenCount];
            t.regimePlanHits = v.u32[telemetryLayout.regimePlanHits];
            t.gpuTimeMs = v.f32[telemetryLayout.gpuTimeMs];
            t.presentFps = v.f32[telemetryLayout.presentFps];
            t.lateLatchMs = v.f32[telemetryLayout.lateLatchMs];
            t.vsyncPeriodMs = v.f32[telemetryLayout.vsyncPeriodMs];
            t.jitActiveArm = v.u32[telemetryLayout.jitActiveArm];
            t.jitTierState = v.u32[telemetryLayout.jitTierState];
            t.jitArmSwitches = v.u32[telemetryLayout.jitArmSwitches];
            t.gpuInFlight = v.u32[telemetryLayout.gpuInFlight];
            return t;
        },
        resetTelemetry() {
            const fn = getExport('wasm_telemetry_reset');
            fn();
        },
        getActiveLayers() {
            if (!STATE.ready || !STATE.memory) return [];
            ensureValidMemory();
            const getAbiPtr = getOptionalExport('wasm_pos_get_eval_planes_ptr');
            if (!getAbiPtr) return [];
            const abiPtr = getAbiPtr() >>> 0;
            if (!abiPtr) return [];
            const buf = STATE.memory.buffer;
            const dv = new DataView(buf, abiPtr, 32);
            const box4Ptr  = dv.getUint32(0, true);
            const metaPtr  = dv.getUint32(8, true);
            const slotCap  = dv.getUint32(12, true);
            const zRankPtr = dv.getUint32(24, true);
            if (!box4Ptr || !metaPtr || !zRankPtr || slotCap === 0) return [];

            const blocksFn = getOptionalExport('wasm_pos_get_mask_blocks');
            const activeWordFn = getOptionalExport('wasm_pos_get_active_mask_word');
            const visWordFn = getOptionalExport('wasm_pos_get_eval_visible_word');
            const dynWordFn = getOptionalExport('wasm_pos_get_eval_dynamic_word');
            const maskBlocks = blocksFn ? (blocksFn() >>> 0) : Math.ceil(slotCap / 64);
            const maxSlots = Math.min(slotCap, maskBlocks * 64);

            const box4F32 = new Float32Array(buf, box4Ptr, maxSlots * 4);
            const metaU16 = new Uint16Array(buf, metaPtr, maxSlots * 8);
            const zRankU16 = new Uint16Array(buf, zRankPtr, maxSlots);

            const TYPE_NAMES = { 2: 'background', 3: 'text', 4: 'image', 5: 'video', 8: 'effect', 10: 'path' };
            const typeCounters = { bg: 0, img: 0, text: 0, vid: 0, path: 0, layer: 0 };
            const layers = [];

            for (let b = 0; b < maskBlocks; b++) {
                let visWord = visWordFn ? BigInt.asUintN(64, visWordFn(b)) : ~0n;
                if (activeWordFn) {
                    visWord &= BigInt.asUintN(64, activeWordFn(b));
                }
                if (visWord === 0n) continue;
                const dynWord = dynWordFn ? BigInt.asUintN(64, dynWordFn(b)) : 0n;
                const baseSlot = b * 64;
                for (let bit = 0; bit < 64; bit++) {
                    const slot = baseSlot + bit;
                    if (slot >= maxSlots) break;
                    const maskBit = 1n << BigInt(bit);
                    if ((visWord & maskBit) === 0n) continue;
                    const b4 = slot * 4;
                    const x0 = box4F32[b4];
                    const y0 = box4F32[b4 + 1];
                    const x1 = box4F32[b4 + 2];
                    const y1 = box4F32[b4 + 3];
                    const w = Math.max(0, x1 - x0);
                    const h = Math.max(0, y1 - y0);
                    const opCode = metaU16[slot * 8 + 4];
                    const zRank = zRankU16[slot];
                    const tlItem = (global.state && global.state.timeline && global.state.timeline[slot]) || null;
                    const rawType = TYPE_NAMES[opCode] || 'layer';
                    const isPath = (opCode === 10) || (tlItem && tlItem.type === 'path');
                    const displayType = isPath ? 'path' : (rawType !== 'layer' ? rawType : (tlItem && tlItem.type ? tlItem.type : rawType));
                    let smartId = '';
                    if (tlItem && tlItem.id && typeof tlItem.id === 'string' && tlItem.id.trim()) {
                        smartId = tlItem.id.trim();
                    } else {
                        const prefix = displayType === 'background' ? 'bg'
                            : displayType === 'image' ? 'img'
                            : displayType === 'video' ? 'vid'
                            : displayType === 'path' ? 'path'
                            : (displayType === 'text' ? 'text' : 'layer');
                        typeCounters[prefix] = (typeCounters[prefix] || 0) + 1;
                        smartId = `${prefix}_${typeCounters[prefix]}`;
                    }
                    const isDynamic = ((dynWord & maskBit) !== 0n) ||
                        (tlItem && (
                            (Array.isArray(tlItem.keyframes) && tlItem.keyframes.length > 1) ||
                            Array.isArray(tlItem.spans) || Array.isArray(tlItem.inlines) ||
                            tlItem.onInit !== undefined || tlItem.onAdd !== undefined ||
                            tlItem.spin || tlItem.spinSpeed ||
                            tlItem.type === 'video'
                        ));
                    layers.push({
                        id: smartId,
                        type: displayType,
                        z: zRank,
                        bounds: `[${Math.round(x0)}, ${Math.round(y0)}, ${Math.round(w)}, ${Math.round(h)}]`,
                        state: isDynamic ? 'dynamic' : 'static'
                    });
                }
            }
            layers.sort((a, b) => a.z - b.z);
            const hasExplicitBg = layers.some(l => l.type === 'background');
            if (!hasExplicitBg) {
                const stageW = (global.state && global.state.renderConfig && global.state.renderConfig.baseW) || 1920;
                const stageH = (global.state && global.state.renderConfig && global.state.renderConfig.baseH) || 1080;
                layers.unshift({
                    id: 'bg_0',
                    type: 'background',
                    z: -1,
                    bounds: `[0, 0, ${Math.round(stageW)}, ${Math.round(stageH)}]`,
                    state: 'static'
                });
            }
            return layers;
        },
        getActiveEffects() {
            if (!STATE.ready || !STATE.memory) return [];
            ensureValidMemory();
            const getPasses = getExport('wasm_timeline_runtime_get_passes');
            const getPassCount = getExport('wasm_timeline_runtime_get_pass_count');
            if (!getPasses || !getPassCount) return [];
            const count = getPassCount();
            if (!count || count <= 0 || count > 2048) return [];
            const ptr = getPasses();
            if (!ptr || (ptr + count * 40) > STATE.memory.buffer.byteLength) return [];
            // Exact 1:1 match with C++ RuntimePassKind (native/timeline/runtime/runtime.h)
            const PASS_NAMES = {
                0: 'clear-scene',
                1: 'draw-layer',
                2: 'downsample',
                3: 'gaussian-h',
                4: 'gaussian-v',
                5: 'composite-blur',
                6: 'composite-glow',
                7: 'composite-scene-blur',
                8: 'copy-scene',
                9: 'fuse-fx-chain',
                10: 'bloom-pyramid'
            };
            const u8 = new Uint8Array(STATE.memory.buffer, ptr, count * 40);
            const u32 = new Uint32Array(STATE.memory.buffer, ptr, count * 10);
            const getStart = getExport('wasm_pos_get_item_start_ms');
            const getEnd = getExport('wasm_pos_get_item_end_ms');
            const getStageFxSlot = getOptionalExport('wasm_timeline_runtime_get_stage_fx_slot');
            const seenSlots = new Set();
            const effects = [];

            const pushEffectSlot = (slot, fallbackName, pipelineName) => {
                if (slot === 0xFFFF || seenSlots.has(slot)) return;
                seenSlots.add(slot);
                const item = (global.state && global.state.timeline && global.state.timeline[slot]) || null;
                const effectName = (item && item.effect) ? item.effect : fallbackName;
                let startMs = 0;
                let endMs = 0;
                if (item && item.start !== undefined && item.end !== undefined) {
                    startMs = Number(item.start) || 0;
                    endMs = Number(item.end) || 0;
                } else if (getStart && getEnd) {
                    startMs = Number(getStart(slot >>> 0));
                    endMs = Number(getEnd(slot >>> 0));
                }
                const hasExplicitLayer = Boolean(
                    item && (item.layer !== undefined || (item['z-index'] !== undefined && item['z-index'] < 9999))
                );
                let groupName = 'full-screen';
                if (effectName === 'intro' || effectName === 'outro' || effectName.startsWith('transition-')) {
                    groupName = 'transition';
                } else if (item && item.type && item.type !== 'effect') {
                    groupName = 'element';
                } else if (hasExplicitLayer) {
                    groupName = 'full-layer';
                }
                const zVal = hasExplicitLayer ? item['z-index'] : slot;
                effects.push({
                    name: effectName,
                    kind: `${pipelineName} (WebGL)`,
                    z: zVal,
                    slot: slot,
                    start: startMs,
                    end: endMs,
                    params: groupName,
                    group: groupName
                });
            };

            for (let i = 0; i < count; i++) {
                const kind = u8[i * 40];
                if (kind <= 1 || kind === 8) continue; // skip ClearScene, DrawLayer, CopyScene
                if (kind === 9) {
                    // FuseFxChain: slot = fxBegin, kernelIndex = fxLen
                    const fxBegin = u32[i * 10 + 1];
                    const fxLen = u8[i * 40 + 3];
                    if (getStageFxSlot && fxLen > 0) {
                        for (let k = 0; k < fxLen; k++) {
                            pushEffectSlot(getStageFxSlot((fxBegin + k) >>> 0) >>> 0, 'fuse-fx-chain', 'UFE-Fused');
                        }
                    } else {
                        pushEffectSlot(fxBegin, 'fuse-fx-chain', 'UFE-Fused');
                    }
                    continue;
                }
                const slot = u32[i * 10 + 1];
                const fallbackName = PASS_NAMES[kind] || `effect-${kind}`;
                const pipelineName = (kind === 10)
                    ? 'MIP-Pyramid'
                    : ((kind >= 2 && kind <= 7) ? 'Dual-Pass' : 'Ping-Pong');
                pushEffectSlot(slot, fallbackName, pipelineName);
            }
            return effects;
        },
        recordFrameTime(deltaMs) {
            const fn = getExport('wasm_telemetry_record_frame_time');
            if (!fn) throw new Error('[WasmBridge] Native frame-time telemetry is unavailable.');
            return fn(deltaMs);
        },
        // --------------------------------------------------------------------
        // 11. DOM-INDEPENDENT VECTOR/MSDF TYPOGRAPHY & WORD-WRAPPING ENGINE
        // Bá»‘ cá»¥c vÄƒn báº£n, ngáº¯t dÃ²ng, cÄƒn lá» vÃ  Ä‘á»‹nh vá»‹ kÃ½ tá»± thuáº§n sá»‘ há»c trong C++ Wasm
        // KhÃ´ng Ä‘á»¥ng vÃ o DOM layout, khÃ´ng kÃ­ch hoáº¡t Browser Reflow, 0-Allocation
        // --------------------------------------------------------------------
        textLayout: {
            FONT_CAT_SANS: 0,
            FONT_CAT_SERIF: 1,
            FONT_CAT_MONO: 2,
            FONT_CAT_CONDENSED: 3,
            FONT_CAT_SCRIPT: 4,
            ALIGN_LEFT: 0,
            ALIGN_CENTER: 1,
            ALIGN_RIGHT: 2,
            ALIGN_JUSTIFY: 3,
            TRANSFORM_NONE: 0,
            TRANSFORM_UPPERCASE: 1,
            TRANSFORM_LOWERCASE: 2,
            parseFontCategory(fontFamily) {
                if (!fontFamily || typeof fontFamily !== 'string') return 0;
                const lower = fontFamily.toLowerCase();
                if (lower.includes('anton') || lower.includes('bebas') || lower.includes('teko') || lower.includes('condensed')) return 3;
                if (lower.includes('playfair') || lower.includes('times') || lower.includes('serif')) return 1;
                if (lower.includes('mono') || lower.includes('courier') || lower.includes('consolas')) return 2;
                if (lower.includes('script') || lower.includes('pacifico') || lower.includes('dancing') || lower.includes('cursive') || lower.includes('vibes')) return 4;
                return 0; // Sans
            },
            parseAlign(align) {
                if (!align || typeof align !== 'string') return 0;
                const lower = align.toLowerCase();
                if (lower === 'center') return 1;
                if (lower === 'right') return 2;
                if (lower === 'justify') return 3;
                return 0;
            },
            parseTransform(transform) {
                if (!transform || typeof transform !== 'string') return 0;
                const lower = transform.toLowerCase();
                if (lower === 'uppercase') return 1;
                if (lower === 'lowercase') return 2;
                return 0;
            },
            layout(text, options = {}) {
                ensureValidMemory();
                const fontSize = typeof options.fontSize === 'number' ? options.fontSize : (parseFloat(options.fontSize) || 60.0);
                const maxWidth = typeof options.maxWidth === 'number' ? options.maxWidth : (parseFloat(options.maxWidth) || 0.0);
                const letterSpacing = typeof options.letterSpacing === 'number' ? options.letterSpacing : (parseFloat(options.letterSpacing) || 0.0);
                const lineHeight = typeof options.lineHeight === 'number' ? options.lineHeight : (parseFloat(options.lineHeight) || 1.2);
                const textAlign = typeof options.textAlign === 'number' ? options.textAlign : this.parseAlign(options.textAlign);
                const fontCat = typeof options.fontCategory === 'number' ? options.fontCategory : this.parseFontCategory(options.fontFamily);
                const transform = typeof options.textTransform === 'number' ? options.textTransform : this.parseTransform(options.textTransform);
                const str = String(text != null ? text : '');
                const charCount = Math.min(str.length, 4096);
                const inputView = getTextInputView();
                for (let i = 0; i < charCount; i++) {
                    inputView[i] = str.charCodeAt(i);
                }
                const fn = getExport('wasm_text_layout');
                fn(charCount, fontSize, maxWidth, letterSpacing, lineHeight, textAlign, fontCat, transform);
                const resView = getTextResultViews();
                return {
                    boundingWidth: resView.f32[0],
                    boundingHeight: resView.f32[1],
                    lineCount: resView.u32[2],
                    glyphCount: resView.u32[3],
                    wordCount: resView.u32[4],
                    firstBaseline: resView.f32[5]
                };
            },
            getGlyphCount() {
                const res = getTextResultViews();
                return res ? res.u32[3] : 0;
            },
            getResult() {
                const res = getTextResultViews();
                return {
                    boundingWidth: res.f32[0],
                    boundingHeight: res.f32[1],
                    lineCount: res.u32[2],
                    glyphCount: res.u32[3],
                    wordCount: res.u32[4],
                    firstBaseline: res.f32[5]
                };
            },
            getGlyph(index, out) {
                const glyphs = getTextGlyphsViews();
                const base = index << 3;
                const obj = out || {};
                obj.x = glyphs.f32[base + 0];
                obj.y = glyphs.f32[base + 1];
                obj.w = glyphs.f32[base + 2];
                obj.h = glyphs.f32[base + 3];
                obj.unicode = glyphs.u32[base + 4];
                const word5 = glyphs.u32[base + 5];
                obj.lineIndex = word5 & 0xFFFF;
                obj.charIndex = (word5 >>> 16) & 0xFFFF;
                obj.advance = glyphs.f32[base + 6];
                obj.flags = glyphs.u32[base + 7];
                return obj;
            },
            registerGlyphMetric(fontCategory, unicode, advance) {
                const fn = getExport('wasm_text_register_glyph_metric');
                if (fn) {
                    fn(fontCategory >>> 0, unicode >>> 0, advance);
                }
            },
            hash(text, options = {}) {
                const fontSize = typeof options.fontSize === 'number' ? options.fontSize : (parseFloat(options.fontSize) || 60.0);
                const maxWidth = typeof options.maxWidth === 'number' ? options.maxWidth : (parseFloat(options.maxWidth) || 0.0);
                const letterSpacing = typeof options.letterSpacing === 'number' ? options.letterSpacing : (parseFloat(options.letterSpacing) || 0.0);
                const lineHeight = typeof options.lineHeight === 'number' ? options.lineHeight : (parseFloat(options.lineHeight) || 1.2);
                const textAlign = typeof options.textAlign === 'number' ? options.textAlign : this.parseAlign(options.textAlign);
                const str = String(text != null ? text : '');
                const charCount = Math.min(str.length, 4096);
                const inputView = getTextInputView();
                for (let i = 0; i < charCount; i++) {
                    inputView[i] = str.charCodeAt(i);
                }
                const fn = getExport('wasm_text_layout_hash');
                if (fn) {
                    return BigInt.asUintN(64, fn(charCount, fontSize, maxWidth, letterSpacing, lineHeight, textAlign));
                }
                return BigInt(strHash(str) ^ (fontSize | 0));
            },
            getViews() {
                return {
                    inputView: getTextInputView(),
                    glyphsViews: getTextGlyphsViews(),
                    resultViews: getTextResultViews()
                };
            }
        },
        textPresets: {
            _cache: null,
            _shaderCache: new Map(),
            getCatalog() {
                if (this._cache) return this._cache;
                const ptrFn = getOptionalExport('wasm_text_preset_catalog_ptr');
                const lenFn = getOptionalExport('wasm_text_preset_catalog_len');
                if (!ptrFn || !lenFn) return null;
                const ptr = ptrFn() >>> 0;
                const len = lenFn() >>> 0;
                if (!ptr || !len) return null;
                ensureValidMemory();
                if (ptr + len > STATE.views.u8.length) return null;
                const text = projectItemsDecoder.decode(STATE.views.u8.subarray(ptr, ptr + len));
                this._cache = JSON.parse(text);
                return this._cache;
            },
            evalMotionPreviews(nowMs) {
                const evalFn = getOptionalExport('wasm_text_motion_preview_eval_all');
                const strideFn = getOptionalExport('wasm_text_motion_preview_stride');
                if (!evalFn) return null;
                const stride = strideFn ? (strideFn() >>> 0) : 24;
                const ptr = evalFn(Number(nowMs) || 0) >>> 0;
                if (!ptr) return null;
                ensureValidMemory();
                const base = ptr >> 2;
                const needed = 32 * stride;
                if (base + needed > STATE.views.f32.length) return null;
                return { stride, data: STATE.views.f32.subarray(base, base + needed) };
            },
            getVisualPreviewShader(visualIdx) {
                const idx = visualIdx >>> 0;
                if (this._shaderCache.has(idx)) return this._shaderCache.get(idx);
                const glslPtrFn = getOptionalExport('wasm_text_visual_preview_glsl_ptr');
                const glslLenFn = getOptionalExport('wasm_text_visual_preview_glsl_len');
                const tapePtrFn = getOptionalExport('wasm_text_visual_preview_tape_ptr');
                if (!glslPtrFn || !glslLenFn || !tapePtrFn) return null;
                const gPtr = glslPtrFn(idx) >>> 0;
                const gLen = glslLenFn(idx) >>> 0;
                if (!gPtr || !gLen) {
                    this._shaderCache.set(idx, null);
                    return null;
                }
                const tPtr = tapePtrFn(idx) >>> 0;
                ensureValidMemory();
                const glsl = projectItemsDecoder.decode(STATE.views.u8.subarray(gPtr, gPtr + gLen));
                const tape = tPtr ? new Float32Array(STATE.views.f32.subarray(tPtr >> 2, (tPtr >> 2) + 32)) : new Float32Array(32);
                const spec = { glsl, tape };
                this._shaderCache.set(idx, spec);
                return spec;
            }
        },
        // --------------------------------------------------------------------
        // 14. THáº¾ TRáº¬N Ká»ŠCH Báº¢N & STATEINFO (TIMELINE POSITION SUBSYSTEM)
        // Ãp dá»¥ng mÃ´ hÃ¬nh Position & StateInfo tá»« Stockfish
        // --------------------------------------------------------------------
        position: {
            clear() {
                getExport('wasm_pos_clear')();
            },
            // ================================================================
            // WARM PATH: DIRECT ATOMIC IN-PLACE MUTATION (< 100ns, Zero JSON)
            // ================================================================
            mutateRegF32(slot, regIdx, val) {
                const fn = getExport('wasm_pos_mutate_reg_f32');
                if (fn) fn(slot >>> 0, regIdx >>> 0, Number(val));
            },
            mutateRegU32(slot, regIdx, val) {
                const fn = getExport('wasm_pos_mutate_reg_u32');
                if (fn) fn(slot >>> 0, regIdx >>> 0, val >>> 0);
            },
            mutateBit(slot, bitIdx, val) {
                const fn = getExport('wasm_pos_mutate_bit');
                if (fn) fn(slot >>> 0, bitIdx >>> 0, val ? 1 : 0);
            },
            getSlotRegF32(slot, regIdx) {
                const fn = getExport('wasm_pos_get_slot_reg_f32');
                return fn ? fn(slot >>> 0, regIdx >>> 0) : 0;
            },
            getSlotRegU32(slot, regIdx) {
                const fn = getExport('wasm_pos_get_slot_reg_u32');
                return fn ? fn(slot >>> 0, regIdx >>> 0) : 0;
            },
            getSlotBit(slot, bitIdx) {
                const fn = getExport('wasm_pos_get_slot_bit');
                return fn ? (fn(slot >>> 0, bitIdx >>> 0) !== 0) : false;
            },
            mutateFxParamF32(instanceSlot, regIdx, val) {
                const fn = getExport('wasm_fx_mutate_param_f32');
                if (fn) fn(instanceSlot >>> 0, regIdx >>> 0, Number(val));
            },
            mutateFxBit(instanceSlot, bitIdx, val) {
                const fn = getExport('wasm_fx_mutate_bit');
                if (fn) fn(instanceSlot >>> 0, bitIdx >>> 0, val ? 1 : 0);
            },
            invalidateTextCaches() {
                const fn = getOptionalExport('wasm_renderer_invalidate_text_caches');
                if (fn) fn();
            },
            putItem(slot, it, baseX = 0, baseY = 0) {
                const fn = getExport('wasm_pos_put_item');
                const typeMap = {
                    background: 1, video: 2, image: 3, path: 4,
                    text: 5, audio: 6, effect: 7
                };
                const t = typeMap[it.type] || 0;
                const flags = (it.spin ? 4 : 0);
                const spinSpeed = Number(it.spin) || 0;
                const vol = it.volume !== undefined ? Number(it.volume) : (it.volunm !== undefined ? Number(it.volunm) : (it.vol !== undefined ? Number(it.vol) : 1));
                const z = it.z || 0;
                const rotateDeg = Number(it.rotateDeg || it.rotation || 0);
                let resId = 0;
                if (it.type === 'background') {
                    const bgCol = (it.css && (it.css['background-color'] || it.css.background)) || it['background-color'] || it.background || '#000000';
                    resId = WasmBridge.manager.parseTimelineColor(bgCol, 0xFF000000);
                } else {
                    resId = strHash(it.src || it.id || '');
                }
                const tier = NATIVE_TIER[(Number(it.tier) || 0) & 3];
                fn(
                    slot >>> 0,
                    (it.uidNum || slot) >>> 0,
                    t >>> 0,
                    tier >>> 0,
                    flags >>> 0,
                    BigInt(Math.round(it.start || 0)),
                    BigInt(Math.round(it.end || 0)),
                    Number(it.width || it.baseW || ((global.state && global.state.renderConfig && global.state.renderConfig.baseW) || 1920)),
                    Number(it.height || it.baseH || ((global.state && global.state.renderConfig && global.state.renderConfig.baseH) || 1080)),
                    spinSpeed,
                    0,
                    vol,
                    z | 0,
                    resId >>> 0,
                    Number(baseX) || 0,
                    Number(baseY) || 0,
                    rotateDeg
                );
            },
            setKeyframe(slot, kfIdx, offsetMs, opacity = 1.0, x = 0, y = 0, w = 0, h = 0, rotateDeg = 0, scale = 1.0) {
                getExport('wasm_pos_set_keyframe')(slot >>> 0, kfIdx >>> 0, offsetMs | 0, opacity, x, y, w, h, rotateDeg, scale);
            },
            setTextParams(slot, params = {}) {
                getExport('wasm_pos_set_text_params')(
                    slot >>> 0,
                    Number(params.fontSize) || 32,
                    Number(params.lineHeight) || 1.25,
                    Number(params.letterSpacing) || 0,
                    Number(params.strokeWidth) || 0,
                    Number(params.anchorX) || 0,
                    Number(params.anchorY) || 0,
                    (params.color !== undefined ? params.color : 0xFFFFFFFF) >>> 0,
                    (params.strokeColor || 0) >>> 0,
                    (params.shadowColor || 0) >>> 0,
                    Number(params.shadowBlur) || 0,
                    Number(params.shadowOffsetX) || 0,
                    Number(params.shadowOffsetY) || 0,
                    (Number(params.fontWeight) || 400) >>> 0,
                    (Number(params.textAlign) || 0) >>> 0,
                    (Number(params.fontCategory) || 0) >>> 0,
                    (Number(params.wordGap) || 0),
                    (Number(params.flowFlags) || 0) >>> 0,
                    (Number(params.textTransform) || 0) >>> 0,
                    (Number(params.fontHash) || 0) >>> 0,
                    (Number(params.lineCount) || 1) >>> 0,
                    // styleBits: bit0 italic | bit1-3 decoration (underline, strike, superscript) | bit4 inheritColor
                    (((params.isItalic ? 1 : 0)) |
                        (((Number(params.textDecoration) || 0) & 7) << 1) |
                        ((params.inheritColor ? 1 : 0) << 4)) >>> 0
                );
            },
            getTextParamsPtr() {
                return getExport('wasm_pos_get_text_params_ptr')();
            },
            getPathParamsPtr() {
                const fn = getOptionalExport('wasm_pos_get_path_params_ptr');
                return fn ? fn() : 0;
            },
            getPathParams(slot) {
                const ptr = this.getPathParamsPtr();
                if (!ptr || !STATE.memory) return null;
                const slotOffset = ptr + (slot >>> 0) * 112;
                if (slotOffset + 112 > STATE.memory.buffer.byteLength) return null;
                const bitsLow = new Uint32Array(STATE.memory.buffer, slotOffset, 2)[0];
                const regF32 = new Float32Array(STATE.memory.buffer, slotOffset + 16, 24);
                const regU32 = new Uint32Array(STATE.memory.buffer, slotOffset + 16, 24);
                const hasFill = (bitsLow & (1 << 6)) !== 0 ? 1 : 0;
                const hasStroke = (bitsLow & (1 << 7)) !== 0 ? 1 : 0;
                const inheritFill = (bitsLow & (1 << 8)) !== 0 ? 1 : 0;
                const fillColor = regU32[14];
                const strokeColor = regU32[15];
                const strokeWidth = regF32[9];
                const strokeMiterlimit = regF32[10] > 0 ? regF32[10] : 4.0;
                const strokeDashoffset = regF32[11];
                const fillRule = ((bitsLow >> 1) & 1) === 1 ? 'evenodd' : 'nonzero';
                const lineCapVal = (bitsLow >> 2) & 3;
                const lineCap = lineCapVal === 1 ? 'round' : (lineCapVal === 2 ? 'square' : 'butt');
                const lineJoinVal = (bitsLow >> 4) & 3;
                const lineJoin = lineJoinVal === 1 ? 'round' : (lineJoinVal === 2 ? 'bevel' : 'miter');
                const toCss = (c) => {
                    const r = c & 0xff, g = (c >> 8) & 0xff, b = (c >> 16) & 0xff, a = ((c >> 24) & 0xff) / 255;
                    return `rgba(${r}, ${g}, ${b}, ${a.toFixed(3)})`;
                };
                return {
                    fillColor, strokeColor, strokeWidth, strokeMiterlimit, strokeDashoffset,
                    fillRule, lineCap, lineJoin, hasFill, hasStroke, inheritFill,
                    fillCss: hasFill ? toCss(fillColor) : 'none',
                    strokeCss: hasStroke ? toCss(strokeColor) : 'none',
                    width: Math.max(0, regF32[2] - regF32[0]),
                    height: Math.max(0, regF32[3] - regF32[1]),
                    viewBox: [regF32[19], regF32[20], regF32[21], regF32[22]]
                };
            },
            setTrackInfo(slot, count, easing = 0, contentMask = 0, hasSpatial = 1) {
                getExport('wasm_pos_set_track_info')(slot >>> 0, count >>> 0, easing >>> 0, contentMask >>> 0, hasSpatial >>> 0);
            },
            getTrackCount(slot) {
                const fn = getOptionalExport('wasm_pos_get_track_count');
                return fn ? fn(slot >>> 0) : 0;
            },
            getTrackContentMask(slot) {
                const fn = getOptionalExport('wasm_pos_get_track_content_mask');
                return fn ? fn(slot >>> 0) : 0;
            },
            getTrackFrameOffset(slot, kfIdx) {
                const fn = getOptionalExport('wasm_pos_get_track_frame_offset');
                return fn ? fn(slot >>> 0, kfIdx >>> 0) : -1;
            },
            getTrackActiveSteps(slot, nowMs) {
                const fn = getOptionalExport('wasm_pos_get_track_active_steps');
                return fn ? fn(slot >>> 0, BigInt(Math.floor(nowMs))) : 0;
            },
            getSlotMode(slot) {
                const fn = getOptionalExport('wasm_pos_get_slot_mode');
                return fn ? fn(slot >>> 0) : -1;
            },
            getByModeBB(mode) {
                const wordFn = getOptionalExport('wasm_pos_get_by_mode_bb_word');
                const blocksFn = getOptionalExport('wasm_pos_get_mask_blocks');
                if (wordFn && blocksFn) {
                    const blocks = blocksFn() >>> 0;
                    let mask = 0n;
                    for (let b = 0; b < blocks; b++) {
                        mask |= BigInt.asUintN(64, wordFn(mode >>> 0, b)) << BigInt(b * 64);
                    }
                    return mask;
                }
                const fn = getOptionalExport('wasm_pos_get_by_mode_bb');
                return fn ? BigInt(fn(mode >>> 0)) : 0n;
            },
            getStateDirtyBB() {
                const wordFn = getOptionalExport('wasm_pos_get_state_dirty_bb_word');
                const blocksFn = getOptionalExport('wasm_pos_get_mask_blocks');
                if (wordFn && blocksFn) {
                    const blocks = blocksFn() >>> 0;
                    let mask = 0n;
                    for (let b = 0; b < blocks; b++) {
                        mask |= BigInt.asUintN(64, wordFn(b)) << BigInt(b * 64);
                    }
                    return mask;
                }
                const fn = getOptionalExport('wasm_pos_get_state_dirty_bb');
                return fn ? BigInt(fn()) : 0n;
            },
            debugEval(slot, nowMs) {
                const fn = getOptionalExport('wasm_pos_debug_eval');
                return fn ? fn(slot >>> 0, BigInt(Math.floor(nowMs))) : 0;
            },
            debugStepInfo(slot) {
                const fn = getOptionalExport('wasm_pos_debug_step_info');
                return fn ? fn(slot >>> 0) : 0;
            },
            debugSlotFilter(slot) {
                const fn = getOptionalExport('wasm_pos_debug_slot_filter');
                return fn ? fn(slot >>> 0) : 0;
            },
            debugSlotFlags(slot) {
                const fn = getOptionalExport('wasm_pos_debug_slot_flags');
                return fn ? fn(slot >>> 0) : 0;
            },
            removeItem(slot) {
                getExport('wasm_pos_remove_item')(slot >>> 0);
            },
            setDuration(durMs) {
                const d = Number.isFinite(durMs) ? durMs : 0;
                getExport('wasm_pos_set_duration')(BigInt(Math.round(d)));
            },
            stepTo(nextTimeMs) {
                const t = Number.isFinite(nextTimeMs) ? nextTimeMs : 0;
                const c = getExport('wasm_pos_step_to')(BigInt(Math.floor(t)));
                dlCount = c;
                return c;
            },
            undoStep() {
                const c = getExport('wasm_pos_undo_step')();
                dlCount = c;
                return c;
            },
            getActiveMask() {
                const wordFn = getOptionalExport('wasm_pos_get_active_mask_word');
                const blocksFn = getOptionalExport('wasm_pos_get_mask_blocks');
                if (wordFn && blocksFn) {
                    const blocks = blocksFn() >>> 0;
                    let mask = 0n;
                    for (let b = 0; b < blocks; b++) {
                        mask |= BigInt.asUintN(64, wordFn(b)) << BigInt(b * 64);
                    }
                    return mask;
                }
                return BigInt.asUintN(64, getExport('wasm_pos_get_active_mask')());
            },
            getActiveAudioMask() {
                return this.getActiveMediaMask();
            },
            getActiveMediaMask() {
                const wordFn = getOptionalExport('wasm_pos_get_active_media_mask_word');
                const blocksFn = getOptionalExport('wasm_pos_get_mask_blocks');
                if (wordFn && blocksFn) {
                    const blocks = blocksFn() >>> 0;
                    let mask = 0n;
                    for (let b = 0; b < blocks; b++) {
                        mask |= BigInt.asUintN(64, wordFn(b)) << BigInt(b * 64);
                    }
                    return mask;
                }
                const fn = getExport('wasm_pos_get_active_media_mask');
                return fn ? BigInt.asUintN(64, fn()) : BigInt.asUintN(64, getExport('wasm_pos_get_active_audio_mask')());
            },
            setStageDimensions(w, h) {
                const rc = (global.state && global.state.renderConfig) || null;
                const defW = (rc && rc.baseW) || 1920;
                const defH = (rc && rc.baseH) || 1080;
                getExport('wasm_pos_set_stage_dimensions')(Number(w) || defW, Number(h) || defH);
            },
            getTime() {
                return Number(getExport('wasm_pos_get_time')());
            },
            hasItems() {
                return getExport('wasm_pos_has_items')() === 1;
            },
            setBassParams(slot, hop, colorCount, isBassActive) {
                getExport('wasm_pos_set_bass_params')(
                    slot >>> 0,
                    Number(hop) || 0.05,
                    colorCount >>> 0,
                    isBassActive ? 1 : 0
                );
            },
            setBassColor(slot, colorIdx, bgRgba, textRgba) {
                getExport('wasm_pos_set_bass_color')(
                    slot >>> 0,
                    colorIdx >>> 0,
                    bgRgba >>> 0,
                    textRgba >>> 0
                );
            },
            setBassHits(slot, hitsArray) {
                if (!hitsArray || !hitsArray.length) return;
                ensureValidMemory();
                const n = Math.min(8192, hitsArray.length);
                const inputPtr = STATE.textInputBufPtr;
                if (!inputPtr) return;
                const u16View = new Uint16Array(STATE.memory.buffer, inputPtr, n);
                for (let i = 0; i < n; i++) {
                    u16View[i] = hitsArray[i] & 0xFFFF;
                }
                getExport('wasm_pos_set_bass_hits')(slot >>> 0, inputPtr, n);
            },
            getDefinedProps(slot) {
                const fn = getExport('wasm_pos_get_defined_props');
                return fn ? BigInt(fn(slot >>> 0)) : 0n;
            },
            getKeyframedProps(slot) {
                const fn = getExport('wasm_pos_get_keyframed_props');
                return fn ? BigInt(fn(slot >>> 0)) : 0n;
            },
            getStaticZobristKey(slot) {
                const fn = getExport('wasm_pos_get_static_zobrist_key');
                return fn ? BigInt(fn(slot >>> 0)) : 0n;
            },
            getDefinedPropsWord(slot, wordIdx) {
                const fn = getExport('wasm_pos_get_defined_props_word');
                return fn ? BigInt(fn(slot >>> 0, wordIdx >>> 0)) : 0n;
            },
            getKeyframedPropsWord(slot, wordIdx) {
                const fn = getExport('wasm_pos_get_keyframed_props_word');
                return fn ? BigInt(fn(slot >>> 0, wordIdx >>> 0)) : 0n;
            },
            getTotalDefinedCount() {
                const fn = getExport('wasm_pos_get_total_defined_count');
                return fn ? fn() : 0;
            },
            getTotalKeyframedCount() {
                const fn = getExport('wasm_pos_get_total_keyframed_count');
                return fn ? fn() : 0;
            },
            getStaticSlotCount() {
                const fn = getExport('wasm_pos_get_static_slot_count');
                return fn ? fn() : 0;
            }
        },
        // --------------------------------------------------------------------
        // 15. C++ NATIVE AUDIO CLOCK & ENVELOPE ENGINE (ZERO-GC / ZERO-CRACKLE)
        // --------------------------------------------------------------------
        audioEngine: {
            get masterSlot() { return STATE.abi.constants.masterAudioSlot; },
            get maxTracks() { return STATE.abi.constants.maxAudioTracks; },
            _syncResult: { actionMask: 0, targetSec: 0, targetVolume: 1, driftEma: 0 },
            scheduleVolumeEnvelope(param, slot, at) {
                ensureValidMemory();
                if (!STATE.audioVolumeEnvelopesPtr) {
                    throw new Error('[WasmBridge FATAL] Audio volume-envelope engine is unavailable.');
                }
                if (!Number.isInteger(slot) || slot < 0 || slot >= STATE.abi.constants.maxAudioTracks) {
                    throw new Error('[WasmBridge FATAL] Invalid native audio track slot: ' + slot);
                }
                const base = (STATE.audioVolumeEnvelopesPtr + slot * audioEnvelopeLayout.size) >> 2;
                const initialVolume = STATE.views.f32[base + audioEnvelopeLayout.index.initialVolume];
                const count = STATE.views.u32[base + audioEnvelopeLayout.index.count];
                param.setValueAtTime(initialVolume, at);
                for (let i = 0; i < count; i++) {
                    const point = base + (audioEnvelopeLayout.byte.points + i * audioPointLayout.size) / 4;
                    const offsetMs = STATE.views.u32[point + audioPointLayout.index.offsetMs] | 0;
                    const volume = STATE.views.f32[point + audioPointLayout.index.volume];
                    param.linearRampToValueAtTime(volume, at + offsetMs / 1000);
                }
            },
            syncTrack(slot, timelineNowMs, mediaCurrentSec, wallNowMs, isPlaying, isPaused, isSeeking) {
                if (STATE.ready && STATE.audioSyncResultPtr) {
                    ensureValidMemory();
                    const fn = getExport('wasm_audio_sync_track');
                    if (fn) {
                        const mask = fn(
                            slot >>> 0,
                            Number(timelineNowMs) || 0,
                            Number(mediaCurrentSec) || 0,
                            Number(wallNowMs) || 0,
                            isPlaying ? 1 : 0,
                            isPaused ? 1 : 0,
                            isSeeking ? 1 : 0
                        ) >>> 0;
                        const baseIdx = STATE.audioSyncResultPtr >> 2;
                        const r = this._syncResult;
                        r.actionMask = mask;
                        r.targetSec = STATE.views.f32[baseIdx + audioSyncLayout.targetSec];
                        r.targetVolume = STATE.views.f32[baseIdx + audioSyncLayout.targetVolume];
                        r.driftEma = STATE.views.f32[baseIdx + audioSyncLayout.driftEma];
                        return r;
                    }
                }
                return null;
            }
        },
        // --------------------------------------------------------------------
        // 16. C++ MASTER ACTIVE CLOCK & SHARED STATE (ZERO-COPY THE LIVING CORE)
        // --------------------------------------------------------------------
        clock: {
            getViews: getSharedStateViews,
            getTime() {
                const v = getSharedStateViews();
                return v.f64[sharedLayout.currentTimeMs];
            },
            getDuration() {
                const v = getSharedStateViews();
                return v.f64[sharedLayout.projectDurationMs];
            },
            getState() {
                const v = getSharedStateViews();
                return v.u32[sharedLayout.playbackState]; // 0=Stopped, 1=Playing, 2=Paused
            },
            getActiveCount() {
                const v = getSharedStateViews();
                return v.u32[sharedLayout.activeItemsCount];
            },
            getActiveMask() {
                const v = getSharedStateViews();
                return v.dataView.getBigUint64(STATE.abi.layouts.SharedState.byte.activeMask, true);
            },
            getFrameIndex() {
                const v = getSharedStateViews();
                return v.u32[sharedLayout.frameIndex];
            },
            getCommandCount() {
                const v = getSharedStateViews();
                return v.u32[sharedLayout.commandCount];
            },
            getActiveBgColor() {
                const v = getSharedStateViews();
                return v.u32[sharedLayout.activeBgColorRgba];
            },
            getActiveTextColor() {
                const v = getSharedStateViews();
                return v.u32[sharedLayout.activeTextColorRgba];
            },
            getActiveBassHitIdx() {
                const v = getSharedStateViews();
                return v.u32[sharedLayout.activeBassHitIdx];
            },
            play() {
                if (STATE.ready) getExport('wasm_clock_play')();
            },
            pause() {
                if (STATE.ready) getExport('wasm_clock_pause')();
            },
            stop() {
                if (STATE.ready) getExport('wasm_clock_stop')();
            },
            setRate(rate) {
                if (STATE.ready) getExport('wasm_clock_set_rate')(Number(rate));
            },
            setDuration(durMs) {
                if (STATE.ready) getExport('wasm_clock_set_duration')(Number(durMs));
            },
            seek(timeMs) {
                if (!STATE.ready) return 0;
                const fn = getExport('wasm_clock_seek');
                return fn(Number(timeMs) || 0.0);
            },
            tickPreview(deltaMs) {
                getExport('wasm_clock_tick_preview')(deltaMs);
            },
            tick(deltaMs) {
                if (!STATE.ready) return 0;
                const fn = getExport('wasm_clock_tick');
                return fn(Number(deltaMs) || 0.0);
            }
        },
        // --------------------------------------------------------------------
        // 17. SLOT STATE TRACKER (STOCKFISH ZERO-MAP DELTA TRACKER)
        // --------------------------------------------------------------------
        slotTracker: {
            reset() {
                const fn = getExport('wasm_slot_tracker_reset');
                if (fn) fn();
            },
            evaluate(frameTick, stageW, stageH, maxDirty = 8, outDirtyBuf = null) {
                const fn = getExport('wasm_slot_tracker_evaluate');
                const count = fn ? fn(frameTick, stageW, stageH, maxDirty) : 0;
                if (count > 0 && outDirtyBuf) {
                    ensureValidMemory();
                    const f64Offset = STATE.dirtyBufPtr >> 3;
                    outDirtyBuf.set(STATE.views.f64.subarray(f64Offset, f64Offset + (count << 2)));
                }
                return count;
            },
            getStillN(slot, subSlot = 0) {
                const fn = getExport('wasm_slot_tracker_get_still_n');
                return fn ? fn(slot, subSlot) : 0;
            },
            getBounds(slot, subSlot = 0, out4) {
                const out = out4 || new Float32Array(4);
                const fn = getExport('wasm_slot_tracker_get_bounds');
                if (fn && STATE.areaPtr) {
                    fn(slot, subSlot, STATE.areaPtr);
                    out.set(STATE.views.f32.subarray(STATE.areaPtr >> 2, (STATE.areaPtr >> 2) + 4));
                }
                return out;
            }
        },
        // --------------------------------------------------------------------
        // 19. NATRON EFFECT ENGINE & PHYSICAL TRANSITIONS (C++ SIMD / ZERO-COPY)
        // --------------------------------------------------------------------
        effectEngine: {
            computeIntroOutroState(isOutro, u) {
                const fn = getExport('wasm_compute_intro_outro_state');
                if (!fn) return false;
                const active = fn(isOutro ? 1 : 0, u) === 1;
                forwardEffectCacheMiss();
                return active;
            },
            getStatePtr() {
                const fn = getExport('wasm_get_intro_outro_state_buf');
                return fn ? fn() : 0;
            },
            getStateView() {
                ensureValidMemory();
                const ptr = this.getStatePtr();
                return STATE.views.f32.subarray(ptr >> 2, (ptr >> 2) + 38);
            },
            isIdentity(effectType, nowMs, startMs, endMs, param0 = 0, param1 = 0) {
                const fn = getExport('wasm_effect_is_identity');
                return fn ? (fn(effectType, nowMs, startMs, endMs, param0, param1) === 1) : false;
            },
            computeRoI(effectType, nowMs, startMs, endMs, W, H, inX0, inY0, inX1, inY1, outRoI4) {
                const fn = getExport('wasm_effect_compute_roi');
                if (fn && STATE.effectScratchPtr) {
                    fn(effectType, nowMs, startMs, endMs, W, H, inX0, inY0, inX1, inY1, STATE.effectScratchPtr);
                    ensureValidMemory();
                    const off = STATE.effectScratchPtr >> 2;
                    if (outRoI4) {
                        outRoI4[0] = STATE.views.f32[off];
                        outRoI4[1] = STATE.views.f32[off + 1];
                        outRoI4[2] = STATE.views.f32[off + 2];
                        outRoI4[3] = STATE.views.f32[off + 3];
                    }
                    forwardEffectCacheMiss();
                    return outRoI4;
                }
                return null;
            }
        },
        // --------------------------------------------------------------------
        // 20. NATRON PROXY RENDER SCALE (SCRUBBING & DOWNSAMPLING SUBSYSTEM)
        // --------------------------------------------------------------------
        renderScale: {
            set(sx, sy) {
                const fn = getExport('wasm_render_scale_set');
                if (fn) fn(sx, sy);
            },
            setLevel(level) {
                const fn = getExport('wasm_render_scale_set_level');
                if (fn) fn(level);
            },
            get(outScale2) {
                const fn = getExport('wasm_render_scale_get');
                if (fn && STATE.areaPtr) {
                    fn(STATE.areaPtr);
                    ensureValidMemory();
                    const off = STATE.areaPtr >> 2;
                    const sx = STATE.views.f32[off];
                    const sy = STATE.views.f32[off + 1];
                    if (outScale2) {
                        outScale2[0] = sx;
                        outScale2[1] = sy;
                    }
                    return [sx, sy];
                }
                return [1.0, 1.0];
            },
            isIdentity() {
                const fn = getExport('wasm_render_scale_is_identity');
                return fn ? (fn() === 1) : true;
            }
        },
        // --------------------------------------------------------------------
        // 21. HEAVY MATHEMATICAL EFFECT SIMULATION ENGINES (C++ SIMD NATIVE)
        // --------------------------------------------------------------------
        effectMath: {
            zoomEvaluatePeriodic(speed, amplitude, phase, tilt, mirror, tMs, out3) {
                const fn = getExport('wasm_zoom_evaluate_periodic');
                if (!fn || !STATE.effectScratchPtr) {
                    throw new Error('[WasmBridge FATAL] Missing native zoom evaluator');
                }
                fn(speed, amplitude, phase, tilt, mirror ? 1 : 0, tMs, STATE.effectScratchPtr);
                ensureValidMemory();
                const off = STATE.effectScratchPtr >> 2;
                const result = out3 || effectZoomResult;
                result[0] = STATE.views.f32[off];
                result[1] = STATE.views.f32[off + 1];
                result[2] = STATE.views.f32[off + 2] > 0.5 ? 1 : 0;
                forwardEffectCacheMiss();
                return result;
            },
            shakeEvaluate(speed, amplitude, tilt, fadeMs, tMs, durMs, W, H, out4) {
                const fn = getExport('wasm_shake_evaluate');
                if (!fn || !STATE.effectScratchPtr) {
                    throw new Error('[WasmBridge FATAL] Missing native shake evaluator');
                }
                fn(speed, amplitude, tilt, fadeMs, tMs, durMs, W, H, STATE.effectScratchPtr);
                ensureValidMemory();
                const off = STATE.effectScratchPtr >> 2;
                const result = out4 || effectShakeResult;
                result[0] = STATE.views.f32[off];
                result[1] = STATE.views.f32[off + 1];
                result[2] = STATE.views.f32[off + 2];
                result[3] = STATE.views.f32[off + 3];
                forwardEffectCacheMiss();
                return result;
            },
            shakeScaleBoost(amplitude, tiltDeg, W, H) {
                const fn = getExport('wasm_shake_scale_boost');
                if (!fn) {
                    throw new Error('[WasmBridge FATAL] Missing native shake scale evaluator');
                }
                return fn(amplitude, tiltDeg, W, H);
            },
            flickerEvaluatePeriodic(speed, brightness, baseVal, isSquare, tMs) {
                const fn = getExport('wasm_flicker_evaluate_periodic');
                if (!fn) {
                    throw new Error('[WasmBridge FATAL] Missing native flicker evaluator');
                }
                const result = fn(speed, brightness, baseVal, isSquare ? 1 : 0, tMs);
                forwardEffectCacheMiss();
                return result;
            },
            renderIntroField(tau, m, flip, ringR, barY0, barY1, barPIn, barPOut, barTIn, barTOut, barSp, barActive, lineYc, linePlateau, lineCore, lineHw1, lineHw2, lineState, lineActive, lw, lh, W, H, baseW, baseH, outPixelsU32) {
                const fn = getExport('wasm_effect_render_intro_field');
                if (fn && outPixelsU32) {
                    ensureValidMemory();
                    // ÄÆ°a bá»™ Ä‘á»‡m ImageData vÃ o tháº³ng Linear Memory hoáº·c render qua static scratch
                    const scratchPtr = STATE.areaPtr;
                    const rendered = fn(
                        tau, m, flip ? 1 : 0,
                        ringR,
                        barY0, barY1, barPIn, barPOut, barTIn, barTOut, barSp, barActive ? 1 : 0,
                        lineYc, linePlateau, lineCore, lineHw1, lineHw2, lineState, lineActive ? 1 : 0,
                        lw, lh,
                        W, H,
                        baseW, baseH,
                        scratchPtr
                    );
                    const count = lw * lh;
                    const u32Off = scratchPtr >> 2;
                    outPixelsU32.set(STATE.views.u32.subarray(u32Off, u32Off + count));
                    return rendered;
                }
                return 0;
            },
            getDefaultsCatalog() {
                if (this._defaultsCache) return this._defaultsCache;
                const ptrFn = getExport('wasm_effect_get_defaults_json_ptr');
                const lenFn = getExport('wasm_effect_get_defaults_json_len');
                if (!ptrFn || !lenFn) return null;
                const ptr = ptrFn();
                const len = lenFn();
                if (!ptr || !len) return null;
                ensureValidMemory();
                const bytes = STATE.views.u8.subarray(ptr, ptr + len);
                const text = new TextDecoder('utf-8').decode(bytes);
                this._defaultsCache = JSON.parse(text);
                return this._defaultsCache;
            },
            createDefault(presetId, start, end) {
                const catalog = this.getDefaultsCatalog();
                const idx = WasmBridge.fxRegistry && WasmBridge.fxRegistry.getCachedIndex ? WasmBridge.fxRegistry.getCachedIndex() : null;
                const canonId = (WasmBridge.fxRegistry && WasmBridge.fxRegistry.canonKey) ? WasmBridge.fxRegistry.canonKey(presetId) : String(presetId || '').toLowerCase().replace(/[- ]/g, '_');
                const aliasId = (idx && idx.aliases && idx.aliases[canonId]) || (canonId === 'rain_drop' ? 'rain_drop_pro' : '');
                const spec = catalog && (catalog[presetId] || catalog[canonId] || (aliasId && catalog[aliasId]));
                let item = null;
                if (spec) {
                    const raw = JSON.parse(JSON.stringify(spec));
                    const RESERVED_ITEM_KEYS = new Set(['type', 'effect', 'start', 'end', 'id', 'src', 'layer', 'z-index', 'inlines', 'spans', 'onInit', 'onAdd', 'params', 'keyframes', 'style', 'css', 'class', 'source']);
                    item = {};
                    for (const [k, v] of Object.entries(raw)) {
                        const stripped = (k.startsWith('_') && k.length > 1) ? k.slice(1) : k;
                        const targetKey = (k.startsWith('_') && RESERVED_ITEM_KEYS.has(stripped)) ? k : stripped;
                        item[targetKey] = v;
                    }
                    if (typeof item.type !== 'string' || !item.type) item.type = 'effect';
                    item.start = start;
                    item.end = (presetId === 'bg-bass') ? (start + 15000) : end;
                } else {
                    item = { type: 'effect', effect: presetId, start, end };
                    if (idx && idx.effects) {
                        const rk = idx.effects[canonId] ? canonId : (aliasId && idx.effects[aliasId] ? aliasId : '');
                        const meta = rk ? idx.effects[rk] : null;
                        if (meta && Array.isArray(meta.defaults)) {
                            for (const entry of meta.defaults) {
                                if (Array.isArray(entry) && entry.length >= 2 && typeof entry[0] === 'string' && !entry[0].startsWith('_')) {
                                    item[entry[0]] = Array.isArray(entry[1]) ? (entry[1].length === 1 ? entry[1][0] : entry[1]) : entry[1];
                                }
                            }
                        }
                    }
                }
                if (canonId === 'rain_drop' || canonId === 'rain_drop_pro' || aliasId === 'rain_drop_pro') {
                    if (Array.isArray(item.inlines) && item.inlines.length > 0) {
                        const anyOn = item.inlines.some(l => l && l.enabled);
                        if (!anyOn) {
                            for (const l of item.inlines) {
                                if (l && (l.layer === 'static1' || l.layer === 'dynamic' || l.layer === 'trail')) {
                                    l.enabled = true;
                                }
                            }
                        }
                    } else {
                        item.effect = 'rain_drop_pro';
                        item.strength = item.strength !== undefined ? item.strength : 1.0;
                        item.blur_type = item.blur_type !== undefined ? item.blur_type : 'glass';
                        item.blur = item.blur !== undefined ? item.blur : 0.0;
                        item.inlines = [
                            { layer: 'static1', enabled: true, amount: 0.5, intensity: 1.0, scale: 4.0, noise: 1.2, speed: 0.2 },
                            { layer: 'static2', enabled: false, amount: 0.5, intensity: 1.0, scale: 1.5, noise: 1.2, speed: 0.1 },
                            { layer: 'dynamic', enabled: true, amount: 0.6, intensity: 1.0, scale: 2.0, speed: 0.2 },
                            { layer: 'trail', enabled: true, amount: 30.0, intensity: 0.8, scale: 1.0, speed: 1.0 },
                            { layer: 'trail2', enabled: false, strength: 0.3, amount: 25.0 }
                        ];
                    }
                }
                return item;
            }
        },
        // --------------------------------------------------------------------
        // 22. OBS STUDIO 4x4 SIMD MATRIX PIPELINE & STACK
        // --------------------------------------------------------------------
        matrix: {
            reset() {
                const fn = getExport('wasm_matrix_stack_reset');
                if (fn) fn();
            },
            push() {
                const fn = getExport('wasm_matrix_stack_push');
                if (fn) fn();
            },
            pop() {
                const fn = getExport('wasm_matrix_stack_pop');
                if (fn) fn();
            },
            translate(tx, ty, tz = 0.0) {
                const fn = getExport('wasm_matrix_stack_translate');
                if (fn) fn(tx, ty, tz);
            },
            scale(sx, sy, sz = 1.0) {
                const fn = getExport('wasm_matrix_stack_scale');
                if (fn) fn(sx, sy, sz);
            },
            rotateZ(rad) {
                const fn = getExport('wasm_matrix_stack_rotate_z');
                if (fn) fn(rad);
            },
            getCurrent(out16) {
                const fn = getExport('wasm_matrix_stack_get_current');
                if (fn) {
                    const ptr = fn();
                    ensureValidMemory();
                    const off = ptr >> 2;
                    const view = STATE.views.f32.subarray(off, off + 16);
                    if (out16) {
                        out16.set(view);
                        return out16;
                    }
                    return view;
                }
                return null;
            },
            ortho(left, right, bottom, top, zNear, zFar, out16) {
                const fn = getExport('wasm_matrix4_ortho');
                if (fn && STATE.areaPtr) {
                    fn(left, right, bottom, top, zNear, zFar, STATE.areaPtr);
                    ensureValidMemory();
                    const off = STATE.areaPtr >> 2;
                    const view = STATE.views.f32.subarray(off, off + 16);
                    if (out16) {
                        out16.set(view);
                        return out16;
                    }
                    return view;
                }
                return null;
            },
            perspective(fovYDeg, aspect, zNear, zFar, out16) {
                const fn = getExport('wasm_matrix4_perspective');
                if (fn && STATE.areaPtr) {
                    fn(fovYDeg, aspect, zNear, zFar, STATE.areaPtr);
                    ensureValidMemory();
                    const off = STATE.areaPtr >> 2;
                    const view = STATE.views.f32.subarray(off, off + 16);
                    if (out16) {
                        out16.set(view);
                        return out16;
                    }
                    return view;
                }
                return null;
            }
        },
        // --------------------------------------------------------------------
        // 23. NATRON REVERSE-DAG RoD / RoI OPTIMIZATION ENGINE
        // --------------------------------------------------------------------
        natron: {
            optimizeRenderPlan(effectType, reqX1, reqY1, reqX2, reqY2, rodX1, rodY1, rodX2, rodY2, nowMs, startMs, endMs, param0 = 0, param1 = 0, W = 1920, H = 1080) {
                const fn = getExport('wasm_natron_optimize_render_plan');
                if (fn) {
                    const planPtr = fn(
                        effectType,
                        reqX1, reqY1, reqX2, reqY2,
                        rodX1, rodY1, rodX2, rodY2,
                        nowMs, startMs, endMs,
                        param0, param1,
                        W, H
                    );
                    ensureValidMemory();
                    const f32Off = planPtr >> 2;
                    const u32Off = planPtr >> 2;
                    return {
                        renderRoI: [
                            STATE.views.f32[f32Off],
                            STATE.views.f32[f32Off + 1],
                            STATE.views.f32[f32Off + 2],
                            STATE.views.f32[f32Off + 3]
                        ],
                        isIdentity: STATE.views.u32[u32Off + 4] === 1,
                        isCulled: STATE.views.u32[u32Off + 5] === 1,
                        splitRectCount: STATE.views.u32[u32Off + 6]
                    };
                }
                return {
                    renderRoI: [reqX1, reqY1, reqX2, reqY2],
                    isIdentity: false,
                    isCulled: false,
                    splitRectCount: 1
                };
            }
        },
        // --------------------------------------------------------------------
        // 24. NATIVE OPENGL ES 3.0 / WEBGL2 DIRECT RENDERER (ZERO-JS RENDER)
        // --------------------------------------------------------------------
        nativeRenderer: {
            init() {
                const fn = getExport('wasm_render_init');
                return fn ? (fn() === 1) : false;
            },
            hasContext() {
                const fn = getExport('wasm_render_has_context');
                return fn ? (fn() === 1) : false;
            },
            allocTexture() {
                const fn = getExport('wasm_render_alloc_texture');
                return fn ? (fn() >>> 0) : 0;
            },
            bindTexture(texId) {
                const fn = getExport('wasm_render_bind_texture');
                if (fn) fn(texId >>> 0);
            },
            freeTexture(texId) {
                const fn = getExport('wasm_render_free_texture');
                if (fn) fn(texId >>> 0);
            },
            setTextureOpaque(texId, isOpaque) {
                const fn = getExport('wasm_render_set_texture_opaque');
                if (fn) fn(texId >>> 0, isOpaque ? 1 : 0);
            },
            registerStaticTexture(slot, texId, width, height) {
                const fn = getExport('wasm_fx_register_static_texture');
                if (fn) fn(slot >>> 0, texId >>> 0, width >>> 0, height >>> 0);
            },
            syncGlyphAtlas() {
                const fn = getExport('wasm_render_sync_glyph_atlas');
                if (fn) fn();
            },
            getGlyphAtlasTexId() {
                const fn = getExport('wasm_render_get_glyph_atlas_tex_id');
                return fn ? (fn() >>> 0) : 0;
            },
            getSceneFboId() {
                const fn = getExport('wasm_render_get_scene_fbo_id');
                return fn ? (fn() >>> 0) : 0;
            },
            getSceneTexId() {
                const fn = getExport('wasm_render_get_scene_tex_id');
                return fn ? (fn() >>> 0) : 0;
            },
            storeGlyphCache(cacheSlot, glyphDataF32, glyphCount, lineWidthsF32, lineCount, lineHeight, alignCode, baselineOffset) {
                const fn = getExport('wasm_render_store_glyph_cache');
                const gPtrFn = getExport('wasm_render_get_glyph_upload_scratch');
                const lPtrFn = getExport('wasm_render_get_line_widths_scratch');
                if (!fn || !gPtrFn || !lPtrFn) return;
                ensureValidMemory();
                const gPtr = gPtrFn() >>> 0;
                const lPtr = lPtrFn() >>> 0;
                const cappedGlyphs = Math.min(512, glyphCount >>> 0);
                const cappedLines = Math.min(32, lineCount >>> 0);
                if (cappedGlyphs > 0 && glyphDataF32) {
                    STATE.views.f32.set(glyphDataF32.subarray(0, cappedGlyphs * 8), gPtr >> 2);
                }
                if (cappedLines > 0 && lineWidthsF32) {
                    STATE.views.f32.set(lineWidthsF32.subarray(0, cappedLines), lPtr >> 2);
                }
                fn(
                    cacheSlot >>> 0,
                    cappedGlyphs,
                    cappedLines,
                    lineHeight,
                    alignCode >>> 0,
                    baselineOffset
                );
            },
            executeFrame(width, height, compositeMode, useNativeRenderPlan, commandCount, staticPrefixCount, staticKey, dirtyRectCount, bgR, bgG, bgB, bgA, blitToScreen = 1) {
                const fn = getExport('wasm_render_execute_frame');
                if (!fn) {
                    throw new Error('[WasmBridge FATAL] Missing wasm_render_execute_frame export');
                }
                return fn(
                    width >>> 0,
                    height >>> 0,
                    compositeMode >>> 0,
                    useNativeRenderPlan ? 1 : 0,
                    commandCount >>> 0,
                    staticPrefixCount >>> 0,
                    staticKey >>> 0,
                    dirtyRectCount >>> 0,
                    bgR, bgG, bgB, bgA,
                    blitToScreen ? 1 : 0
                ) >>> 0;
            },
            renderTimelineFrame(nowMs, width, height, frameTick, sceneValid, bgR = 0, bgG = 0, bgB = 0, bgA = 1, blitToScreen = 1) {
                const fn = getExport('wasm_render_timeline_frame');
                if (!fn) throw new Error('[WasmBridge] wasm_render_timeline_frame is not available.');
                return fn(
                    Number(nowMs),
                    width >>> 0,
                    height >>> 0,
                    frameTick >>> 0,
                    sceneValid ? 1 : 0,
                    Number(bgR),
                    Number(bgG),
                    Number(bgB),
                    Number(bgA),
                    blitToScreen ? 1 : 0
                ) >>> 0;
            },
            setSlotTexture(slot, texId) {
                const fn = getExport('wasm_render_set_slot_texture');
                if (fn) fn(slot >>> 0, texId >>> 0);
            },
            getSlotTexturesView() {
                const fn = getOptionalExport('wasm_render_get_slot_textures_ptr');
                if (!fn) return null;
                try {
                    const ptr = fn();
                    if (!ptr) return null;
                    const buf = (STATE.memory && STATE.memory.buffer) || (STATE.instance && STATE.instance.HEAPU32 && STATE.instance.HEAPU32.buffer);
                    if (!buf) return null;
                    const slotsLen = (STATE.limits && STATE.limits.maxTimelineSlots) ? STATE.limits.maxTimelineSlots : 256;
                    return new Uint32Array(buf, ptr, slotsLen);
                } catch (e) {
                    return null;
                }
            },
            setResourceTexture(resourceId, texId) {
                const fn = getExport('wasm_render_set_resource_texture');
                if (fn) fn(resourceId >>> 0, texId >>> 0);
            },
            registerTextureDims(texId, width, height) {
                const fn = getOptionalExport('wasm_render_register_texture_dims');
                if (fn) fn(texId >>> 0, width >>> 0, height >>> 0);
            },
            computeResourceId(str) {
                if (typeof str !== 'string' || !str.length) return 0;
                const bytes = projectJsonEncoder.encode(str);
                let hash = 0;
                for (let i = 0; i < bytes.length; i++) {
                    hash = (((hash << 5) - hash) + bytes[i]) >>> 0;
                }
                return hash;
            },
            setSlotGlyphCache(slot, cacheSlot) {
                const fn = getExport('wasm_render_set_slot_glyph_cache');
                if (fn) fn(slot >>> 0, cacheSlot >>> 0);
            },
            getGlyphCacheCount(cacheSlot) {
                const fn = getExport('wasm_render_get_glyph_cache_count');
                return fn ? (fn(cacheSlot >>> 0) >>> 0) : 0;
            },
            getProjectDuration() {
                return _projectDurationResult.durationMs || 0;
            },
            resetProjectState() {
                const fn = getExport('wasm_render_reset_project_state');
                if (fn) fn();
            },
            getStateTransferPolicy() {
                const fn = getExport('wasm_shared_get_state_transfer_policy');
                return fn ? (fn() >>> 0) : 0;
            },
            batchEvaluateTimeline(startMs, endMs, stepMs, maxFrames = 16384) {
                const fn = getOptionalExport('wasm_render_batch_evaluate');
                const getPtr = getOptionalExport('wasm_render_get_batch_buffer_ptr');
                if (!fn || !getPtr) return null;
                const count = fn(Number(startMs), Number(endMs), Number(stepMs), maxFrames >>> 0) >>> 0;
                if (count === 0) return new BigUint64Array(0);
                const ptr = getPtr();
                const buf = (STATE.memory && STATE.memory.buffer) || (STATE.instance && STATE.instance.HEAPU32 && STATE.instance.HEAPU32.buffer);
                if (!buf) return null;
                return new BigUint64Array(buf.slice(ptr, ptr + count * 8));
            }
        },
        get nativeRender() {
            return this.nativeRenderer;
        },
        stream: (() => {
            const _sources = new Map();
            const _inFlight = new Set();
            function _calcResId(str) {
                if (typeof str !== 'string' || !str.length) return 0;
                const bytes = projectJsonEncoder.encode(str);
                let hash = 0;
                for (let i = 0; i < bytes.length; i++) {
                    hash = (((hash << 5) - hash) + bytes[i]) >>> 0;
                }
                return hash;
            }
            return {
                registerSource(srcPath, descriptor = {}) {
                    if (!srcPath) return 0;
                    const resId = (WasmBridge.nativeRenderer && typeof WasmBridge.nativeRenderer.computeResourceId === 'function')
                        ? WasmBridge.nativeRenderer.computeResourceId(String(srcPath))
                        : _calcResId(String(srcPath));
                    if (!resId) return 0;
                    const prev = _sources.get(resId) || {};
                    const merged = {
                        src: srcPath,
                        handle: descriptor.handle || prev.handle || null,
                        file: descriptor.file || prev.file || null,
                        url: descriptor.url || prev.url || (typeof srcPath === 'string' ? srcPath : null),
                        mediaType: descriptor.mediaType || prev.mediaType || 0,
                        size: descriptor.size || (descriptor.file && descriptor.file.size) || prev.size || 0
                    };
                    _sources.set(resId, merged);
                    if (STATE.ready) {
                        const regFn = getOptionalExport('wasm_stream_register_resource');
                        if (regFn) regFn(resId >>> 0, merged.mediaType >>> 0, Number(merged.size) || 0);
                        this.pumpRequests();
                    }
                    return resId;
                },
                scheduleAt(timeMs, isPlaying = false) {
                    if (!STATE.ready) return;
                    const schedFn = getOptionalExport('wasm_stream_schedule_at');
                    if (!schedFn) return;
                    const count = schedFn(Number(timeMs) || 0, isPlaying ? 1 : 0) >>> 0;
                    if (count > 0) this.pumpRequests();
                },
                getDurationMs(srcOrResId) {
                    if (!STATE.ready) return 0;
                    const resId = typeof srcOrResId === 'number'
                        ? (srcOrResId >>> 0)
                        : ((WasmBridge.nativeRenderer && typeof WasmBridge.nativeRenderer.computeResourceId === 'function')
                            ? WasmBridge.nativeRenderer.computeResourceId(String(srcOrResId || ''))
                            : _calcResId(String(srcOrResId || '')));
                    const fn = getOptionalExport('wasm_stream_get_resource_duration_ms');
                    return (fn && resId) ? (fn(resId) >>> 0) : 0;
                },
                pumpRequests() {
                    if (!STATE.ready) return;
                    const countFn = getOptionalExport('wasm_stream_get_request_count');
                    const ptrFn = getOptionalExport('wasm_stream_get_requests_ptr');
                    const clearFn = getOptionalExport('wasm_stream_clear_requests');
                    const commitFn = getOptionalExport('wasm_stream_commit_chunk');
                    if (!countFn || !ptrFn || !clearFn || !commitFn) return;
                    ensureValidMemory();
                    const count = countFn() >>> 0;
                    if (!count) return;
                    const basePtr = ptrFn() >>> 0;
                    const cmds = [];
                    for (let i = 0; i < count; i++) {
                        const byteOff = basePtr + i * 32;
                        const u32Idx = byteOff >> 2;
                        const f64Idx = (byteOff + 16) >> 3;
                        cmds.push({
                            resourceId: STATE.views.u32[u32Idx] >>> 0,
                            slot: STATE.views.u32[u32Idx + 1] >>> 0,
                            ringPageIdx: STATE.views.u32[u32Idx + 2] >>> 0,
                            wasmDestPtr: STATE.views.u32[u32Idx + 3] >>> 0,
                            byteStart: STATE.views.f64[f64Idx],
                            byteLength: STATE.views.u32[u32Idx + 6] >>> 0,
                            flags: STATE.views.u32[u32Idx + 7] >>> 0
                        });
                    }
                    clearFn();
                    for (const cmd of cmds) {
                        const key = `${cmd.resourceId}:${cmd.byteStart}`;
                        if (_inFlight.has(key)) continue;
                        const info = _sources.get(cmd.resourceId);
                        if (!info) continue;
                        _inFlight.add(key);
                        (async () => {
                            try {
                                let ab = null;
                                if (info.file || info.handle) {
                                    const f = info.file || await info.handle.getFile();
                                    if (f) {
                                        info.file = f;
                                        info.size = f.size;
                                        const end = Math.min(f.size, cmd.byteStart + cmd.byteLength);
                                        if (cmd.byteStart < end) {
                                            ab = await f.slice(cmd.byteStart, end).arrayBuffer();
                                        }
                                    }
                                } else if (info.url) {
                                    const endByte = cmd.byteStart + cmd.byteLength - 1;
                                    const resp = await fetch(info.url, {
                                        headers: { 'Range': `bytes=${cmd.byteStart}-${endByte}` }
                                    });
                                    if (resp.ok || resp.status === 206) {
                                        ab = await resp.arrayBuffer();
                                    }
                                }
                                if (ab && ab.byteLength > 0) {
                                    ensureValidMemory();
                                    const validLen = Math.min(ab.byteLength, cmd.byteLength);
                                    if (cmd.wasmDestPtr + validLen <= STATE.views.u8.length) {
                                        STATE.views.u8.set(new Uint8Array(ab, 0, validLen), cmd.wasmDestPtr);
                                        commitFn(cmd.resourceId, cmd.ringPageIdx, cmd.byteStart, validLen);
                                    }
                                }
                            } catch (streamErr) {
                                console.warn('[WasmBridge] Stream chunk fetch failed:', cmd.resourceId, cmd.byteStart, streamErr);
                            } finally {
                                _inFlight.delete(key);
                            }
                        })();
                    }
                }
            };
        })(),
        resources: {
            register(mediaType, path, name = '', title = '', artist = '', genre = '', fileSize = 0, durationMs = 0, width = 0, height = 0, flags = 0) {
                const fn = getOptionalExport('wasm_res_register');
                const getBuf = getOptionalExport('wasm_res_get_input_buffer_ptr');
                if (!fn || !getBuf) return 0;
                const bufPtr = getBuf();
                const mem = new Uint8Array((STATE.memory && STATE.memory.buffer) || (STATE.instance && STATE.instance.HEAPU8 && STATE.instance.HEAPU8.buffer));
                const encoder = new TextEncoder();
                let offset = bufPtr;

                const pBytes = encoder.encode(path || '');
                mem.set(pBytes, offset);
                mem[offset + pBytes.length] = 0;
                const pathPtr = offset;
                offset += pBytes.length + 1;

                const nBytes = encoder.encode(name || '');
                mem.set(nBytes, offset);
                mem[offset + nBytes.length] = 0;
                const namePtr = offset;
                offset += nBytes.length + 1;

                const tBytes = encoder.encode(title || '');
                mem.set(tBytes, offset);
                mem[offset + tBytes.length] = 0;
                const titlePtr = offset;
                offset += tBytes.length + 1;

                const aBytes = encoder.encode(artist || '');
                mem.set(aBytes, offset);
                mem[offset + aBytes.length] = 0;
                const artistPtr = offset;
                offset += aBytes.length + 1;

                const gBytes = encoder.encode(genre || '');
                mem.set(gBytes, offset);
                mem[offset + gBytes.length] = 0;
                const genrePtr = offset;

                return fn(
                    mediaType >>> 0,
                    pathPtr,
                    namePtr,
                    titlePtr,
                    artistPtr,
                    genrePtr,
                    Number(fileSize) || 0,
                    durationMs >>> 0,
                    width >>> 0,
                    height >>> 0,
                    flags >>> 0
                ) >>> 0;
            },
            unregister(resourceId) {
                const fn = getOptionalExport('wasm_res_unregister');
                return fn ? (fn(resourceId >>> 0) === 1) : false;
            },
            getCount() {
                const fn = getOptionalExport('wasm_res_get_count');
                return fn ? (fn() >>> 0) : 0;
            },
            getCountByType(mediaType) {
                const fn = getOptionalExport('wasm_res_get_count_by_type');
                return fn ? (fn(mediaType >>> 0) >>> 0) : 0;
            },
            getIdByTypeIndex(mediaType, index) {
                const fn = getOptionalExport('wasm_res_get_id_by_type_index');
                return fn ? (fn(mediaType >>> 0, index >>> 0) >>> 0) : 0;
            },
            findByPath(path) {
                const fn = getOptionalExport('wasm_res_find_by_path');
                const getBuf = getOptionalExport('wasm_res_get_input_buffer_ptr');
                if (!fn || !getBuf || !path) return 0;
                const bufPtr = getBuf();
                const mem = new Uint8Array((STATE.memory && STATE.memory.buffer) || (STATE.instance && STATE.instance.HEAPU8 && STATE.instance.HEAPU8.buffer));
                const pBytes = new TextEncoder().encode(path);
                mem.set(pBytes, bufPtr);
                mem[bufPtr + pBytes.length] = 0;
                return fn(bufPtr) >>> 0;
            },
            findByName(name) {
                const fn = getOptionalExport('wasm_res_find_by_name');
                const getBuf = getOptionalExport('wasm_res_get_input_buffer_ptr');
                if (!fn || !getBuf || !name) return 0;
                const bufPtr = getBuf();
                const mem = new Uint8Array((STATE.memory && STATE.memory.buffer) || (STATE.instance && STATE.instance.HEAPU8 && STATE.instance.HEAPU8.buffer));
                const nBytes = new TextEncoder().encode(name);
                mem.set(nBytes, bufPtr);
                mem[bufPtr + nBytes.length] = 0;
                return fn(bufPtr) >>> 0;
            },
            getEntry(resourceId) {
                const getPtr = getOptionalExport('wasm_res_get_entry_ptr');
                if (!getPtr) return null;
                const ptr = getPtr(resourceId >>> 0);
                if (!ptr) return null;
                const memBuf = (STATE.memory && STATE.memory.buffer) || (STATE.instance && STATE.instance.HEAPU8 && STATE.instance.HEAPU8.buffer);
                if (!memBuf) return null;

                const u8 = new Uint8Array(memBuf);
                const u32 = new Uint32Array(memBuf);

                function readStr(offset, maxLen) {
                    let end = offset;
                    const limit = offset + maxLen;
                    while (end < limit && u8[end] !== 0) end++;
                    return new TextDecoder().decode(u8.subarray(offset, end));
                }

                const rId = u32[(ptr + 0) >> 2] >>> 0;
                const mType = u32[(ptr + 4) >> 2] >>> 0;
                const fSize = Number(new BigUint64Array(memBuf, ptr + 16, 1)[0]);
                const durMs = u32[(ptr + 24) >> 2] >>> 0;
                const u16 = new Uint16Array(memBuf);
                const w = u16[(ptr + 32) >> 1];
                const h = u16[(ptr + 34) >> 1];
                const flags = u16[(ptr + 36) >> 1];
                const memBytes = u32[(ptr + 44) >> 2] >>> 0;

                const pathStr = readStr(ptr + 48, 256);
                const nameStr = readStr(ptr + 304, 64);
                const titleStr = readStr(ptr + 368, 64);
                const artistStr = readStr(ptr + 432, 64);
                const genreStr = readStr(ptr + 496, 32);

                const typeNames = ['video', 'image', 'audio', 'font'];
                const typeStr = typeNames[mType] || 'video';

                return {
                    resourceId: rId,
                    id: `res_${typeStr}_${nameStr.replace(/[^a-zA-Z0-9]/g, '_')}`,
                    key: pathStr,
                    path: pathStr,
                    name: nameStr,
                    title: titleStr || nameStr,
                    artist: artistStr,
                    genre: genreStr || 'All',
                    type: typeStr,
                    mediaType: mType,
                    size: fSize,
                    duration: durMs > 0 ? (durMs / 1000) : 0,
                    durationMs: durMs,
                    width: w,
                    height: h,
                    flags,
                    memoryBytes: memBytes,
                    isAsset: !!(flags & 1),
                    isProjectFile: !!(flags & 2),
                    isMemoryLoaded: !!(flags & 4)
                };
            },
            touch(resourceId) {
                const fn = getOptionalExport('wasm_res_touch');
                if (fn) fn(resourceId >>> 0);
            },
            setMemoryLoaded(resourceId, bytes) {
                const fn = getOptionalExport('wasm_res_set_memory_loaded');
                if (fn) fn(resourceId >>> 0, bytes >>> 0);
            },
            setMemoryUnloaded(resourceId) {
                const fn = getOptionalExport('wasm_res_set_memory_unloaded');
                if (fn) fn(resourceId >>> 0);
            },
            enforceBudget(maxBytes) {
                const fn = getOptionalExport('wasm_res_enforce_budget');
                return fn ? (fn(maxBytes >>> 0) >>> 0) : 0;
            },
            clearProjectFiles() {
                const fn = getOptionalExport('wasm_res_clear_project_files');
                return fn ? (fn() >>> 0) : 0;
            },
            pollEvent() {
                const fn = getOptionalExport('wasm_res_poll_event');
                const getBuf = getOptionalExport('wasm_res_get_input_buffer_ptr');
                if (!fn || !getBuf) return null;
                const bufPtr = getBuf();
                const mem = (STATE.memory && STATE.memory.buffer) || (STATE.instance && STATE.instance.HEAPU32 && STATE.instance.HEAPU32.buffer);
                if (!mem) return null;
                const u32 = new Uint32Array(mem);
                const typePtr = bufPtr;
                const idPtr = bufPtr + 4;
                const mTypePtr = bufPtr + 8;
                const ok = fn(typePtr, idPtr, mTypePtr);
                if (!ok) return null;
                return {
                    eventType: u32[typePtr >> 2] >>> 0,
                    resourceId: u32[idPtr >> 2] >>> 0,
                    mediaType: u32[mTypePtr >> 2] >>> 0
                };
            }
        },
        selection: {
            computeOutlines(topLevelIndices) {
                if (!STATE.ready) return 0;
                const compFn = getOptionalExport('wasm_selection_compute_outlines');
                if (!compFn) return 0;
                if (!topLevelIndices || topLevelIndices.length === 0) {
                    return compFn(0);
                }
                const getInPtr = getOptionalExport('wasm_selection_get_input_indices_ptr');
                if (!getInPtr) return 0;
                const inPtr = getInPtr();
                const mem = (STATE.memory && STATE.memory.buffer) || (STATE.instance && STATE.instance.HEAPU32 && STATE.instance.HEAPU32.buffer);
                if (!mem) return 0;
                const u32 = new Uint32Array(mem);
                const count = Math.min(topLevelIndices.length, 64);
                const baseIdx = inPtr >> 2;
                for (let i = 0; i < count; i++) {
                    u32[baseIdx + i] = topLevelIndices[i] >>> 0;
                }
                return compFn(count);
            },
            getSegments(count) {
                if (!STATE.ready || count <= 0) return null;
                const getSegPtr = getOptionalExport('wasm_selection_get_segments_ptr');
                if (!getSegPtr) return null;
                const segPtr = getSegPtr();
                const mem = (STATE.memory && STATE.memory.buffer) || (STATE.instance && STATE.instance.HEAPF32 && STATE.instance.HEAPF32.buffer);
                if (!mem) return null;
                return new Float32Array(mem, segPtr, count * 4);
            },
            hitTest(stageX, stageY) {
                if (!STATE.ready) return -1;
                const fn = getOptionalExport('wasm_selection_hit_test');
                if (!fn) return -1;
                return fn(stageX, stageY);
            },
            marqueeHitTest(x0, y0, x1, y1) {
                if (!STATE.ready) return [];
                const fn = getOptionalExport('wasm_selection_marquee_hit_test');
                const getHitPtr = getOptionalExport('wasm_selection_get_hit_indices_ptr');
                if (!fn || !getHitPtr) return [];
                const count = fn(x0, y0, x1, y1);
                if (count <= 0) return [];
                const hitPtr = getHitPtr();
                const mem = (STATE.memory && STATE.memory.buffer) || (STATE.instance && STATE.instance.HEAPU32 && STATE.instance.HEAPU32.buffer);
                if (!mem) return [];
                const u32 = new Uint32Array(mem, hitPtr, count);
                return Array.from(u32);
            },
            renderOverlay(stageW, stageH, dx = 0, dy = 0, lineThick = 2.0) {
                if (!STATE.ready) return;
                const fn = getOptionalExport('wasm_render_selection_overlay');
                if (fn) {
                    fn(stageW, stageH, dx, dy, lineThick);
                }
            },
            clearOverlay(stageW, stageH) {
                if (!STATE.ready) return;
                const fn = getOptionalExport('wasm_clear_selection_overlay');
                if (fn) {
                    fn(stageW, stageH);
                }
            }
        },
        get pos() {
            return this.position;
        },
        fxRegistry: (() => {
            let _indexPromise = null;
            let _indexData = null;
            const _loadedSchemas = new Map(); // canonKey -> { canonicalName, aliasName, glslText, defaults }
            const _inFlight = new Map();

            function canonKey(raw) {
                if (!raw) return '';
                let s = String(raw).replace(/\\/g, '/');
                const slash = s.lastIndexOf('/');
                if (slash >= 0) s = s.slice(slash + 1);
                s = s.replace(/^_+/, '');
                if (/\.shader\.glsl$/i.test(s)) s = s.slice(0, -12);
                else if (/\.glsl$/i.test(s)) s = s.slice(0, -5);
                return s.toLowerCase().replace(/[- ]/g, '_');
            }

            function fnv1aCanon(raw) {
                const s = canonKey(raw);
                let h = 2166136261 >>> 0;
                for (let i = 0; i < s.length; i++) {
                    h ^= s.charCodeAt(i) & 0xFF;
                    h = Math.imul(h, 16777619) >>> 0;
                }
                return h >>> 0;
            }

            function fetchEffectIndex(forceRefresh = false) {
                if (!forceRefresh && _indexData && _indexData.ok) return Promise.resolve(_indexData);
                if (!forceRefresh && _indexPromise) return _indexPromise;
                _indexData = null;
                const tryUrl = (url, cacheMode = 'default') => fetch(url, { cache: cacheMode })
                    .then(r => (r && r.ok) ? r.json() : null)
                    .then(d => (d && d.ok && (d.effects || Array.isArray(d.shards))) ? d : null)
                    .catch(() => null);
                _indexPromise = (async () => {
                    // Static-Web-First: only hit live serve.py endpoint if DiskBridge is confirmed active;
                    // static hosts (GitHub Pages / Cloudflare / Live Server) go straight to effects/index.json (0 404s!).
                    const diskLive = Boolean(global.StockCutDiskBridge && typeof global.StockCutDiskBridge.isAvailable === 'function' && global.StockCutDiskBridge.isAvailable());
                    let data = null;
                    if (diskLive) {
                        data = await tryUrl('/@stockcut/effect-index', 'no-store');
                    }
                    if (!data) {
                        data = await tryUrl('effects/index.json', forceRefresh ? 'no-cache' : 'default') ||
                               await tryUrl('/effects/index.json', forceRefresh ? 'no-cache' : 'default');
                    }
                    if (data) {
                        // Support optional static sharded catalogs for 10,000+ effects on static CDN
                        if (!data.effects) data.effects = {};
                        if (!data.aliases) data.aliases = {};
                        if (Array.isArray(data.shards) && data.shards.length > 0) {
                            const shardDocs = await Promise.all(
                                data.shards.map((sh) => {
                                    const shardUrl = (typeof sh === 'string') ? sh : (sh && sh.url);
                                    return shardUrl ? tryUrl(shardUrl, forceRefresh ? 'no-cache' : 'default') : Promise.resolve(null);
                                })
                            );
                            for (const sd of shardDocs) {
                                if (sd && sd.effects && typeof sd.effects === 'object') {
                                    Object.assign(data.effects, sd.effects);
                                }
                                if (sd && sd.aliases && typeof sd.aliases === 'object') {
                                    Object.assign(data.aliases, sd.aliases);
                                }
                            }
                            data.count = Object.keys(data.effects).length;
                        }
                        _indexData = data;
                        return _indexData;
                    }
                    _indexData = { ok: false, effects: {}, aliases: {} };
                    return _indexData;
                })();
                return _indexPromise;
            }

            function registerGlsl(canonicalName, aliasName, glslText, defaultsList = []) {
                if (!STATE.ready || !glslText) return 0;
                ensureValidMemory();
                const getScratchPtr = getOptionalExport('wasm_fx_get_shader_scratch_ptr');
                const getScratchCap = getOptionalExport('wasm_fx_get_shader_scratch_cap');
                const getDefPtr     = getOptionalExport('wasm_fx_get_defaults_scratch_ptr');
                const getDefCap     = getOptionalExport('wasm_fx_get_defaults_scratch_cap');
                const regFn         = getOptionalExport('wasm_fx_register_glsl');
                if (!getScratchPtr || !regFn) return 0;

                const enc = new TextEncoder();
                const srcBytes = enc.encode(glslText);
                const nameBytes = enc.encode(canonicalName);
                const cap = getScratchCap ? getScratchCap() : 262144;
                if (srcBytes.length + 1 + nameBytes.length + 1 > cap) return 0;

                const scratchPtr = getScratchPtr();
                STATE.views.u8.set(srcBytes, scratchPtr);
                STATE.views.u8[scratchPtr + srcBytes.length] = 0;
                const namePtr = scratchPtr + srcBytes.length + 1;
                STATE.views.u8.set(nameBytes, namePtr);
                STATE.views.u8[namePtr + nameBytes.length] = 0;

                let defCount = 0;
                if (Array.isArray(defaultsList) && defaultsList.length > 0 && getDefPtr) {
                    const maxDefs = getDefCap ? getDefCap() : 128;
                    const defPtr = getDefPtr();
                    const dv = new DataView(STATE.memory.buffer);
                    for (let i = 0; i < defaultsList.length && defCount < maxDefs; i++) {
                        const entry = defaultsList[i];
                        if (!Array.isArray(entry) || entry.length < 2) continue;
                        const pName = entry[0];
                        const vals = Array.isArray(entry[1]) ? entry[1] : [Number(entry[1]) || 0];
                        const comps = Math.min(4, Math.max(1, vals.length));
                        const base = defPtr + defCount * 24;
                        dv.setUint32(base, fnv1aCanon(pName), true);
                        dv.setUint8(base + 4, comps);
                        dv.setUint8(base + 5, 0);
                        dv.setUint8(base + 6, 0);
                        dv.setUint8(base + 7, 0);
                        for (let c = 0; c < 4; c++) {
                            dv.setFloat32(base + 8 + c * 4, c < comps ? (Number(vals[c]) || 0) : 0, true);
                        }
                        defCount++;
                    }
                }

                const aliasHash = aliasName ? fnv1aCanon(aliasName) : 0;
                const schemaId = regFn(namePtr, aliasHash >>> 0, srcBytes.length >>> 0, defCount >>> 0) >>> 0;

                if (schemaId > 0) {
                    if (WasmBridge.effectMath) WasmBridge.effectMath._defaultsCache = null;
                    if (global.CanvasCompositor && typeof global.CanvasCompositor.registerExternalEffect === 'function') {
                        global.CanvasCompositor.registerExternalEffect(canonicalName, aliasName || '', glslText, defaultsList || []);
                    }
                }
                return schemaId;
            }

            function registerZip(canonicalName, aliasName, zipBytes) {
                if (!STATE.ready || !zipBytes) return 0;
                const u8 = (zipBytes instanceof Uint8Array) ? zipBytes : new Uint8Array(zipBytes);
                if (u8.length < 22) return 0;
                ensureValidMemory();
                const allocFn = getOptionalExport('wasm_fx_alloc_zip_buf');
                const regFn   = getOptionalExport('wasm_fx_register_zip');
                if (!allocFn || !regFn) return 0;

                const ptr = allocFn(u8.length >>> 0) >>> 0;
                if (!ptr) return 0;
                ensureValidMemory(); // Re-bind views in case WASM memory grew during alloc!
                STATE.views.u8.set(u8, ptr);

                const aliasHash = aliasName ? fnv1aCanon(aliasName) : 0;
                const schemaId = regFn(u8.length >>> 0, aliasHash >>> 0) >>> 0;

                if (schemaId > 0) {
                    if (WasmBridge.effectMath) WasmBridge.effectMath._defaultsCache = null;
                    if (global.CanvasCompositor && typeof global.CanvasCompositor.registerExternalEffectZip === 'function') {
                        global.CanvasCompositor.registerExternalEffectZip(canonicalName, aliasName || '', u8);
                    }
                }
                return schemaId;
            }

            function readNullTermUtf8(ptr) {
                if (!ptr) return '';
                ensureValidMemory();
                const u8 = STATE.views.u8;
                let end = ptr;
                while (end < u8.length && u8[end] !== 0) end++;
                return new TextDecoder().decode(u8.subarray(ptr, end));
            }

            function getMissingCount() {
                if (!STATE.ready) return 0;
                const fn = getOptionalExport('wasm_fx_get_missing_count');
                return fn ? (fn() >>> 0) : 0;
            }

            function getMissingEffects() {
                const count = getMissingCount();
                if (count === 0) return [];
                const getNamePtr = getOptionalExport('wasm_fx_get_missing_name_ptr');
                const getHash = getOptionalExport('wasm_fx_get_missing_hash');
                const out = [];
                for (let i = 0; i < count; i++) {
                    const p = getNamePtr ? getNamePtr(i) : 0;
                    const name = p ? readNullTermUtf8(p) : '';
                    const hash = getHash ? (getHash(i) >>> 0) : 0;
                    if (name) out.push({ name, hash });
                }
                return out;
            }

            async function ensureEffectNamesLoaded(namesList, onAnyLoaded, onEachLoaded) {
                if (!Array.isArray(namesList) || namesList.length === 0) return 0;
                let idx = await fetchEffectIndex(false);
                let effectsMap = (idx && idx.effects) || {};
                let aliasesMap = (idx && idx.aliases) || {};
                // If any requested effect is absent from the cached index (e.g. newly added .zip), refresh once!
                const hasUnresolved = namesList.some(rawName => {
                    const rk = canonKey(rawName);
                    return rk && !effectsMap[rk] && !aliasesMap[rk];
                });
                if (hasUnresolved) {
                    idx = await fetchEffectIndex(true);
                    effectsMap = (idx && idx.effects) || {};
                    aliasesMap = (idx && idx.aliases) || {};
                }
                let newlyRegistered = 0;

                await Promise.all(namesList.map(async (rawName) => {
                    const reqKey = canonKey(rawName);
                    if (!reqKey) return;
                    let resolvedKey = effectsMap[reqKey] ? reqKey : (aliasesMap[reqKey] || '');
                    let meta = resolvedKey ? effectsMap[resolvedKey] : null;
                    // Tier 3 direct disk probe if both dynamic & static indexes were unavailable
                    if (!meta || !meta.url) {
                        const zipUrl = `effects/${reqKey}.zip`;
                        const glslUrl = `shaders/effects/${reqKey}.glsl`;
                        try {
                            const rZip = await fetch(zipUrl, { method: 'HEAD', cache: 'no-store' });
                            if (rZip && rZip.ok) {
                                resolvedKey = reqKey;
                                meta = { name: reqKey, format: 'zip', url: zipUrl, defaults: [] };
                            } else {
                                const rGlsl = await fetch(glslUrl, { method: 'HEAD', cache: 'no-store' });
                                if (rGlsl && rGlsl.ok) {
                                    resolvedKey = reqKey;
                                    meta = { name: reqKey, url: glslUrl, defaults: [] };
                                }
                            }
                        } catch (probeErr) {
                            console.warn('[WasmBridge] Effect schema HEAD probe failed:', reqKey, probeErr);
                        }
                    }
                    if (!meta || !meta.url) return;
                    const aliasName = (resolvedKey !== reqKey) ? reqKey : '';
                    const isZip = (meta.format === 'zip') || meta.url.toLowerCase().endsWith('.zip');

                    if (_loadedSchemas.has(resolvedKey)) {
                        const cached = _loadedSchemas.get(resolvedKey);
                        const sid = cached.zipBytes
                            ? registerZip(cached.canonicalName, aliasName, cached.zipBytes)
                            : registerGlsl(cached.canonicalName, aliasName, cached.glslText, cached.defaults);
                        if (sid > 0) {
                            newlyRegistered++;
                            if (typeof onEachLoaded === 'function') onEachLoaded(rawName, resolvedKey, sid);
                        }
                        return;
                    }
                    if (!_inFlight.has(resolvedKey)) {
                        _inFlight.set(resolvedKey, fetch(meta.url, { cache: 'default' })
                            .then(r => {
                                if (!r.ok) {
                                    if (global.ResourceSystem && typeof global.ResourceSystem.reportMissingResource === 'function') {
                                        global.ResourceSystem.reportMissingResource(meta.url, meta.url, `HTTP ${r.status}`, false, 'effect');
                                    }
                                    return null;
                                }
                                return isZip ? r.arrayBuffer().then(b => new Uint8Array(b)) : r.text();
                            })
                            .catch((err) => {
                                if (global.ResourceSystem && typeof global.ResourceSystem.reportMissingResource === 'function') {
                                    global.ResourceSystem.reportMissingResource(meta.url, meta.url, err && err.message ? err.message : 'effect_fetch_error', false, 'effect');
                                }
                                return null;
                            })
                            .finally(() => _inFlight.delete(resolvedKey)));
                    }
                    const payload = await _inFlight.get(resolvedKey);
                    if (!payload) return;
                    let sid = 0;
                    if (isZip) {
                        const rec = { canonicalName: resolvedKey, aliasName, zipBytes: payload };
                        _loadedSchemas.set(resolvedKey, rec);
                        sid = registerZip(rec.canonicalName, aliasName, rec.zipBytes);
                    } else {
                        const rec = {
                            canonicalName: resolvedKey,
                            aliasName,
                            glslText: payload,
                            defaults: meta.defaults || []
                        };
                        _loadedSchemas.set(resolvedKey, rec);
                        sid = registerGlsl(rec.canonicalName, aliasName, rec.glslText, rec.defaults);
                    }
                    if (sid > 0) {
                        newlyRegistered++;
                        if (typeof onEachLoaded === 'function') onEachLoaded(rawName, resolvedKey, sid);
                    }
                }));

                if (newlyRegistered > 0 && typeof onAnyLoaded === 'function') {
                    onAnyLoaded(newlyRegistered);
                }
                return newlyRegistered;
            }

            async function ensureMissingEffectsLoaded(onAnyLoaded, onEachLoaded) {
                const missing = getMissingEffects();
                if (missing.length === 0) return 0;
                const names = missing.map(m => m.name).filter(Boolean);
                const newlyRegistered = await ensureEffectNamesLoaded(names, onAnyLoaded, onEachLoaded);
                const clr = getOptionalExport('wasm_fx_clear_missing');
                if (clr) clr();
                return newlyRegistered;
            }

            async function ensureEffectIdsLoaded(effectIds, onAnyLoaded, onEachLoaded) {
                if (!STATE.ready || !Array.isArray(effectIds) || effectIds.length === 0) return 0;
                ensureValidMemory();
                const idx = await fetchEffectIndex(false);
                const effectsMap = (idx && idx.effects) || {};
                const aliasesMap = (idx && idx.aliases) || {};
                const findFn = getOptionalExport('wasm_fx_find_schema');
                const getScratchPtr = getOptionalExport('wasm_fx_get_shader_scratch_ptr');
                const enc = new TextEncoder();
                const unloaded = [];
                for (let i = 0; i < effectIds.length; i++) {
                    const id = String(effectIds[i] || '').trim();
                    const rk = canonKey(id);
                    if (!id || (!effectsMap[rk] && !aliasesMap[rk])) {
                        if (typeof onEachLoaded === 'function') onEachLoaded(id, rk, 0);
                        continue;
                    }
                    let sid = 0;
                    if (findFn && getScratchPtr) {
                        const bytes = enc.encode(id);
                        const ptr = getScratchPtr();
                        if (ptr && bytes.length < 256) {
                            STATE.views.u8.set(bytes, ptr);
                            STATE.views.u8[ptr + bytes.length] = 0;
                            sid = findFn(ptr) >>> 0;
                        }
                    }
                    if (sid === 0) unloaded.push(id);
                    else if (typeof onEachLoaded === 'function') onEachLoaded(id, rk, sid);
                }
                if (unloaded.length === 0) return 0;
                return ensureEffectNamesLoaded(unloaded, onAnyLoaded, onEachLoaded);
            }

            function getStats() {
                if (!STATE.ready) return null;
                const fn = getOptionalExport('wasm_fx_get_registry_stats');
                if (!fn) return null;
                const scratch = getOptionalExport('wasm_fx_get_shader_scratch_ptr');
                if (!scratch) return null;
                ensureValidMemory();
                const ptr = scratch();
                fn(ptr);
                const w = ptr >>> 2;
                return {
                    schemas: STATE.views.u32[w],
                    instances: STATE.views.u32[w + 1],
                    regSlabBytes: STATE.views.u32[w + 2],
                    glslPoolBytes: STATE.views.u32[w + 3]
                };
            }

            return {
                canonKey,
                fnv1aCanon,
                fetchEffectIndex,
                registerGlsl,
                registerZip,
                getMissingCount,
                getMissingEffects,
                ensureMissingEffectsLoaded,
                ensureEffectIdsLoaded,
                getStats,
                getCachedIndex() { return _indexData; },
                getCachedShaders() { return Array.from(_loadedSchemas.values()); }
            };
        })(),
        get effects() {
            return this.effectMath;
        },
        getPathParams(slot) {
            return this.position ? this.position.getPathParams(slot) : null;
        },
        getOptionalExport(name) {
            return getOptionalExport(name);
        },
        get LIMITS() {
            return STATE.limits || null;
        },
        getExports() { return STATE.exports; },
        RENDER_MODE_CODES: RENDER_MODE_CODES,
        RENDER_MODE_NAMES: RENDER_MODE_NAMES
    };
    if (typeof window !== 'undefined') {
        window.WasmBridge = WasmBridge;
        // Táº£i vÃ  khá»Ÿi táº¡o Wasm ngay láº­p tá»©c song song vá»›i quÃ¡ trÃ¬nh táº£i trang
        WasmBridge.init();
    }
    if (typeof module !== 'undefined' && module.exports) {
        module.exports = WasmBridge;
    }
})(typeof window !== 'undefined' ? window : this);
