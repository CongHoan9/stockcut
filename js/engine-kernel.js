// ============================================================================
// js/engine-kernel.js
// Single Isomorphic WASM Engine Kernel (Main Thread, Dedicated Worker & Node)
// ----------------------------------------------------------------------------
// Architectural Invariant ("Write Once, Run Everywhere"):
//   - Zero DOM dependencies: loads via <script> on Main, importScripts() in
//     RenderWorker, and require() in Node.js tests.
//   - Single Source of Truth for all C++ WASM bindings shared between Worker
//     and Main: selection, debug list extraction, zero-allocation telemetry,
//     FX GLSL/ZIP registration, font upload, music script baking, project load.
//   - Unified command dispatcher: `kernel.dispatch(op, payload)` executes the
//     exact same logic regardless of transport (WorkerTransport or InlineTransport).
// ============================================================================
(function (global) {
    'use strict';

    const RENDER_MODE_NAMES = Object.freeze(['FULL', 'DIRTY', 'NONE', 'ZOBRIST_SKIP', 'TT_HIT']);
    const LAYER_TYPE_NAMES = Object.freeze({
        2: 'background',
        3: 'text',
        4: 'image',
        5: 'video',
        8: 'effect',
        10: 'path'
    });
    // Exact 1:1 match with C++ RuntimePassKind (native/timeline/runtime/runtime.h)
    const RUNTIME_PASS_NAMES = Object.freeze({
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
    });

    const _utf8Encoder = (typeof TextEncoder !== 'undefined') ? new TextEncoder() : null;
    const _utf8Decoder = (typeof TextDecoder !== 'undefined') ? new TextDecoder() : null;

    function canonKey(raw) {
        if (!raw) return '';
        let s = String(raw).replace(/\\/g, '/');
        const slash = s.lastIndexOf('/');
        if (slash >= 0) s = s.slice(slash + 1);
        s = s.replace(/^_+/, '');
        if (/\.shader\.glsl$/i.test(s)) s = s.slice(0, -12);
        else if (/\.glsl$/i.test(s)) s = s.slice(0, -5);
        else if (/\.zip$/i.test(s)) s = s.slice(0, -4);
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

    function encodeUtf8(str) {
        if (_utf8Encoder) return _utf8Encoder.encode(str);
        const s = String(str || '');
        const out = new Uint8Array(s.length);
        for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i) & 0xFF;
        return out;
    }

    function decodeUtf8(u8) {
        if (_utf8Decoder) return _utf8Decoder.decode(u8);
        let out = '';
        for (let i = 0; i < u8.length; i++) out += String.fromCharCode(u8[i]);
        return out;
    }

    function computeDebugListsSignature(activeLayersList, activeFxList) {
        const layers = Array.isArray(activeLayersList) ? activeLayersList : [];
        const fx = Array.isArray(activeFxList) ? activeFxList : [];
        let sig = `${layers.length}/${fx.length}:`;
        for (let i = 0; i < layers.length; i++) {
            const l = layers[i];
            sig += `${l.id},${l.type},${l.z},${l.bounds},${l.state};`;
        }
        sig += '|';
        for (let i = 0; i < fx.length; i++) {
            const f = fx[i];
            sig += `${f.name},${f.z},${f.kind},${f.start},${f.end},${f.group};`;
        }
        return sig;
    }

    function create(opts = {}) {
        const getModule = (typeof opts.getModule === 'function')
            ? opts.getModule
            : () => opts.module || null;
        const getAbi = (typeof opts.getAbi === 'function')
            ? opts.getAbi
            : () => opts.abi || null;
        const getMemory = (typeof opts.getMemory === 'function')
            ? opts.getMemory
            : () => opts.memory || null;

        // Cached TypedArray views keyed by linear-memory ArrayBuffer identity (0 alloc in 60 FPS hot path)
        let _cachedBuf = null;
        let _views = null;
        let _segBuf = null;
        let _segPtr = 0;
        let _segLen = 0;
        let _segView = null;

        // Cached telemetry base offsets keyed by (module, abi, buffer)
        let _telemPtr = 0;
        let _telemModule = null;
        let _telemViewsBuf = null;
        let _telemSubViews = null;

        // Single canonical selection state owned by the kernel
        const selectionState = {
            indices: [],
            stageW: 1920,
            stageH: 1080,
            lineThick: 2.0
        };

        function getFn(name) {
            const mod = getModule();
            if (!mod) return null;
            const fn = mod['_' + name] || mod[name];
            return (typeof fn === 'function') ? fn : null;
        }

        function getBuffer() {
            const mem = getMemory();
            if (mem && mem.buffer) return mem.buffer;
            const mod = getModule();
            if (!mod) return null;
            if (mod.wasmMemory && mod.wasmMemory.buffer) return mod.wasmMemory.buffer;
            if (mod.HEAPU8 && mod.HEAPU8.buffer) return mod.HEAPU8.buffer;
            if (mod.memory && mod.memory.buffer) return mod.memory.buffer;
            return null;
        }

        function getViews() {
            const buf = getBuffer();
            if (!buf) return null;
            if (_cachedBuf !== buf || !_views) {
                _cachedBuf = buf;
                _views = {
                    buf,
                    u8: new Uint8Array(buf),
                    u16: new Uint16Array(buf),
                    u32: new Uint32Array(buf),
                    f32: new Float32Array(buf),
                    f64: new Float64Array(buf),
                    u64: (typeof BigUint64Array !== 'undefined') ? new BigUint64Array(buf) : null
                };
            }
            return _views;
        }

        function ensureTelemetryBindings() {
            const mod = getModule();
            const abi = getAbi();
            if (!mod || !abi || !abi.layouts || !abi.layouts.Telemetry) return null;
            const v = getViews();
            if (!v) return null;
            if (_telemModule !== mod || !_telemPtr) {
                const ptrFn = getFn('wasm_telemetry_get_ptr');
                _telemPtr = (abi.pointers && abi.pointers.Telemetry)
                    ? (abi.pointers.Telemetry >>> 0)
                    : (ptrFn ? (ptrFn() >>> 0) : 0);
                _telemModule = mod;
                _telemViewsBuf = null;
                _telemSubViews = null;
            }
            if (!_telemPtr) return null;
            const size = abi.layouts.Telemetry.size >>> 0;
            if (_telemPtr + size > v.buf.byteLength) return null;
            if (_telemViewsBuf !== v.buf || !_telemSubViews) {
                _telemViewsBuf = v.buf;
                _telemSubViews = {
                    base32: _telemPtr >>> 2,
                    base64: _telemPtr >>> 3,
                    f64: new Float64Array(v.buf, _telemPtr, size >>> 3),
                    f32: new Float32Array(v.buf, _telemPtr, size >>> 2),
                    u32: new Uint32Array(v.buf, _telemPtr, size >>> 2),
                    u64: (typeof BigUint64Array !== 'undefined')
                        ? new BigUint64Array(v.buf, _telemPtr, size >>> 3)
                        : null,
                    index: abi.layouts.Telemetry.index
                };
            }
            return _telemSubViews;
        }

        // --------------------------------------------------------------------
        // 1. SELECTION ENGINE (100% Unified Hit-Test, Marquee, State & Overlay)
        // --------------------------------------------------------------------
        const selection = {
            getState() {
                return {
                    indices: selectionState.indices.slice(),
                    stageW: selectionState.stageW,
                    stageH: selectionState.stageH,
                    lineThick: selectionState.lineThick
                };
            },
            set(indices, stageW = 1920, stageH = 1080, lineThick = 2.0) {
                const next = Array.isArray(indices)
                    ? indices.slice(0, 64).map(v => (Number(v) >>> 0))
                    : [];
                selectionState.indices = next;
                selectionState.stageW = Number(stageW) || 1920;
                selectionState.stageH = Number(stageH) || 1080;
                selectionState.lineThick = Number(lineThick) || 2.0;
                return { indices: selectionState.indices.slice() };
            },
            clear(stageW, stageH) {
                selectionState.indices = [];
                if (Number(stageW) > 0) selectionState.stageW = Number(stageW);
                if (Number(stageH) > 0) selectionState.stageH = Number(stageH);
                return { indices: [] };
            },
            computeOutlines(topLevelIndices) {
                const compFn = getFn('wasm_selection_compute_outlines');
                if (!compFn) return 0;
                const list = Array.isArray(topLevelIndices) ? topLevelIndices : selectionState.indices;
                if (!list || list.length === 0) {
                    return compFn(0) >>> 0;
                }
                const getInPtr = getFn('wasm_selection_get_input_indices_ptr');
                const v = getViews();
                if (!getInPtr || !v) return 0;
                const inPtr = getInPtr() >>> 0;
                if (!inPtr) return 0;
                const count = Math.min(list.length, 64);
                const base = inPtr >>> 2;
                for (let i = 0; i < count; i++) {
                    v.u32[base + i] = list[i] >>> 0;
                }
                return compFn(count >>> 0) >>> 0;
            },
            getSegments(count) {
                const n = Number(count) | 0;
                if (n <= 0) return null;
                const getSegPtr = getFn('wasm_selection_get_segments_ptr');
                const buf = getBuffer();
                if (!getSegPtr || !buf) return null;
                const segPtr = getSegPtr() >>> 0;
                const elemLen = n * 4;
                if (!segPtr || segPtr + n * 16 > buf.byteLength) return null;
                if (_segBuf !== buf || _segPtr !== segPtr || _segLen !== elemLen || !_segView) {
                    _segBuf = buf;
                    _segPtr = segPtr;
                    _segLen = elemLen;
                    _segView = new Float32Array(buf, segPtr, elemLen);
                }
                return _segView;
            },
            hitTestRaw(stageX, stageY) {
                const fn = getFn('wasm_selection_hit_test');
                if (!fn) return -1;
                return fn(Number(stageX) || 0, Number(stageY) || 0) | 0;
            },
            marqueeHitTestRaw(x0, y0, x1, y1) {
                const fn = getFn('wasm_selection_marquee_hit_test');
                const getHitPtr = getFn('wasm_selection_get_hit_indices_ptr');
                if (!fn || !getHitPtr) return [];
                const count = fn(
                    Number(x0) || 0,
                    Number(y0) || 0,
                    Number(x1) || 0,
                    Number(y1) || 0
                ) >>> 0;
                if (count === 0) return [];
                const hitPtr = getHitPtr() >>> 0;
                const v = getViews();
                if (!hitPtr || !v) return [];
                const capped = Math.min(count, 256);
                const base = hitPtr >>> 2;
                const out = new Array(capped);
                for (let i = 0; i < capped; i++) {
                    out[i] = v.u32[base + i] >>> 0;
                }
                return out;
            },
            hitTest(stageX, stageY, optsHit = {}) {
                const hit = selection.hitTestRaw(stageX, stageY);
                const additive = !!optsHit.additive;
                const updateState = optsHit.updateState !== false;
                if (updateState) {
                    if (hit !== -1) {
                        if (additive) {
                            const idx = selectionState.indices.indexOf(hit);
                            if (idx !== -1) selectionState.indices.splice(idx, 1);
                            else selectionState.indices.push(hit);
                        } else {
                            selectionState.indices = [hit];
                        }
                    } else if (!additive) {
                        selectionState.indices = [];
                    }
                    if (Number(optsHit.stageW) > 0) selectionState.stageW = Number(optsHit.stageW);
                    if (Number(optsHit.stageH) > 0) selectionState.stageH = Number(optsHit.stageH);
                    if (Number(optsHit.lineThick) > 0) selectionState.lineThick = Number(optsHit.lineThick);
                }
                return { hit, indices: selectionState.indices.slice() };
            },
            marqueeHitTest(x0, y0, x1, y1, optsMarquee = {}) {
                const hits = selection.marqueeHitTestRaw(x0, y0, x1, y1);
                if (optsMarquee.updateState !== false) {
                    selectionState.indices = hits.slice();
                    if (Number(optsMarquee.stageW) > 0) selectionState.stageW = Number(optsMarquee.stageW);
                    if (Number(optsMarquee.stageH) > 0) selectionState.stageH = Number(optsMarquee.stageH);
                    if (Number(optsMarquee.lineThick) > 0) selectionState.lineThick = Number(optsMarquee.lineThick);
                }
                return { indices: hits };
            },
            renderOverlay(stageW, stageH, dx = 0, dy = 0, lineThick = 2.0) {
                const fn = getFn('wasm_render_selection_overlay');
                if (fn) {
                    fn(
                        Number(stageW) || selectionState.stageW || 1920,
                        Number(stageH) || selectionState.stageH || 1080,
                        Number(dx) || 0,
                        Number(dy) || 0,
                        Number(lineThick) || selectionState.lineThick || 2.0
                    );
                }
            },
            drawOverlay(overrideW, overrideH, dx = 0, dy = 0, overrideThick) {
                if (selectionState.indices.length === 0) return 0;
                const segCount = selection.computeOutlines(selectionState.indices);
                selection.renderOverlay(
                    overrideW || selectionState.stageW,
                    overrideH || selectionState.stageH,
                    dx,
                    dy,
                    overrideThick || selectionState.lineThick
                );
                return segCount;
            },
            clearOverlay(stageW, stageH) {
                const fn = getFn('wasm_clear_selection_overlay');
                if (fn) {
                    fn(
                        Number(stageW) || selectionState.stageW || 1920,
                        Number(stageH) || selectionState.stageH || 1080
                    );
                }
            }
        };

        // --------------------------------------------------------------------
        // 2. DEBUG INSPECTOR EXTRACTION (100% Unified Layers & Effects Lists)
        // --------------------------------------------------------------------
        const debug = {
            extractActiveLayers(compiledItems = null, fallbackStageW = 1920, fallbackStageH = 1080) {
                const v = getViews();
                if (!v) return [];
                const getAbiPtr = getFn('wasm_pos_get_eval_planes_ptr');
                if (!getAbiPtr) return [];
                const abiPtr = getAbiPtr() >>> 0;
                if (!abiPtr || abiPtr + 32 > v.buf.byteLength) return [];

                const abiBase = abiPtr >>> 2;
                const box4Ptr = v.u32[abiBase + 0] >>> 0;
                const metaPtr = v.u32[abiBase + 2] >>> 0;
                const slotCap = v.u32[abiBase + 3] >>> 0;
                const zRankPtr = v.u32[abiBase + 6] >>> 0;
                if (!box4Ptr || !metaPtr || !zRankPtr || slotCap === 0) return [];

                const blocksFn = getFn('wasm_pos_get_mask_blocks');
                const activeWordFn = getFn('wasm_pos_get_active_mask_word');
                const visWordFn = getFn('wasm_pos_get_eval_visible_word');
                const dynWordFn = getFn('wasm_pos_get_eval_dynamic_word');
                const maskBlocks = blocksFn ? (blocksFn() >>> 0) : Math.ceil(slotCap / 64);
                const maxSlots = Math.min(slotCap, maskBlocks * 64);
                const byteLen = v.buf.byteLength;
                if (box4Ptr + maxSlots * 16 > byteLen ||
                    metaPtr + maxSlots * 16 > byteLen ||
                    zRankPtr + maxSlots * 2 > byteLen) return [];

                const f32 = v.f32;
                const u16 = v.u16;
                const box4Base = box4Ptr >>> 2;
                const metaBase = metaPtr >>> 1;
                const zRankBase = zRankPtr >>> 1;

                const items = Array.isArray(compiledItems) ? compiledItems : null;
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
                        const b4 = box4Base + slot * 4;
                        const x0 = f32[b4];
                        const y0 = f32[b4 + 1];
                        const x1 = f32[b4 + 2];
                        const y1 = f32[b4 + 3];
                        const w = Math.max(0, x1 - x0);
                        const h = Math.max(0, y1 - y0);
                        const opCode = u16[metaBase + slot * 8 + 4];
                        const zRank = u16[zRankBase + slot];
                        const tlItem = items ? (items[slot] || null) : null;
                        const rawType = LAYER_TYPE_NAMES[opCode] || 'layer';
                        const isPath = (opCode === 10) || (tlItem && tlItem.type === 'path');
                        const displayType = isPath
                            ? 'path'
                            : (rawType !== 'layer' ? rawType : (tlItem && tlItem.type ? tlItem.type : rawType));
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
                            Boolean(tlItem && (
                                (tlItem.tracks && typeof tlItem.tracks === 'object' && Object.keys(tlItem.tracks).length > 0) ||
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
                if (!layers.some(l => l.type === 'background')) {
                    layers.unshift({
                        id: 'bg_0',
                        type: 'background',
                        z: -1,
                        bounds: `[0, 0, ${Math.round(fallbackStageW || 1920)}, ${Math.round(fallbackStageH || 1080)}]`,
                        state: 'static'
                    });
                }
                return layers;
            },
            extractActiveEffects(compiledItems = null) {
                const v = getViews();
                if (!v) return [];
                const getPasses = getFn('wasm_timeline_runtime_get_passes');
                const getPassCount = getFn('wasm_timeline_runtime_get_pass_count');
                if (!getPasses || !getPassCount) return [];
                const count = getPassCount() | 0;
                if (count <= 0 || count > 2048) return [];
                const ptr = getPasses() >>> 0;
                if (!ptr || (ptr + count * 40) > v.buf.byteLength) return [];

                const u8 = v.u8;
                const u32 = v.u32;
                const u32Base = ptr >>> 2;
                const getStart = getFn('wasm_pos_get_item_start_ms');
                const getEnd = getFn('wasm_pos_get_item_end_ms');
                const getStageFxSlot = getFn('wasm_timeline_runtime_get_stage_fx_slot');
                const items = Array.isArray(compiledItems) ? compiledItems : null;
                const seenSlots = new Set();
                const effects = [];

                const pushEffectSlot = (slot, fallbackName, pipelineName) => {
                    if (slot === 0xFFFF || seenSlots.has(slot)) return;
                    seenSlots.add(slot);
                    const item = items ? (items[slot] || null) : null;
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
                    if (effectName === 'intro' || effectName === 'outro' || String(effectName).startsWith('transition-')) {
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
                        slot,
                        start: startMs,
                        end: endMs,
                        params: groupName,
                        group: groupName
                    });
                };

                for (let i = 0; i < count; i++) {
                    const kind = u8[ptr + i * 40];
                    if (kind <= 1 || kind === 8) continue; // skip ClearScene, DrawLayer, CopyScene
                    if (kind === 9) {
                        const fxBegin = u32[u32Base + i * 10 + 1];
                        const fxLen = u8[ptr + i * 40 + 3];
                        if (getStageFxSlot && fxLen > 0) {
                            for (let k = 0; k < fxLen; k++) {
                                pushEffectSlot(getStageFxSlot((fxBegin + k) >>> 0) >>> 0, 'fuse-fx-chain', 'UFE-Fused');
                            }
                        } else {
                            pushEffectSlot(fxBegin, 'fuse-fx-chain', 'UFE-Fused');
                        }
                        continue;
                    }
                    const slot = u32[u32Base + i * 10 + 1];
                    const fallbackName = RUNTIME_PASS_NAMES[kind] || `effect-${kind}`;
                    const pipelineName = (kind === 10)
                        ? 'MIP-Pyramid'
                        : ((kind >= 2 && kind <= 7) ? 'Dual-Pass' : 'Ping-Pong');
                    pushEffectSlot(slot, fallbackName, pipelineName);
                }
                return effects;
            },
            extractLists(compiledItems = null, stageW = 1920, stageH = 1080) {
                return {
                    activeLayersList: debug.extractActiveLayers(compiledItems, stageW, stageH),
                    activeFxList: debug.extractActiveEffects(compiledItems)
                };
            },
            computeListsSignature: computeDebugListsSignature
        };

        // --------------------------------------------------------------------
        // 3. ZERO-ALLOCATION TELEMETRY (Unified Main Full Read + Worker Snap)
        // --------------------------------------------------------------------
        const telemetry = {
            readFull(out) {
                const tb = ensureTelemetryBindings();
                if (!tb) return null;
                const idx = tb.index;
                const t = out || {};
                t.fps = tb.f64[idx.fps];
                t.frameTimeMs = tb.f64[idx.frameTimeMs];
                t.cpuTimeMs = tb.f64[idx.cpuTimeMs];
                t.nowMs = tb.f64[idx.nowMs];
                if (tb.u64) {
                    t.currentHash = tb.u64[idx.currentHash];
                } else {
                    t.currentHash = BigInt(tb.u32[idx.currentHashLo]) | (BigInt(tb.u32[idx.currentHashHi]) << 32n);
                }
                t.currentHashHex = '0x' + t.currentHash.toString(16).padStart(16, '0');
                t.frameIndex = tb.u32[idx.frameIndex];
                const mCode = tb.u32[idx.renderMode];
                t.renderMode = RENDER_MODE_NAMES[mCode] || 'DIRTY';
                t.dirtyN = tb.u32[idx.dirtyN];
                t.culledCount = tb.u32[idx.culledCount];
                t.activeFxCount = tb.u32[idx.activeFxCount];
                t.activeLayersCount = tb.u32[idx.activeLayersCount];
                t.styleEpoch = tb.u32[idx.styleEpoch];
                t.fontsVer = tb.u32[idx.fontsVer];
                t.mediaVer = tb.u32[idx.mediaVer];
                t.baseW = tb.u32[idx.baseW];
                t.baseH = tb.u32[idx.baseH];
                t.previewW = tb.u32[idx.previewW];
                t.previewH = tb.u32[idx.previewH];
                t.scale = tb.f32[idx.scale];
                t.dpr = tb.f32[idx.dpr];
                t.ttHits = tb.u32[idx.ttHits];
                t.ttMisses = tb.u32[idx.ttMisses];
                t.zobristBreakers = tb.u32[idx.zobristBreakers];
                t.dirtyAreaPx = tb.u32[idx.dirtyAreaPx];
                t.isPlaying = (tb.u32[idx.flags] & 1) !== 0;
                t.heartbeat = tb.u32[idx.heartbeat];
                t.fullCount = tb.u32[idx.fullCount];
                t.dirtyCount = tb.u32[idx.dirtyCount];
                t.noneCount = tb.u32[idx.noneCount];
                t.unifiedPullCount = tb.u32[idx.unifiedPullCount];
                t.stageFxFusedCount = tb.u32[idx.stageFxFusedCount];
                t.bloomOpCount = tb.u32[idx.bloomOpCount];
                t.cpuFoldedFxCount = tb.u32[idx.cpuFoldedFxCount];
                t.directScreenCount = tb.u32[idx.directScreenCount];
                t.regimePlanHits = tb.u32[idx.regimePlanHits];
                t.gpuTimeMs = tb.f32[idx.gpuTimeMs];
                t.presentFps = tb.f32[idx.presentFps];
                t.lateLatchMs = tb.f32[idx.lateLatchMs];
                t.vsyncPeriodMs = tb.f32[idx.vsyncPeriodMs];
                t.jitActiveArm = tb.u32[idx.jitActiveArm];
                t.jitTierState = tb.u32[idx.jitTierState];
                t.jitArmSwitches = tb.u32[idx.jitArmSwitches];
                t.gpuInFlight = tb.u32[idx.gpuInFlight];
                return t;
            },
            readWorkerSnapshot(snap, drawnCount, seq, nowMs, nonRafRenders = 0, backpressureSkips = 0) {
                const tb = ensureTelemetryBindings();
                if (!tb || !snap) return snap;
                const idx = tb.index;
                snap.fps = tb.f64[idx.fps];
                snap.frameTimeMs = tb.f64[idx.frameTimeMs];
                snap.cpuTimeMs = tb.f64[idx.cpuTimeMs];
                snap.nowMs = nowMs;
                snap.hashLow = tb.u32[idx.currentHashLo] >>> 0;
                snap.hashHigh = tb.u32[idx.currentHashHi] >>> 0;
                snap.frameIndex = tb.u32[idx.frameIndex] >>> 0;
                snap.mode = tb.u32[idx.renderMode] >>> 0;
                snap.dirtyN = tb.u32[idx.dirtyN] >>> 0;
                snap.activeFxCount = tb.u32[idx.activeFxCount] >>> 0;
                snap.activeLayers = tb.u32[idx.activeLayersCount] >>> 0;
                snap.baseW = tb.u32[idx.baseW] >>> 0;
                snap.baseH = tb.u32[idx.baseH] >>> 0;
                snap.ttHits = tb.u32[idx.ttHits] >>> 0;
                snap.ttMisses = tb.u32[idx.ttMisses] >>> 0;
                snap.zobristBreakers = tb.u32[idx.zobristBreakers] >>> 0;
                snap.dirtyAreaPx = tb.u32[idx.dirtyAreaPx] >>> 0;
                snap.fullCount = tb.u32[idx.fullCount] >>> 0;
                snap.dirtyCount = tb.u32[idx.dirtyCount] >>> 0;
                snap.noneCount = tb.u32[idx.noneCount] >>> 0;
                snap.gpuTimeMs = tb.f32[idx.gpuTimeMs];
                snap.presentFps = tb.f32[idx.presentFps];
                snap.lateLatchMs = tb.f32[idx.lateLatchMs];
                snap.vsyncPeriodMs = tb.f32[idx.vsyncPeriodMs];
                snap.jitActiveArm = tb.u32[idx.jitActiveArm] >>> 0;
                snap.jitTierState = tb.u32[idx.jitTierState] >>> 0;
                snap.jitArmSwitches = tb.u32[idx.jitArmSwitches] >>> 0;
                snap.gpuInFlight = tb.u32[idx.gpuInFlight] >>> 0;
                snap.nonRafRenders = nonRafRenders >>> 0;
                snap.backpressureSkips = backpressureSkips >>> 0;
                snap.drawnCount = drawnCount >>> 0;
                snap.seq = seq >>> 0;
                return snap;
            },
            reset() {
                const fn = getFn('wasm_telemetry_reset');
                if (fn) fn();
                return true;
            }
        };

        // --------------------------------------------------------------------
        // 4. FX REGISTRATION (GLSL & ZIP — Memory-Growth Safe, 1 Hash Function)
        // --------------------------------------------------------------------
        const fx = {
            getMissingCount() {
                const fn = getFn('wasm_fx_get_missing_count');
                return fn ? (fn() >>> 0) : 0;
            },
            registerGlsl(canonicalName, aliasName, glslText, defaultsList = []) {
                if (!canonicalName || !glslText) return { schemaId: 0, prevMissing: 0 };
                const getScratchPtr = getFn('wasm_fx_get_shader_scratch_ptr');
                const getScratchCap = getFn('wasm_fx_get_shader_scratch_cap');
                const getDefPtr = getFn('wasm_fx_get_defaults_scratch_ptr');
                const getDefCap = getFn('wasm_fx_get_defaults_scratch_cap');
                const regFn = getFn('wasm_fx_register_glsl');
                if (!getScratchPtr || !regFn) return { schemaId: 0, prevMissing: 0 };

                const srcBytes = encodeUtf8(glslText);
                const nameBytes = encodeUtf8(canonicalName);
                const cap = getScratchCap ? (getScratchCap() >>> 0) : 262144;
                if (srcBytes.length + 1 + nameBytes.length + 1 > cap) {
                    return { schemaId: 0, prevMissing: fx.getMissingCount() };
                }

                const scratchPtr = getScratchPtr() >>> 0;
                const v = getViews();
                if (!scratchPtr || !v) return { schemaId: 0, prevMissing: 0 };

                v.u8.set(srcBytes, scratchPtr);
                v.u8[scratchPtr + srcBytes.length] = 0;
                const namePtr = scratchPtr + srcBytes.length + 1;
                v.u8.set(nameBytes, namePtr);
                v.u8[namePtr + nameBytes.length] = 0;

                let defCount = 0;
                if (Array.isArray(defaultsList) && defaultsList.length > 0 && getDefPtr) {
                    const maxDefs = getDefCap ? (getDefCap() >>> 0) : 128;
                    const defPtr = getDefPtr() >>> 0;
                    const dv = new DataView(v.buf);
                    for (let i = 0; i < defaultsList.length && defCount < maxDefs; i++) {
                        const entry = defaultsList[i];
                        if (!Array.isArray(entry) || entry.length < 2) continue;
                        const vals = Array.isArray(entry[1]) ? entry[1] : [Number(entry[1]) || 0];
                        const comps = Math.min(4, Math.max(1, vals.length));
                        const base = defPtr + defCount * 24;
                        dv.setUint32(base, fnv1aCanon(entry[0]), true);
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
                const prevMissing = fx.getMissingCount();
                const schemaId = regFn(namePtr >>> 0, aliasHash >>> 0, srcBytes.length >>> 0, defCount >>> 0) >>> 0;
                return { schemaId, prevMissing };
            },
            registerZip(canonicalName, aliasName, zipBytes) {
                if (!zipBytes) return { schemaId: 0, prevMissing: 0 };
                const u8 = (zipBytes instanceof Uint8Array) ? zipBytes : new Uint8Array(zipBytes);
                if (u8.length < 22) return { schemaId: 0, prevMissing: 0 };
                const allocFn = getFn('wasm_fx_alloc_zip_buf');
                const regFn = getFn('wasm_fx_register_zip');
                if (!allocFn || !regFn) return { schemaId: 0, prevMissing: 0 };

                const ptr = allocFn(u8.length >>> 0) >>> 0;
                if (!ptr) return { schemaId: 0, prevMissing: 0 };
                // Re-fetch views AFTER alloc in case WASM linear memory grew!
                const v = getViews();
                if (!v || ptr + u8.length > v.u8.length) return { schemaId: 0, prevMissing: 0 };
                v.u8.set(u8, ptr);

                const aliasHash = aliasName ? fnv1aCanon(aliasName) : 0;
                const prevMissing = fx.getMissingCount();
                const schemaId = regFn(u8.length >>> 0, aliasHash >>> 0) >>> 0;
                return { schemaId, prevMissing };
            }
        };

        // --------------------------------------------------------------------
        // 5. FONT MANIFEST & BINARY REGISTRATION (100% Unified)
        // --------------------------------------------------------------------
        const font = {
            loadManifest(jsonText) {
                if (!jsonText) return false;
                const fn = getFn('wasm_font_map_load_manifest');
                const getPtr = getFn('wasm_font_map_get_upload_ptr');
                const getCap = getFn('wasm_font_map_get_upload_capacity');
                if (!fn || !getPtr || !getCap) return false;
                const bytes = encodeUtf8(jsonText);
                const cap = getCap() >>> 0;
                const ptr = getPtr() >>> 0;
                const v = getViews();
                if (!ptr || !v || bytes.length > cap) return false;
                v.u8.set(bytes, ptr);
                return fn(ptr, bytes.length) === 1;
            },
            registerFile(fontPath, bytes) {
                if (!fontPath) return 0;
                const u8 = (bytes instanceof Uint8Array) ? bytes : (bytes ? new Uint8Array(bytes) : null);
                if (!u8 || u8.length === 0) return 0;
                const commitFn = getFn('wasm_font_map_commit_file');
                const getPtr = getFn('wasm_font_map_get_upload_ptr');
                const getCap = getFn('wasm_font_map_get_upload_capacity');
                if (!commitFn || !getPtr || !getCap) return 0;
                const cap = getCap() >>> 0;
                const ptr = getPtr() >>> 0;
                const v = getViews();
                if (!ptr || !v || u8.length > cap) return 0;
                const pathBytes = encodeUtf8(fontPath);
                const pathPtr = ptr + ((u8.length + 15) & ~15);
                if (pathPtr + pathBytes.length + 1 > ptr + cap) return 0;
                v.u8.set(u8, ptr);
                v.u8.set(pathBytes, pathPtr);
                v.u8[pathPtr + pathBytes.length] = 0;
                const fileId = commitFn(pathPtr, pathBytes.length, u8.length) >>> 0;
                if (fileId) {
                    const invFn = getFn('wasm_renderer_invalidate_text_caches');
                    if (invFn) invFn();
                }
                return fileId;
            }
        };

        // --------------------------------------------------------------------
        // 6. AUDIO MUSIC SCRIPT BAKING (100% Unified)
        // --------------------------------------------------------------------
        const audio = {
            bakeMusicScript(levels, hits, sampleCount, hopSec, durationMs = 0) {
                const getLevelsPtr = getFn('wasm_music_script_get_levels_ptr');
                const getHitsPtr = getFn('wasm_music_script_get_hits_ptr');
                const getCap = getFn('wasm_music_script_get_capacity');
                const bakeInplace = getFn('wasm_music_script_bake_inplace');
                if (!getLevelsPtr || !getHitsPtr || !getCap || !bakeInplace) return false;
                if (!levels || !hits || !(Number(hopSec) > 0)) return false;
                const cap = getCap() >>> 0;
                const rawCount = (sampleCount !== undefined && sampleCount !== null)
                    ? (Number(sampleCount) >>> 0)
                    : Math.min(levels.length, hits.length);
                const count = Math.min(rawCount, cap, levels.length, hits.length) >>> 0;
                if (count === 0) return false;
                const levelsPtr = getLevelsPtr() >>> 0;
                const hitsPtr = getHitsPtr() >>> 0;
                const buf = getBuffer();
                if (!levelsPtr || !hitsPtr || !buf) return false;
                const f32 = new Float32Array(buf, levelsPtr, count);
                const u16 = new Uint16Array(buf, hitsPtr, count);
                if (levels instanceof Float32Array) {
                    f32.set(levels.subarray(0, count));
                } else {
                    for (let i = 0; i < count; i++) f32[i] = levels[i];
                }
                if (hits instanceof Uint16Array) {
                    u16.set(hits.subarray(0, count));
                } else {
                    for (let i = 0; i < count; i++) u16[i] = hits[i] & 0xFFFF;
                }
                return bakeInplace(count >>> 0, Number(hopSec), Number(durationMs) || 0) === 1;
            }
        };

        // --------------------------------------------------------------------
        // 7. PROJECT LOAD / CHUNKED PROGRESSIVE INGESTION / BINARY SLOT READER
        // --------------------------------------------------------------------
        const SLOT_TYPE_NAMES = Object.freeze({
            1: 'audio', 2: 'background', 3: 'text', 4: 'image',
            5: 'video', 8: 'effect', 9: 'div', 10: 'path'
        });
        const _loadProgress = { state: 0, processed: 0, total: 0, gen: 0 };
        const project = {
            loadSourceBytes(bytes, stageW = 1920, stageH = 1080) {
                const u8 = (bytes instanceof Uint8Array) ? bytes : encodeUtf8(String(bytes || ''));
                const getPtr = getFn('wasm_manager_get_project_source_ptr');
                const loadFn = getFn('wasm_manager_load_project');
                const getCap = getFn('wasm_manager_get_project_source_capacity');
                if (!getPtr || !loadFn) return false;
                const cap = getCap ? (getCap() >>> 0) : 16777216;
                const bufPtr = getPtr() >>> 0;
                const v = getViews();
                if (!bufPtr || !v || u8.length === 0 || u8.length > cap) return false;
                v.u8.set(u8, bufPtr);
                loadFn(u8.length >>> 0, Number(stageW) || 1920, Number(stageH) || 1080);
                return true;
            },
            beginLoadSourceBytes(bytes, stageW = 1920, stageH = 1080) {
                const u8 = (bytes instanceof Uint8Array) ? bytes : encodeUtf8(String(bytes || ''));
                const getPtr = getFn('wasm_manager_get_project_source_ptr');
                const beginFn = getFn('wasm_manager_begin_load_project');
                const getCap = getFn('wasm_manager_get_project_source_capacity');
                if (!getPtr || !beginFn) return 0;
                const cap = getCap ? (getCap() >>> 0) : 16777216;
                const bufPtr = getPtr() >>> 0;
                const v = getViews();
                if (!bufPtr || !v || u8.length === 0 || u8.length > cap) return 0;
                v.u8.set(u8, bufPtr);
                return beginFn(u8.length >>> 0, Number(stageW) || 1920, Number(stageH) || 1080) >>> 0;
            },
            stepLoad(itemBudget = 64) {
                const stepFn = getFn('wasm_manager_step_load_project');
                if (!stepFn) return 6; // INGEST_ERROR
                return stepFn((itemBudget >>> 0) || 1) >>> 0;
            },
            abortLoad() {
                const fn = getFn('wasm_manager_abort_load_project');
                if (fn) fn();
                return true;
            },
            readLoadProgress(out = _loadProgress) {
                const getProgPtr = getFn('wasm_manager_get_load_progress_ptr');
                const v = getViews();
                if (!getProgPtr || !v) {
                    out.state = 0; out.processed = 0; out.total = 0; out.gen = 0;
                    return out;
                }
                const idx = (getProgPtr() >>> 0) >>> 2;
                out.state = v.u32[idx] >>> 0;
                out.processed = v.u32[idx + 1] >>> 0;
                out.total = v.u32[idx + 2] >>> 0;
                out.gen = v.u32[idx + 3] >>> 0;
                return out;
            },
            // Pure binary WASM slot summary reader (ZERO JSON.parse, ZERO compiled_items_json!)
            readCompiledItems() {
                const cntFn = getFn('wasm_manager_get_compiled_item_count');
                const typeFn = getFn('wasm_manager_get_slot_type');
                const flagsFn = getFn('wasm_manager_get_slot_flags');
                const fPtrFn = getFn('wasm_manager_get_slot_field_ptr');
                const fLenFn = getFn('wasm_manager_get_slot_field_len');
                const stFn = getFn('wasm_pos_get_item_start_ms');
                const enFn = getFn('wasm_pos_get_item_end_ms');
                const v = getViews();
                if (!cntFn || !typeFn || !fPtrFn || !fLenFn || !v) return [];
                const count = cntFn() >>> 0;
                if (count === 0) return [];
                const readField = (slot, kind) => {
                    const ptr = fPtrFn(slot >>> 0, kind >>> 0) >>> 0;
                    const len = fLenFn(slot >>> 0, kind >>> 0) >>> 0;
                    if (!ptr || !len || ptr + len > v.u8.length) return '';
                    return decodeUtf8(v.u8.subarray(ptr, ptr + len));
                };
                const out = new Array(count);
                for (let s = 0; s < count; s++) {
                    const tCode = typeFn(s >>> 0) >>> 0;
                    const typeStr = SLOT_TYPE_NAMES[tCode] || readField(s, 0) || 'div';
                    const fl = flagsFn ? (flagsFn(s >>> 0) >>> 0) : 0;
                    const item = {
                        _nativeSlot: s,
                        type: typeStr,
                        id: readField(s, 1) || `${typeStr}_${s}`,
                        start: stFn ? Number(stFn(s >>> 0)) : 0,
                        end: enFn ? Number(enFn(s >>> 0)) : 0
                    };
                    const src = readField(s, 2);
                    if (src) item.src = src;
                    const eff = readField(s, 3);
                    if (eff) item.effect = eff;
                    const ff = readField(s, 4);
                    if (ff) item['font-family'] = ff;
                    if (typeStr === 'path') {
                        const d = readField(s, 5); if (d) item.d = d;
                        const fill = readField(s, 6); if (fill) item.fill = fill;
                        const stroke = readField(s, 7); if (stroke) item.stroke = stroke;
                        const sw = readField(s, 8); if (sw) item['stroke-width'] = sw;
                        const vb = readField(s, 9); if (vb) item.viewBox = vb;
                        const fr = readField(s, 10); if (fr) item['fill-rule'] = fr;
                        const lc = readField(s, 11); if (lc) item['stroke-linecap'] = lc;
                    }
                    if (fl & 1) item.muted = true;
                    if (fl & 2) item.source = 'bass';
                    if (fl & 4) item.hasVolumeTrack = true;
                    if (fl & 32) item.hasSpans = true;
                    if (fl & 64) item.volume = 0;
                    out[s] = item;
                }
                return out;
            },
            reset() {
                selection.clear();
                const fn = getFn('wasm_render_reset_project_state');
                if (fn) fn();
                return true;
            }
        };

        // --------------------------------------------------------------------
        // 8. SINGLE UNIFIED COMMAND DISPATCHER (Same Contract for Worker & Main)
        // --------------------------------------------------------------------
        function dispatch(op, payload = {}) {
            const p = payload || {};
            switch (op) {
                case 'selection.hitTest':
                    return selection.hitTest(p.stageX, p.stageY, p);
                case 'selection.marquee':
                    return selection.marqueeHitTest(p.x0, p.y0, p.x1, p.y1, p);
                case 'selection.set':
                    return selection.set(p.indices, p.stageW, p.stageH, p.lineThick);
                case 'selection.clear':
                    return selection.clear(p.stageW, p.stageH);
                case 'selection.getState':
                    return selection.getState();
                case 'debug.extractLists':
                    return debug.extractLists(p.compiledItems, p.stageW, p.stageH);
                case 'telemetry.reset':
                    return telemetry.reset();
                case 'fx.registerGlsl':
                    return fx.registerGlsl(p.canonicalName, p.aliasName, p.glslText, p.defaultsList);
                case 'fx.registerZip':
                    return fx.registerZip(p.canonicalName, p.aliasName, p.bytes);
                case 'font.loadManifest':
                    return font.loadManifest(p.jsonText);
                case 'font.registerFile':
                    return font.registerFile(p.path, p.bytes);
                case 'audio.bakeMusicScript':
                    return audio.bakeMusicScript(p.levels, p.hits, p.sampleCount, p.hopSec, p.durationMs);
                case 'project.reset':
                    return project.reset();
                default:
                    throw new Error(`[EngineKernel] Unknown engine op: ${String(op)}`);
            }
        }

        return {
            selection,
            debug,
            telemetry,
            fx,
            font,
            audio,
            project,
            dispatch,
            getFn,
            getBuffer,
            getViews
        };
    }

    const EngineKernel = {
        RENDER_MODE_NAMES,
        LAYER_TYPE_NAMES,
        RUNTIME_PASS_NAMES,
        canonKey,
        fnv1aCanon,
        computeDebugListsSignature,
        create
    };

    if (typeof module !== 'undefined' && module.exports) {
        module.exports = EngineKernel;
    }
    if (global && typeof global === 'object') {
        global.EngineKernel = EngineKernel;
    }
})(typeof self !== 'undefined' ? self : (typeof window !== 'undefined' ? window : globalThis));
