'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { TextEncoder, TextDecoder } = require('node:util');

const ROOT = path.resolve(__dirname, '..');
const EngineKernel = require('../js/engine-kernel.js');
const EngineClientMod = require('../js/engine-client.js');

// Deterministic mock WASM module exercising all shared EngineKernel surfaces
function createMockWasmEnv() {
    let memBuf = new ArrayBuffer(65536);
    const calls = {
        computeOutlines: [],
        renderOverlay: [],
        clearOverlay: [],
        telemetryResets: 0,
        textCacheInvalidations: 0,
        fxGlslRegs: [],
        fxZipRegs: [],
        fontManifests: [],
        fontCommits: [],
        musicBakes: []
    };

    const IN_PTR = 256;          // 64 * u32
    const HIT_PTR = 512;         // 256 * u32
    const SEG_PTR = 2048;        // segments f32
    const TELEM_PTR = 4096;      // 192 bytes Telemetry
    const ABI_PLANES_PTR = 4608; // 32 bytes EvalPlanesABI
    const BOX4_PTR = 4864;       // 8 slots * 16 bytes
    const META_PTR = 5120;       // 8 slots * 16 bytes
    const ZRANK_PTR = 5376;      // 8 slots * 2 bytes
    const PASSES_PTR = 5632;     // 4 passes * 40 bytes
    const FX_SCRATCH_PTR = 8192;
    const FX_DEF_PTR = 16384;
    const FONT_UP_PTR = 20480;
    const MUSIC_LVL_PTR = 28672;
    const MUSIC_HIT_PTR = 32768;

    const abi = {
        layouts: {
            Telemetry: {
                size: 192,
                index: {
                    fps: 0, frameTimeMs: 1, cpuTimeMs: 2, nowMs: 3,
                    currentHash: 4, currentHashLo: 8, currentHashHi: 9,
                    frameIndex: 10, renderMode: 11, dirtyN: 12, culledCount: 13,
                    activeFxCount: 14, activeLayersCount: 15, styleEpoch: 16,
                    fontsVer: 17, mediaVer: 18, baseW: 19, baseH: 20,
                    previewW: 21, previewH: 22, scale: 23, dpr: 24,
                    ttHits: 25, ttMisses: 26, zobristBreakers: 27, dirtyAreaPx: 28,
                    flags: 29, heartbeat: 30, fullCount: 31, dirtyCount: 32,
                    noneCount: 33, unifiedPullCount: 34, stageFxFusedCount: 35,
                    bloomOpCount: 36, cpuFoldedFxCount: 37, directScreenCount: 38,
                    regimePlanHits: 39, gpuTimeMs: 40, presentFps: 41,
                    lateLatchMs: 42, vsyncPeriodMs: 43, jitActiveArm: 44,
                    jitTierState: 45, jitArmSwitches: 46, gpuInFlight: 47
                }
            }
        },
        pointers: { Telemetry: TELEM_PTR }
    };

    // Populate eval planes (slot 0 = bg, slot 4 = CD image, slot 6 = lyrics text)
    {
        const dv = new DataView(memBuf);
        dv.setUint32(ABI_PLANES_PTR + 0, BOX4_PTR, true);
        dv.setUint32(ABI_PLANES_PTR + 8, META_PTR, true);
        dv.setUint32(ABI_PLANES_PTR + 12, 8, true);
        dv.setUint32(ABI_PLANES_PTR + 24, ZRANK_PTR, true);

        const box = new Float32Array(memBuf, BOX4_PTR, 32);
        const meta = new Uint16Array(memBuf, META_PTR, 64);
        const zRank = new Uint16Array(memBuf, ZRANK_PTR, 8);

        // slot 0: background
        box.set([0, 0, 1920, 1080], 0);
        meta[0 * 8 + 4] = 2;
        zRank[0] = 0;

        // slot 4: image
        box.set([994, 190, 1694, 890], 4 * 4);
        meta[4 * 8 + 4] = 4;
        zRank[4] = 2;

        // slot 6: text
        box.set([226, 278, 926, 803], 6 * 4);
        meta[6 * 8 + 4] = 3;
        zRank[6] = 3;

        // Passes: 0 = ClearScene (skip), 1 = FuseFxChain (kind=9, fxBegin=0, fxLen=2), 2 = Dual-Pass blur (kind=5, slot=7)
        const pU8 = new Uint8Array(memBuf, PASSES_PTR, 3 * 40);
        const pU32 = new Uint32Array(memBuf, PASSES_PTR, 3 * 10);
        pU8[0] = 0;
        pU8[40] = 9; pU32[10 + 1] = 0; pU8[40 + 3] = 2;
        pU8[80] = 5; pU32[20 + 1] = 7;

        // Telemetry initial values
        const tF64 = new Float64Array(memBuf, TELEM_PTR, 24);
        const tU32 = new Uint32Array(memBuf, TELEM_PTR, 48);
        tF64[0] = 60.0;
        tF64[2] = 1.25;
        tF64[3] = 5000.0;
        tU32[10] = 42; // frameIndex
        tU32[11] = 1;  // DIRTY
        tU32[19] = 1920;
        tU32[20] = 1080;
        tU32[25] = 99; // ttHits
    }

    let missingFxCount = 1;
    const mod = {
        wasmMemory: {
            get buffer() { return memBuf; }
        },
        get HEAPU8() { return new Uint8Array(memBuf); },
        get HEAPU32() { return new Uint32Array(memBuf); },
        get HEAPF32() { return new Float32Array(memBuf); },
        get HEAPF64() { return new Float64Array(memBuf); },

        _wasm_selection_get_input_indices_ptr: () => IN_PTR,
        _wasm_selection_get_hit_indices_ptr: () => HIT_PTR,
        _wasm_selection_get_segments_ptr: () => SEG_PTR,
        _wasm_selection_hit_test(x, y) {
            if (x >= 994 && x <= 1694 && y >= 190 && y <= 890) return 0;
            if (x >= 226 && x <= 926 && y >= 278 && y <= 803) return 6;
            return -1;
        },
        _wasm_selection_marquee_hit_test(x0, y0, x1, y1) {
            const minX = Math.min(x0, x1), maxX = Math.max(x0, x1);
            const minY = Math.min(y0, y1), maxY = Math.max(y0, y1);
            const hits = [];
            if (maxX >= 994 && minX <= 1694 && maxY >= 190 && minY <= 890) hits.push(0);
            if (maxX >= 226 && minX <= 926 && maxY >= 278 && minY <= 803) hits.push(6);
            const u32 = new Uint32Array(memBuf);
            for (let i = 0; i < hits.length; i++) u32[(HIT_PTR >> 2) + i] = hits[i];
            return hits.length;
        },
        _wasm_selection_compute_outlines(count) {
            const u32 = new Uint32Array(memBuf);
            const arr = [];
            for (let i = 0; i < count; i++) arr.push(u32[(IN_PTR >> 2) + i]);
            calls.computeOutlines.push(arr);
            return count * 4;
        },
        _wasm_render_selection_overlay(w, h, dx, dy, thick) {
            calls.renderOverlay.push({ w, h, dx, dy, thick });
        },
        _wasm_clear_selection_overlay(w, h) {
            calls.clearOverlay.push({ w, h });
        },

        _wasm_pos_get_eval_planes_ptr: () => ABI_PLANES_PTR,
        _wasm_pos_get_mask_blocks: () => 1,
        _wasm_pos_get_active_mask_word: () => (1n << 0n) | (1n << 4n) | (1n << 6n),
        _wasm_pos_get_eval_visible_word: () => (1n << 0n) | (1n << 4n) | (1n << 6n),
        _wasm_pos_get_eval_dynamic_word: () => (1n << 4n),
        _wasm_timeline_runtime_get_passes: () => PASSES_PTR,
        _wasm_timeline_runtime_get_pass_count: () => 3,
        _wasm_timeline_runtime_get_stage_fx_slot: (idx) => (idx === 0 ? 2 : 5),
        _wasm_pos_get_item_start_ms: (slot) => slot * 1000,
        _wasm_pos_get_item_end_ms: (slot) => (slot + 5) * 1000,

        _wasm_telemetry_get_ptr: () => TELEM_PTR,
        _wasm_telemetry_reset() {
            calls.telemetryResets++;
            const u32 = new Uint32Array(memBuf, TELEM_PTR, 48);
            u32[10] = 0;
            u32[25] = 0;
        },

        _wasm_fx_get_shader_scratch_ptr: () => FX_SCRATCH_PTR,
        _wasm_fx_get_shader_scratch_cap: () => 4096,
        _wasm_fx_get_defaults_scratch_ptr: () => FX_DEF_PTR,
        _wasm_fx_get_defaults_scratch_cap: () => 64,
        _wasm_fx_get_missing_count: () => missingFxCount,
        _wasm_fx_register_glsl(namePtr, aliasHash, srcLen, defCount) {
            const u8 = new Uint8Array(memBuf);
            let end = namePtr;
            while (u8[end] !== 0) end++;
            const name = new TextDecoder().decode(u8.subarray(namePtr, end));
            calls.fxGlslRegs.push({ name, aliasHash: aliasHash >>> 0, srcLen, defCount });
            missingFxCount = 0;
            return 101;
        },
        _wasm_fx_alloc_zip_buf(len) {
            // Simulate WebAssembly.Memory.grow() replacing ArrayBuffer!
            const grown = new ArrayBuffer(memBuf.byteLength + 65536);
            new Uint8Array(grown).set(new Uint8Array(memBuf));
            memBuf = grown;
            return 65536;
        },
        _wasm_fx_register_zip(len, aliasHash) {
            const firstByte = new Uint8Array(memBuf)[65536];
            calls.fxZipRegs.push({ len, aliasHash: aliasHash >>> 0, firstByte });
            return 202;
        },

        _wasm_font_map_get_upload_ptr: () => FONT_UP_PTR,
        _wasm_font_map_get_upload_capacity: () => 4096,
        _wasm_font_map_load_manifest(ptr, len) {
            const str = new TextDecoder().decode(new Uint8Array(memBuf, ptr, len));
            calls.fontManifests.push(str);
            return 1;
        },
        _wasm_font_map_commit_file(pathPtr, pathLen, byteLen) {
            const pStr = new TextDecoder().decode(new Uint8Array(memBuf, pathPtr, pathLen));
            calls.fontCommits.push({ path: pStr, byteLen });
            return 77;
        },
        _wasm_renderer_invalidate_text_caches() {
            calls.textCacheInvalidations++;
        },

        _wasm_music_script_get_levels_ptr: () => MUSIC_LVL_PTR,
        _wasm_music_script_get_hits_ptr: () => MUSIC_HIT_PTR,
        _wasm_music_script_get_capacity: () => 512,
        _wasm_music_script_bake_inplace(count, hopSec, durMs) {
            const lvl = Array.from(new Float32Array(memBuf, MUSIC_LVL_PTR, count));
            const hits = Array.from(new Uint16Array(memBuf, MUSIC_HIT_PTR, count));
            calls.musicBakes.push({ count, hopSec, durMs, lvl, hits });
            return 1;
        }
    };

    const compiledItems = [];
    compiledItems[0] = { type: 'background' };
    compiledItems[2] = { type: 'effect', effect: 'glow-bloom', start: 0, end: 13000 };
    compiledItems[4] = { id: 'cd_disc', type: 'image' };
    compiledItems[5] = { type: 'effect', effect: 'film-grain', start: 1000, end: 9000 };
    compiledItems[6] = { type: 'text' };
    compiledItems[7] = { type: 'effect', effect: 'soft-blur', start: 2000, end: 8000, 'z-index': 10 };

    return { mod, abi, calls, compiledItems };
}

function createWorkerHarness(env) {
    const workerSource = fs.readFileSync(path.join(ROOT, 'js/render-worker.js'), 'utf8');
    const posted = [];
    let onMessageFromWorker = null;

    const sandbox = {
        TextEncoder,
        TextDecoder,
        console,
        performance: { now: () => 1000 },
        setTimeout,
        clearTimeout,
        Uint8Array, Uint16Array, Uint32Array, Int32Array, Float32Array, Float64Array,
        BigUint64Array, DataView, Map, Set, Promise,
        EngineKernel,
        self: null,
        postMessage(msg) {
            posted.push(msg);
            if (onMessageFromWorker) onMessageFromWorker({ data: msg });
        }
    };
    sandbox.self = sandbox;
    const ctx = vm.createContext(sandbox);
    vm.runInContext(workerSource, ctx, { filename: 'render-worker.js' });

    // Bind mock WASM + compiled items into the real RenderWorker context
    sandbox.__env = env;
    vm.runInContext(`
        wasmModule = __env.mod;
        workerAbi = __env.abi;
        wasmReady = true;
        workerCompiledItems = __env.compiledItems;
        offscreenCanvas = { width: 1920, height: 1080, transferToImageBitmap: () => ({ close() {} }) };
        gl = {};
        renderFrameInWorker = () => 3;
        scheduleWorkerStep = () => executeWorkerStep();
    `, ctx);

    // Minimal WorkerPresenter adapter implementing callEngine/sendEngine/setDebugInspectorActive
    const waiters = new Map();
    let reqSeq = 0;
    const wp = {
        enabled: true,
        ready: true,
        _debugActiveLayersList: [],
        _debugActiveFxList: [],
        isActive: () => true,
        callEngine(op, payload = {}) {
            const reqId = ++reqSeq;
            return new Promise((resolve) => {
                waiters.set(reqId, resolve);
                sandbox.self.onmessage({ data: { type: 'ENGINE_CALL', reqId, op, payload } });
            });
        },
        sendEngine(op, payload = {}) {
            sandbox.self.onmessage({ data: { type: 'ENGINE_CALL', reqId: 0, op, payload } });
        },
        setDebugInspectorActive(active) {
            sandbox.self.onmessage({ data: { type: 'SET_DEBUG_INSPECTOR', active: !!active } });
        },
        getTelemetry(out) {
            const k = vm.runInContext('getWorkerKernel()', ctx);
            return k ? k.telemetry.readFull(out) : null;
        },
        getVsyncPeriodMs: () => 16.6667,
        getPresentFps: () => 60.0
    };

    onMessageFromWorker = (ev) => {
        const msg = ev.data;
        if (!msg) return;
        if (msg.type === 'ENGINE_RESULT') {
            const resolve = waiters.get(msg.reqId);
            if (resolve) {
                waiters.delete(msg.reqId);
                resolve(msg.ok ? msg.result : null);
            }
        } else if (msg.type === 'DEBUG_LISTS') {
            wp._debugActiveLayersList = msg.activeLayersList || [];
            wp._debugActiveFxList = msg.activeFxList || [];
        }
    };

    return { wp, posted };
}

async function runArchitecturalGuards() {
    const selSrc = fs.readFileSync(path.join(ROOT, 'js/selection-tool.js'), 'utf8');
    const dbgSrc = fs.readFileSync(path.join(ROOT, 'js/debug-inspector.js'), 'utf8');
    const workerSrc = fs.readFileSync(path.join(ROOT, 'js/render-worker.js'), 'utf8');

    assert.equal(/\bWorkerPresenter\b/.test(selSrc), false, 'selection-tool.js must NOT branch on WorkerPresenter');
    assert.equal(/\bWasmBridge\b/.test(selSrc), false, 'selection-tool.js must NOT call WasmBridge directly');
    assert.equal(/\bWorkerPresenter\b/.test(dbgSrc), false, 'debug-inspector.js must NOT branch on WorkerPresenter');
    assert.equal(/\bWasmBridge\b/.test(dbgSrc), false, 'debug-inspector.js must NOT call WasmBridge directly');
    assert.equal(workerSrc.includes("case 'ENGINE_CALL':"), true, 'render-worker.js must expose unified ENGINE_CALL');
    assert.equal(workerSrc.includes('const fnv1aCanon ='), false, 'render-worker.js must NOT duplicate fnv1aCanon');
    assert.equal(workerSrc.includes('const PASS_NAMES ='), false, 'render-worker.js must NOT duplicate PASS_NAMES');
}

async function runTransportParitySuite() {
    // 1. Canonical FX key normalization (.shader.glsl, .glsl, .zip)
    assert.equal(EngineKernel.canonKey('effects/Glow-Bloom.shader.glsl'), 'glow_bloom');
    assert.equal(EngineKernel.canonKey('D:\\FX\\_Film Grain.zip'), 'film_grain');
    assert.equal(EngineKernel.fnv1aCanon('Glow-Bloom.glsl'), EngineKernel.fnv1aCanon('glow_bloom.zip'));

    // 2. Build identical InlineTransport (Main) and WorkerTransport (Real RenderWorker) clients
    const mainEnv = createMockWasmEnv();
    const mainKernel = EngineKernel.create({
        getModule: () => mainEnv.mod,
        getAbi: () => mainEnv.abi
    });
    const inlineClient = EngineClientMod.createClient({
        transport: EngineClientMod.createInlineTransport({
            getKernel: () => mainKernel,
            isReady: () => true,
            getCompiledItems: () => mainEnv.compiledItems,
            getStageDimensions: () => ({ w: 1920, h: 1080 })
        })
    });

    const workerEnv = createMockWasmEnv();
    const { wp } = createWorkerHarness(workerEnv);
    const workerClient = EngineClientMod.createClient({
        transport: EngineClientMod.createWorkerTransport(() => wp)
    });

    // 3. Selection Parity: click, additive add, additive toggle-off, miss clear, marquee, explicit clear
    const mHit1 = await inlineClient.selection.hitTest(1344, 540, { stageW: 1920, stageH: 1080, lineThick: 4.0, additive: false });
    const wHit1 = await workerClient.selection.hitTest(1344, 540, { stageW: 1920, stageH: 1080, lineThick: 4.0, additive: false });
    assert.deepEqual(mHit1, { hit: 0, indices: [0] });
    assert.deepEqual(wHit1, mHit1, 'Click hitTest must match 1:1 between Inline and Worker');

    const mAdd = await inlineClient.selection.hitTest(450, 500, { stageW: 1920, stageH: 1080, lineThick: 4.0, additive: true });
    const wAdd = await workerClient.selection.hitTest(450, 500, { stageW: 1920, stageH: 1080, lineThick: 4.0, additive: true });
    assert.deepEqual(mAdd, { hit: 6, indices: [0, 6] });
    assert.deepEqual(wAdd, mAdd, 'Additive click must match 1:1');

    const mToggle = await inlineClient.selection.hitTest(1344, 540, { stageW: 1920, stageH: 1080, lineThick: 4.0, additive: true });
    const wToggle = await workerClient.selection.hitTest(1344, 540, { stageW: 1920, stageH: 1080, lineThick: 4.0, additive: true });
    assert.deepEqual(mToggle, { hit: 0, indices: [6] });
    assert.deepEqual(wToggle, mToggle, 'Additive toggle-off must match 1:1');

    const mMiss = await inlineClient.selection.hitTest(50, 50, { stageW: 1920, stageH: 1080, lineThick: 4.0, additive: false });
    const wMiss = await workerClient.selection.hitTest(50, 50, { stageW: 1920, stageH: 1080, lineThick: 4.0, additive: false });
    assert.deepEqual(mMiss, { hit: -1, indices: [] });
    assert.deepEqual(wMiss, mMiss, 'Empty-stage miss must match 1:1');

    const mMarq = await inlineClient.selection.marqueeHitTest(200, 150, 1700, 900, { stageW: 1920, stageH: 1080, lineThick: 3.0 });
    const wMarq = await workerClient.selection.marqueeHitTest(200, 150, 1700, 900, { stageW: 1920, stageH: 1080, lineThick: 3.0 });
    assert.deepEqual(mMarq, { indices: [0, 6] });
    assert.deepEqual(wMarq, mMarq, 'Marquee hitTest must match 1:1');

    inlineClient.selection.clear(1920, 1080);
    workerClient.selection.clear(1920, 1080);
    assert.ok(mainEnv.calls.renderOverlay.length >= 4, 'Inline transport must draw overlays');
    assert.ok(workerEnv.calls.renderOverlay.length >= 4, 'Worker transport must draw overlays');
    assert.ok(mainEnv.calls.clearOverlay.length >= 2, 'Inline transport must clear overlay on miss & clear');
    assert.ok(workerEnv.calls.clearOverlay.length >= 2, 'Worker transport must clear overlay on miss & clear');

    // 4. Debug Inspector Lists Parity (Layers + UFE-Fused Effects + Dual-Pass Effects)
    inlineClient.debug.setSubscribed(true);
    workerClient.debug.setSubscribed(true);
    const mLists = inlineClient.debug.getLists();
    const wLists = workerClient.debug.getLists();
    assert.equal(mLists.activeLayersList.length, 3);
    assert.equal(mLists.activeFxList.length, 3);
    assert.deepEqual(wLists, mLists, 'Debug activeLayersList & activeFxList must be 100% identical');

    // 5. Telemetry Read & Reset Parity (Loop reset reaches Worker WASM!)
    const mTelemBefore = inlineClient.telemetry.read({});
    const wTelemBefore = workerClient.telemetry.read({});
    assert.equal(mTelemBefore.frameIndex, 42);
    assert.equal(wTelemBefore.frameIndex, 42);
    assert.equal(mTelemBefore.ttHits, 99);
    assert.equal(wTelemBefore.ttHits, 99);

    inlineClient.telemetry.reset();
    workerClient.telemetry.reset();
    assert.equal(mainEnv.calls.telemetryResets, 1);
    assert.equal(workerEnv.calls.telemetryResets, 1, 'EngineClient.telemetry.reset() must reset Worker WASM telemetry!');
    assert.equal(inlineClient.telemetry.read({}).frameIndex, 0);
    assert.equal(workerClient.telemetry.read({}).frameIndex, 0);

    // 6. FX GLSL + ZIP (with WebAssembly.Memory.grow!) + Font + Audio Parity via unified dispatch
    const glslPayload = {
        canonicalName: 'Glow-Bloom',
        aliasName: 'glow.glsl',
        glslText: 'void main(){}',
        defaultsList: [['uIntensity', [1.5]], ['uColor', [1, 0.5, 0.25, 1]]]
    };
    const mGlsl = await inlineClient.call('fx.registerGlsl', glslPayload);
    const wGlsl = await workerClient.call('fx.registerGlsl', glslPayload);
    assert.deepEqual(wGlsl, mGlsl);
    assert.deepEqual(workerEnv.calls.fxGlslRegs, mainEnv.calls.fxGlslRegs);

    const zipBytes = new Uint8Array(32);
    zipBytes[0] = 0x50; zipBytes[1] = 0x4B;
    const mZip = await inlineClient.call('fx.registerZip', { canonicalName: 'FilmGrain', aliasName: 'film-grain.zip', bytes: zipBytes });
    const wZip = await workerClient.call('fx.registerZip', { canonicalName: 'FilmGrain', aliasName: 'film-grain.zip', bytes: zipBytes });
    assert.deepEqual(wZip, mZip);
    assert.equal(mainEnv.calls.fxZipRegs[0].firstByte, 0x50, 'Inline FX ZIP must survive WASM Memory.grow()');
    assert.equal(workerEnv.calls.fxZipRegs[0].firstByte, 0x50, 'Worker FX ZIP must survive WASM Memory.grow()');

    const mFontMan = await inlineClient.call('font.loadManifest', { jsonText: '{"fonts":[]}' });
    const wFontMan = await workerClient.call('font.loadManifest', { jsonText: '{"fonts":[]}' });
    assert.equal(mFontMan, true);
    assert.equal(wFontMan, true);

    const fontBytes = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
    const mFontFile = await inlineClient.call('font.registerFile', { path: 'Asset/font/Test.ttf', bytes: fontBytes });
    const wFontFile = await workerClient.call('font.registerFile', { path: 'Asset/font/Test.ttf', bytes: fontBytes });
    assert.equal(mFontFile, 77);
    assert.equal(wFontFile, 77);
    assert.equal(mainEnv.calls.textCacheInvalidations, 1);
    assert.equal(workerEnv.calls.textCacheInvalidations, 1);

    const musicPayload = {
        levels: new Float32Array([0.1, 0.8, 0.4]),
        hits: new Uint16Array([0, 1, 0]),
        sampleCount: 3,
        hopSec: 0.01,
        durationMs: 13000
    };
    const mMusic = await inlineClient.call('audio.bakeMusicScript', musicPayload);
    const wMusic = await workerClient.call('audio.bakeMusicScript', musicPayload);
    assert.equal(mMusic, true);
    assert.equal(wMusic, true);
    assert.deepEqual(workerEnv.calls.musicBakes, mainEnv.calls.musicBakes);
}

(async () => {
    await runArchitecturalGuards();
    await runTransportParitySuite();
    console.log('PASS: Unified EngineKernel + EngineClient (InlineTransport == WorkerTransport 1:1 parity + zero UI branching)');
})().catch((err) => {
    console.error(err);
    process.exit(1);
});
