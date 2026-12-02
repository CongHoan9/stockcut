// ============================================================================
// js/render-worker.js
// Dedicated Web Worker Render Engine â€” Unified Single-Surface ImageBitmap Pipeline
// ----------------------------------------------------------------------------
// Golden Architectural Invariant (Architecture 2 â€” Zero Tearing by Construction):
//   - Worker renders into its own standalone `new OffscreenCanvas(w, h)` back buffer
//     (NOT bound to any DOM Viz SurfaceId -> zero dual-surface / dual-rAF beating!).
//   - Finished frames detach via zero-copy `offscreenCanvas.transferToImageBitmap()`
//     (~0.036 ms GPU SharedImage + hardware SyncToken barrier) and post to Main.
//   - Main Thread's SOLE `window.requestAnimationFrame` atomically binds the bitmap
//     via `bitmapCtx.transferFromImageBitmap()` (~0.052 ms) in the exact same Viz
//     CompositorFrame as UI -> 1:1 locked to hardware DWM VSync, impossible to tear!
// ============================================================================
'use strict';

const WORKER_CACHE_VER = '20261202_v2';

let gl = null;
let offscreenCanvas = null;
let wasmModule = null;
let wasmReady = false;
let workerAbi = null;
let telemetryIndex = null;
let telemetryBase32 = 0;
let telemetryBase64 = 0;
let workerClockPlaying = false;
let lastRenderedNowMs = 0;
let lastWorkerProject = null;
let lastWorkerMusicScript = null;
let frameTick = 0;

// Event-Driven Coalesced Worker Scheduler (0 busy loop, 0 self.rAF beating, ~0.05ms wake)
let workerStepScheduled = false;
let workerUnsolicitedTimer = 0;
let workerSceneDirty = false;
let workerForceInvalidate = false;
let workerSelectionDirty = false;
let pendingResizeW = 0;
let pendingResizeH = 0;
let workerNonRafRenders = 0;
let workerBackpressureSkips = 0;
let lastPublishedSeq = 0;

// MessageTransport Coalesced Mailbox (used when SharedArrayBuffer unavailable)
let msgPendingCmd = null;

// Worker-Owned Selection Overlay State (rendered atomically onto offscreen fbo=0 before transferToImageBitmap)
const workerSelection = {
    indices: [],
    stageW: 1920,
    stageH: 1080,
    lineThick: 2.0
};

// Dedicated Export Readback Buffer (never touches live preview offscreenCanvas!)
let exportScratchPtr = 0;
let exportScratchCap = 0;
const previewSrcTexCache = new Map();
const previewSrcPending = new Map();

function ensureExportScratch(byteLen) {
    if (!wasmModule || !wasmModule._malloc) return 0;
    const needed = byteLen >>> 0;
    if (needed > exportScratchCap) {
        if (exportScratchPtr && wasmModule._free) wasmModule._free(exportScratchPtr);
        exportScratchPtr = wasmModule._malloc(needed);
        exportScratchCap = exportScratchPtr ? needed : 0;
    }
    return exportScratchPtr;
}

async function copyRgbaScratchToImageBitmap(ptr, w, h) {
    if (!ptr || !wasmModule || typeof createImageBitmap !== 'function' || typeof ImageData !== 'function') return null;
    const needed = (w * h * 4) >>> 0;
    const copy = new Uint8ClampedArray(needed);
    copy.set(wasmModule.HEAPU8.subarray(ptr, ptr + needed));
    try {
        return await createImageBitmap(new ImageData(copy, w, h), { imageOrientation: 'flipY' });
    } catch (_) {
        return null;
    }
}

async function decodeWorkerBitmap(blobOrFile, flipY = true) {
    if (!blobOrFile || typeof createImageBitmap !== 'function') return null;
    const opts = flipY
        ? { premultiplyAlpha: 'premultiply', imageOrientation: 'flipY' }
        : { premultiplyAlpha: 'premultiply' };
    return createImageBitmap(blobOrFile, opts)
        .catch(() => createImageBitmap(blobOrFile, { premultiplyAlpha: 'premultiply' }))
        .catch(() => createImageBitmap(blobOrFile));
}

async function resolveWorkerDiskOrFetchBlob(rawSrc, url) {
    const fileOrHandle = lookupWorkerAssetFile(rawSrc) || lookupWorkerAssetFile(url);
    let handleErrLast = null;
    if (fileOrHandle) {
        try {
            if (fileOrHandle instanceof Blob) return fileOrHandle;
            if (typeof fileOrHandle.getFile === 'function') {
                return await fileOrHandle.getFile();
            }
        } catch (handleErr) {
            handleErrLast = handleErr;
        }
    }
    if (!url || typeof fetch !== 'function') {
        if (handleErrLast) throw handleErrLast;
        throw new Error(`No resolvable source URL for "${rawSrc}"`);
    }
    const resp = await fetch(url);
    if (!resp || !resp.ok) {
        const status = resp ? resp.status : 0;
        throw new Error(`HTTP ${status} (${url})`);
    }
    return resp.blob();
}

async function ensurePreviewSourceTexture(srcUrl, w, h) {
    if (!gl || !wasmModule || !wasmModule._wasm_render_alloc_texture || !srcUrl) return 0;
    const key = `${srcUrl}|${w}x${h}`;
    if (previewSrcTexCache.has(key)) return previewSrcTexCache.get(key);
    if (previewSrcPending.has(key)) return previewSrcPending.get(key);
    const url = resolveWorkerMediaUrl(srcUrl) || srcUrl;
    if (workerMissingResourceUrls.has(url)) return 0;
    const p = (async () => {
        try {
            const blob = await resolveWorkerDiskOrFetchBlob(srcUrl, url);
            const rawBmp = await decodeWorkerBitmap(blob, false);
            if (!rawBmp) return 0;
            const fitCanvas = new OffscreenCanvas(w, h);
            const fctx = fitCanvas.getContext('2d');
            if (!fctx) {
                if (typeof rawBmp.close === 'function') rawBmp.close();
                return 0;
            }
            fctx.drawImage(rawBmp, 0, 0, w, h);
            if (typeof rawBmp.close === 'function') rawBmp.close();
            const texId = wasmModule._wasm_render_alloc_texture();
            if (!texId) return 0;
            prepareTextureUpload(texId, true, false);
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, fitCanvas);
            previewSrcTexCache.set(key, texId);
            return texId;
        } catch (err) {
            workerMissingResourceUrls.add(url);
            const reason = err && err.message ? err.message : String(err);
            console.warn(`[ResourceSystem] Không tải được tài nguyên (image, preview): "${srcUrl}" -> ${url} (${reason})`);
            postWorkerMessage('RESOURCE_MISSING', { kind: 'image', src: srcUrl, url, reason });
            return 0;
        } finally {
            previewSrcPending.delete(key);
        }
    })();
    previewSrcPending.set(key, p);
    return p;
}

// Reusable flat telemetry snapshot (Zero-Allocation in Worker hot path)
const workerTelemSnap = {
    frameIndex: 0,
    fps: 60.0,
    frameTimeMs: 16.6,
    cpuTimeMs: 0.0,
    mode: 0,
    hashLow: 0,
    hashHigh: 0,
    dirtyN: 0,
    activeLayers: 0,
    activeFxCount: 0,
    drawnCount: 0,
    seq: 0,
    nowMs: 0,
    ttHits: 0,
    ttMisses: 0,
    zobristBreakers: 0,
    fullCount: 0,
    dirtyCount: 0,
    noneCount: 0,
    dirtyAreaPx: 0,
    baseW: 0,
    baseH: 0,
    gpuTimeMs: 0.0,
    presentFps: 60.0,
    lateLatchMs: 0.0,
    vsyncPeriodMs: 16.6667,
    jitActiveArm: 0,
    jitTierState: 0,
    jitArmSwitches: 0,
    gpuInFlight: 0,
    nonRafRenders: 0,
    backpressureSkips: 0
};

// Local cache for textures & fonts inside Web Worker WebGL context
const workerImageTexByUrl = new Map(); // url -> texId
const workerImagePending = new Map();  // url -> Array<{ slot, resId }>
const workerMissingResourceUrls = new Set(); // kind-agnostic failed/deleted URLs (image, mask, font, etc.; logged once)
const workerAssetUrlMap = new Map();   // raw src -> resolved url
const workerAssetFileMap = new Map();  // raw src -> File | Blob | FileSystemFileHandle (Zero-RAM direct disk)
const workerVideoDims = new Map();     // texId -> { w, h }
let workerWorkspaceRoot = '';
let workerProjectBaseUrl = '';
let workerProjectRootPath = '';
const workerLoadedFontPaths = new Set();
const workerFetchingFontPaths = new Set();
let workerFontManifestLoaded = false;
let slotTexMap = new Uint32Array(256);
let consumer = null;

function ensureSlotTexCap(slot) {
    if (slot < slotTexMap.length) return;
    let nextLen = slotTexMap.length || 256;
    while (nextLen <= slot) nextLen <<= 1;
    const grown = new Uint32Array(nextLen);
    grown.set(slotTexMap);
    slotTexMap = grown;
}

function postWorkerMessage(type, payload = {}) {
    self.postMessage({ type, ...payload });
}

function markWorkerDirty(forceInvalidate = false) {
    workerSceneDirty = true;
    if (forceInvalidate) workerForceInvalidate = true;
}

const workerWakeCh = (typeof MessageChannel !== 'undefined') ? new MessageChannel() : null;
if (workerWakeCh) {
    workerWakeCh.port1.onmessage = () => {
        executeWorkerStep();
    };
}

function scheduleWorkerStep() {
    if (!wasmReady || !gl || !offscreenCanvas) return;
    if (workerUnsolicitedTimer) {
        clearTimeout(workerUnsolicitedTimer);
        workerUnsolicitedTimer = 0;
    }
    if (workerStepScheduled) return;
    if (consumer) consumer.disarmSleep();
    workerStepScheduled = true;
    if (workerWakeCh) {
        workerWakeCh.port2.postMessage(0);
    } else {
        setTimeout(executeWorkerStep, 0);
    }
}

// Coalesce burst unsolicited asset/font/FX updates (e.g. 10 startup messages in 50ms -> 1 GPU frame!)
function scheduleUnsolicitedRedraw() {
    if (!wasmReady || !gl || !offscreenCanvas) return;
    if (workerClockPlaying) return; // Next playback VSync frame will pick up dirty state automatically!
    if (workerStepScheduled || workerUnsolicitedTimer) return;
    workerUnsolicitedTimer = setTimeout(() => {
        workerUnsolicitedTimer = 0;
        scheduleWorkerStep();
    }, 16);
}

function requestWorkerVsync() {
    scheduleUnsolicitedRedraw();
}

function applyWorkerMusicScript() {
    if (!wasmModule || !lastWorkerMusicScript) return false;
    const getLevelsPtr = wasmModule._wasm_music_script_get_levels_ptr;
    const getHitsPtr   = wasmModule._wasm_music_script_get_hits_ptr;
    const getCap       = wasmModule._wasm_music_script_get_capacity;
    const bakeInplace  = wasmModule._wasm_music_script_bake_inplace;
    if (!getLevelsPtr || !getHitsPtr || !getCap || !bakeInplace) return false;
    const ms = lastWorkerMusicScript;
    const cap = getCap() >>> 0;
    const count = Math.min(ms.sampleCount >>> 0, cap);
    if (count === 0 || !(ms.hopSec > 0)) return false;
    const levelsPtr = getLevelsPtr();
    const hitsPtr   = getHitsPtr();
    if (!levelsPtr || !hitsPtr) return false;
    const f32 = new Float32Array(wasmModule.HEAPU8.buffer, levelsPtr, count);
    const u16 = new Uint16Array(wasmModule.HEAPU8.buffer, hitsPtr, count);
    f32.set(ms.levels.subarray(0, count));
    u16.set(ms.hits.subarray(0, count));
    return bakeInplace(count >>> 0, Number(ms.hopSec), Number(ms.durationMs) || 0) === 1;
}

function reloadWorkerProjectAfterFxReg() {
    if (!wasmModule || !lastWorkerProject) return;
    const getPtr = wasmModule._wasm_manager_get_project_json_ptr;
    const loadFn = wasmModule._wasm_manager_load_project_json;
    const getCap = wasmModule._wasm_manager_get_project_json_capacity;
    const cap = getCap ? getCap() : 1048576;
    const bufPtr = getPtr ? getPtr() : 0;
    const bytes = lastWorkerProject.bytes;
    if (bufPtr && loadFn && bytes && bytes.length <= cap) {
        wasmModule.HEAPU8.set(bytes, bufPtr);
        loadFn(bytes.length, lastWorkerProject.stageW, lastWorkerProject.stageH);
        applyWorkerMusicScript();
        // Refresh active waiter slots in-place without aborting in-flight image decodes!
        for (const waiters of workerImagePending.values()) {
            waiters.length = 0;
        }
        syncWorkerCompiledAssets();
        markWorkerDirty(true);
        requestWorkerVsync();
    }
}

// 1. Initialize WebAssembly Module in Worker
async function initWasmInWorker(wasmBinary = null, fontManifest = null) {
    try {
        importScripts(`native-abi.js?v=${WORKER_CACHE_VER}`);
        if (typeof importScripts === 'function') {
            try {
                importScripts(`stockcut_runtime.js?v=${WORKER_CACHE_VER}`);
            } catch (e) {
                try {
                    importScripts(`../stockcut_runtime.js?v=${WORKER_CACHE_VER}`);
                } catch (e2) {
                    console.warn('[RenderWorker] importScripts stockcut_runtime.js fallback:', e2);
                }
            }
        }
        if (typeof self.createStockcutModule !== 'function') {
            throw new Error('[RenderWorker] createStockcutModule not found.');
        }

        const config = {
            noInitialRun: true,
            canvas: offscreenCanvas,
            locateFile: (p) => (typeof p === 'string' && p.endsWith('.wasm') ? `${p}?v=${WORKER_CACHE_VER}` : p),
            print: (text) => console.log('[RenderWorker WASM]', text),
            printErr: (text) => console.warn('[RenderWorker WASM ERR]', text)
        };
        if (wasmBinary) {
            config.wasmBinary = wasmBinary;
        }

        wasmModule = await self.createStockcutModule(config);
        workerAbi = self.StockcutAbi.bind(wasmModule);
        telemetryIndex = workerAbi.layouts.Telemetry.index;
        telemetryBase32 = workerAbi.pointers.Telemetry >>> 2;
        telemetryBase64 = workerAbi.pointers.Telemetry >>> 3;
        if (wasmModule._wasm_render_init) {
            const initOk = wasmModule._wasm_render_init();
            if (!initOk) console.warn('[RenderWorker] wasm_render_init failed on OffscreenCanvas');
        }
        wasmReady = true;
        if (fontManifest) {
            loadFontManifestInWorker(fontManifest);
        }
        postWorkerMessage('READY', { success: true });
        if (consumer && consumer.hasPendingWork()) {
            scheduleWorkerStep();
        } else if (consumer) {
            if (consumer.armSleepAndCheck()) scheduleWorkerStep();
        }
    } catch (err) {
        console.error('[RenderWorker] initWasm error:', err);
        postWorkerMessage('ERROR', { message: err.message });
    }
}

// 2. Initialize Standalone OffscreenCanvas WebGL2 Private Back Buffer (Zero Viz Surface Ownership!)
function initCanvas(width, height) {
    const w = (width | 0) > 0 ? (width | 0) : 1920;
    const h = (height | 0) > 0 ? (height | 0) : 1080;
    offscreenCanvas = new OffscreenCanvas(w, h);

    // Private offscreen WebGL2 back buffer: rendered entirely off Main Thread and detached
    // atomically via zero-copy transferToImageBitmap() (~0.036 ms GPU SharedImage + SyncToken).
    // depth: false avoids allocating/clearing an 8.3 MB D24S8 buffer on every transferToImageBitmap() detach!
    const opt = {
        alpha: true,
        premultipliedAlpha: true,
        antialias: false,
        depth: false,
        stencil: false,
        preserveDrawingBuffer: false,
        desynchronized: false,
        powerPreference: 'high-performance'
    };
    gl = offscreenCanvas.getContext('webgl2', opt) || offscreenCanvas.getContext('webgl', opt);
    if (!gl) {
        postWorkerMessage('ERROR', { message: 'WebGL2 not supported in Worker' });
        return;
    }
    gl.getExtension('EXT_color_buffer_float');
    gl.getExtension('EXT_disjoint_timer_query_webgl2');
    gl.getExtension('KHR_parallel_shader_compile');
    postWorkerMessage('CANVAS_INITIALIZED', { width: offscreenCanvas.width, height: offscreenCanvas.height });
}

const _workerUtf8Encoder = new TextEncoder();
function computeWorkerResId(str) {
    if (typeof str !== 'string' || !str.length) return 0;
    const bytes = _workerUtf8Encoder.encode(str);
    let hash = 0;
    for (let i = 0; i < bytes.length; i++) {
        hash = (((hash << 5) - hash) + bytes[i]) >>> 0;
    }
    return hash >>> 0;
}

function lookupWorkerAssetFile(rawSrc) {
    if (!rawSrc || typeof rawSrc !== 'string' || workerAssetFileMap.size === 0) return null;
    const trimmed = rawSrc.trim();
    if (workerAssetFileMap.has(trimmed)) return workerAssetFileMap.get(trimmed);
    const clean = trimmed.replace(/^\/+/, '');
    if (workerAssetFileMap.has(clean)) return workerAssetFileMap.get(clean);
    if (workerAssetFileMap.has('/' + clean)) return workerAssetFileMap.get('/' + clean);
    const base = clean.split('/').filter(Boolean).pop();
    return (base && workerAssetFileMap.get(base)) || null;
}

function absorbWorkerAssetContext(baseUrl, rootPath, assetMap, assetFiles, workspaceRoot) {
    if (typeof workspaceRoot === 'string' && workspaceRoot) {
        workerWorkspaceRoot = workspaceRoot.replace(/\\/g, '/').replace(/\/+$/, '');
    }
    if (typeof baseUrl === 'string' && baseUrl) {
        workerProjectBaseUrl = baseUrl.replace(/\/+$/, '');
    }
    if (typeof rootPath === 'string' && rootPath) {
        workerProjectRootPath = rootPath.replace(/\\/g, '/').replace(/\/+$/, '');
    }
    if (assetMap && typeof assetMap === 'object') {
        for (const k of Object.keys(assetMap)) {
            const v = assetMap[k];
            if (v && typeof v === 'string') {
                const prev = workerAssetUrlMap.get(k);
                if (prev && prev !== v) workerMissingResourceUrls.delete(normalizeWorkerFetchUrl(prev));
                workerMissingResourceUrls.delete(normalizeWorkerFetchUrl(v));
                workerAssetUrlMap.set(k, v);
                const cleanK = k.replace(/^\/+/, '');
                if (cleanK) workerAssetUrlMap.set(cleanK, v);
            }
        }
    }
    if (assetFiles && typeof assetFiles === 'object') {
        for (const k of Object.keys(assetFiles)) {
            const f = assetFiles[k];
            if (f) {
                workerAssetFileMap.set(k, f);
                const cleanK = k.replace(/^\/+/, '');
                if (cleanK) workerAssetFileMap.set(cleanK, f);
                const resolvedK = resolveWorkerMediaUrl(k);
                if (resolvedK) workerMissingResourceUrls.delete(resolvedK);
            }
        }
    }
}

function normalizeWorkerFetchUrl(u) {
    if (!u || typeof u !== 'string') return '';
    const s = u.trim().replace(/\\/g, '/');
    if (s.startsWith('/') || s.startsWith('http://') || s.startsWith('https://') ||
        s.startsWith('data:') || s.startsWith('blob:')) {
        return s;
    }
    if (/^[a-zA-Z]:\//.test(s)) return '/@fs/' + s;
    return '/' + s.replace(/^\.\//, '');
}

function resolveWorkerMediaUrl(src) {
    if (!src || typeof src !== 'string') return '';
    const trimmed = src.trim();
    const s = trimmed.replace(/\\/g, '/');
    const cleanLookup = trimmed.replace(/^\/+/, '');
    let mapped = '';
    if (workerAssetUrlMap.has(trimmed)) mapped = workerAssetUrlMap.get(trimmed);
    else if (workerAssetUrlMap.has(cleanLookup)) mapped = workerAssetUrlMap.get(cleanLookup);
    else if (workerAssetUrlMap.has('/' + cleanLookup)) mapped = workerAssetUrlMap.get('/' + cleanLookup);
    else if (cleanLookup.toLowerCase().startsWith('project/')) {
        const sub = cleanLookup.slice(8);
        if (workerAssetUrlMap.has(sub)) mapped = workerAssetUrlMap.get(sub);
        else if (workerAssetUrlMap.has('/' + sub)) mapped = workerAssetUrlMap.get('/' + sub);
    }
    if (mapped && (mapped.startsWith('blob:') || mapped.startsWith('data:'))) {
        return mapped;
    }
    // 1. Built-in server /Asset/ (relative Asset/, /Asset/, or strictly inside workerWorkspaceRoot/Asset/)
    //    NEVER hijacks external user disk folders like D:/MyGame/Asset/foo.png!
    const lowS = s.toLowerCase();
    if (lowS.startsWith('/asset/')) return '/Asset/' + s.slice(7);
    if (lowS.startsWith('asset/')) return '/Asset/' + s.slice(6);
    if (workerWorkspaceRoot) {
        const wsLow = workerWorkspaceRoot.toLowerCase();
        if (lowS.startsWith(wsLow + '/')) {
            const relWs = s.slice(workerWorkspaceRoot.length);
            if (relWs.toLowerCase().startsWith('/asset/')) return '/Asset/' + relWs.slice(7);
            return relWs.startsWith('/') ? relWs : '/' + relWs;
        }
    }
    // 2. Registered URL from Resource Repository (any user folder ever loaded or project override)
    if (mapped) return normalizeWorkerFetchUrl(mapped);

    // 3. Direct URLs & arbitrary user disk paths (/@fs/D:/...)
    if (s.startsWith('http://') || s.startsWith('https://') || s.startsWith('data:') || s.startsWith('blob:') || s.startsWith('/@fs/')) {
        return s;
    }
    if (/^[a-zA-Z]:\//.test(s)) return '/@fs/' + s;
    if (s.startsWith('/')) return s;
    const rel = s.replace(/^\.\//, '');
    if (workerProjectRootPath) {
        const joined = `${workerProjectRootPath}/${rel}`;
        if (workerWorkspaceRoot && joined.toLowerCase().startsWith(workerWorkspaceRoot.toLowerCase() + '/')) {
            return joined.slice(workerWorkspaceRoot.length);
        }
        return `/@fs/${joined}`;
    }
    if (workerProjectBaseUrl) {
        return normalizeWorkerFetchUrl(`${workerProjectBaseUrl}/${rel.split('/').map(encodeURIComponent).join('/')}`);
    }
    return '/' + rel;
}

function loadFontManifestInWorker(jsonText) {
    if (!wasmModule || !jsonText || !wasmModule._wasm_font_map_load_manifest || !wasmModule._wasm_font_map_get_upload_ptr) return false;
    const bytes = _workerUtf8Encoder.encode(jsonText);
    const ptr = wasmModule._wasm_font_map_get_upload_ptr();
    const cap = wasmModule._wasm_font_map_get_upload_capacity ? wasmModule._wasm_font_map_get_upload_capacity() : 0;
    if (!ptr || bytes.length > cap) return false;
    wasmModule.HEAPU8.set(bytes, ptr);
    const ok = wasmModule._wasm_font_map_load_manifest(ptr, bytes.length) === 1;
    if (ok) workerFontManifestLoaded = true;
    return ok;
}

function registerFontFileInWorker(fontPath, bytes) {
    if (!wasmModule || !fontPath || !(bytes instanceof Uint8Array) || bytes.length === 0) return 0;
    if (!wasmModule._wasm_font_map_commit_file || !wasmModule._wasm_font_map_get_upload_ptr) return 0;
    const cap = wasmModule._wasm_font_map_get_upload_capacity ? wasmModule._wasm_font_map_get_upload_capacity() : 0;
    const ptr = wasmModule._wasm_font_map_get_upload_ptr();
    if (!ptr || bytes.length > cap) return 0;
    const pathBytes = _workerUtf8Encoder.encode(fontPath);
    const pathPtr = ptr + ((bytes.length + 15) & ~15);
    if (pathPtr + pathBytes.length + 1 > ptr + cap) return 0;
    wasmModule.HEAPU8.set(bytes, ptr);
    wasmModule.HEAPU8.set(pathBytes, pathPtr);
    wasmModule.HEAPU8[pathPtr + pathBytes.length] = 0;
    const fileId = wasmModule._wasm_font_map_commit_file(pathPtr, pathBytes.length, bytes.length);
    if (fileId) {
        workerLoadedFontPaths.add(fontPath);
        if (wasmModule._wasm_renderer_invalidate_text_caches) {
            wasmModule._wasm_renderer_invalidate_text_caches();
        }
        markWorkerDirty(true);
        requestWorkerVsync();
    }
    return fileId;
}

function fetchFontFileInWorker(fontPath) {
    if (!fontPath || workerLoadedFontPaths.has(fontPath) || workerFetchingFontPaths.has(fontPath)) return;
    if (typeof fetch !== 'function') return;
    const url = resolveWorkerMediaUrl(fontPath) || (fontPath.startsWith('/') ? fontPath : ('/' + fontPath));
    if (workerMissingResourceUrls.has(url)) return;
    workerFetchingFontPaths.add(fontPath);
    resolveWorkerDiskOrFetchBlob(fontPath, url)
        .then(blob => blob.arrayBuffer())
        .then(buf => {
            if (buf && buf.byteLength > 0) registerFontFileInWorker(fontPath, new Uint8Array(buf));
        })
        .catch((err) => {
            workerMissingResourceUrls.add(url);
            const reason = err && err.message ? err.message : String(err);
            console.warn(`[ResourceSystem] Không tải được tài nguyên (font, file không tồn tại hoặc đã bị xóa): "${fontPath}" -> ${url} (${reason})`);
            postWorkerMessage('RESOURCE_MISSING', { kind: 'font', src: fontPath, url, reason });
        })
        .finally(() => { workerFetchingFontPaths.delete(fontPath); });
}

function ensureWorkerFontForItem(it) {
    if (!wasmModule || !wasmModule._wasm_font_map_resolve_file || !wasmModule._wasm_font_map_get_upload_ptr) return;
    const style = it.css || it.style || {};
    let family = style['font-family'] || style.fontFamily || it['font-family'] || it.fontFamily || '';
    if (!family || family === 'sans-serif') family = 'Roboto Condensed';
    const rawW = style['font-weight'] || style.fontWeight || it['font-weight'] || it.fontWeight || 400;
    const weight = Number(rawW) || (String(rawW).toLowerCase().includes('bold') ? 700 : 400);
    const isItalic = (it['font-style'] === 'italic' || it.fontStyle === 'italic' || style['font-style'] === 'italic' || String(family).toLowerCase().includes('italic')) ? 1 : 0;

    const tryResolve = (famName) => {
        const famBytes = _workerUtf8Encoder.encode(famName);
        const ptr = wasmModule._wasm_font_map_get_upload_ptr();
        if (!ptr) return 0;
        wasmModule.HEAPU8.set(famBytes, ptr);
        wasmModule.HEAPU8[ptr + famBytes.length] = 0;
        return wasmModule._wasm_font_map_resolve_file(ptr, famBytes.length, weight >>> 0, isItalic >>> 0);
    };

    let fileId = tryResolve(family);
    if (!fileId && family !== 'Roboto Condensed') fileId = tryResolve('Roboto Condensed');
    if (!fileId) fileId = tryResolve('Roboto');
    if (!fileId) return;

    const loadedSize = wasmModule._wasm_font_map_get_file_buffer_size ? wasmModule._wasm_font_map_get_file_buffer_size(fileId) : 0;
    if (loadedSize > 0) return;
    if (wasmModule._wasm_font_map_get_file_path) {
        const ptr = wasmModule._wasm_font_map_get_upload_ptr();
        const len = wasmModule._wasm_font_map_get_file_path(fileId, ptr, 256);
        if (len > 0) {
            const pathStr = new TextDecoder().decode(wasmModule.HEAPU8.subarray(ptr, ptr + len));
            fetchFontFileInWorker(pathStr);
        }
    }
}

let workerFetchingManifest = false;
function ensureWorkerFontManifest() {
    if (workerFontManifestLoaded || workerFetchingManifest || typeof fetch !== 'function') return;
    workerFetchingManifest = true;
    fetch('/Asset/font/fonts.json')
        .then(r => {
            if (!r.ok) throw new Error(`HTTP ${r.status}`);
            return r.text();
        })
        .then(txt => {
            if (!txt || workerFontManifestLoaded) return;
            if (loadFontManifestInWorker(txt)) {
                syncWorkerCompiledAssets();
            }
        })
        .catch((err) => {
            console.warn('[RenderWorker] Font manifest fetch warning:', err);
        })
        .finally(() => { workerFetchingManifest = false; });
}

function prepareTextureUpload(texId, flipY, premulAlpha) {
    if (wasmModule && wasmModule._wasm_render_prepare_upload) {
        wasmModule._wasm_render_prepare_upload(texId >>> 0, flipY ? 1 : 0, premulAlpha ? 1 : 0);
    } else if (wasmModule && wasmModule._wasm_render_bind_texture) {
        wasmModule._wasm_render_bind_texture(texId >>> 0);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, !!flipY);
        gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, !!premulAlpha);
    }
}

function ensureWorkerImageForItem(it, slot) {
    if (!it || !it.src || !gl || !wasmModule) return;
    const srcKey = it.src || it.id || '';
    const resId = it._resId ? (it._resId >>> 0) : computeWorkerResId(srcKey);
    const url = resolveWorkerMediaUrl(it.src);
    if (!url) return;

    const bindSlotRes = (sIdx, rId, texId) => {
        if (!texId) return;
        if (sIdx !== undefined && sIdx >= 0) {
            ensureSlotTexCap(sIdx);
            slotTexMap[sIdx] = texId;
            if (wasmModule._wasm_render_set_slot_texture) wasmModule._wasm_render_set_slot_texture(sIdx, texId);
        }
        if (rId && wasmModule._wasm_render_set_resource_texture) wasmModule._wasm_render_set_resource_texture(rId, texId);
    };

    if (workerImageTexByUrl.has(url)) {
        bindSlotRes(slot, resId, workerImageTexByUrl.get(url));
        return;
    }
    if (workerMissingResourceUrls.has(url)) {
        return;
    }
    if (workerImagePending.has(url)) {
        const list = workerImagePending.get(url);
        if (!list.some(w => w.slot === slot && w.resId === resId)) {
            list.push({ slot, resId });
        }
        return;
    }
    if (typeof createImageBitmap !== 'function') return;
    const resourceKind = (slot === -1) ? 'mask' : (it.type || 'image');
    // The waiter array is the request identity. Project replacement discards it;
    // an old completion must never bind into the new project's reused slots.
    const waiters = [{ slot, resId }];
    workerImagePending.set(url, waiters);
    resolveWorkerDiskOrFetchBlob(it.src, url)
        .then(blob => decodeWorkerBitmap(blob, true))
        .then(bmp => {
            if (workerImagePending.get(url) !== waiters ||
                !bmp || !gl || !wasmModule || !wasmModule._wasm_render_alloc_texture) {
                if (bmp && typeof bmp.close === 'function') bmp.close();
                return;
            }
            const texId = wasmModule._wasm_render_alloc_texture();
            if (texId) {
                prepareTextureUpload(texId, false, false);
                gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bmp);
                if (wasmModule._wasm_render_register_texture_dims && bmp.width && bmp.height) {
                    wasmModule._wasm_render_register_texture_dims(texId, bmp.width >>> 0, bmp.height >>> 0);
                }
                if (wasmModule._wasm_render_set_texture_opaque && /\.(jpe?g|jfif|bmp)(\?.*)?$/i.test(url)) {
                    wasmModule._wasm_render_set_texture_opaque(texId, 1);
                }
                workerImageTexByUrl.set(url, texId);
                for (let w = 0; w < waiters.length; w++) {
                    bindSlotRes(waiters[w].slot, waiters[w].resId, texId);
                }
                markWorkerDirty(true);
                requestWorkerVsync();
            }
            if (typeof bmp.close === 'function') bmp.close();
        })
        .catch((err) => {
            if (workerImagePending.get(url) !== waiters) return;
            workerMissingResourceUrls.add(url);
            const reason = err && err.message ? err.message : String(err);
            console.warn(`[ResourceSystem] Không tải được tài nguyên (${resourceKind}, file không tồn tại hoặc đã bị xóa): "${it.src}" -> ${url} (${reason})`);
            postWorkerMessage('RESOURCE_MISSING', { kind: resourceKind, src: it.src, url, reason });
        })
        .finally(() => {
            if (workerImagePending.get(url) === waiters) workerImagePending.delete(url);
        });
}

// 3. Render a single timeline frame inside Worker (blitToScreen=1 ONLY called from executePresentPass!)
function renderFrameInWorker(nowMs, width, height, sceneValid = 1, bgR = 0, bgG = 0, bgB = 0, bgA = 1, playing = workerClockPlaying, blitToScreen = 1) {
    if (!wasmReady || !wasmModule || !gl) return 0;
    const nextPlaying = !!playing;
    if (nextPlaying !== workerClockPlaying) {
        workerClockPlaying = nextPlaying;
        if (workerClockPlaying) {
            if (wasmModule._wasm_clock_play) wasmModule._wasm_clock_play();
        } else {
            if (wasmModule._wasm_clock_pause) wasmModule._wasm_clock_pause();
        }
    }

    const effNow = Number(nowMs) || 0;
    if (blitToScreen) {
        lastRenderedNowMs = effNow;
        if (offscreenCanvas.width !== width || offscreenCanvas.height !== height) {
            offscreenCanvas.width = width;
            offscreenCanvas.height = height;
            sceneValid = 0;
        }
    }

    const currentTick = ++frameTick;
    const fn = wasmModule._wasm_render_timeline_frame;
    if (!fn) return 0;

    return fn(
        effNow,
        width >>> 0,
        height >>> 0,
        currentTick >>> 0,
        sceneValid ? 1 : 0,
        Number(bgR),
        Number(bgG),
        Number(bgB),
        Number(bgA),
        blitToScreen ? 1 : 0
    ) >>> 0;
}

// Draw Worker-Owned Selection Outlines directly onto fbo=0 before swap (Zero Main-Thread GL calls!)
function drawWorkerSelectionOverlay() {
    if (!wasmReady || !wasmModule || workerSelection.indices.length === 0) return;
    const getPtr = wasmModule._wasm_selection_get_input_indices_ptr;
    const computeFn = wasmModule._wasm_selection_compute_outlines;
    const renderFn = wasmModule._wasm_render_selection_overlay;
    if (!getPtr || !computeFn || !renderFn) return;
    const ptr = getPtr();
    if (!ptr) return;
    const u32 = wasmModule.HEAPU32;
    const count = Math.min(workerSelection.indices.length, 256);
    const base = ptr >> 2;
    for (let i = 0; i < count; ++i) {
        u32[base + i] = workerSelection.indices[i] >>> 0;
    }
    computeFn(count >>> 0);
    renderFn(workerSelection.stageW, workerSelection.stageH, 0.0, 0.0, workerSelection.lineThick);
}

// 4. Unified Zero-Allocation C++ Telemetry Snapshot (includes real GPU ms, Present FPS, FrameJit Arm/Tier!)
function publishTelemetry(drawnCount, seq = 0, nowMs = lastRenderedNowMs) {
    const f64 = wasmModule.HEAPF64;
    const f32 = wasmModule.HEAPF32;
    const u32 = wasmModule.HEAPU32;
    const p8 = telemetryBase64;
    const p4 = telemetryBase32;

    const seqU = (seq | 0) >>> 0;
    if (seqU > lastPublishedSeq) lastPublishedSeq = seqU;

    const snap = workerTelemSnap;
    snap.fps               = f64[p8 + telemetryIndex.fps];
    snap.frameTimeMs       = f64[p8 + telemetryIndex.frameTimeMs];
    snap.cpuTimeMs         = f64[p8 + telemetryIndex.cpuTimeMs];
    snap.nowMs             = nowMs;
    snap.hashLow           = u32[p4 + telemetryIndex.currentHashLo] >>> 0;
    snap.hashHigh          = u32[p4 + telemetryIndex.currentHashHi] >>> 0;
    snap.frameIndex        = u32[p4 + telemetryIndex.frameIndex] >>> 0;
    snap.mode              = u32[p4 + telemetryIndex.renderMode] >>> 0;
    snap.dirtyN            = u32[p4 + telemetryIndex.dirtyN] >>> 0;
    snap.activeFxCount     = u32[p4 + telemetryIndex.activeFxCount] >>> 0;
    snap.activeLayers      = u32[p4 + telemetryIndex.activeLayersCount] >>> 0;
    snap.baseW             = u32[p4 + telemetryIndex.baseW] >>> 0;
    snap.baseH             = u32[p4 + telemetryIndex.baseH] >>> 0;
    snap.ttHits            = u32[p4 + telemetryIndex.ttHits] >>> 0;
    snap.ttMisses          = u32[p4 + telemetryIndex.ttMisses] >>> 0;
    snap.zobristBreakers   = u32[p4 + telemetryIndex.zobristBreakers] >>> 0;
    snap.dirtyAreaPx       = u32[p4 + telemetryIndex.dirtyAreaPx] >>> 0;
    snap.fullCount         = u32[p4 + telemetryIndex.fullCount] >>> 0;
    snap.dirtyCount        = u32[p4 + telemetryIndex.dirtyCount] >>> 0;
    snap.noneCount         = u32[p4 + telemetryIndex.noneCount] >>> 0;
    // Smart Reflex VSync & Continuous Frame JIT Hardware Fields (Telemetry offsets [40..47])
    snap.gpuTimeMs         = f32[p4 + telemetryIndex.gpuTimeMs];
    snap.presentFps        = f32[p4 + telemetryIndex.presentFps];
    snap.lateLatchMs       = f32[p4 + telemetryIndex.lateLatchMs];
    snap.vsyncPeriodMs     = f32[p4 + telemetryIndex.vsyncPeriodMs];
    snap.jitActiveArm      = u32[p4 + telemetryIndex.jitActiveArm] >>> 0;
    snap.jitTierState      = u32[p4 + telemetryIndex.jitTierState] >>> 0;
    snap.jitArmSwitches    = u32[p4 + telemetryIndex.jitArmSwitches] >>> 0;
    snap.gpuInFlight       = u32[p4 + telemetryIndex.gpuInFlight] >>> 0;
    snap.nonRafRenders     = workerNonRafRenders >>> 0;
    snap.backpressureSkips = workerBackpressureSkips >>> 0;
    snap.drawnCount        = drawnCount >>> 0;
    snap.seq               = lastPublishedSeq;

    if (consumer) {
        consumer.writeTelemetry(snap);
    }
    return snap;
}

function setWorkerPlayingState(playing) {
    const nextPlaying = !!playing;
    if (nextPlaying !== workerClockPlaying) {
        workerClockPlaying = nextPlaying;
        if (wasmModule) {
            if (workerClockPlaying) {
                if (wasmModule._wasm_clock_play) wasmModule._wasm_clock_play();
            } else {
                if (wasmModule._wasm_clock_pause) wasmModule._wasm_clock_pause();
            }
        }
    }
}

// 5. UNIFIED SINGLE-SURFACE EVENT-DRIVEN RENDER STEP + ZERO-COPY IMAGEBITMAP HANDOFF
function executeWorkerStep() {
    workerStepScheduled = false;
    if (!wasmReady || !gl || !offscreenCanvas) return;

    // Drain any legacy anchor mailbox updates (play/pause & sticky invalidation)
    if (consumer) {
        const anc = consumer.pollPlaybackAnchor();
        if (anc) {
            setWorkerPlayingState(anc.playing);
            if (anc.invalidated) workerForceInvalidate = true;
        }
    }

    let cmd = null;
    if (consumer) {
        cmd = consumer.pollLatestRenderCommand();
    } else if (msgPendingCmd) {
        cmd = msgPendingCmd;
        msgPendingCmd = null;
    }

    const fromRequest = !!(cmd && (cmd.seq >>> 0) > 0);
    const hasWork = !!cmd || workerSceneDirty || workerSelectionDirty || pendingResizeW > 0 || pendingResizeH > 0;
    if (!hasWork) {
        if (consumer && consumer.armSleepAndCheck()) {
            scheduleWorkerStep();
        }
        return;
    }

    const targetMs = cmd ? cmd.nowMs : lastRenderedNowMs;
    const w = pendingResizeW || (cmd && cmd.width > 0 ? cmd.width : (offscreenCanvas.width || 1920));
    const h = pendingResizeH || (cmd && cmd.height > 0 ? cmd.height : (offscreenCanvas.height || 1080));
    const sceneValid = (workerForceInvalidate || (cmd && cmd.sceneValid === 0)) ? 0 : 1;
    const bgR = cmd ? cmd.bgR : 0;
    const bgG = cmd ? cmd.bgG : 0;
    const bgB = cmd ? cmd.bgB : 0;
    const bgA = cmd ? cmd.bgA : 1;
    const playing = cmd ? !!cmd.isPlaying : workerClockPlaying;
    const isInteractive = cmd ? !!cmd.isInteractive : (!playing && workerSelectionDirty);
    const ackSeq = (cmd && (cmd.seq >>> 0) > 0) ? (cmd.seq >>> 0) : lastPublishedSeq;

    pendingResizeW = 0;
    pendingResizeH = 0;
    workerSceneDirty = false;
    workerForceInvalidate = false;
    workerSelectionDirty = false;

    // 1. Poll real hardware EXT_disjoint_timer_query_webgl2 GPU timings & drive FrameJit (0ns CPU stall).
    //    Main Thread's 1..2 in-flight token window governs backpressure cleanly without dropping frames here.
    if (wasmModule._wasm_render_vsync_begin) {
        wasmModule._wasm_render_vsync_begin(performance.now(), isInteractive ? 1 : 0);
    }

    // 2. Non-blocking Tier-1 Lookahead Shader Pre-Compile (1.5s horizon, KHR_parallel_shader_compile)
    if (wasmModule._wasm_render_jit_step_lookahead) {
        wasmModule._wasm_render_jit_step_lookahead(targetMs, 1500.0);
    }

    // 3. Render frame into standalone offscreenCanvas back buffer + optional selection outlines
    const drawn = renderFrameInWorker(targetMs, w, h, sceneValid, bgR, bgG, bgB, bgA, playing, 1);
    if (workerSelection.indices.length > 0) {
        drawWorkerSelectionOverlay();
    }
    const snap = publishTelemetry(drawn, ackSeq, targetMs);

    // 4. Zero-Copy GPU SharedImage + Hardware SyncToken Handoff (~0.036 ms @ 1080p)
    const bitmap = (offscreenCanvas.width > 0 && offscreenCanvas.height > 0)
        ? offscreenCanvas.transferToImageBitmap()
        : null;
    const payload = {
        type: 'FRAME_BITMAP',
        seq: lastPublishedSeq,
        nowMs: targetMs,
        width: w,
        height: h,
        drawn,
        fromRequest,
        bitmap,
        telemetry: consumer ? null : snap
    };
    if (bitmap) {
        self.postMessage(payload, [bitmap]);
    } else {
        self.postMessage(payload);
    }

    // 5. Continue immediately ONLY if new work arrived during render; otherwise Futex-sleep at 0% CPU!
    const hasMore = workerSceneDirty ||
                    workerSelectionDirty ||
                    pendingResizeW > 0 ||
                    pendingResizeH > 0 ||
                    msgPendingCmd !== null ||
                    (consumer ? consumer.hasPendingWork() : false);
    if (hasMore) {
        scheduleWorkerStep();
    } else if (consumer && consumer.armSleepAndCheck()) {
        scheduleWorkerStep();
    }
}

// 6. Path Rasterizer & Compiled Asset Sync
function rasterizeWorkerPath(it, slot) {
    const d = it.d || it.path || (it.style && (it.style.d || it.style.path)) || '';
    if (!d) return null;
    const style = it.style || it.css || {};
    const overrides = it._nativeOverrides || {};
    const fill = overrides.fill || overrides.color || style.fill || style.color || it.fill || it.color || '#ffffff';
    const fillRule = (overrides['fill-rule'] || overrides.fillRule || style['fill-rule'] || style.fillRule || it['fill-rule'] || it.fillRule || 'nonzero');
    const stroke = overrides.stroke || overrides['stroke-color'] || overrides.strokeColor || style.stroke || it.stroke || 'none';
    const strokeWidth = parseFloat(overrides['stroke-width'] || overrides.strokeWidth || style['stroke-width'] || style.strokeWidth || it['stroke-width'] || it.strokeWidth || 0) || 0;
    const lineCap = overrides['stroke-linecap'] || overrides.strokeLinecap || style['stroke-linecap'] || style.strokeLinecap || it['stroke-linecap'] || it.strokeLinecap || 'butt';
    const lineJoin = overrides['stroke-linejoin'] || overrides.strokeLinejoin || style['stroke-linejoin'] || style.strokeLinejoin || it['stroke-linejoin'] || it.strokeLinejoin || 'miter';
    const viewBox = it.viewBox || (style && style.viewBox) || '';

    let x0 = 0, y0 = 0, w = 512, h = 512;
    let targetW = 0, targetH = 0;
    let hasBounds = false;
    if (wasmModule && wasmModule._wasm_pos_get_path_params_ptr && slot !== undefined) {
        const ptr = wasmModule._wasm_pos_get_path_params_ptr();
        const slotOffset = ptr + (slot >>> 0) * 112;
        if (ptr && slotOffset + 112 <= wasmModule.HEAPU8.buffer.byteLength) {
            const regF32 = new Float32Array(wasmModule.HEAPU8.buffer, slotOffset + 16, 24);
            targetW = Math.max(0, regF32[2] - regF32[0]);
            targetH = Math.max(0, regF32[3] - regF32[1]);
            if (regF32[21] > regF32[19] && regF32[22] > regF32[20]) {
                x0 = regF32[19]; y0 = regF32[20];
                w = regF32[21] - regF32[19];
                h = regF32[22] - regF32[20];
                hasBounds = true;
            }
        }
    }
    if (!hasBounds && viewBox) {
        const parts = String(viewBox).trim().split(/[\s,]+/).map(Number);
        if (parts.length >= 4 && parts[2] > 0 && parts[3] > 0) {
            [x0, y0, w, h] = parts;
            hasBounds = true;
        }
    }
    if (!(targetW > 1)) targetW = Math.max(w, 1);
    if (!(targetH > 1)) targetH = Math.max(h, 1);
    const longest = Math.max(targetW, targetH);
    const resScale = Math.min(1024, Math.max(512, Math.ceil(longest))) / longest;
    const cw = Math.max(4, Math.min(1024, Math.round(targetW * resScale)));
    const ch = Math.max(4, Math.min(1024, Math.round(targetH * resScale)));

    if (typeof OffscreenCanvas === 'undefined') return null;
    const cv = new OffscreenCanvas(cw, ch);
    const ctx = cv.getContext('2d');
    if (!ctx) return null;

    if (typeof Path2D !== 'undefined') {
        const pathObj = new Path2D(d);
        const hasStroke = !!(stroke && stroke !== 'none' && strokeWidth > 0);
        ctx.save();
        if (hasBounds) {
            const rawScale = Math.min(cw / Math.max(w, 1), ch / Math.max(h, 1));
            const pad = hasStroke ? Math.min(Math.min(cw, ch) * 0.25, Math.ceil(strokeWidth * 0.5 * rawScale + 2)) : 2;
            const scale = Math.min((cw - pad * 2) / Math.max(w, 1), (ch - pad * 2) / Math.max(h, 1));
            const tx = (cw - w * scale) * 0.5 - x0 * scale;
            const ty = (ch - h * scale) * 0.5 - y0 * scale;
            ctx.translate(tx, ty);
            ctx.scale(scale, scale);
        }
        if (fill && fill !== 'none') {
            ctx.fillStyle = hasStroke ? fill : '#ffffff';
            ctx.fill(pathObj, fillRule);
        }
        if (hasStroke) {
            ctx.strokeStyle = stroke;
            ctx.lineWidth = strokeWidth;
            ctx.lineCap = lineCap;
            ctx.lineJoin = lineJoin;
            ctx.stroke(pathObj);
        }
        ctx.restore();
    }
    return cv;
}

function syncWorkerCompiledAssets() {
    if (!wasmModule || !gl) return;
    const getOutPtr = wasmModule._wasm_manager_get_compiled_items_json_ptr;
    const getOutLen = wasmModule._wasm_manager_get_compiled_items_json_length;
    if (!getOutPtr || !getOutLen) return;
    const outPtr = getOutPtr();
    const outLen = getOutLen();
    if (!outPtr || outLen === 0) return;

    try {
        const jsonStr = new TextDecoder().decode(wasmModule.HEAPU8.subarray(outPtr, outPtr + outLen));
        const items = JSON.parse(jsonStr);
        if (!Array.isArray(items)) return;

        const nearItems = [];
        const laterItems = [];
        const focusMs = lastRenderedNowMs || 0;
        for (let i = 0; i < items.length; ++i) {
            const it = items[i];
            if (!it) continue;
            const slot = it._nativeSlot !== undefined ? it._nativeSlot : i;
            const st = (typeof it.start === 'number') ? it.start : 0;
            const en = (typeof it.end === 'number') ? it.end : st;
            const isNear = (st <= focusMs + 5000 && (en === 0 || en >= focusMs));
            (isNear ? nearItems : laterItems).push({ it, slot });
        }
        const ordered = nearItems.concat(laterItems);
        for (let k = 0; k < ordered.length; ++k) {
            const { it, slot } = ordered[k];
            if (it.type === 'text') {
                ensureWorkerFontForItem(it);
                if (Array.isArray(it.spans)) {
                    for (let r = 0; r < it.spans.length; ++r) {
                        if (it.spans[r] && (it.spans[r].fontFamily || it.spans[r]['font-family'])) {
                            ensureWorkerFontForItem(it.spans[r]);
                        }
                    }
                }
            } else if (it.type === 'image') {
                ensureWorkerImageForItem(it, slot);
            } else if (it.type === 'path') {
                const pathCanvas = rasterizeWorkerPath(it, slot);
                if (pathCanvas) {
                    ensureSlotTexCap(slot);
                    let texId = slotTexMap[slot];
                    if (!texId && wasmModule._wasm_render_alloc_texture) {
                        texId = wasmModule._wasm_render_alloc_texture();
                        slotTexMap[slot] = texId;
                    }
                    if (texId) {
                        prepareTextureUpload(texId, true, true);
                        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, pathCanvas);
                        if (wasmModule._wasm_render_set_slot_texture) {
                            wasmModule._wasm_render_set_slot_texture(slot, texId);
                        }
                    }
                }
            }
        }
        // SSOT C++ CSS mask-image: url(...) texture preloading (0 JS CSS parsing!)
        if (wasmModule._wasm_pos_get_mask_url_count &&
            wasmModule._wasm_pos_get_mask_url_res_id &&
            wasmModule._wasm_pos_get_mask_url_ptr) {
            const maskUrlCount = wasmModule._wasm_pos_get_mask_url_count() >>> 0;
            if (maskUrlCount > 0) {
                const heap = wasmModule.HEAPU8;
                const decoder = new TextDecoder();
                for (let mi = 0; mi < maskUrlCount; ++mi) {
                    const ptr = wasmModule._wasm_pos_get_mask_url_ptr(mi >>> 0) >>> 0;
                    const resId = wasmModule._wasm_pos_get_mask_url_res_id(mi >>> 0) >>> 0;
                    if (!ptr || !resId) continue;
                    let end = ptr;
                    while (end < heap.length && heap[end] !== 0) ++end;
                    if (end > ptr) {
                        const maskSrc = decoder.decode(heap.subarray(ptr, end));
                        ensureWorkerImageForItem({ src: maskSrc, _resId: resId }, -1);
                    }
                }
            }
        }
    } catch (e) {
        console.warn('[RenderWorker] syncWorkerCompiledAssets error:', e);
    }
}

// 7. Message Dispatcher (Standalone OffscreenCanvas + Zero-Copy transferToImageBitmap Pipeline)
self.onmessage = async function (e) {
    const data = e.data;
    if (!data || !data.type) return;

    switch (data.type) {
        case 'INIT': {
            if (typeof data.workspaceRoot === 'string' && data.workspaceRoot) {
                workerWorkspaceRoot = data.workspaceRoot.replace(/\\/g, '/').replace(/\/+$/, '');
            }
            initCanvas(data.width || 1920, data.height || 1080);
            if (data.sab) {
                if (typeof SharedChannel === 'undefined' && typeof importScripts === 'function') {
                    try {
                        importScripts(`shared-channel.js?v=${WORKER_CACHE_VER}`);
                    } catch (e1) {
                        try {
                            importScripts(`../js/shared-channel.js?v=${WORKER_CACHE_VER}`);
                        } catch (e2) {
                            console.warn('[RenderWorker] SharedChannel importScripts failed; falling back to MessageTransport:', e2);
                        }
                    }
                }
                if (typeof SharedChannel !== 'undefined' && SharedChannel.SharedChannelConsumer) {
                    consumer = new SharedChannel.SharedChannelConsumer(data.sab);
                }
            }
            await initWasmInWorker(data.wasmBinary || null, data.fontManifest || null);
            break;
        }
        case 'WAKE': {
            scheduleWorkerStep();
            break;
        }
        case 'RESIZE': {
            if (data.width > 0 && data.height > 0) {
                pendingResizeW = data.width | 0;
                pendingResizeH = data.height | 0;
                markWorkerDirty(true);
                scheduleWorkerStep();
            }
            break;
        }
        case 'SET_PLAYBACK_STATE':
        case 'SET_PLAYBACK_ANCHOR': {
            setWorkerPlayingState(!!data.playing);
            if (data.invalidate) {
                workerForceInvalidate = true;
            }
            break;
        }
        case 'RENDER_FRAME': {
            const stickyZero = (msgPendingCmd && msgPendingCmd.sceneValid === 0) ? 0 : (data.sceneValid !== undefined ? (data.sceneValid ? 1 : 0) : 1);
            msgPendingCmd = {
                nowMs: Number(data.nowMs) || 0,
                width: (data.width | 0) || (offscreenCanvas ? offscreenCanvas.width : 1920),
                height: (data.height | 0) || (offscreenCanvas ? offscreenCanvas.height : 1080),
                sceneValid: stickyZero,
                bgR: Number(data.bgR) || 0,
                bgG: Number(data.bgG) || 0,
                bgB: Number(data.bgB) || 0,
                bgA: data.bgA !== undefined ? Number(data.bgA) : 1,
                isPlaying: !!data.isPlaying,
                isInteractive: !!data.isInteractive,
                seq: (data.seq | 0) >>> 0
            };
            scheduleWorkerStep();
            break;
        }
        case 'SET_SELECTION': {
            workerSelection.indices   = Array.isArray(data.indices) ? data.indices : [];
            workerSelection.stageW    = Number(data.stageW) || 1920;
            workerSelection.stageH    = Number(data.stageH) || 1080;
            workerSelection.lineThick = Number(data.lineThick) || 2.0;
            workerSelectionDirty = true;
            scheduleWorkerStep();
            break;
        }
        case 'UPDATE_VIDEO_BITMAP': {
            const { slot, resId, bitmap } = data;
            if (gl && bitmap) {
                ensureSlotTexCap(slot);
                let texId = slotTexMap[slot];
                if (!texId && wasmModule && wasmModule._wasm_render_alloc_texture) {
                    texId = wasmModule._wasm_render_alloc_texture();
                    slotTexMap[slot] = texId;
                    if (wasmModule._wasm_render_set_slot_texture) {
                        wasmModule._wasm_render_set_slot_texture(slot, texId);
                    }
                    if (resId && wasmModule._wasm_render_set_resource_texture) {
                        wasmModule._wasm_render_set_resource_texture(resId, texId);
                    }
                }
                if (texId) {
                    prepareTextureUpload(texId, false, true);
                    const prev = workerVideoDims.get(texId);
                    const bw = bitmap.width >>> 0;
                    const bh = bitmap.height >>> 0;
                    if (!prev || prev.w !== bw || prev.h !== bh) {
                        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);
                        workerVideoDims.set(texId, { w: bw, h: bh });
                        if (wasmModule && wasmModule._wasm_render_register_texture_dims && bw && bh) {
                            wasmModule._wasm_render_register_texture_dims(texId, bw, bh);
                        }
                        if (wasmModule && wasmModule._wasm_render_set_texture_opaque) {
                            wasmModule._wasm_render_set_texture_opaque(texId, 1);
                        }
                    } else {
                        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);
                    }
                    if (wasmModule && wasmModule._wasm_render_notify_slot_media_updated) {
                        wasmModule._wasm_render_notify_slot_media_updated(slot >>> 0);
                    }
                    markWorkerDirty(false);
                    requestWorkerVsync();
                }
                if (typeof bitmap.close === 'function') {
                    bitmap.close();
                }
            }
            break;
        }
        case 'START_PLAYBACK': {
            setWorkerPlayingState(true);
            markWorkerDirty(false);
            scheduleWorkerStep();
            break;
        }
        case 'STOP_PLAYBACK': {
            setWorkerPlayingState(false);
            markWorkerDirty(false);
            scheduleWorkerStep();
            break;
        }
        case 'REGISTER_FX_GLSL': {
            if (wasmModule && data.canonicalName && data.glslText && wasmModule._wasm_fx_register_glsl) {
                const srcBytes = _workerUtf8Encoder.encode(data.glslText);
                const nameBytes = _workerUtf8Encoder.encode(data.canonicalName);
                const cap = wasmModule._wasm_fx_get_shader_scratch_cap ? wasmModule._wasm_fx_get_shader_scratch_cap() : 262144;
                const scratchPtr = wasmModule._wasm_fx_get_shader_scratch_ptr ? wasmModule._wasm_fx_get_shader_scratch_ptr() : 0;
                if (scratchPtr && srcBytes.length + 1 + nameBytes.length + 1 <= cap) {
                    wasmModule.HEAPU8.set(srcBytes, scratchPtr);
                    wasmModule.HEAPU8[scratchPtr + srcBytes.length] = 0;
                    const namePtr = scratchPtr + srcBytes.length + 1;
                    wasmModule.HEAPU8.set(nameBytes, namePtr);
                    wasmModule.HEAPU8[namePtr + nameBytes.length] = 0;

                    const fnv1aCanon = (raw) => {
                        let s = String(raw || '').replace(/\\/g, '/');
                        const sl = s.lastIndexOf('/');
                        if (sl >= 0) s = s.slice(sl + 1);
                        s = s.replace(/^_+/, '');
                        if (/\.shader\.glsl$/i.test(s)) s = s.slice(0, -12);
                        else if (/\.glsl$/i.test(s)) s = s.slice(0, -5);
                        s = s.toLowerCase().replace(/[- ]/g, '_');
                        let h = 2166136261 >>> 0;
                        for (let i = 0; i < s.length; i++) {
                            h ^= s.charCodeAt(i) & 0xFF;
                            h = Math.imul(h, 16777619) >>> 0;
                        }
                        return h >>> 0;
                    };

                    let defCount = 0;
                    const defs = data.defaultsList;
                    if (Array.isArray(defs) && defs.length > 0 && wasmModule._wasm_fx_get_defaults_scratch_ptr) {
                        const maxDefs = wasmModule._wasm_fx_get_defaults_scratch_cap ? wasmModule._wasm_fx_get_defaults_scratch_cap() : 128;
                        const defPtr = wasmModule._wasm_fx_get_defaults_scratch_ptr();
                        const dv = new DataView(wasmModule.HEAPU8.buffer);
                        for (let i = 0; i < defs.length && defCount < maxDefs; i++) {
                            const entry = defs[i];
                            if (!Array.isArray(entry) || entry.length < 2) continue;
                            const vals = Array.isArray(entry[1]) ? entry[1] : [Number(entry[1]) || 0];
                            const comps = Math.min(4, Math.max(1, vals.length));
                            const base = defPtr + defCount * 24;
                            dv.setUint32(base, fnv1aCanon(entry[0]), true);
                            dv.setUint8(base + 4, comps);
                            dv.setUint8(base + 5, 0); dv.setUint8(base + 6, 0); dv.setUint8(base + 7, 0);
                            for (let c = 0; c < 4; c++) {
                                dv.setFloat32(base + 8 + c * 4, c < comps ? (Number(vals[c]) || 0) : 0, true);
                            }
                            defCount++;
                        }
                    }

                    const aliasHash = data.aliasName ? fnv1aCanon(data.aliasName) : 0;
                    const prevMissing = wasmModule._wasm_fx_get_missing_count ? (wasmModule._wasm_fx_get_missing_count() >>> 0) : 0;
                    const sid = wasmModule._wasm_fx_register_glsl(namePtr, aliasHash >>> 0, srcBytes.length >>> 0, defCount >>> 0) >>> 0;
                    if (sid > 0 && prevMissing > 0) reloadWorkerProjectAfterFxReg();
                }
            }
            break;
        }
        case 'REGISTER_FX_ZIP': {
            if (wasmModule && data.bytes && wasmModule._wasm_fx_alloc_zip_buf && wasmModule._wasm_fx_register_zip) {
                const u8 = (data.bytes instanceof Uint8Array) ? data.bytes : new Uint8Array(data.bytes);
                if (u8.length >= 22) {
                    const ptr = wasmModule._wasm_fx_alloc_zip_buf(u8.length >>> 0) >>> 0;
                    if (ptr) {
                        wasmModule.HEAPU8.set(u8, ptr);
                        let aliasHash = 0;
                        if (data.aliasName) {
                            let s = String(data.aliasName).replace(/\\/g, '/');
                            const sl = s.lastIndexOf('/');
                            if (sl >= 0) s = s.slice(sl + 1);
                            s = s.replace(/^_+/, '').replace(/\.zip$/i, '').toLowerCase().replace(/[- ]/g, '_');
                            let h = 2166136261 >>> 0;
                            for (let i = 0; i < s.length; i++) {
                                h ^= s.charCodeAt(i) & 0xFF;
                                h = Math.imul(h, 16777619) >>> 0;
                            }
                            aliasHash = h >>> 0;
                        }
                        const prevMissing = wasmModule._wasm_fx_get_missing_count ? (wasmModule._wasm_fx_get_missing_count() >>> 0) : 0;
                        const sid = wasmModule._wasm_fx_register_zip(u8.length >>> 0, aliasHash >>> 0) >>> 0;
                        if (sid > 0 && prevMissing > 0) reloadWorkerProjectAfterFxReg();
                    }
                }
            }
            break;
        }
        case 'LOAD_FONT_MANIFEST': {
            if (data.jsonText) {
                loadFontManifestInWorker(data.jsonText);
                syncWorkerCompiledAssets();
                markWorkerDirty(true);
                requestWorkerVsync();
            }
            break;
        }
        case 'REGISTER_FONT_FILE': {
            if (data.path && data.bytes) {
                const bytes = (data.bytes instanceof Uint8Array) ? data.bytes : new Uint8Array(data.bytes);
                registerFontFileInWorker(data.path, bytes);
            }
            break;
        }
        case 'SYNC_ASSET_URLS': {
            absorbWorkerAssetContext(data.baseUrl, data.rootPath, data.assetMap, data.assetFiles, data.workspaceRoot);
            if (lastWorkerProject) {
                syncWorkerCompiledAssets();
                markWorkerDirty(true);
                requestWorkerVsync();
            }
            break;
        }
        case 'SET_PROJECT_JSON': {
            absorbWorkerAssetContext(data.baseUrl, data.rootPath, data.assetMap, data.assetFiles, data.workspaceRoot);
            if (wasmModule && data.jsonString) {
                const bytes = _workerUtf8Encoder.encode(data.jsonString);
                const getPtr = wasmModule._wasm_manager_get_project_json_ptr;
                const loadFn = wasmModule._wasm_manager_load_project_json;
                const getCap = wasmModule._wasm_manager_get_project_json_capacity;
                const cap = getCap ? getCap() : 1048576;
                const bufPtr = getPtr ? getPtr() : 0;
                if (bufPtr && loadFn && bytes.length <= cap) {
                    workerImagePending.clear();
                    lastWorkerProject = { bytes, stageW: data.stageW || 1920, stageH: data.stageH || 1080 };
                    wasmModule.HEAPU8.set(bytes, bufPtr);
                    loadFn(bytes.length, lastWorkerProject.stageW, lastWorkerProject.stageH);
                    applyWorkerMusicScript();
                    syncWorkerCompiledAssets();
                    markWorkerDirty(true);
                    requestWorkerVsync();
                    postWorkerMessage('PROJECT_UPDATED', { length: bytes.length });
                }
            }
            break;
        }
        case 'SET_MUSIC_SCRIPT': {
            const count = (data.sampleCount >>> 0);
            if (data.levels && data.hits && count > 0 && data.hopSec > 0) {
                const lvl = (data.levels instanceof Float32Array) ? data.levels : new Float32Array(data.levels);
                const hit = (data.hits instanceof Uint16Array) ? data.hits : new Uint16Array(data.hits);
                lastWorkerMusicScript = {
                    levels: lvl,
                    hits: hit,
                    sampleCount: Math.min(count, lvl.length, hit.length) >>> 0,
                    hopSec: Number(data.hopSec),
                    durationMs: Number(data.durationMs) || 0
                };
                if (applyWorkerMusicScript()) {
                    markWorkerDirty(true);
                    requestWorkerVsync();
                }
            }
            break;
        }
        case 'EXPORT_FRAME_BITMAP': {
            // Dedicated Offscreen FBO Export: NEVER touches live preview fbo=0 or transferToImageBitmap()!
            const w = (data.width | 0) || (offscreenCanvas ? offscreenCanvas.width : 1920);
            const h = (data.height | 0) || (offscreenCanvas ? offscreenCanvas.height : 1080);
            let bmp = null;
            let drawn = 0;
            if (wasmReady && wasmModule && gl && wasmModule._wasm_render_read_scene_rgba && wasmModule._malloc) {
                drawn = renderFrameInWorker(data.nowMs || 0, w, h, 0, 0, 0, 0, 1, false, 0);
                const ptr = ensureExportScratch((w * h * 4) >>> 0);
                if (ptr && wasmModule._wasm_render_read_scene_rgba(ptr, w >>> 0, h >>> 0)) {
                    bmp = await copyRgbaScratchToImageBitmap(ptr, w, h);
                }
            }
            if (bmp) {
                self.postMessage({ type: 'EXPORT_BITMAP_READY', frameIdx: data.frameIdx, drawn, bitmap: bmp }, [bmp]);
            } else {
                postWorkerMessage('EXPORT_BITMAP_READY', { frameIdx: data.frameIdx, drawn, bitmap: null });
            }
            break;
        }
        case 'RENDER_EFFECT_PREVIEW': {
            // Anonymous C++ Video Effect Preview on isolated s_groupRtPool FBOs (0 disturbance of live scene!)
            const w = (data.width | 0) || 160;
            const h = (data.height | 0) || 160;
            let bmp = null;
            let ok = 0;
            if (wasmReady && wasmModule && gl &&
                wasmModule._wasm_render_effect_preview &&
                wasmModule._wasm_fx_get_shader_scratch_ptr &&
                data.effectId) {
                const srcTexId = await ensurePreviewSourceTexture(data.srcUrl || 'Asset/image/hoannaoh.png', w, h);
                const idBytes = _workerUtf8Encoder.encode(String(data.effectId));
                const idPtr = wasmModule._wasm_fx_get_shader_scratch_ptr();
                const idCap = wasmModule._wasm_fx_get_shader_scratch_cap ? wasmModule._wasm_fx_get_shader_scratch_cap() : 262144;
                const rgbaPtr = ensureExportScratch((w * h * 4) >>> 0);
                if (srcTexId && idPtr && idBytes.length + 1 <= idCap && rgbaPtr) {
                    wasmModule.HEAPU8.set(idBytes, idPtr);
                    wasmModule.HEAPU8[idPtr + idBytes.length] = 0;
                    ok = wasmModule._wasm_render_effect_preview(
                        idPtr,
                        srcTexId >>> 0,
                        w >>> 0,
                        h >>> 0,
                        Number(data.nowMs) || 0,
                        Number(data.durMs) || 1000,
                        -1.0,
                        -1,
                        rgbaPtr
                    ) >>> 0;
                    if (ok === 1) {
                        bmp = await copyRgbaScratchToImageBitmap(rgbaPtr, w, h);
                    }
                }
            }
            if (bmp) {
                self.postMessage({ type: 'EXPORT_BITMAP_READY', frameIdx: data.frameIdx, drawn: ok, bitmap: bmp }, [bmp]);
            } else {
                postWorkerMessage('EXPORT_BITMAP_READY', { frameIdx: data.frameIdx, drawn: ok, bitmap: null });
            }
            break;
        }
        case 'RESET_PROJECT': {
            lastWorkerProject = null;
            lastWorkerMusicScript = null;
            msgPendingCmd = null;
            workerClockPlaying = false;
            workerSceneDirty = false;
            workerForceInvalidate = false;
            workerSelectionDirty = false;
            workerSelection.indices = [];
            workerVideoDims.clear();
            slotTexMap.fill(0);
            workerAssetUrlMap.clear();
            workerAssetFileMap.clear();
            workerImagePending.clear();
            workerMissingResourceUrls.clear();
            workerProjectBaseUrl = '';
            workerProjectRootPath = '';
            if (wasmModule && wasmModule._wasm_clock_pause) {
                wasmModule._wasm_clock_pause();
            }
            if (wasmModule && wasmModule._wasm_render_reset_project_state) {
                wasmModule._wasm_render_reset_project_state();
            }
            break;
        }
        default:
            break;
    }
};
