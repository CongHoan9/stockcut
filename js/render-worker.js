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

const WORKER_CACHE_VER = (() => {
    const search = (typeof self !== 'undefined' && self.location && typeof self.location.search === 'string') ? self.location.search : '';
    const m = search.match(/[?&]v=([^&]+)/);
    return m ? m[1] : '20261216_v1';
})();
const WORKER_ARCH = (() => {
    const search = (typeof self !== 'undefined' && self.location && typeof self.location.search === 'string') ? self.location.search : '';
    const m = search.match(/[?&]arch=(desktop|mobile)/i);
    return m ? m[1].toLowerCase() : '';
})();
const WORKER_RUNTIME_JS = WORKER_ARCH ? `stockcut_${WORKER_ARCH}.js` : 'stockcut_runtime.js';

function resolveWorkerScriptUrl(filename) {
    const pathname = (typeof self !== 'undefined' && self.location && self.location.pathname) ? self.location.pathname : '';
    const prefix = /\/js\/[^/]+$/i.test(pathname) ? '' : 'js/';
    return `${prefix}${filename}?v=${WORKER_CACHE_VER}`;
}

// Single batched parallel importScripts() at worker boot (eliminates 4 serial RTTs inside INIT!)
if (typeof self !== 'undefined' && typeof importScripts === 'function') {
    const toImport = [];
    if (typeof self.StockcutAbi === 'undefined') toImport.push(resolveWorkerScriptUrl('native-abi.js'));
    if (typeof self.EngineKernel === 'undefined') toImport.push(resolveWorkerScriptUrl('engine-kernel.js'));
    if (typeof self.SharedChannel === 'undefined') toImport.push(resolveWorkerScriptUrl('shared-channel.js'));
    if (typeof self.createStockcutModule !== 'function') toImport.push(resolveWorkerScriptUrl(WORKER_RUNTIME_JS));
    if (toImport.length > 0) {
        importScripts.apply(self, toImport);
    }
}

let gl = null;
let offscreenCanvas = null;
let wasmModule = null;
let wasmReady = false;
let workerAbi = null;
let workerKernel = null;
let telemetryIndex = null;
let telemetryBase32 = 0;
let telemetryBase64 = 0;
let workerClockPlaying = false;
let lastRenderedNowMs = 0;
let lastWorkerProject = null;
let lastWorkerMusicScript = null;
let frameTick = 0;
let workerHwCapsMask = 0;

function getWorkerKernel() {
    if (!workerKernel && typeof self !== 'undefined' && self.EngineKernel && typeof self.EngineKernel.create === 'function') {
        workerKernel = self.EngineKernel.create({
            getModule: () => wasmModule,
            getAbi: () => workerAbi
        });
    }
    return workerKernel;
}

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

// Unified EngineKernel Command Dispatcher (same contract & logic as Main InlineTransport)
function handleWorkerEngineCall(op, payload = {}) {
    const k = getWorkerKernel();
    if (!k || !wasmModule) return null;
    const res = k.dispatch(op, payload);
    switch (op) {
        case 'selection.hitTest':
        case 'selection.marquee':
        case 'selection.set':
        case 'selection.clear':
            workerSelectionDirty = true;
            scheduleWorkerStep();
            break;
        case 'telemetry.reset':
            workerNonRafRenders = 0;
            workerBackpressureSkips = 0;
            break;
        case 'fx.registerGlsl':
        case 'fx.registerZip':
            if (res && res.schemaId > 0 && res.prevMissing > 0) {
                scheduleWorkerFxProjectReload();
            }
            break;
        case 'font.loadManifest':
            if (res) {
                workerFontManifestLoaded = true;
                if (wasmModule && wasmModule._wasm_res_schedule_project_fonts) {
                    wasmModule._wasm_res_schedule_project_fonts();
                }
                if (wasmModule && wasmModule._wasm_res_demand_count && wasmModule._wasm_res_demand_ptr) {
                    drainCppResourceDemands();
                } else {
                    syncWorkerCompiledAssets();
                }
                markWorkerDirty(true);
                requestWorkerVsync();
            }
            break;
        case 'font.registerFile':
            if (res) {
                if (payload && payload.path) workerLoadedFontPaths.add(payload.path);
                markWorkerDirty(true);
                requestWorkerVsync();
            }
            break;
        case 'audio.bakeMusicScript':
            if (res) {
                markWorkerDirty(true);
                requestWorkerVsync();
            }
            break;
        default:
            break;
    }
    return res;
}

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
    return createImageBitmap(new ImageData(copy, w, h), { imageOrientation: 'flipY' });
}

async function decodeWorkerBitmap(blobOrFile, flipY = true, resizeW = 0, resizeH = 0) {
    if (!blobOrFile || typeof createImageBitmap !== 'function') return null;
    const opts = { premultiplyAlpha: 'premultiply' };
    if (flipY) opts.imageOrientation = 'flipY';
    if (resizeW > 0 && resizeH > 0) {
        opts.resizeWidth = resizeW | 0;
        opts.resizeHeight = resizeH | 0;
        opts.resizeQuality = 'high';
    }
    return createImageBitmap(blobOrFile, opts);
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
    if (!url || workerMissingResourceUrls.has(url)) return 0;
    const p = new Promise((resolve) => {
        workerResourceBroker.dispatch(srcUrl, url, 'bitmap', (ok, resizedBmp) => {
            previewSrcPending.delete(key);
            if (!ok || !resizedBmp) {
                workerMissingResourceUrls.add(url);
                resolve(0);
                return;
            }
            const texId = wasmModule._wasm_render_alloc_texture();
            if (!texId) {
                if (typeof resizedBmp.close === 'function') resizedBmp.close();
                resolve(0);
                return;
            }
            prepareTextureUpload(texId, false, false);
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, resizedBmp);
            if (typeof resizedBmp.close === 'function') resizedBmp.close();
            previewSrcTexCache.set(key, texId);
            resolve(texId);
        }, w, h);
    });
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

// ============================================================================
// UNIFIED NON-BLOCKING WORKER RESOURCE BROKER (Load-Once, Parallel, Silent)
//   - Single intermediary for all image, mask, font & preview texture reads.
//   - Synchronous non-blocking acquire(): callers never await or check readiness.
//   - State machine: idle -> loading -> ready | absent (zero retry spam).
//   - Parallel multi-threaded fetch + decode pool (nested Worker pool + async fallback).
// ============================================================================
const workerImageTexByUrl = new Map(); // url -> texId
const workerImagePending = new Map();  // url -> Array<{ slot, resId }>
const workerMissingResourceUrls = new Set(); // deduplicated absent URLs (silent, 0 retry)
const workerAssetUrlMap = new Map();   // raw src -> resolved url
const workerAssetFileMap = new Map();  // raw src -> File | Blob | FileSystemFileHandle (Zero-RAM direct disk)
const workerVideoDims = new Map();     // texId -> { w, h }
let workerWorkspaceRoot = '';
let workerProjectBaseUrl = '';
let workerProjectRootPath = '';
let workerDebugListsEnabled = false;
let workerLastDebugListsSig = '';
let workerCompiledItems = [];
let workerCompiledItemsDirty = false;
const workerLoadedFontPaths = new Set();
const workerFetchingFontPaths = new Set();
let workerFontManifestLoaded = false;
let slotTexMap = new Uint32Array(256);
let consumer = null;

// Shared WebAssembly.Module handoff from Main Thread (0 re-download, 0 re-compilation!)
let _sharedWasmModuleResolved = false;
let _sharedWasmModuleValue = null;
let _sharedWasmModuleResolveFn = null;
const _sharedWasmModulePromise = new Promise((resolve) => {
    _sharedWasmModuleResolveFn = resolve;
});
function deliverSharedWasmModule(mod) {
    if (_sharedWasmModuleResolved) return;
    _sharedWasmModuleResolved = true;
    _sharedWasmModuleValue = mod || null;
    if (_sharedWasmModuleResolveFn) {
        _sharedWasmModuleResolveFn(_sharedWasmModuleValue);
        _sharedWasmModuleResolveFn = null;
    }
}

const workerResourceBroker = (() => {
    const MAX_CONCURRENCY = 12;
    const MAX_JOBS_PER_WORKER = 4;
    const POOL_SIZE = Math.min(4, Math.max(2, ((typeof navigator !== 'undefined' && navigator.hardwareConcurrency) ? navigator.hardwareConcurrency : 4) >> 1));
    const queue = [];
    const pool = [];
    const inflight = new Map();
    let nextId = 1;
    let activeAsync = 0;
    let poolBooted = false;
    let poolDisabled = (typeof Worker !== 'function');

    function ensurePool() {
        if (poolBooted || poolDisabled) return;
        poolBooted = true;
        try {
            const loaderUrl = resolveWorkerScriptUrl('resource-loader-worker.js');
            for (let i = 0; i < POOL_SIZE; i++) {
                const w = new Worker(loaderUrl);
                const slot = { worker: w, activeJobs: 0, jobIds: new Set() };
                w.onmessage = (e) => {
                    const msg = e.data || {};
                    const job = inflight.get(msg.id);
                    inflight.delete(msg.id);
                    if (slot.jobIds.delete(msg.id)) {
                        slot.activeJobs = Math.max(0, slot.activeJobs - 1);
                    }
                    if (job) {
                        const val = msg.ok ? (msg.bitmap || msg.buffer || null) : null;
                        job.done(Boolean(msg.ok && val), val, msg.reason || 'unavailable');
                    }
                    pump();
                };
                w.onerror = () => {
                    for (const jid of slot.jobIds) {
                        const job = inflight.get(jid);
                        inflight.delete(jid);
                        if (job) job.done(false, null, 'worker_error');
                    }
                    slot.jobIds.clear();
                    slot.activeJobs = 0;
                    pump();
                };
                pool.push(slot);
            }
        } catch (err) {
            console.warn('[RenderWorker] Parallel loader pool fallback to concurrent async I/O:', err && err.message ? err.message : err);
            pool.length = 0;
            poolDisabled = true;
        }
    }

    function runDirectJob(job) {
        activeAsync++;
        const finish = (ok, val, reason) => {
            activeAsync = Math.max(0, activeAsync - 1);
            job.done(ok, val, reason);
            pump();
        };
        const isBlob = typeof Blob !== 'undefined' && (job.fileOrHandle instanceof Blob);
        const blobPromise = isBlob
            ? Promise.resolve(job.fileOrHandle)
            : (job.fileOrHandle && typeof job.fileOrHandle.getFile === 'function')
                ? job.fileOrHandle.getFile().then(f => f, () => null)
                : (job.url && typeof fetch === 'function')
                    ? fetch(job.url).then(r => (r && r.ok) ? r.blob() : null, () => null)
                    : Promise.resolve(null);
        blobPromise.then((blob) => {
            if (!blob) {
                finish(false, null, 'unavailable');
                return;
            }
            if (job.loadType === 'bitmap') {
                if (typeof createImageBitmap !== 'function') {
                    finish(false, null, 'no_bitmap');
                    return;
                }
                decodeWorkerBitmap(blob, job.resizeW > 0 && job.resizeH > 0, job.resizeW, job.resizeH)
                    .then(
                        (bmp) => finish(Boolean(bmp), bmp || null, bmp ? '' : 'decode_failed'),
                        (err) => finish(false, null, (err && err.message) ? err.message : 'decode_failed')
                    );
            } else {
                blob.arrayBuffer().then(
                    (buf) => finish(Boolean(buf && buf.byteLength > 0), (buf && buf.byteLength > 0) ? buf : null, 'empty'),
                    (err) => finish(false, null, (err && err.message) ? err.message : 'read_failed')
                );
            }
        }, (err) => finish(false, null, (err && err.message) ? err.message : 'unavailable'));
    }

    function pump() {
        if (queue.length === 0) return;
        ensurePool();
        if (!poolDisabled && pool.length > 0) {
            while (queue.length > 0) {
                let bestSlot = null;
                for (let i = 0; i < pool.length; i++) {
                    const slot = pool[i];
                    if (slot.activeJobs < MAX_JOBS_PER_WORKER && (!bestSlot || slot.activeJobs < bestSlot.activeJobs)) {
                        bestSlot = slot;
                    }
                }
                if (!bestSlot) break;
                const job = queue.shift();
                if (!job) continue;
                const canCloneHandle = !job.fileOrHandle ||
                    (typeof Blob !== 'undefined' && (job.fileOrHandle instanceof Blob)) ||
                    (typeof FileSystemFileHandle !== 'undefined' && job.fileOrHandle instanceof FileSystemFileHandle);
                if (!canCloneHandle) {
                    runDirectJob(job);
                    continue;
                }
                bestSlot.activeJobs++;
                bestSlot.jobIds.add(job.id);
                inflight.set(job.id, job);
                bestSlot.worker.postMessage({
                    id: job.id,
                    loadType: job.loadType,
                    url: job.url,
                    fileOrHandle: job.fileOrHandle || null,
                    resizeW: job.resizeW || 0,
                    resizeH: job.resizeH || 0
                });
            }
            return;
        }
        while (queue.length > 0 && activeAsync < MAX_CONCURRENCY) {
            const job = queue.shift();
            if (job) runDirectJob(job);
        }
    }

    function prewarm() {
        ensurePool();
    }

    function dispatch(rawSrc, url, loadType, done, resizeW = 0, resizeH = 0) {
        const fileOrHandle = lookupWorkerAssetFile(rawSrc) || lookupWorkerAssetFile(url) || null;
        if (!url && !fileOrHandle) {
            done(false, null, 'no_link');
            return;
        }
        queue.push({
            id: nextId++,
            rawSrc: rawSrc || '',
            url: url || '',
            fileOrHandle,
            loadType: loadType || 'bytes',
            resizeW: resizeW | 0,
            resizeH: resizeH | 0,
            done
        });
        pump();
    }

    function clearQueue() {
        queue.length = 0;
    }

    function getStats() {
        return {
            readyTextures: workerImageTexByUrl.size,
            readyFonts: workerLoadedFontPaths.size,
            absent: workerMissingResourceUrls.size,
            queued: queue.length,
            workerThreads: pool.length
        };
    }

    return { dispatch, clearQueue, prewarm, getStats };
})();

const _workerUtf8Decoder = new TextDecoder();
function readWasmCstr(ptr) {
    if (!ptr || !wasmModule || !wasmModule.HEAPU8) return '';
    const heap = wasmModule.HEAPU8;
    let end = ptr >>> 0;
    while (end < heap.length && heap[end] !== 0) ++end;
    return (end > ptr) ? _workerUtf8Decoder.decode(heap.subarray(ptr >>> 0, end)) : '';
}

// ============================================================================
// ZERO-COPY C++ ResReg DEMAND PUMP (HEAPU32 -> Parallel Loader Pool -> Commit)
//   - C++ Render/Compiler owns 100% of state machine (IDLE->LOADING->READY|ABSENT).
//   - JS ONLY reads demanded u32 resourceIds from HEAPU32, fetches in parallel
//     directly from disk/URL, and commits back into WASM/WebGL in 1 call.
//   - Unloaded/missing files commit mark_absent silently (0 error, 0 retry).
// ============================================================================
let workerProjectEpoch = 0;
function drainCppResourceDemands() {
    if (!wasmModule || !wasmModule._wasm_res_demand_count || !wasmModule._wasm_res_demand_ptr) return 0;
    const count = wasmModule._wasm_res_demand_count() >>> 0;
    if (count === 0) return 0;
    const reqEpoch = workerProjectEpoch;
    const baseIdx = (wasmModule._wasm_res_demand_ptr() >>> 0) >>> 2;
    const ids = new Uint32Array(count);
    ids.set(wasmModule.HEAPU32.subarray(baseIdx, baseIdx + count));
    if (wasmModule._wasm_res_demand_clear) wasmModule._wasm_res_demand_clear();

    const getPath = wasmModule._wasm_res_get_entry_path;
    const getType = wasmModule._wasm_res_get_entry_media_type;
    const commitTex = wasmModule._wasm_res_commit_texture;
    const commitFont = wasmModule._wasm_res_commit_font;
    const markAbsent = wasmModule._wasm_res_mark_absent;
    const allocTex = wasmModule._wasm_render_alloc_texture;

    for (let i = 0; i < count; ++i) {
        const resId = ids[i] >>> 0;
        if (!resId) continue;
        const rawPath = getPath ? readWasmCstr(getPath(resId) >>> 0) : '';
        const mediaType = getType ? (getType(resId) >>> 0) : 1;
        if (!rawPath) {
            if (markAbsent) markAbsent(resId);
            continue;
        }
        const url = resolveWorkerMediaUrl(rawPath);
        if (!url && !lookupWorkerAssetFile(rawPath)) {
            if (markAbsent) markAbsent(resId);
            continue;
        }
        if (mediaType === 1) {
            // Image / CSS Mask texture
            if (url && workerImageTexByUrl.has(url)) {
                const cachedTex = workerImageTexByUrl.get(url);
                if (commitTex) commitTex(resId, cachedTex >>> 0, 0, 0, 0);
                markWorkerDirty(true);
                requestWorkerVsync();
                continue;
            }
            workerResourceBroker.dispatch(rawPath, url, 'bitmap', (ok, bmp) => {
                if (reqEpoch !== workerProjectEpoch) {
                    if (bmp && typeof bmp.close === 'function') bmp.close();
                    return;
                }
                if (!ok || !bmp || !gl || !wasmModule || !allocTex) {
                    if (bmp && typeof bmp.close === 'function') bmp.close();
                    if (markAbsent) markAbsent(resId);
                    return;
                }
                const texId = allocTex() >>> 0;
                if (texId) {
                    prepareTextureUpload(texId, false, false);
                    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bmp);
                    const bw = bmp.width >>> 0;
                    const bh = bmp.height >>> 0;
                    if (wasmModule._wasm_render_register_texture_dims && bw && bh) {
                        wasmModule._wasm_render_register_texture_dims(texId, bw, bh, 0);
                    }
                    if (wasmModule._wasm_render_set_texture_opaque && url && /\.(jpe?g|jfif|bmp)(\?.*)?$/i.test(url)) {
                        wasmModule._wasm_render_set_texture_opaque(texId, 1);
                    }
                    if (url) workerImageTexByUrl.set(url, texId);
                    if (commitTex) commitTex(resId, texId, bw, bh, (bw * bh * 4) >>> 0);
                    markWorkerDirty(true);
                    requestWorkerVsync();
                } else if (markAbsent) {
                    markAbsent(resId);
                }
                if (typeof bmp.close === 'function') bmp.close();
            });
        } else if (mediaType === 3) {
            // Binary Font file -> zero-copy into WASM FontMap upload buffer
            workerResourceBroker.dispatch(rawPath, url, 'bytes', (ok, buf) => {
                if (reqEpoch !== workerProjectEpoch) return;
                if (!ok || !buf || buf.byteLength === 0 || !wasmModule) {
                    if (markAbsent) markAbsent(resId);
                    return;
                }
                const u8 = new Uint8Array(buf);
                const upPtr = wasmModule._wasm_font_map_get_upload_ptr ? (wasmModule._wasm_font_map_get_upload_ptr() >>> 0) : 0;
                const upCap = wasmModule._wasm_font_map_get_upload_capacity ? (wasmModule._wasm_font_map_get_upload_capacity() >>> 0) : 0;
                const pathPtr = wasmModule._wasm_res_get_input_buffer_ptr ? (wasmModule._wasm_res_get_input_buffer_ptr() >>> 0) : 0;
                if (commitFont && upPtr && pathPtr && u8.length <= upCap) {
                    wasmModule.HEAPU8.set(u8, upPtr);
                    const pBytes = _workerUtf8Encoder.encode(rawPath);
                    wasmModule.HEAPU8.set(pBytes, pathPtr);
                    wasmModule.HEAPU8[pathPtr + pBytes.length] = 0;
                    const fid = commitFont(resId, pathPtr, pBytes.length >>> 0, u8.length >>> 0) >>> 0;
                    if (fid > 0) {
                        workerLoadedFontPaths.add(rawPath);
                        markWorkerDirty(true);
                        requestWorkerVsync();
                    }
                } else {
                    const fid = registerFontFileInWorker(rawPath, u8);
                    if (!fid && markAbsent) markAbsent(resId);
                }
            });
        } else if (markAbsent) {
            markAbsent(resId);
        }
    }
    return count;
}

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
// For the very first frame (lastPublishedSeq === 0), fire immediately (0ms MessageChannel) with zero artificial 16ms stall!
function scheduleUnsolicitedRedraw() {
    if (!wasmReady || !gl || !offscreenCanvas) return;
    if (workerClockPlaying) return; // Next playback VSync frame will pick up dirty state automatically!
    if (lastPublishedSeq === 0) {
        scheduleWorkerStep();
        return;
    }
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
    const k = getWorkerKernel();
    if (!k) return false;
    const ms = lastWorkerMusicScript;
    return k.audio.bakeMusicScript(ms.levels, ms.hits, ms.sampleCount, ms.hopSec, ms.durationMs);
}

const CHUNKED_INGEST_THRESHOLD_BYTES = 65536;
const CHUNKED_INGEST_BUDGET = 64;
const CHUNKED_INGEST_SLICE_MS = 4;
let workerLoadGen = 0;
let workerLoadTimerId = 0;
let workerLoadPumpFn = null;
let workerPendingLoad = null;
let workerFxReloadPending = false;

const workerLoadCh = (typeof MessageChannel !== 'undefined') ? new MessageChannel() : null;
if (workerLoadCh) {
    workerLoadCh.port1.onmessage = () => {
        const fn = workerLoadPumpFn;
        workerLoadPumpFn = null;
        if (typeof fn === 'function') fn();
    };
}

const workerFxReloadCh = (typeof MessageChannel !== 'undefined') ? new MessageChannel() : null;
if (workerFxReloadCh) {
    workerFxReloadCh.port1.onmessage = () => {
        if (!workerFxReloadPending) return;
        workerFxReloadPending = false;
        reloadWorkerProjectAfterFxReg();
    };
}

function scheduleWorkerFxProjectReload() {
    if (workerFxReloadPending) return;
    workerFxReloadPending = true;
    if (workerFxReloadCh) {
        workerFxReloadCh.port2.postMessage(0);
    } else {
        setTimeout(() => {
            if (!workerFxReloadPending) return;
            workerFxReloadPending = false;
            reloadWorkerProjectAfterFxReg();
        }, 0);
    }
}

function cancelWorkerProjectLoad() {
    workerLoadGen = (workerLoadGen + 1) >>> 0;
    workerLoadPumpFn = null;
    workerFxReloadPending = false;
    if (workerLoadTimerId) {
        clearTimeout(workerLoadTimerId);
        workerLoadTimerId = 0;
    }
    workerPendingLoad = null;
    if (wasmModule && wasmModule._wasm_manager_abort_load_project) {
        wasmModule._wasm_manager_abort_load_project();
    }
}

function notifyMissingEffectsFromWorker() {
    if (!wasmModule || !wasmModule._wasm_fx_get_missing_count || !wasmModule._wasm_fx_get_missing_name_ptr) return;
    const missingCnt = wasmModule._wasm_fx_get_missing_count() >>> 0;
    if (missingCnt === 0) return;
    const names = [];
    for (let i = 0; i < missingCnt; ++i) {
        const ptr = wasmModule._wasm_fx_get_missing_name_ptr(i >>> 0) >>> 0;
        const name = readWasmCstr(ptr);
        if (name) names.push(name);
    }
    if (names.length > 0) {
        postWorkerMessage('MISSING_EFFECTS', { names });
    }
}

function finalizeWorkerProjectLoad(bytes, stageW, stageH, clearPendingImages, rebindSlotTextures, onDone) {
    lastWorkerProject = { bytes, stageW, stageH };
    workerCompiledItemsDirty = true;
    if (clearPendingImages) {
        workerImagePending.clear();
    } else {
        for (const waiters of workerImagePending.values()) {
            waiters.length = 0;
        }
    }
    if (rebindSlotTextures && wasmModule && wasmModule._wasm_render_set_slot_texture) {
        for (let s = 0; s < slotTexMap.length; ++s) {
            if (slotTexMap[s] !== 0) {
                wasmModule._wasm_render_set_slot_texture(s >>> 0, slotTexMap[s] >>> 0);
            }
        }
    }
    applyWorkerMusicScript();
    const cppOwnsResDemands = Boolean(wasmModule && wasmModule._wasm_res_demand_count && wasmModule._wasm_res_demand_ptr);
    if (cppOwnsResDemands) {
        // Zero-copy O(demands) HEAPU32 pump directly from C++ ResReg — ZERO TextDecoder, ZERO JSON.parse!
        drainCppResourceDemands();
        const pathCount = (wasmModule._wasm_pos_get_path_count) ? (wasmModule._wasm_pos_get_path_count() >>> 0) : 1;
        if (pathCount > 0 || workerDebugListsEnabled) {
            syncWorkerCompiledAssets();
        }
    } else {
        syncWorkerCompiledAssets();
    }
    notifyMissingEffectsFromWorker();
    markWorkerDirty(true);
    requestWorkerVsync();
    if (typeof onDone === 'function') {
        onDone(bytes.length);
    }
}

function startWorkerProjectLoad(bytes, stageW, stageH, clearPendingImages, rebindSlotTextures, onDone) {
    cancelWorkerProjectLoad();
    if (!wasmModule || !bytes || bytes.length === 0) return false;
    const getPtr = wasmModule._wasm_manager_get_project_source_ptr;
    const getCap = wasmModule._wasm_manager_get_project_source_capacity;
    const cap = getCap ? (getCap() >>> 0) : 16777216;
    const bufPtr = getPtr ? (getPtr() >>> 0) : 0;
    if (!bufPtr || bytes.length > cap) {
        postWorkerMessage('PROJECT_LOAD_ERROR', { status: 9, gen: workerLoadGen });
        return false;
    }

    const myGen = workerLoadGen;
    wasmModule.HEAPU8.set(bytes, bufPtr);

    const beginFn = wasmModule._wasm_manager_begin_load_project;
    const stepFn = wasmModule._wasm_manager_step_load_project;
    const progPtrFn = wasmModule._wasm_manager_get_load_progress_ptr;
    // Only use cooperative time-sliced chunked ingest when a live scene already exists (hot reload / giant paste).
    // On cold initial boot (!lastWorkerProject), the worker is already off-main-thread with no live playback to protect,
    // so compiling in 1 pass avoids slice overhead completely.
    const useChunkedIngest = Boolean(
        beginFn && stepFn && lastWorkerProject && bytes.length > CHUNKED_INGEST_THRESHOLD_BYTES
    );
    if (useChunkedIngest) {
        workerPendingLoad = { bytes, stageW, stageH, clearPendingImages, rebindSlotTextures, onDone };
        beginFn(bytes.length >>> 0, stageW, stageH);
        const pumpSlice = () => {
            workerLoadTimerId = 0;
            if (myGen !== workerLoadGen || !wasmModule) return;
            const t0 = (typeof performance !== 'undefined' && performance.now) ? performance.now() : 0;
            let st = 0;
            do {
                st = stepFn(CHUNKED_INGEST_BUDGET) >>> 0;
                if (st < 1 || st > 4) break;
            } while (t0 > 0 && (performance.now() - t0) < CHUNKED_INGEST_SLICE_MS);
            if (progPtrFn) {
                const idx = (progPtrFn() >>> 0) >>> 2;
                const u32 = wasmModule.HEAPU32;
                postWorkerMessage('PROJECT_LOAD_PROGRESS', {
                    state: u32[idx] >>> 0,
                    processed: u32[idx + 1] >>> 0,
                    total: u32[idx + 2] >>> 0,
                    gen: myGen
                });
            }
            if (st >= 1 && st <= 4) {
                if (workerLoadCh) {
                    workerLoadPumpFn = pumpSlice;
                    workerLoadCh.port2.postMessage(0);
                } else {
                    workerLoadTimerId = setTimeout(pumpSlice, 0);
                }
            } else if (st === 5) {
                workerPendingLoad = null;
                finalizeWorkerProjectLoad(bytes, stageW, stageH, clearPendingImages, rebindSlotTextures, onDone);
            } else {
                workerPendingLoad = null;
                const status = wasmModule._wasm_manager_get_project_compile_status
                    ? (wasmModule._wasm_manager_get_project_compile_status() >>> 0) : 1;
                postWorkerMessage('PROJECT_LOAD_ERROR', { status, gen: myGen });
            }
        };
        pumpSlice();
        return true;
    }

    const loadFn = wasmModule._wasm_manager_load_project;
    if (!loadFn) return false;
    loadFn(bytes.length >>> 0, stageW, stageH);
    const compileStatus = wasmModule._wasm_manager_get_project_compile_status
        ? (wasmModule._wasm_manager_get_project_compile_status() >>> 0) : 0;
    if (compileStatus !== 0) {
        postWorkerMessage('PROJECT_LOAD_ERROR', { status: compileStatus, gen: myGen });
        return false;
    }
    finalizeWorkerProjectLoad(bytes, stageW, stageH, clearPendingImages, rebindSlotTextures, onDone);
    return true;
}

function reloadWorkerProjectAfterFxReg() {
    if (!wasmModule) return;
    // Preserve in-flight SET_PROJECT_SOURCE payload & callbacks if a chunked load was interrupted by FX registration
    const src = workerPendingLoad || (lastWorkerProject && lastWorkerProject.bytes
        ? {
            bytes: lastWorkerProject.bytes,
            stageW: lastWorkerProject.stageW,
            stageH: lastWorkerProject.stageH,
            clearPendingImages: false,
            rebindSlotTextures: false,
            onDone: null
        }
        : null);
    if (!src || !src.bytes) return;
    startWorkerProjectLoad(
        src.bytes,
        src.stageW,
        src.stageH,
        src.clearPendingImages,
        src.rebindSlotTextures,
        src.onDone
    );
}

// 1. Initialize WebAssembly Module in Worker (reuses compiled WebAssembly.Module when provided!)
async function initWasmInWorker(wasmBinary = null, fontManifest = null, compiledWasmModule = null, awaitSharedWasmModule = false) {
    try {
        if (typeof importScripts === 'function') {
            const missing = [];
            if (typeof self.StockcutAbi === 'undefined') missing.push(resolveWorkerScriptUrl('native-abi.js'));
            if (typeof self.EngineKernel === 'undefined') missing.push(resolveWorkerScriptUrl('engine-kernel.js'));
            if (typeof self.createStockcutModule !== 'function') missing.push(resolveWorkerScriptUrl(WORKER_RUNTIME_JS));
            if (missing.length > 0) importScripts.apply(self, missing);
        }
        if (typeof self.createStockcutModule !== 'function') {
            throw new Error('[RenderWorker] createStockcutModule not found.');
        }

        let sharedMod = compiledWasmModule || (_sharedWasmModuleResolved ? _sharedWasmModuleValue : null);
        if (!sharedMod && awaitSharedWasmModule && !wasmBinary) {
            sharedMod = await _sharedWasmModulePromise;
        }

        const config = {
            noInitialRun: true,
            canvas: offscreenCanvas,
            locateFile: (p) => (typeof p === 'string' && p.endsWith('.wasm') ? `${p}?v=${WORKER_CACHE_VER}` : p),
            print: (text) => console.log('[RenderWorker WASM]', text),
            printErr: (text) => console.warn('[RenderWorker WASM ERR]', text)
        };
        if (sharedMod && typeof WebAssembly !== 'undefined' && typeof WebAssembly.instantiate === 'function') {
            config.instantiateWasm = (imports, successCallback) => {
                WebAssembly.instantiate(sharedMod, imports).then(
                    (instance) => successCallback(instance, sharedMod),
                    (err) => {
                        console.error('[RenderWorker] Shared WebAssembly.Module instantiate failed:', err);
                        postWorkerMessage('ERROR', { message: err && err.message ? err.message : 'wasm_instantiate_failed' });
                    }
                );
                return {};
            };
        } else if (wasmBinary) {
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
        if (wasmModule._wasm_render_set_hw_caps) {
            let caps = 0;
            // Always enable & probe extensions on THIS Worker's real WebGL2 context (never trust a destroyed 1x1 probe!)
            if (gl) {
                if (gl.getExtension('WEBGL_compressed_texture_astc')) caps |= (1 << 0);
                if (gl.getExtension('WEBGL_compressed_texture_etc'))  caps |= (1 << 1);
                if (gl.getExtension('EXT_texture_compression_bptc'))  caps |= (1 << 2);
                if (gl.getExtension('WEBGL_compressed_texture_s3tc')) caps |= (1 << 3);
                if (gl.getExtension('EXT_disjoint_timer_query_webgl2')) caps |= (1 << 4);
                if (gl.getExtension('KHR_parallel_shader_compile'))   caps |= (1 << 5);
                if (gl.getExtension('EXT_color_buffer_float'))        caps |= (1 << 6);
            } else {
                caps = workerHwCapsMask >>> 0;
            }
            workerHwCapsMask = caps >>> 0;
            wasmModule._wasm_render_set_hw_caps(caps >>> 0);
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
                if (prev && prev !== v) {
                    workerMissingResourceUrls.delete(normalizeWorkerFetchUrl(prev));
                    const rid = computeWorkerResId(k) >>> 0;
                    if (wasmModule && wasmModule._wasm_res_invalidate) {
                        wasmModule._wasm_res_invalidate(rid);
                        if (wasmModule._wasm_res_request_async) wasmModule._wasm_res_request_async(rid);
                    }
                }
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
                const rid = computeWorkerResId(k) >>> 0;
                if (wasmModule && wasmModule._wasm_res_invalidate) {
                    wasmModule._wasm_res_invalidate(rid);
                    if (wasmModule._wasm_res_request_async) wasmModule._wasm_res_request_async(rid);
                }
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
    const k = getWorkerKernel();
    if (!k || !wasmModule || !jsonText) return false;
    const ok = k.font.loadManifest(jsonText);
    if (ok) workerFontManifestLoaded = true;
    return ok;
}

function registerFontFileInWorker(fontPath, bytes) {
    const k = getWorkerKernel();
    if (!k || !wasmModule || !fontPath) return 0;
    const fileId = k.font.registerFile(fontPath, bytes);
    if (fileId) {
        workerLoadedFontPaths.add(fontPath);
        markWorkerDirty(true);
        requestWorkerVsync();
    }
    return fileId;
}

function fetchFontFileInWorker(fontPath) {
    if (!fontPath || workerLoadedFontPaths.has(fontPath) || workerFetchingFontPaths.has(fontPath)) return;
    const url = resolveWorkerMediaUrl(fontPath) || (fontPath.startsWith('/') ? fontPath : ('/' + fontPath));
    if (!url || workerMissingResourceUrls.has(url)) return;
    workerFetchingFontPaths.add(fontPath);
    workerResourceBroker.dispatch(fontPath, url, 'bytes', (ok, buf, reason) => {
        workerFetchingFontPaths.delete(fontPath);
        if (ok && buf && buf.byteLength > 0) {
            registerFontFileInWorker(fontPath, new Uint8Array(buf));
        } else {
            workerMissingResourceUrls.add(url);
            postWorkerMessage('RESOURCE_MISSING', { kind: 'font', src: fontPath, url, reason: reason || 'unavailable' });
        }
    });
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
    workerResourceBroker.dispatch(it.src, url, 'bitmap', (ok, bmp, reason) => {
        if (workerImagePending.get(url) !== waiters) {
            if (bmp && typeof bmp.close === 'function') bmp.close();
            return;
        }
        workerImagePending.delete(url);
        if (!ok || !bmp || !gl || !wasmModule || !wasmModule._wasm_render_alloc_texture) {
            if (bmp && typeof bmp.close === 'function') bmp.close();
            workerMissingResourceUrls.add(url);
            postWorkerMessage('RESOURCE_MISSING', { kind: resourceKind, src: it.src, url, reason: reason || 'unavailable' });
            return;
        }
        const texId = wasmModule._wasm_render_alloc_texture();
        if (texId) {
            prepareTextureUpload(texId, false, false);
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bmp);
            if (wasmModule._wasm_render_register_texture_dims && bmp.width && bmp.height) {
                wasmModule._wasm_render_register_texture_dims(texId, bmp.width >>> 0, bmp.height >>> 0, 0);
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

// Draw Worker-Owned Selection Outlines via single EngineKernel directly onto fbo=0 before swap
function drawWorkerSelectionOverlay() {
    if (!wasmReady || !wasmModule) return;
    const k = getWorkerKernel();
    if (!k) return;
    k.selection.drawOverlay();
}

// 4. Unified Zero-Allocation C++ Telemetry Snapshot (delegated to EngineKernel)
function publishTelemetry(drawnCount, seq = 0, nowMs = lastRenderedNowMs) {
    const seqU = (seq | 0) >>> 0;
    if (seqU > lastPublishedSeq) lastPublishedSeq = seqU;

    const snap = workerTelemSnap;
    const k = getWorkerKernel();
    if (k) {
        k.telemetry.readWorkerSnapshot(
            snap,
            drawnCount,
            lastPublishedSeq,
            nowMs,
            workerNonRafRenders,
            workerBackpressureSkips
        );
    }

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
    const wasSelectionDirty = workerSelectionDirty;
    const hadResize = (pendingResizeW > 0 || pendingResizeH > 0);

    pendingResizeW = 0;
    pendingResizeH = 0;
    workerSceneDirty = false;
    workerForceInvalidate = false;
    workerSelectionDirty = false;

    // 1. Poll real hardware EXT_disjoint_timer_query_webgl2 GPU timings & drive Jit (0ns CPU stall).
    //    Main Thread's 1..2 in-flight token window governs backpressure cleanly without dropping frames here.
    if (wasmModule._wasm_render_vsync_begin) {
        wasmModule._wasm_render_vsync_begin(performance.now(), isInteractive ? 1 : 0);
    }

    // 2. Non-blocking Tier-1 Lookahead Shader Pre-Compile (1.5s horizon, KHR_parallel_shader_compile)
    if (wasmModule._wasm_render_jit_step_lookahead) {
        wasmModule._wasm_render_jit_step_lookahead(targetMs, 1500.0);
    }

    // 3. Render frame into standalone offscreenCanvas back buffer + optional selection outlines
    //    (PURE READ-ONLY: Render NEVER checks/drains/loads resources!)
    const drawn = renderFrameInWorker(targetMs, w, h, sceneValid, bgR, bgG, bgB, bgA, playing, 1);
    const k = getWorkerKernel();
    let hasSelectionOverlay = false;
    if (k) {
        const selState = k.selection.getState();
        if (selState.indices.length > 0) {
            drawWorkerSelectionOverlay();
            hasSelectionOverlay = true;
        } else if (wasSelectionDirty) {
            k.selection.clearOverlay(selState.stageW, selState.stageH);
            hasSelectionOverlay = true;
        }
    }
    const snap = publishTelemetry(drawn, ackSeq, targetMs);

    // 4. Zero-Copy GPU SharedImage Handoff with TBDR Static-Frame Skip:
    //    When Zobrist Breaker reports TELEMETRY_MODE_NONE (4) on an already-presented
    //    static frame without resize/selection changes, skip transferToImageBitmap()
    //    to eliminate 100% of redundant SharedImage detach + Main compositor uploads!
    const isStaticSkip = (snap && snap.mode === 4) && !wasSelectionDirty && !hasSelectionOverlay && sceneValid === 1 && !hadResize && (lastPublishedSeq > 1);
    const bitmap = (!isStaticSkip && offscreenCanvas.width > 0 && offscreenCanvas.height > 0)
        ? offscreenCanvas.transferToImageBitmap()
        : null;
    const payload = {
        type: bitmap ? 'FRAME_BITMAP' : 'FRAME_DONE',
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

    // 5. Debug Inspector live lists (ONLY extracted when Effects/Layers tab is open)
    if (workerDebugListsEnabled) {
        maybePostWorkerDebugLists(false);
    }

    // 6. Continue immediately ONLY if new work arrived during render; otherwise Futex-sleep at 0% CPU!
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

// 6. Native C++ Path Rasterizer & Compiled Asset Sync (Zero 2D Canvas, Zero Path2D)
function parseCssColorRgbaU32(raw, fallbackRgba = 0xFFFFFFFF) {
    if (!raw || raw === 'none' || raw === 'transparent') return 0;
    const s = String(raw).trim().toLowerCase();
    if (s === 'white') return 0xFFFFFFFF;
    if (s === 'black') return 0xFF000000;
    if (s[0] === '#') {
        const hex = s.slice(1);
        if (hex.length === 3 || hex.length === 4) {
            const r = parseInt(hex[0] + hex[0], 16) & 0xFF;
            const g = parseInt(hex[1] + hex[1], 16) & 0xFF;
            const b = parseInt(hex[2] + hex[2], 16) & 0xFF;
            const a = hex.length === 4 ? (parseInt(hex[3] + hex[3], 16) & 0xFF) : 255;
            return ((a << 24) | (b << 16) | (g << 8) | r) >>> 0;
        }
        if (hex.length === 6 || hex.length === 8) {
            const r = parseInt(hex.slice(0, 2), 16) & 0xFF;
            const g = parseInt(hex.slice(2, 4), 16) & 0xFF;
            const b = parseInt(hex.slice(4, 6), 16) & 0xFF;
            const a = hex.length === 8 ? (parseInt(hex.slice(6, 8), 16) & 0xFF) : 255;
            return ((a << 24) | (b << 16) | (g << 8) | r) >>> 0;
        }
    }
    const m = s.match(/^rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)$/);
    if (m) {
        const r = Math.max(0, Math.min(255, Math.round(Number(m[1]))));
        const g = Math.max(0, Math.min(255, Math.round(Number(m[2]))));
        const b = Math.max(0, Math.min(255, Math.round(Number(m[3]))));
        const a = m[4] !== undefined ? Math.max(0, Math.min(255, Math.round(Number(m[4]) * 255))) : 255;
        return ((a << 24) | (b << 16) | (g << 8) | r) >>> 0;
    }
    return fallbackRgba >>> 0;
}

function rasterizeWorkerPathNative(it, slot) {
    if (!wasmModule || !wasmModule._wasm_render_rasterize_path_slot) return 0;
    const d = it.d || it.path || (it.style && (it.style.d || it.style.path)) || '';
    if (!d) return 0;
    const style = it.style || it.css || {};
    const overrides = it._nativeOverrides || {};
    const fill = overrides.fill || overrides.color || style.fill || style.color || it.fill || it.color || '#ffffff';
    const fillRuleStr = (overrides['fill-rule'] || overrides.fillRule || style['fill-rule'] || style.fillRule || it['fill-rule'] || it.fillRule || 'nonzero');
    const stroke = overrides.stroke || overrides['stroke-color'] || overrides.strokeColor || style.stroke || it.stroke || 'none';
    const strokeWidth = parseFloat(overrides['stroke-width'] || overrides.strokeWidth || style['stroke-width'] || style.strokeWidth || it['stroke-width'] || it.strokeWidth || 0) || 0;
    const lineCapStr = overrides['stroke-linecap'] || overrides.strokeLinecap || style['stroke-linecap'] || style.strokeLinecap || it['stroke-linecap'] || it.strokeLinecap || 'butt';
    const viewBox = it.viewBox || (style && style.viewBox) || '';

    let x0 = 0, y0 = 0, w = 0, h = 0;
    let targetW = 0, targetH = 0;
    if (wasmModule._wasm_pos_get_path_params_ptr && slot !== undefined) {
        const ptr = wasmModule._wasm_pos_get_path_params_ptr() >>> 0;
        const slotOffset = ptr + (slot >>> 0) * 112;
        if (ptr && slotOffset + 112 <= wasmModule.HEAPU8.buffer.byteLength) {
            const f32 = wasmModule.HEAPF32;
            const fb = (slotOffset + 16) >>> 2;
            targetW = Math.max(0, f32[fb + 2] - f32[fb + 0]);
            targetH = Math.max(0, f32[fb + 3] - f32[fb + 1]);
            if (f32[fb + 21] > f32[fb + 19] && f32[fb + 22] > f32[fb + 20]) {
                x0 = f32[fb + 19]; y0 = f32[fb + 20];
                w = f32[fb + 21] - f32[fb + 19];
                h = f32[fb + 22] - f32[fb + 20];
            }
        }
    }
    if (!(w > 0 && h > 0) && viewBox) {
        const parts = String(viewBox).trim().split(/[\s,]+/).map(Number);
        if (parts.length >= 4 && parts[2] > 0 && parts[3] > 0) {
            [x0, y0, w, h] = parts;
        }
    }
    if (!(targetW > 1)) targetW = Math.max(w, 512);
    if (!(targetH > 1)) targetH = Math.max(h, 512);
    const longest = Math.max(targetW, targetH);
    const resScale = Math.min(2048, Math.max(512, Math.ceil(longest))) / longest;
    const cw = Math.max(4, Math.min(2048, Math.round(targetW * resScale)));
    const ch = Math.max(4, Math.min(2048, Math.round(targetH * resScale)));

    const hasStroke = !!(stroke && stroke !== 'none' && strokeWidth > 0);
    const fillRgba = (fill && fill !== 'none')
        ? parseCssColorRgbaU32(hasStroke ? fill : '#ffffff', 0xFFFFFFFF)
        : 0;
    const strokeRgba = hasStroke ? parseCssColorRgbaU32(stroke, 0xFFFFFFFF) : 0;
    const fillRule = (String(fillRuleStr).toLowerCase() === 'evenodd') ? 1 : 0;
    const lineCap = (lineCapStr === 'round') ? 1 : ((lineCapStr === 'square') ? 2 : 0);

    const texId = wasmModule._wasm_render_rasterize_path_slot(
        slot >>> 0, cw >>> 0, ch >>> 0,
        x0, y0, w, h,
        fillRgba >>> 0, strokeRgba >>> 0, strokeWidth,
        fillRule >>> 0, lineCap >>> 0
    ) >>> 0;
    if (texId) {
        ensureSlotTexCap(slot);
        slotTexMap[slot] = texId;
    }
    return texId;
}

function absorbEmbeddedStkAssets() {
    if (!wasmModule || !wasmModule._wasm_stk_asset_count) return;
    const cnt = wasmModule._wasm_stk_asset_count() >>> 0;
    if (cnt === 0) return;
    const heap = wasmModule.HEAPU8;
    for (let i = 0; i < cnt; ++i) {
        const pPtr = wasmModule._wasm_stk_asset_path_ptr(i >>> 0) >>> 0;
        const pLen = wasmModule._wasm_stk_asset_path_len(i >>> 0) >>> 0;
        const bPtr = wasmModule._wasm_stk_asset_bytes_ptr(i >>> 0) >>> 0;
        const bLen = wasmModule._wasm_stk_asset_bytes_len(i >>> 0) >>> 0;
        if (!pPtr || !pLen || !bPtr || !bLen) continue;
        const relPath = _workerUtf8Decoder.decode(heap.subarray(pPtr, pPtr + pLen)).replace(/\\/g, '/');
        const clean = relPath.replace(/^\/+/, '').replace(/^\.\//, '');
        const blob = new Blob([heap.slice(bPtr, bPtr + bLen)]);
        workerAssetFileMap.set(relPath, blob);
        if (clean) workerAssetFileMap.set(clean, blob);
        const base = clean.split('/').pop();
        if (base && !workerAssetFileMap.has(base)) workerAssetFileMap.set(base, blob);
    }
}

function syncWorkerCompiledAssets() {
    if (!wasmModule || !gl) return;
    absorbEmbeddedStkAssets();
    const k = getWorkerKernel();
    const items = (k && k.project && typeof k.project.readCompiledItems === 'function')
        ? k.project.readCompiledItems()
        : [];
    workerCompiledItems = items;
    workerCompiledItemsDirty = false;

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
    const cppOwnsResDemands = Boolean(wasmModule._wasm_res_demand_count && wasmModule._wasm_res_demand_ptr);
    for (let kIdx = 0; kIdx < ordered.length; ++kIdx) {
        const { it, slot } = ordered[kIdx];
        if (it.type === 'path') {
            rasterizeWorkerPathNative(it, slot);
        } else if (!cppOwnsResDemands) {
            if (it.type === 'text') {
                ensureWorkerFontForItem(it);
            } else if (it.type === 'image') {
                ensureWorkerImageForItem(it, slot);
            }
        }
    }
    if (cppOwnsResDemands) {
        drainCppResourceDemands();
    } else if (wasmModule._wasm_pos_get_mask_url_count &&
               wasmModule._wasm_pos_get_mask_url_res_id &&
               wasmModule._wasm_pos_get_mask_url_ptr) {
        const maskUrlCount = wasmModule._wasm_pos_get_mask_url_count() >>> 0;
        if (maskUrlCount > 0) {
            const heap = wasmModule.HEAPU8;
            for (let mi = 0; mi < maskUrlCount; ++mi) {
                const ptr = wasmModule._wasm_pos_get_mask_url_ptr(mi >>> 0) >>> 0;
                const resId = wasmModule._wasm_pos_get_mask_url_res_id(mi >>> 0) >>> 0;
                if (!ptr || !resId) continue;
                let end = ptr;
                while (end < heap.length && heap[end] !== 0) ++end;
                if (end > ptr) {
                    const maskSrc = _workerUtf8Decoder.decode(heap.subarray(ptr, end));
                    ensureWorkerImageForItem({ src: maskSrc, _resId: resId }, -1);
                }
            }
        }
    }
}

function ensureWorkerCompiledItemsParsed() {
    if (!workerCompiledItemsDirty || !wasmModule) return;
    const k = getWorkerKernel();
    if (k && k.project && typeof k.project.readCompiledItems === 'function') {
        workerCompiledItems = k.project.readCompiledItems();
        workerCompiledItemsDirty = false;
    }
}

function extractWorkerDebugLists() {
    const k = getWorkerKernel();
    if (!wasmReady || !wasmModule || !k) {
        return { activeLayersList: [], activeFxList: [] };
    }
    if (workerCompiledItemsDirty) {
        ensureWorkerCompiledItemsParsed();
    }
    const stW = offscreenCanvas ? offscreenCanvas.width : 1920;
    const stH = offscreenCanvas ? offscreenCanvas.height : 1080;
    return k.debug.extractLists(workerCompiledItems, stW, stH);
}

function maybePostWorkerDebugLists(force = false) {
    const k = getWorkerKernel();
    const { activeLayersList, activeFxList } = extractWorkerDebugLists();
    const sig = k
        ? k.debug.computeListsSignature(activeLayersList, activeFxList)
        : `${activeLayersList.length}/${activeFxList.length}`;
    if (!force && sig === workerLastDebugListsSig) return;
    workerLastDebugListsSig = sig;
    postWorkerMessage('DEBUG_LISTS', { activeLayersList, activeFxList });
}

// 7. Message Dispatcher (Standalone OffscreenCanvas + Zero-Copy transferToImageBitmap Pipeline)
self.onmessage = async function (e) {
    const data = e.data;
    if (!data || !data.type) return;

    switch (data.type) {
        case 'WASM_MODULE': {
            deliverSharedWasmModule(data.compiledWasmModule || null);
            break;
        }
        case 'INIT': {
            workerHwCapsMask = (data.hwCapsMask >>> 0) || 0;
            if (typeof data.workspaceRoot === 'string' && data.workspaceRoot) {
                workerWorkspaceRoot = data.workspaceRoot.replace(/\\/g, '/').replace(/\/+$/, '');
            }
            if (data.compiledWasmModule) {
                deliverSharedWasmModule(data.compiledWasmModule);
            }
            // Pre-warm WebGL2 back buffer + nested loader pool in parallel while shared WebAssembly.Module compiles!
            initCanvas(data.width || 1920, data.height || 1080);
            workerResourceBroker.prewarm();
            if (data.sab) {
                if (typeof SharedChannel === 'undefined' && typeof importScripts === 'function') {
                    importScripts(resolveWorkerScriptUrl('shared-channel.js'));
                }
                if (typeof SharedChannel !== 'undefined' && SharedChannel.SharedChannelConsumer) {
                    consumer = new SharedChannel.SharedChannelConsumer(data.sab);
                }
            }
            await initWasmInWorker(
                data.wasmBinary || null,
                data.fontManifest || null,
                data.compiledWasmModule || null,
                Boolean(data.awaitSharedWasmModule)
            );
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
        case 'ENGINE_CALL': {
            const reqId = data.reqId >>> 0;
            try {
                const result = handleWorkerEngineCall(data.op, data.payload);
                if (reqId > 0) {
                    postWorkerMessage('ENGINE_RESULT', { reqId, ok: true, result });
                }
            } catch (err) {
                const errMsg = err && err.message ? err.message : String(err);
                console.error(`[RenderWorker] ENGINE_CALL "${data.op}" failed:`, err);
                if (reqId > 0) {
                    postWorkerMessage('ENGINE_RESULT', {
                        reqId,
                        ok: false,
                        error: errMsg
                    });
                } else {
                    postWorkerMessage('ERROR', { message: `ENGINE_CALL(${data.op}): ${errMsg}` });
                }
            }
            break;
        }
        case 'SET_SELECTION': {
            handleWorkerEngineCall('selection.set', data);
            break;
        }
        case 'SELECTION_HIT_TEST': {
            const res = handleWorkerEngineCall('selection.hitTest', data) || { hit: -1, indices: [] };
            postWorkerMessage('SELECTION_HIT_RESULT', {
                reqId: data.reqId >>> 0,
                hit: res.hit,
                indices: res.indices
            });
            break;
        }
        case 'SELECTION_MARQUEE_HIT_TEST': {
            const res = handleWorkerEngineCall('selection.marquee', data) || { indices: [] };
            postWorkerMessage('SELECTION_MARQUEE_RESULT', {
                reqId: data.reqId >>> 0,
                indices: res.indices
            });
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
                    if (wasmModule && wasmModule._wasm_render_set_slot_texture) {
                        wasmModule._wasm_render_set_slot_texture(slot, texId);
                    }
                    if (resId && wasmModule && wasmModule._wasm_render_set_resource_texture) {
                        wasmModule._wasm_render_set_resource_texture(resId, texId);
                    }
                    const prev = workerVideoDims.get(texId);
                    const vr = bitmap.visibleRect;
                    const texW = ((vr && vr.width) || bitmap.codedWidth || bitmap.displayWidth || bitmap.width) >>> 0;
                    const texH = ((vr && vr.height) || bitmap.codedHeight || bitmap.displayHeight || bitmap.height) >>> 0;
                    const dispW = (bitmap.displayWidth || texW) >>> 0;
                    const dispH = (bitmap.displayHeight || texH) >>> 0;
                    const frameTs = (data.timestamp !== undefined) ? data.timestamp : bitmap.timestamp;
                    // Phase 3 VideoFrame Timestamp Deduplication: skip duplicate GPU upload on identical frame ts
                    if (frameTs !== undefined && prev && prev.ts === frameTs && prev.w === texW && prev.h === texH) {
                        if (typeof bitmap.close === 'function') bitmap.close();
                        break;
                    }
                    // Zero-Flip & Zero-Premul Upload Law: opaque VideoFrame / ImageBitmap uploads raw Y-down with premul=false -> true GPU SharedImage zero-copy!
                    prepareTextureUpload(texId, false, false);
                    if (!prev || prev.w !== texW || prev.h !== texH || prev.dw !== dispW || prev.dh !== dispH) {
                        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);
                        workerVideoDims.set(texId, { w: texW, h: texH, dw: dispW, dh: dispH, ts: frameTs });
                        if (wasmModule && wasmModule._wasm_render_register_texture_dims && dispW && dispH) {
                            wasmModule._wasm_render_register_texture_dims(texId, dispW, dispH, 1);
                        }
                        if (wasmModule && wasmModule._wasm_render_set_texture_opaque) {
                            wasmModule._wasm_render_set_texture_opaque(texId, 1);
                        }
                    } else {
                        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);
                        prev.ts = frameTs;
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
            handleWorkerEngineCall('fx.registerGlsl', data);
            break;
        }
        case 'REGISTER_FX_ZIP': {
            handleWorkerEngineCall('fx.registerZip', data);
            break;
        }
        case 'LOAD_FONT_MANIFEST': {
            if (data.jsonText) {
                loadFontManifestInWorker(data.jsonText);
                if (wasmModule && wasmModule._wasm_res_schedule_project_fonts) {
                    wasmModule._wasm_res_schedule_project_fonts();
                }
                if (wasmModule && wasmModule._wasm_res_demand_count && wasmModule._wasm_res_demand_ptr) {
                    drainCppResourceDemands();
                } else {
                    syncWorkerCompiledAssets();
                }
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
                if (wasmModule && wasmModule._wasm_res_demand_count && wasmModule._wasm_res_demand_ptr) {
                    drainCppResourceDemands();
                } else {
                    syncWorkerCompiledAssets();
                }
                markWorkerDirty(true);
                requestWorkerVsync();
            }
            break;
        }
        case 'SET_PROJECT_SOURCE': {
            absorbWorkerAssetContext(data.baseUrl, data.rootPath, data.assetMap, data.assetFiles, data.workspaceRoot);
            if (wasmModule && (data.sourceBytes || data.sourceText)) {
                const bytes = (data.sourceBytes instanceof Uint8Array)
                    ? data.sourceBytes
                    : _workerUtf8Encoder.encode(data.sourceText);
                startWorkerProjectLoad(
                    bytes,
                    data.stageW || 1920,
                    data.stageH || 1080,
                    true,
                    true,
                    (len) => postWorkerMessage('PROJECT_UPDATED', { length: len })
                );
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
                if (wasmModule._wasm_render_set_export_mode) {
                    wasmModule._wasm_render_set_export_mode(1);
                }
                try {
                    drawn = renderFrameInWorker(data.nowMs || 0, w, h, 0, 0, 0, 0, 1, false, 0);
                    const ptr = ensureExportScratch((w * h * 4) >>> 0);
                    if (ptr && wasmModule._wasm_render_read_scene_rgba(ptr, w >>> 0, h >>> 0)) {
                        bmp = await copyRgbaScratchToImageBitmap(ptr, w, h);
                    }
                } finally {
                    if (wasmModule._wasm_render_set_export_mode) {
                        wasmModule._wasm_render_set_export_mode(0);
                    }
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
        case 'SET_DEBUG_INSPECTOR': {
            workerDebugListsEnabled = !!data.active;
            if (workerDebugListsEnabled) {
                maybePostWorkerDebugLists(true);
            }
            break;
        }
        case 'RESET_PROJECT': {
            workerProjectEpoch = (workerProjectEpoch + 1) >>> 0;
            cancelWorkerProjectLoad();
            workerResourceBroker.clearQueue();
            if (wasmModule && wasmModule._wasm_res_clear_project_files) {
                wasmModule._wasm_res_clear_project_files();
            }
            lastWorkerProject = null;
            lastWorkerMusicScript = null;
            workerCompiledItems = [];
            workerCompiledItemsDirty = false;
            workerLastDebugListsSig = '';
            msgPendingCmd = null;
            workerClockPlaying = false;
            workerSceneDirty = false;
            workerForceInvalidate = false;
            workerSelectionDirty = false;
            const resetK = getWorkerKernel();
            if (resetK) resetK.selection.clear();
            if (wasmModule && wasmModule._wasm_render_free_texture) {
                const freedTex = new Set();
                for (let s = 0; s < slotTexMap.length; ++s) {
                    const tid = slotTexMap[s] >>> 0;
                    if (tid !== 0 && !freedTex.has(tid)) {
                        freedTex.add(tid);
                        wasmModule._wasm_render_free_texture(tid);
                    }
                }
                for (const tid of workerImageTexByUrl.values()) {
                    const t = tid >>> 0;
                    if (t !== 0 && !freedTex.has(t)) {
                        freedTex.add(t);
                        wasmModule._wasm_render_free_texture(t);
                    }
                }
            }
            workerImageTexByUrl.clear();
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
