
    function normalizeFontWeightValue(w) {
        if (w === undefined || w === null || w === '') return 400;
        const s = String(w).trim().toLowerCase();
        if (s === 'bold') return 700;
        if (s === 'normal' || s === 'regular') return 400;
        if (s === 'light') return 300;
        if (s === 'medium') return 500;
        if (s === 'semibold' || s === 'semi-bold') return 600;
        if (s === 'extrabold' || s === 'extra-bold') return 800;
        if (s === 'black') return 900;
        const n = parseInt(s, 10);
        return Number.isFinite(n) && n > 0 ? n : 400;
    }

    function preloadProjectFonts(items, templates, refreshPreview = true) {
        if (!window.NativeFontAssets || typeof NativeFontAssets.ensureNativeBinary !== 'function') return Promise.resolve([]);
        const fontVariants = new Map();
        const visited = new Set();
        let hasText = false;
        const presetFontBySlug = new Map();
        try {
            const cat = window.WasmBridge && window.WasmBridge.textPresets && window.WasmBridge.textPresets.getCatalog();
            if (cat && Array.isArray(cat.visuals)) {
                for (const vp of cat.visuals) {
                    if (vp && vp.id && vp.fontFamily) {
                        presetFontBySlug.set(String(vp.id).toLowerCase(), {
                            family: String(vp.fontFamily),
                            weight: normalizeFontWeightValue(vp.fontWeight),
                            italic: !!vp.italic
                        });
                    }
                }
            }
        } catch (_) {}
        const addVariant = (fam, weight = 400, italic = false) => {
            if (!fam || typeof fam !== 'string') return;
            const cleanFam = fam.trim();
            if (!cleanFam) return;
            const w = normalizeFontWeightValue(weight);
            const it = !!italic;
            const key = `${cleanFam.toLowerCase()}|${w}|${it ? 1 : 0}`;
            if (!fontVariants.has(key)) {
                fontVariants.set(key, { fam: cleanFam, weight: w, italic: it });
            }
        };
        const scan = (obj) => {
            if (!obj || typeof obj !== 'object' || visited.has(obj)) return;
            visited.add(obj);
            const type = obj.type;
            if (type === 'text' || type === 'caption') {
                hasText = true;
            }
            const p = (obj.params && typeof obj.params === 'object') ? obj.params : {};
            const fam = obj['font-family'] || obj.fontFamily || p['font-family'] || p.fontFamily;
            const wt = obj['font-weight'] ?? obj.fontWeight ?? obj.weight ?? p['font-weight'] ?? p.fontWeight ?? p.weight;
            const styleStr = String(obj['font-style'] || obj.fontStyle || p['font-style'] || p.fontStyle || '').toLowerCase();
            const isItal = (obj.italic === true || p.italic === true || styleStr === 'italic');
            if (fam && typeof fam === 'string' && fam.trim()) {
                addVariant(fam, wt, isItal);
            }
            if (typeof obj.preset === 'string' && obj.preset.trim()) {
                const pMeta = presetFontBySlug.get(obj.preset.trim().toLowerCase());
                if (pMeta) {
                    hasText = true;
                    addVariant(pMeta.family, wt !== undefined ? wt : pMeta.weight, isItal || pMeta.italic);
                }
            }
            const clsStr = obj.class || obj.className;
            if (typeof clsStr === 'string' && clsStr.trim() && presetFontBySlug.size > 0) {
                for (const tok of clsStr.trim().split(/\s+/)) {
                    const pMeta = presetFontBySlug.get(tok.toLowerCase());
                    if (pMeta) {
                        hasText = true;
                        addVariant(pMeta.family, wt !== undefined ? wt : pMeta.weight, isItal || pMeta.italic);
                    }
                }
            }
            for (const value of Object.values(obj)) scan(value);
        };
        if (Array.isArray(templates)) templates.forEach(scan);
        if (Array.isArray(items)) items.forEach(scan);
        if (hasText && fontVariants.size === 0) {
            const defFam = (window.NativeFontAssets && typeof NativeFontAssets.getDefaultFamily === 'function')
                ? NativeFontAssets.getDefaultFamily()
                : '';
            if (defFam) addVariant(defFam, 400, false);
        }
        return Promise.all([...fontVariants.values()].map(v => NativeFontAssets.ensureNativeBinary(v.fam, v.weight, v.italic, false).catch(() => false)))
            .then(results => {
                if (window.WasmBridge && window.WasmBridge.renderer && typeof window.WasmBridge.renderer.invalidateTextCaches === 'function') {
                    window.WasmBridge.renderer.invalidateTextCaches();
                }
                if (refreshPreview && fontVariants.size > 0 && typeof updateFrame === 'function') {
                    updateFrame(getAccurateTimeMs());
                }
                return results;
            });
    }
// ============================================================================
// Browser adapter for the native project compiler and timeline runtime.
// Native owns compiled/evaluated state, property masks, audio timing/envelopes,
// effect math and rendering. JS owns authoring/UI snapshots, browser resource
// handles, media hardware calls and WebAudio decoding/mixing.
// ============================================================================
(function () {
    'use strict';
    const global = typeof window !== 'undefined' ? window : globalThis;
    const state = global.state || (global.state = {});
    // State & Configurations
    state.timeline = state.timeline || [];
    state.config = state.config || {};
    state.renderConfig = state.renderConfig || {};
    state.timelineMeta = state.timelineMeta || { stage: {}, stylesheet: '', animations: {} };
    const OPT = {
        nativeCompositor: true,
        dirtyRect: true,
        skipStaticFrames: true
    };
    const dirtyStats = {
        full: 0, dirty: 0, none: 0, rects: 0, px: 0,
        zobristBreaker: 0, ttHit: 0, ttMiss: 0,
        runBuild: 0, runBlit: 0, sprBuild: 0, sprDraw: 0,
        frozen: 0, culled: 0
    };
    // ------------------------------------------------------------------------
    // 1. ASSET I/O & BLOB MANAGEMENT (Delegates 100% to SSOT ResourceSystem)
    // ------------------------------------------------------------------------
    let assetDir = null;
    function registerAssetBlob(path, blobUrl, extra) {
        if (!path || !blobUrl) return;
        if (!window.ResourceSystem || typeof window.ResourceSystem.registerAsset !== 'function') {
            throw new Error('[TimelineEngine] ResourceSystem SSOT unavailable.');
        }
        window.ResourceSystem.registerAsset(path, blobUrl, extra || {});
    }
    function unregisterAssetBlob(path) {
        if (!path || !window.ResourceSystem) return;
        if (typeof window.ResourceSystem.unregisterAsset === 'function') {
            window.ResourceSystem.unregisterAsset(path);
        } else if (typeof window.ResourceSystem.unregister === 'function') {
            window.ResourceSystem.unregister(path);
        }
    }
    function getAssetBlob(src) {
        if (!src || !window.ResourceSystem) return null;
        if (typeof window.ResourceSystem.getAssetUrl === 'function') {
            const url = window.ResourceSystem.getAssetUrl(src);
            if (url) return url;
        }
        if (typeof window.ResourceSystem.resolveDescriptor === 'function') {
            const desc = window.ResourceSystem.resolveDescriptor(src);
            if (desc && desc.url) return desc.url;
        }
        return null;
    }
    function getAssetUrlMap() {
        return (window.ResourceSystem && typeof window.ResourceSystem.getAssetUrlMap === 'function')
            ? window.ResourceSystem.getAssetUrlMap()
            : {};
    }
    function getAssetFileMap() {
        return (window.ResourceSystem && typeof window.ResourceSystem.getAssetFileMap === 'function')
            ? window.ResourceSystem.getAssetFileMap()
            : {};
    }
    function resolveSrc(src) {
        if (!src) return '';
        if (window.ResourceSystem && typeof window.ResourceSystem.resolveUrl === 'function') {
            const resolved = window.ResourceSystem.resolveUrl(src);
            if (resolved) return resolved;
        }
        if (typeof window.resolveFileUrl === 'function') {
            return window.resolveFileUrl(src);
        }
        return src;
    }
    async function getFileHandleByPath(dirHandle, path) {
        if (!dirHandle || !path) throw new Error('Invalid dirHandle or path');
        const cleanPath = String(path).trim().replace(/^\/+/, '').replace(/^\.\//, '');
        try {
            const parts = cleanPath.split('/').filter(p => p && p !== '.');
            let dir = dirHandle;
            for (let i = 0; i < parts.length - 1; i++) {
                dir = await dir.getDirectoryHandle(parts[i]);
            }
            const fileHandle = await dir.getFileHandle(parts[parts.length - 1]);
            const file = await fileHandle.getFile();
            return { fileHandle, file };
        } catch (e1) {
            if (cleanPath.toLowerCase().startsWith('project/')) {
                const subPath = cleanPath.slice(8);
                const parts = subPath.split('/').filter(p => p && p !== '.');
                let dir = dirHandle;
                for (let i = 0; i < parts.length - 1; i++) {
                    dir = await dir.getDirectoryHandle(parts[i]);
                }
                const fileHandle = await dir.getFileHandle(parts[parts.length - 1]);
                const file = await fileHandle.getFile();
                return { fileHandle, file };
            }
            try {
                const filename = cleanPath.split('/').filter(Boolean).pop();
                if (filename) {
                    const fileHandle = await dirHandle.getFileHandle(filename);
                    const file = await fileHandle.getFile();
                    return { fileHandle, file };
                }
            } catch (_) {}
            throw e1;
        }
    }
    async function getFileByPath(dirHandle, path) {
        const res = await getFileHandleByPath(dirHandle, path);
        return res.file;
    }
    async function preloadAssets(dirHandle) {
        const epoch = window.ResourceSystem ? window.ResourceSystem.currentProjectEpoch() : 0;
        const workerOwnsImages = Boolean(
            global.CanvasCompositor &&
            global.CanvasCompositor.WorkerPresenter &&
            global.CanvasCompositor.WorkerPresenter.enabled
        );
        if (dirHandle && assetDir !== dirHandle) {
            assetDir = dirHandle;
        }
        const missing = [];
        const srcs = new Set();
        function collectSrcs(items) {
            if (!Array.isArray(items)) return;
            for (const it of items) {
                if (!it) continue;
                if (it.src && !it.src.startsWith('data:') && !it.src.startsWith('blob:') && !it.src.startsWith('http')) {
                    srcs.add(it.src);
                }
                if (Array.isArray(it.spans)) collectSrcs(it.spans);
                if (Array.isArray(it.inlines)) collectSrcs(it.inlines);
            }
        }
        collectSrcs(state.timeline);
        if (window.WasmBridge && window.WasmBridge.stream && typeof window.WasmBridge.stream.registerSource === 'function') {
            for (const src of srcs) {
                if (/\.(mp4|mov|m4v|webm|mkv)$/i.test(src)) {
                    const resolved = resolveSrc(src) || src;
                    const fObj = (window.ResourceSystem && typeof window.ResourceSystem.getAssetFile === 'function')
                        ? window.ResourceSystem.getAssetFile(src)
                        : null;
                    window.WasmBridge.stream.registerSource(src, {
                        url: resolved,
                        file: fObj instanceof File ? fObj : null,
                        handle: fObj && typeof fObj.getFile === 'function' ? fObj : null,
                        size: fObj && fObj.size ? fObj.size : 0
                    });
                }
            }
        }
        if (!dirHandle) {
            if (!workerOwnsImages && window.ResourceSystem) {
                await Promise.all(Array.from(srcs).map(async (src) => {
                    if (/\.(png|jpe?g|webp|gif|svg)$/i.test(src)) {
                        await window.ResourceSystem.loadDecodedImage(src, () => {
                            if (global.CanvasCompositor && global.CanvasCompositor.invalidateScene) {
                                global.CanvasCompositor.invalidateScene('ASSET_LOADED');
                            }
                        });
                    }
                }));
            }
            if (epoch && window.ResourceSystem && window.ResourceSystem.currentProjectEpoch() !== epoch) {
                return missing;
            }
            if (state.timeline && state.timeline.some(it => (it.params && it.params.source === 'bass') || it.source === 'bass')) {
                prepareBass();
            }
            return missing;
        }
        let newAssetsRegistered = false;
        const resolvedDiskJobs = [];
        await Promise.all(Array.from(srcs).map(async (src) => {
            const hasUrl = window.ResourceSystem && typeof window.ResourceSystem.getAssetUrl === 'function' && window.ResourceSystem.getAssetUrl(src);
            const hasFile = window.ResourceSystem && typeof window.ResourceSystem.getAssetFile === 'function' && window.ResourceSystem.getAssetFile(src);
            if (hasUrl || hasFile) {
                if (!workerOwnsImages && /\.(png|jpe?g|webp|gif|svg)$/i.test(src) && window.ResourceSystem) {
                    await window.ResourceSystem.loadDecodedImage(src);
                }
                return;
            }
            const normSrc = src.replace(/\\/g, '/');
            const cleanNorm = normSrc.replace(/^\/+/, '').replace(/^\.\//, '');
            const isBuiltinAsset = (typeof window.isBuiltinServerAsset === 'function')
                ? window.isBuiltinServerAsset(src)
                : (cleanNorm.toLowerCase().startsWith('asset/'));
            if (isBuiltinAsset) {
                const canonicalUrl = resolveSrc(src);
                if (canonicalUrl) {
                    registerAssetBlob(src, canonicalUrl, { isProjectFile: false });
                    newAssetsRegistered = true;
                }
                if (!workerOwnsImages && /\.(png|jpe?g|webp|gif|svg)$/i.test(src) && window.ResourceSystem) {
                    await window.ResourceSystem.loadDecodedImage(src, () => {
                        if (global.CanvasCompositor && global.CanvasCompositor.invalidateScene) {
                            global.CanvasCompositor.invalidateScene('ASSET_LOADED');
                        }
                    });
                }
                return;
            }
            try {
                const { fileHandle, file } = await getFileHandleByPath(dirHandle, src);
                registerAssetBlob(src, file, {
                    handle: fileHandle,
                    file,
                    blob: file,
                    relPath: src,
                    name: file.name,
                    byteLength: file.size || 0,
                    lastModified: file.lastModified || 0,
                    isProjectFile: false
                });
                if (window.ResourceSystem && typeof window.ResourceSystem.persistUserVaultEntry === 'function') {
                    const inferredKind = (typeof window.inferResourceKind === 'function')
                        ? window.inferResourceKind(src || file.name)
                        : '';
                    window.ResourceSystem.persistUserVaultEntry({
                        key: src,
                        path: src,
                        name: file.name,
                        type: inferredKind,
                        folderName: dirHandle && dirHandle.name ? dirHandle.name : '',
                        size: file.size || 0,
                        lastModified: file.lastModified || 0,
                        handle: fileHandle
                    });
                }
                newAssetsRegistered = true;
                if (window.StockCutDiskBridge && window.StockCutDiskBridge.isAvailable && window.StockCutDiskBridge.isAvailable()) {
                    resolvedDiskJobs.push({ src, file });
                }
                if (!workerOwnsImages && (/\.(png|jpe?g|webp|gif|svg)$/i.test(src) || (file.type && file.type.startsWith('image/'))) && window.ResourceSystem) {
                    await window.ResourceSystem.loadDecodedImage(src, () => {
                        if (global.CanvasCompositor && global.CanvasCompositor.invalidateScene) {
                            global.CanvasCompositor.invalidateScene('ASSET_LOADED');
                        }
                    });
                }
            } catch (e) {
                const resolvedUrl = resolveSrc(src);
                const fetchUrl = (resolvedUrl && resolvedUrl !== src)
                    ? resolvedUrl
                    : (src.startsWith('/') ? src : ('/' + cleanNorm));
                registerAssetBlob(src, fetchUrl, { isProjectFile: true });
                newAssetsRegistered = true;
                if (!workerOwnsImages && /\.(png|jpe?g|webp|gif|svg)$/i.test(src) && window.ResourceSystem) {
                    await window.ResourceSystem.loadDecodedImage(src, () => {
                        if (global.CanvasCompositor && global.CanvasCompositor.invalidateScene) {
                            global.CanvasCompositor.invalidateScene('ASSET_LOADED');
                        }
                    });
                }
            }
        }));
        if (epoch && window.ResourceSystem && window.ResourceSystem.currentProjectEpoch() !== epoch) {
            return missing;
        }
        if (newAssetsRegistered && global.CanvasCompositor && typeof global.CanvasCompositor.syncAssetUrls === 'function') {
            const pctx = state.projectContext || {};
            global.CanvasCompositor.syncAssetUrls(getAssetUrlMap(), pctx.baseUrl || '', pctx.rootPath || '', getAssetFileMap());
        }
        if (resolvedDiskJobs.length > 0 && window.StockCutDiskBridge) {
            const pctx = state.projectContext || {};
            const extraDirs = pctx.rootPath ? [pctx.rootPath] : [];
            Promise.all(resolvedDiskJobs.map(async ({ src, file }) => {
                const diskAbsPath = await window.StockCutDiskBridge.resolveFilePath(file.name, file.size || 0, extraDirs);
                if (diskAbsPath) {
                    const diskStreamUrl = window.StockCutDiskBridge.toFsUrl(diskAbsPath);
                    if (diskStreamUrl) {
                        registerAssetBlob(src, diskStreamUrl, {
                            absPath: diskAbsPath,
                            file,
                            blob: file,
                            relPath: src,
                            name: file.name,
                            byteLength: file.size || 0
                        });
                        await window.StockCutDiskBridge.addLink({
                            absPath: diskAbsPath,
                            name: file.name,
                            size: file.size || 0
                        });
                    }
                }
            })).catch((err) => {
                console.warn('[TimelineEngine] Disk bridge link sync warning:', err);
            });
        }
        if (state.timeline && state.timeline.some(it => (it.params && it.params.source === 'bass') || it.source === 'bass')) prepareBass();
        return missing;
    }
    // ------------------------------------------------------------------------
    // 2. BROWSER MEDIA HARDWARE SYNC
    // ------------------------------------------------------------------------
    const mediaPool = new Map();
    function safePlay(media) {
        if (!media || !media.paused) return;
        if (media._playPending) return;
        media._playPending = true;
        const p = media.play();
        if (p && typeof p.then === 'function') {
            p.then(() => {
                media._playPending = false;
                if (media._pausePending) {
                    media._pausePending = false;
                    media.pause();
                }
            }).catch((err) => {
                media._playPending = false;
                // Browser autoplay policy blocked unmuted <video>: retry muted so video frames still decode & render!
                if (media.tagName === 'VIDEO' && !media.muted && err && err.name === 'NotAllowedError') {
                    media.muted = true;
                    media._playPending = true;
                    media.play().then(() => {
                        media._playPending = false;
                        if (media._pausePending) {
                            media._pausePending = false;
                            media.pause();
                        }
                    }).catch((err2) => {
                        media._playPending = false;
                        console.warn('[TimelineEngine] Video muted play rejected:', err2 && err2.message ? err2.message : err2);
                    });
                } else {
                    console.warn('[TimelineEngine] Media play rejected:', err && err.message ? err.message : err);
                }
            });
        } else {
            media._playPending = false;
        }
    }
    function safePause(media) {
        if (!media || media.paused) return;
        if (media._playPending) {
            media._pausePending = true;
            return;
        }
        media.pause();
    }
    // C++ owns timing, drift correction and envelope interpolation. Browser code
    // applies its command to HTMLMediaElement, whose volume range is [0, 1].
    function applyNativeAudioSync(media, slot, nowMs, isPlaying) {
        const res = window.WasmBridge.audioEngine.syncTrack(
            slot, nowMs, media.currentTime, performance.now(), isPlaying, media.paused, media.seeking
        );
        const mask = res.actionMask;
        if ((mask & 8) && !media.paused) safePause(media);
        if ((mask & 1) && media.readyState >= 1) media.currentTime = res.targetSec;
        const hardwareVolume = Math.max(0, Math.min(1, res.targetVolume));
        if (Math.abs(media.volume - hardwareVolume) > 0.002) media.volume = hardwareVolume;
        if ((mask & 4) && media.paused) safePlay(media);
    }
    let mediaTracks = [];
    let nativeMediaSlots = new WeakMap();
    function bindCompiledTimeline(items) {
        state.timeline = items;
        mediaTracks = [];
        nativeMediaSlots = new WeakMap();
        const retained = new Set();
        items.forEach((it, slot) => {
            if (it && (it.type === 'audio' || it.type === 'video')) {
                const nativeSlot = it._nativeSlot ?? slot;
                const uid = it.uid || it.id || ('slot_' + nativeSlot);
                mediaTracks.push({ it, uid, slot: nativeSlot });
                nativeMediaSlots.set(it, nativeSlot);
                retained.add(uid);
                const rec = mediaPool.get(uid);
                if (rec && rec.el) rec.el.muted = !!it.muted;
            }
        });
        // Removed tracks must stop during an edit; they no longer appear in the
        // per-frame binding list and would otherwise continue playing forever.
        for (const [uid, rec] of mediaPool) {
            if (!retained.has(uid)) {
                safePause(rec.el);
                mediaPool.delete(uid);
            }
        }
    }
    function captureAndSendVideoFrame(rec, force = false) {
        if (!rec || !rec.video || rec._loadError) return false;
        const video = rec.video;
        if (video.readyState < 2 || video.videoWidth <= 0 || video.videoHeight <= 0) return false;
        if (rec._bmpPending) return false;
        const captureT = video.currentTime;
        if (!force && rec._lastBmpTime === captureT) return false;
        if (!global.CanvasCompositor || typeof global.CanvasCompositor.updateVideoBitmap !== 'function') return false;

        const slot = rec._slot;
        const src = (rec.item && rec.item.src) || rec.rawSrc || '';
        const resId = (window.WasmBridge && window.WasmBridge.nativeRenderer && typeof window.WasmBridge.nativeRenderer.computeResourceId === 'function')
            ? window.WasmBridge.nativeRenderer.computeResourceId(src)
            : 0;

        // Fast Path: Zero-Copy GPU VideoFrame (0 CPU decode copy, ~0.05ms transfer)
        if (typeof global.VideoFrame === 'function') {
            let vf = null;
            try {
                vf = new global.VideoFrame(video);
            } catch (err) {
                console.warn('[TimelineEngine] VideoFrame capture warning:', err && err.message ? err.message : err);
                vf = null;
            }
            if (vf) {
                const sent = global.CanvasCompositor.updateVideoBitmap(slot, resId, vf);
                if (sent) {
                    rec._lastBmpTime = captureT;
                    return true;
                }
                return false;
            }
        }

        // Standard Path: raw Y-down ImageBitmap (Zero-Flip Upload Law: 0 row flip on decode/upload!)
        if (typeof createImageBitmap !== 'function') return false;
        rec._bmpPending = true;
        createImageBitmap(video, { premultiplyAlpha: 'premultiply' }).then((bmp) => {
            rec._bmpPending = false;
            if (global.CanvasCompositor && global.CanvasCompositor.updateVideoBitmap) {
                const sent = global.CanvasCompositor.updateVideoBitmap(slot, resId, bmp);
                if (sent) rec._lastBmpTime = captureT;
            } else if (bmp && typeof bmp.close === 'function') {
                bmp.close();
            }
        }).catch((err) => {
            rec._bmpPending = false;
            console.warn('[TimelineEngine] createImageBitmap(video) failed:', err && err.message ? err.message : err);
        });
        return true;
    }

    function attachVideoFramePump(rec) {
        if (!rec || !rec.video || rec._pumpAttached) return;
        rec._pumpAttached = true;
        const v = rec.video;
        const onFrameReady = () => {
            captureAndSendVideoFrame(rec, true);
        };
        v.addEventListener('loadeddata', onFrameReady);
        v.addEventListener('canplay', onFrameReady);
        v.addEventListener('seeked', onFrameReady);
        if (typeof v.requestVideoFrameCallback === 'function') {
            const onRvfc = () => {
                rec._rvfcHandle = 0;
                if (!mediaPool.has(rec.uid)) return;
                captureAndSendVideoFrame(rec, false);
                rec._rvfcHandle = v.requestVideoFrameCallback(onRvfc);
            };
            rec._rvfcHandle = v.requestVideoFrameCallback(onRvfc);
        }
    }

    if (typeof global.addEventListener === 'function') {
        global.addEventListener('render-worker-ready', () => {
            for (const rec of mediaPool.values()) {
                if (rec && rec.video && !rec._loadError) {
                    captureAndSendVideoFrame(rec, true);
                }
            }
        });
    }

    function syncMedia(nowMs, isPlaying) {
        if (!window.WasmBridge || !window.WasmBridge.isReady()) return;
        // 0. Điều phối đường ống Streaming Random-Access 1:1 (C++ DemuxPipeline)
        if (window.WasmBridge.stream) {
            window.WasmBridge.stream.scheduleAt(nowMs, isPlaying);
        }
        // The native contract reserves the final audio slot for external media.
        if (typeof UI !== 'undefined' && UI.mediaPlayer && UI.mediaPlayer.src) {
            applyNativeAudioSync(UI.mediaPlayer, window.WasmBridge.audioEngine.masterSlot, nowMs, isPlaying);
        }
        // 2. Đồng bộ các audio/video items trong timeline qua C++ slot riêng
        for (const {it, uid, slot} of mediaTracks) {
            let rec = mediaPool.get(uid);
            const isActive = (nowMs >= it.start && nowMs <= it.end);
            if (isActive) {
                if (!rec) {
                    const el = document.createElement(it.type);
                    el.preload = (it.type === 'video') ? 'auto' : 'metadata';
                    el.crossOrigin = 'anonymous';
                    if (it.type === 'video') {
                        el.muted = !!it.muted || (it.volume === 0 && !(it.tracks && it.tracks.volume));
                        el.playsInline = true;
                    } else if (it.type === 'audio' && it.muted !== undefined) {
                        el.muted = !!it.muted;
                    }
                    const resolved = resolveSrc(it.src);
                    rec = {
                        uid,
                        _slot: slot,
                        item: it,
                        rawSrc: it.src,
                        el,
                        video: it.type === 'video' ? el : null,
                        audio: it.type === 'audio' ? el : null,
                        _lastBmpTime: -1,
                        _bmpPending: false,
                        _loadError: false,
                        _pumpAttached: false,
                        _rvfcHandle: 0
                    };
                    el.onerror = () => {
                        rec._loadError = true;
                        if (window.ResourceSystem && typeof window.ResourceSystem.reportMissingResource === 'function') {
                            window.ResourceSystem.reportMissingResource(rec.rawSrc, el.src || resolved || '', `${it.type}_not_found`, false, it.type);
                        } else {
                            console.warn(`[ResourceSystem] Không tải được ${it.type} (file không tồn tại hoặc đã bị xóa):`, rec.rawSrc);
                        }
                    };
                    if (it.type === 'video') attachVideoFramePump(rec);
                    if (resolved) el.src = resolved;
                    mediaPool.set(uid, rec);
                } else {
                    rec.item = it;
                    rec._slot = slot;
                    if (rec.rawSrc !== it.src) {
                        rec.rawSrc = it.src;
                        rec._lastBmpTime = -1;
                        rec._loadError = false;
                        const resolved = resolveSrc(it.src);
                        if (resolved) rec.el.src = resolved;
                    }
                }
                if (rec._loadError) continue;
                applyNativeAudioSync(rec.el, slot, nowMs, isPlaying);
                if (rec.video) {
                    captureAndSendVideoFrame(rec, false);
                }
            } else if (rec && rec.el) {
                safePause(rec.el);
            }
        }
    }
    function unlockAudio() {
        for (const rec of mediaPool.values()) {
            if (rec && rec.el && rec.el.paused && state.isPlaying) {
                safePlay(rec.el);
            }
        }
    }
    function pauseAllMedia() {
        if (typeof UI !== 'undefined' && UI.mediaPlayer && !UI.mediaPlayer.paused) {
            try { UI.mediaPlayer.pause(); } catch (e) { }
        }
        for (const rec of mediaPool.values()) {
            if (rec && rec.el && !rec.el.paused) {
                safePause(rec.el);
            }
        }
    }
    function setAllPlaybackRate(rate) {
        const r = Number.isFinite(rate) && rate > 0 ? rate : 1;
        if (typeof UI !== 'undefined' && UI.mediaPlayer) {
            UI.mediaPlayer.playbackRate = r;
        }
        for (const rec of mediaPool.values()) {
            if (rec && rec.el && rec.el.playbackRate !== r) {
                rec.el.playbackRate = r;
            }
        }
    }
    function getPlaybackMediaTimeMs() {
        if (typeof UI !== 'undefined' && UI.mediaPlayer && UI.mediaPlayer.src &&
            !UI.mediaPlayer.paused && !UI.mediaPlayer.seeking) {
            return UI.mediaPlayer.currentTime * 1000;
        }
        for (const rec of mediaPool.values()) {
            const it = rec.item;
            if (it && it.type === 'audio' && rec.audio && !rec.audio.paused && !rec.audio.seeking) {
                return it.start + rec.audio.currentTime * 1000;
            }
        }
        return null;
    }
    // Lightweight stage wrapper for CanvasCompositor video texture lookups
    const stage = {
        items: {
            get(uid) { return mediaPool.get(uid) || null; }
        },
        cache: { w: 1920, h: 1080, bg: '#000000' },
        tile: { isNativeGL: true },
        isNativeGL: true,
        dirty: false
    };
    // ------------------------------------------------------------------------
    // 3. AUDIO DECODING & DSP SCRIPT BAKING
    // ------------------------------------------------------------------------
    let decodeCtx = null;
    function getDecodeCtx() {
        if (!decodeCtx || decodeCtx.state === 'closed') {
            const AC = window.AudioContext || window.webkitAudioContext;
            if (AC) try { decodeCtx = new AC(); } catch(e){}
            if (!decodeCtx) { const OAC = window.OfflineAudioContext || window.webkitOfflineAudioContext; if (OAC) try { decodeCtx = new OAC(2, 44100, 44100); } catch(_) {} }
        }
        return decodeCtx;
    }
    function audioSources() {
        return mediaTracks.map(track => track.it).filter(it => !it.muted && it.src);
    }
    function applyVolumeEnvelope(param, it, at) {
        const mapped = nativeMediaSlots.get(it);
        const slot = (mapped !== undefined) ? mapped
            : (it && Number.isInteger(it._nativeSlot) ? it._nativeSlot : undefined);
        if (slot === undefined) throw new Error('[Timeline] Audio item is not part of the compiled project.');
        const atTime = Number.isFinite(at) ? at : 0;
        param.cancelScheduledValues(atTime);
        window.WasmBridge.audioEngine.scheduleVolumeEnvelope(param, slot, atTime);
    }
    // Browser codecs/mixing provide PCM; native DSP owns analysis and envelopes.
    let _bassPrepGen = 0;
    let _lastBassKey = '';
    function extractRawTimelineList(rawData) {
        if (Array.isArray(rawData)) return rawData;
        if (rawData && Array.isArray(rawData.timeline)) return rawData.timeline;
        return null;
    }
    function timelineHasBassSource(tl, rawData) {
        const checkArr = (arr) => Array.isArray(arr) && arr.some(it =>
            it && (it.source === 'bass' || it.sourse === 'bass' || (it.params && (it.params.source === 'bass' || it.params.sourse === 'bass')))
        );
        if (checkArr(tl)) return true;
        if (typeof rawData === 'string') {
            return /"(?:source|sourse)"\s*:\s*"bass"/i.test(rawData);
        }
        return checkArr(extractRawTimelineList(rawData));
    }
    function readBassDspConfig(tl, rawData) {
        let cutoff = 150, sensitivity = 1.0, threshold = 0.2, release = 180;
        const lists = [extractRawTimelineList(rawData), tl];
        for (const list of lists) {
            if (!Array.isArray(list)) continue;
            for (const it of list) {
                if (it && (it.source === 'bass' || it.sourse === 'bass' || (it.params && (it.params.source === 'bass' || it.params.sourse === 'bass')))) {
                    const p = it.params || it;
                    if (p.cutoff !== undefined) cutoff = Number(p.cutoff);
                    if (p.sensitivity !== undefined) sensitivity = Number(p.sensitivity);
                    if (p.threshold !== undefined) threshold = Number(p.threshold);
                    if (p.release !== undefined) release = Number(p.release);
                    return { cutoff, sensitivity, threshold, release };
                }
            }
        }
        return { cutoff, sensitivity, threshold, release };
    }
    function computeBassConfigKey(tl, rawData) {
        const cfg = readBassDspConfig(tl, rawData);
        const srcs = audioSources().map(it => `${it.src || ''}:${it.start || 0}:${it.end || 0}:${it.volume ?? 1}`).join('|');
        return `${srcs}#${cfg.cutoff},${cfg.sensitivity},${cfg.threshold},${cfg.release}`;
    }
    function applyBakedBassEnvelopeToEngine(levelsArr, hitsArr, hopSec, durMs, bassKey) {
        if (!window.WasmBridge || !window.WasmBridge.manager || !window.WasmBridge.isReady()) return false;
        const ok = window.WasmBridge.manager.bakeMusicScript({
            hop: hopSec,
            level: levelsArr,
            hit: hitsArr
        }, durMs);
        if (!ok) return false;
        const env = window.WasmBridge.manager.getMusicScriptEnvelope();
        const frameCount = Math.min(levelsArr.length, hitsArr.length);
        if (env && frameCount > 0) {
            env.hop = hopSec;
            env.sampleCount = frameCount;
            env.durationMs = durMs;
        }
        state.bassEnvelope = env;
        _lastBassKey = bassKey;
        syncNativeBassHits(state.timeline);
        if (global.CanvasCompositor && typeof global.CanvasCompositor.setMusicScript === 'function' && frameCount > 0) {
            const lvlCopy = new Float32Array(levelsArr.subarray(0, frameCount));
            const hitCopy = new Uint16Array(hitsArr.subarray(0, frameCount));
            global.CanvasCompositor.setMusicScript(lvlCopy, hitCopy, frameCount, hopSec, durMs);
        }
        if (global.CanvasCompositor && global.CanvasCompositor.invalidateScene) {
            global.CanvasCompositor.invalidateScene('BASS_READY');
        }
        window.dispatchEvent(new CustomEvent('timeline-bass-ready'));
        if (typeof global.updateFrame === 'function' && !state.isPlaying) {
            global.updateFrame();
        }
        return true;
    }

    async function prepareBass(rawData) {
        const items = audioSources();
        if (!items.length) return;
        const myGen = ++_bassPrepGen;
        const bassKey = computeBassConfigKey(state.timeline, rawData);
        if (typeof window.getAudioArtifactCache === 'function') {
            try {
                const cached = await window.getAudioArtifactCache('bass:' + bassKey);
                if (myGen !== _bassPrepGen) return;
                if (cached && cached.levels && cached.hits && cached.hop > 0) {
                    const levelsArr = (cached.levels instanceof Float32Array) ? cached.levels : new Float32Array(cached.levels);
                    const hitsArr = (cached.hits instanceof Uint16Array) ? cached.hits : new Uint16Array(cached.hits);
                    if (applyBakedBassEnvelopeToEngine(levelsArr, hitsArr, cached.hop, cached.durationMs || getDurationMs(), bassKey)) {
                        return;
                    }
                }
            } catch (_) {}
        }
        const OAC = window.OfflineAudioContext || window.webkitOfflineAudioContext;
        if (!OAC) return;
        const dec = getDecodeCtx() || new OAC(1, 1, 44100);
        const plans = [];
        for (const it of items) {
            try {
                const buf = (window.ResourceSystem && typeof window.ResourceSystem.loadDecodedAudio === 'function')
                    ? await window.ResourceSystem.loadDecodedAudio(it.src, dec)
                    : await dec.decodeAudioData(await (await fetch(resolveSrc(it.src))).arrayBuffer());
                if (buf) plans.push({ it, buf });
            } catch (err) {
                console.warn('[TimelineEngine] Audio decoding error for', it.src, err);
            }
        }
        if (myGen !== _bassPrepGen || !plans.length) return;
        const { cutoff, sensitivity, threshold, release } = readBassDspConfig(state.timeline, rawData);
        try {
            const durMs = getDurationMs() || (plans[0].buf.duration * 1000);
            const nativeSr = plans[0].buf.sampleRate || 44100;
            // Mix down audio tracks to mono PCM using WebAudio OfflineAudioContext
            const total = Math.max(2048 * 2, Math.ceil(durMs / 1000 * nativeSr));
            const off = new OAC(1, total, nativeSr);
            for (const { it, buf } of plans) {
                const durS = (it.end - it.start) / 1000;
                const at = it.start / 1000;
                const g = off.createGain();
                applyVolumeEnvelope(g.gain, it, at);
                const s = off.createBufferSource();
                s.buffer = buf;
                s.connect(g);
                g.connect(off.destination);
                s.start(at, 0, Math.min(durS, buf.duration));
            }
            const rendered = await off.startRendering();
            if (myGen !== _bassPrepGen) return;
            const samples = rendered.getChannelData(0);
            // 100% C++ Native STFT, SuperFlux, Moving Average Peak-Picking & Bitboard Baking
            if (window.WasmBridge && window.WasmBridge.manager && window.WasmBridge.isReady()) {
                const bakedFrames = window.WasmBridge.manager.analyzeAndBakeAudio(
                    samples, nativeSr, cutoff, sensitivity, threshold, release, durMs
                ) >>> 0;
                const env = window.WasmBridge.manager.getMusicScriptEnvelope();
                if (env && bakedFrames > 0) {
                    const hopSize = Math.max(1, Math.round(nativeSr / 100));
                    const hopSec = hopSize / nativeSr;
                    env.hop = hopSec;
                    env.sampleCount = bakedFrames;
                    env.durationMs = durMs;
                    state.bassEnvelope = env;
                    _lastBassKey = bassKey;
                    syncNativeBassHits(state.timeline);
                    const lvlSlice = new Float32Array(env.level.subarray(0, bakedFrames));
                    const hitSlice = new Uint16Array(env.hit.subarray(0, bakedFrames));
                    if (global.CanvasCompositor && typeof global.CanvasCompositor.setMusicScript === 'function') {
                        global.CanvasCompositor.setMusicScript(lvlSlice, hitSlice, bakedFrames, hopSec, durMs);
                    }
                    if (typeof window.saveAudioArtifactCache === 'function') {
                        window.saveAudioArtifactCache({
                            key: 'bass:' + bassKey,
                            levels: lvlSlice.buffer.slice(0),
                            hits: hitSlice.buffer.slice(0),
                            hop: hopSec,
                            durationMs: durMs,
                            sampleCount: bakedFrames,
                            updatedAt: Date.now()
                        }).catch(() => {});
                    }
                } else {
                    state.bassEnvelope = env;
                }
            }
            if (global.CanvasCompositor && global.CanvasCompositor.invalidateScene) {
                global.CanvasCompositor.invalidateScene('BASS_READY');
            }
            window.dispatchEvent(new CustomEvent('timeline-bass-ready'));
            if (typeof global.updateFrame === 'function' && !state.isPlaying) {
                global.updateFrame();
            }
        } catch (e) {
            console.warn('[TimelineEngine] Native audio analysis error:', e);
        }
    }
    async function buildWaveformBuffer(durationMs) {
        const items = audioSources();
        if (!items.length || !(durationMs > 0)) return null;
        const sr = 8000;
        const total = Math.max(1, Math.ceil(durationMs / 1000 * sr));
        const OAC = window.OfflineAudioContext || window.webkitOfflineAudioContext;
        const off = new OAC(1, total, sr);
        const dec = getDecodeCtx();
        if (!dec) return null;
        let any = false;
        for (const it of items) {
            try {
                const buf = (window.ResourceSystem && typeof window.ResourceSystem.loadDecodedAudio === 'function')
                    ? await window.ResourceSystem.loadDecodedAudio(it.src, dec)
                    : await dec.decodeAudioData(await (await fetch(resolveSrc(it.src))).arrayBuffer());
                const durS = (it.end - it.start) / 1000;
                const at = it.start / 1000;
                const g = off.createGain();
                applyVolumeEnvelope(g.gain, it, at);
                const src = off.createBufferSource();
                src.buffer = buf;
                src.connect(g); g.connect(off.destination);
                src.start(at, 0, Math.min(durS, buf.duration));
                any = true;
            } catch (e) {
                console.warn(`[Timeline] Waveform decode error for "${it.id}" (${it.src}):`, e);
            }
        }
        return any ? off.startRendering() : null;
    }
    async function buildHighResAudioBuffer(durationMs) {
        const items = audioSources();
        if (!items.length || !(durationMs > 0)) return null;
        const sr = 44100;
        const total = Math.max(1, Math.ceil(durationMs / 1000 * sr));
        const OAC = window.OfflineAudioContext || window.webkitOfflineAudioContext;
        const off = new OAC(2, total, sr);
        const dec = getDecodeCtx();
        if (!dec) return null;
        let any = false;
        for (const it of items) {
            try {
                const buf = (window.ResourceSystem && typeof window.ResourceSystem.loadDecodedAudio === 'function')
                    ? await window.ResourceSystem.loadDecodedAudio(it.src, dec)
                    : await dec.decodeAudioData(await (await fetch(resolveSrc(it.src))).arrayBuffer());
                const durS = (it.end - it.start) / 1000;
                const at = it.start / 1000;
                const g = off.createGain();
                applyVolumeEnvelope(g.gain, it, at);
                const src = off.createBufferSource();
                src.buffer = buf;
                src.connect(g); g.connect(off.destination);
                src.start(at, 0, Math.min(durS, buf.duration));
                any = true;
            } catch (e) {
                console.warn(`[Timeline] High-res audio decode error for "${it.id}" (${it.src}):`, e);
            }
        }
        return any ? off.startRendering() : null;
    }
    async function buildExportAudio() {
        const items = audioSources();
        if (!items.length) return null;
        const AC = window.AudioContext || window.webkitAudioContext;
        const ctx = new AC();
        const dest = ctx.createMediaStreamDestination();
        const plans = [];
        for (const it of items) {
            try {
                const buf = (window.ResourceSystem && typeof window.ResourceSystem.loadDecodedAudio === 'function')
                    ? await window.ResourceSystem.loadDecodedAudio(it.src, ctx)
                    : await ctx.decodeAudioData(await (await fetch(resolveSrc(it.src))).arrayBuffer());
                plans.push({ it, buf });
            } catch (e) {
                console.warn(`[Timeline] Export audio decode error for "${it.id}" (${it.src}):`, e);
            }
        }
        if (!plans.length) { ctx.close(); return null; }
        let t0 = null;
        let endAt = 0;
        return {
            stream: dest.stream,
            async resume() {
                if (ctx.state !== 'running') { try { await ctx.resume(); } catch (e) { } }
            },
            elapsedMs() { return t0 === null ? 0 : Math.max(0, (ctx.currentTime - t0) * 1000); },
            hasStarted() { return t0 !== null && ctx.currentTime >= t0; },
            remainingMs() { return t0 === null ? 0 : (endAt - ctx.currentTime) * 1000; },
            start(leadSec = 0.25) {
                t0 = ctx.currentTime + leadSec;
                for (const { it, buf } of plans) {
                    const durS = (it.end - it.start) / 1000;
                    const at = t0 + it.start / 1000;
                    const g = ctx.createGain();
                    applyVolumeEnvelope(g.gain, it, at);
                    const src = ctx.createBufferSource();
                    src.buffer = buf;
                    src.connect(g); g.connect(dest);
                    const playS = Math.min(durS, buf.duration);
                    src.start(at, 0, playS);
                    endAt = Math.max(endAt, at + playS);
                }
            },
            close() { try { ctx.close(); } catch (e) { } }
        };
    }
    // ------------------------------------------------------------------------
    // 4. PROJECT INGESTION & C++ BINDING
    // ------------------------------------------------------------------------
    function parseCssHexU32(str) {
        if (!str) return 0xFF000000;
        let s = String(str).trim();
        if (s.startsWith('#')) s = s.slice(1);
        if (s.length === 3) s = s[0] + s[0] + s[1] + s[1] + s[2] + s[2];
        if (s.length === 6) {
            const r = parseInt(s.slice(0, 2), 16) || 0;
            const g = parseInt(s.slice(2, 4), 16) || 0;
            const b = parseInt(s.slice(4, 6), 16) || 0;
            return ((0xFF << 24) | (b << 16) | (g << 8) | r) >>> 0;
        }
        return 0xFF000000;
    }
    function syncNativeBassHits(tl) {
        const bridge = window.WasmBridge;
        if (!bridge || !bridge.position || !Array.isArray(tl)) return;
        for (let slot = 0; slot < tl.length; slot++) {
            const item = tl[slot];
            const inlineBass = item.params && item.params.bass;
            const bass = inlineBass || state.bassEnvelope;
            if (bass && bass.hit && bass.hit.length) {
                bridge.position.setBassHits(slot, bass.hit);
            }
            if (inlineBass && inlineBass.hit && inlineBass.hit.length &&
                (item.effect === 'zoom' || item.effect === 'flicker') &&
                (item.source === 'bass' || (item.params && item.params.source === 'bass'))) {
                bridge.manager.setNativeBassEnvelope(slot, inlineBass);
            }
        }
    }
    // [BYPASS 1]: Direct Wasm buffer ingestion without JSON.parse intermediary
    function loadTimelineProjectBuffer(buffer, stageW, stageH, opts = null) {
        const rc = state.renderConfig || {};
        const sW = ((Number(stageW || rc.baseW) || (15 << 7)) + 1) & ~1;
        const sH = ((Number(stageH || rc.baseH) || (135 << 3)) + 1) & ~1;
        const skipWorkerPost = Boolean(opts && opts.skipWorkerProjectPost);
        const suppressLoadedEvt = Boolean(opts && opts.suppressProjectLoadedEvent);
        const workerOwnsRenderAssets = Boolean(
            global.CanvasCompositor &&
            global.CanvasCompositor.WorkerPresenter &&
            global.CanvasCompositor.WorkerPresenter.enabled
        );
        state.bassEnvelope = null;
        _lastBassKey = '';
        _bassPrepGen++;
        const bridge = window.WasmBridge;
        if (!bridge || !bridge.isReady() || !bridge.manager) {
            throw new Error('[Timeline Fatal] Native EngineManager is not ready.');
        }
        if (!skipWorkerPost && global.CanvasCompositor && global.CanvasCompositor.resetProject) {
            global.CanvasCompositor.resetProject();
        }
        const compiled = bridge.manager.loadProjectBuffer(buffer, sW, sH);
        if (!compiled || !Array.isArray(compiled.items)) {
            throw new Error('[Timeline Fatal] Native project compiler failed.');
        }
        state.durationMs = compiled.durationMs;
        bindCompiledTimeline(compiled.items);
        const decodedJsonText = (opts && typeof opts.rawJsonText === 'string' && opts.rawJsonText.length > 0)
            ? opts.rawJsonText
            : new TextDecoder().decode(buffer);
        if (!skipWorkerPost && global.CanvasCompositor && global.CanvasCompositor.setProjectJson) {
            const pctx = state.projectContext || {};
            global.CanvasCompositor.setProjectJson(decodedJsonText, sW, sH, {
                baseUrl: pctx.baseUrl || '',
                rootPath: pctx.rootPath || '',
                assetMap: getAssetUrlMap(),
                assetFiles: getAssetFileMap()
            });
        }
        if (bridge.fxRegistry && bridge.fxRegistry.getMissingCount() > 0) {
            const capturedJson = decodedJsonText;
            const fxEpoch = window.ResourceSystem ? window.ResourceSystem.currentProjectEpoch() : 0;
            bridge.fxRegistry.ensureMissingEffectsLoaded(() => {
                if (fxEpoch && window.ResourceSystem && window.ResourceSystem.currentProjectEpoch() !== fxEpoch) return;
                if (capturedJson) {
                    applyJsonMove(JSON.parse(capturedJson), capturedJson, { skipWorkerProjectPost: true });
                }
                if (typeof global.updateFrame === 'function') {
                    const tMs = (typeof global.getAccurateTimeMs === 'function') ? global.getAccurateTimeMs() : (state.currentTimeMs || 0);
                    global.updateFrame(tMs);
                }
            });
        }
        if (!state.templates && state.ram && state.ram.projectJson) {
            const p = JSON.parse(state.ram.projectJson);
            state.templates = Array.isArray(p.controls) ? p.controls : [];
        }
        for (const rec of mediaPool.values()) {
            if (rec && rec.el) {
                try { rec.el.pause(); } catch (e) { }
            }
        }
        mediaPool.clear();
        syncNativeBassHits(state.timeline);
        if (!workerOwnsRenderAssets) {
            preloadProjectFonts(state.timeline, state.templates || []);
        }
        for (const k in dirtyStats) dirtyStats[k] = 0;
        if (global.EngineClient && global.EngineClient.telemetry) global.EngineClient.telemetry.reset();
        else if (bridge.resetTelemetry) bridge.resetTelemetry();
        if (global.DebugInspector && global.DebugInspector.reset) {
            global.DebugInspector.reset();
        }
        if (timelineHasBassSource(state.timeline, decodedJsonText)) {
            prepareBass();
        }
        if (bridge.manager.readNnueCutTelemetry) {
            window.dispatchEvent(new CustomEvent('nnue-cut-move', { detail: bridge.manager.readNnueCutTelemetry() }));
        }
        const compileError = compiled.compileError || '';
        if (compileError) console.error(compileError);
        window.dispatchEvent(new CustomEvent('project-compile-error', { detail: { message: compileError } }));
        if (!suppressLoadedEvt) {
            window.dispatchEvent(new CustomEvent('project-loaded'));
        }
        return {
            timeline: state.timeline,
            durationMs: state.durationMs,
            compileError
        };
    }
    function parseTimelineProject(data, sourceJson) {
        const config = data.config || {};
        state.config = config;
        state.templates = Array.isArray(data.controls) ? data.controls : (state.templates || []);
        const rc = state.renderConfig || {};
        const stageW = ((Number(rc.baseW) || (15 << 7)) + 1) & ~1;
        const stageH = ((Number(rc.baseH) || (135 << 3)) + 1) & ~1;
        state.bassEnvelope = null;
        _lastBassKey = '';
        _bassPrepGen++;
        const bridge = window.WasmBridge;
        if (!bridge || !bridge.isReady() || !bridge.manager) {
            throw new Error('[Timeline Fatal] Native EngineManager is not ready.');
        }
        if (global.CanvasCompositor && global.CanvasCompositor.resetProject) {
            global.CanvasCompositor.resetProject();
        }
        const json = (data && typeof data === 'object') ? JSON.stringify(data) : (typeof sourceJson === 'string' ? sourceJson : JSON.stringify(data));
        const compiled = bridge.manager.loadProjectJson(json, stageW, stageH);
        if (!compiled || !Array.isArray(compiled.items)) {
            throw new Error('[Timeline Fatal] Native project compiler failed.');
        }
        if (global.CanvasCompositor && global.CanvasCompositor.setProjectJson) {
            const pctx = state.projectContext || {};
            global.CanvasCompositor.setProjectJson(json, stageW, stageH, {
                baseUrl: pctx.baseUrl || '',
                rootPath: pctx.rootPath || '',
                assetMap: getAssetUrlMap(),
                assetFiles: getAssetFileMap()
            });
        }
        if (bridge.fxRegistry && bridge.fxRegistry.getMissingCount() > 0) {
            const capturedData = data;
            const capturedJson = json;
            const fxEpoch = window.ResourceSystem ? window.ResourceSystem.currentProjectEpoch() : 0;
            bridge.fxRegistry.ensureMissingEffectsLoaded(() => {
                if (fxEpoch && window.ResourceSystem && window.ResourceSystem.currentProjectEpoch() !== fxEpoch) return;
                applyJsonMove(capturedData, capturedJson, { skipWorkerProjectPost: true });
                if (typeof global.updateFrame === 'function') {
                    const tMs = (typeof global.getAccurateTimeMs === 'function') ? global.getAccurateTimeMs() : (state.currentTimeMs || 0);
                    global.updateFrame(tMs);
                }
            });
        }
        state.durationMs = compiled.durationMs;
        bindCompiledTimeline(compiled.items);
        state.timelineMeta = {
            stylesheet: config.stylesheet || '',
            stage: data.stage || config.stage || {},
            animations: data.animations || config.animations || {}
        };
        // Reset and clear mediaPool on new project load
        for (const rec of mediaPool.values()) {
            if (rec && rec.el) {
                try { rec.el.pause(); } catch (e) { }
            }
        }
        mediaPool.clear();
        syncNativeBassHits(state.timeline);
        if (!(global.CanvasCompositor && global.CanvasCompositor.WorkerPresenter && global.CanvasCompositor.WorkerPresenter.enabled)) {
            preloadProjectFonts(state.timeline, state.templates || []);
        }
        for (const k in dirtyStats) dirtyStats[k] = 0;
        if (global.EngineClient && global.EngineClient.telemetry) global.EngineClient.telemetry.reset();
        else if (bridge.resetTelemetry) bridge.resetTelemetry();
        if (global.DebugInspector && global.DebugInspector.reset) {
            global.DebugInspector.reset();
        }
        if (timelineHasBassSource(state.timeline, data)) {
            prepareBass(data);
        }
        if (bridge.manager.readNnueCutTelemetry) {
            window.dispatchEvent(new CustomEvent('nnue-cut-move', { detail: bridge.manager.readNnueCutTelemetry() }));
        }
        const compileError = compiled.compileError || '';
        if (compileError) console.error(compileError);
        window.dispatchEvent(new CustomEvent('project-compile-error', { detail: { message: compileError } }));
        window.dispatchEvent(new CustomEvent('project-loaded'));
        return {
            config,
            controls: Array.isArray(data.controls) ? data.controls : [],
            timeline: state.timeline,
            style: Array.isArray(data.style) ? data.style : [],
            meta: state.timelineMeta,
            compileError
        };
    }
    function applyJsonMove(data, sourceJson, opts = null) {
        const config = data.config || {};
        state.config = config;
        const rc = state.renderConfig || {};
        const stageW = ((Number(rc.baseW) || (15 << 7)) + 1) & ~1;
        const stageH = ((Number(rc.baseH) || (135 << 3)) + 1) & ~1;
        const bridge = window.WasmBridge;
        if (!bridge || !bridge.isReady() || !bridge.manager) {
            return parseTimelineProject(data, sourceJson);
        }
        const json = (data && typeof data === 'object') ? JSON.stringify(data) : (typeof sourceJson === 'string' ? sourceJson : JSON.stringify(data));
        const compiled = (typeof bridge.manager.doJsonMove === 'function')
            ? bridge.manager.doJsonMove(json, stageW, stageH)
            : bridge.manager.loadProjectJson(json, stageW, stageH);
        if (!compiled || !Array.isArray(compiled.items)) {
            throw new Error('[Timeline Fatal] Native project do_edit_move failed.');
        }
        const skipWorkerPost = Boolean(opts && opts.skipWorkerProjectPost);
        if (!skipWorkerPost && global.CanvasCompositor && global.CanvasCompositor.setProjectJson) {
            const pctx = state.projectContext || {};
            global.CanvasCompositor.setProjectJson(json, stageW, stageH, {
                baseUrl: pctx.baseUrl || '',
                rootPath: pctx.rootPath || '',
                assetMap: getAssetUrlMap(),
                assetFiles: getAssetFileMap()
            });
        }
        if (bridge.fxRegistry && bridge.fxRegistry.getMissingCount() > 0) {
            const capturedData = data;
            const capturedJson = json;
            const fxEpoch = window.ResourceSystem ? window.ResourceSystem.currentProjectEpoch() : 0;
            bridge.fxRegistry.ensureMissingEffectsLoaded(() => {
                if (fxEpoch && window.ResourceSystem && window.ResourceSystem.currentProjectEpoch() !== fxEpoch) return;
                applyJsonMove(capturedData, capturedJson, { skipWorkerProjectPost: true });
                if (typeof global.updateFrame === 'function') {
                    const tMs = (typeof global.getAccurateTimeMs === 'function') ? global.getAccurateTimeMs() : (state.currentTimeMs || 0);
                    global.updateFrame(tMs);
                }
            });
        }
        state.durationMs = compiled.durationMs;
        bindCompiledTimeline(compiled.items);
        state.timelineMeta = {
            stylesheet: config.stylesheet || '',
            stage: data.stage || config.stage || {},
            animations: data.animations || config.animations || {}
        };
        syncNativeBassHits(state.timeline);
        if (timelineHasBassSource(state.timeline, data)) {
            const wantKey = computeBassConfigKey(state.timeline, data);
            if (!state.bassEnvelope || !state.bassEnvelope.sampleCount || _lastBassKey !== wantKey) {
                prepareBass(data);
            }
        }
        if (!(global.CanvasCompositor && global.CanvasCompositor.WorkerPresenter && global.CanvasCompositor.WorkerPresenter.enabled)) {
            preloadProjectFonts(state.timeline, state.templates || []);
        }
        if (global.CanvasCompositor && global.CanvasCompositor.invalidateScene) {
            global.CanvasCompositor.invalidateScene('DO_JSON_MOVE');
        }
        if (compiled.nnueCut) {
            window.dispatchEvent(new CustomEvent('nnue-cut-move', { detail: compiled.nnueCut }));
        }
        const compileError = compiled.compileError || '';
        if (compileError) console.error(compileError);
        window.dispatchEvent(new CustomEvent('project-compile-error', { detail: { message: compileError } }));
        return {
            config,
            controls: Array.isArray(data.controls) ? data.controls : [],
            timeline: state.timeline,
            style: Array.isArray(data.style) ? data.style : [],
            meta: state.timelineMeta,
            nnueCut: compiled.nnueCut || null,
            compileError
        };
    }

    /**
     * WARM PATH ATOMIC IN-PLACE MUTATION (< 100ns, Zero JSON)
     */
    function mutateSlotReg(slot, regIdx, val) {
        const bridge = window.WasmBridge;
        if (bridge && bridge.position && typeof bridge.position.mutateRegF32 === 'function') {
            bridge.position.mutateRegF32(slot, regIdx, Number(val));
            if (state.timeline && state.timeline[slot]) {
                const item = state.timeline[slot];
                switch (regIdx) {
                    case 0: item.baseX = val; break;
                    case 1: item.baseY = val; break;
                    case 2: item.baseW = val; break;
                    case 3: item.baseH = val; break;
                    case 4: item.rotateDeg = val; break;
                    case 6: item.opacity = val; break;
                    default: break;
                }
            }
            if (global.CanvasCompositor && global.CanvasCompositor.invalidateScene) {
                global.CanvasCompositor.invalidateScene('WARM_MUTATE');
            }
            return true;
        }
        return false;
    }

    function mutateSlotBit(slot, bitIdx, val) {
        const bridge = window.WasmBridge;
        if (bridge && bridge.position && typeof bridge.position.mutateBit === 'function') {
            bridge.position.mutateBit(slot, bitIdx, val ? 1 : 0);
            if (global.CanvasCompositor && global.CanvasCompositor.invalidateScene) {
                global.CanvasCompositor.invalidateScene('WARM_MUTATE_BIT');
            }
            return true;
        }
        return false;
    }

    function mutateFxParam(instanceSlot, regIdx, val) {
        const bridge = window.WasmBridge;
        if (bridge && bridge.position && typeof bridge.position.mutateFxParamF32 === 'function') {
            bridge.position.mutateFxParamF32(instanceSlot, regIdx, Number(val));
            if (global.CanvasCompositor && global.CanvasCompositor.invalidateScene) {
                global.CanvasCompositor.invalidateScene('WARM_FX_MUTATE');
            }
            return true;
        }
        return false;
    }

    function mutateFxBit(instanceSlot, bitIdx, val) {
        const bridge = window.WasmBridge;
        if (bridge && bridge.position && typeof bridge.position.mutateFxBit === 'function') {
            bridge.position.mutateFxBit(instanceSlot, bitIdx, val ? 1 : 0);
            if (global.CanvasCompositor && global.CanvasCompositor.invalidateScene) {
                global.CanvasCompositor.invalidateScene('WARM_FX_MUTATE_BIT');
            }
            return true;
        }
        return false;
    }

    function getDurationMs() {
        if (state.durationMs !== undefined && state.durationMs > 0) return state.durationMs;
        if (window.WasmBridge) {
            if (window.WasmBridge.manager && typeof window.WasmBridge.manager.getProjectDuration === 'function') {
                const d = window.WasmBridge.manager.getProjectDuration();
                if (d > 0) return d;
            }
            if (window.WasmBridge.sharedState && typeof window.WasmBridge.sharedState.getDuration === 'function') {
                const d = window.WasmBridge.sharedState.getDuration();
                if (d > 0) return d;
            }
        }
        return (state.config && state.config.durationMs) || 0;
    }
    // ------------------------------------------------------------------------
    // 5. RESOLUTION & RENDER HOOKS (Clock / rAF Hook)
    // ------------------------------------------------------------------------
    function resolvePreviewResolution(cfg, baseW, baseH, k = 1, dpr = 1) {
        if (typeof global.resolvePreviewResolution === 'function' && global.resolvePreviewResolution !== resolvePreviewResolution) {
            return global.resolvePreviewResolution(cfg, baseW, baseH, k, dpr);
        }
        const rc = state.renderConfig || {};
        const defW = ((baseW || rc.baseW || (15 << 7)) + 1) & ~1;
        const defH = ((baseH || rc.baseH || (135 << 3)) + 1) & ~1;
        return { w: defW, h: defH, source: 'fallback' };
    }
    function resetRenderStats() {
        for (const k in dirtyStats) dirtyStats[k] = 0;
    }
    function renderTimelineFrame(nowMs, container, opts) {
        opts = opts || {};
        const rc = state.renderConfig || {};
        const baseW = opts.baseW || rc.baseW || 1920;
        const baseH = opts.baseH || rc.baseH || 1080;
        const isPlaying = !!state.isPlaying;
        // 1. Browser Hardware Media Synchronization
        syncMedia(nowMs, isPlaying);
        // 2. Resolve Viewport Resolution
        const cfg = state.config || {};
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const res = resolvePreviewResolution(cfg, baseW, baseH, 1, dpr);
        const rw = (res && res.w > 0) ? res.w : (baseW > 0 ? baseW : 1920);
        const rh = (res && res.h > 0) ? res.h : (baseH > 0 ? baseH : 1080);
        // 3. 100% C++ Core Engine Execution via CanvasCompositor (Errors surface directly per Rule 11)
        if (window.CanvasCompositor && window.CanvasCompositor.compositeTimelineFrame) {
            window.CanvasCompositor.compositeTimelineFrame(
                stage, null, nowMs, rw, rh, baseW, baseH, null, opts
            );
        }
    }
    const exportFontPreloads = new WeakMap();
    async function drawTimelineFrameAsync(ctx, width, height, nowMs, ec) {
        ec = ec || {};
        const rc = state.renderConfig || {};
        const baseW = ec.baseW || rc.baseW || width;
        const baseH = ec.baseH || rc.baseH || height;
        const items = state.timeline;
        let fontPreload = exportFontPreloads.get(items);
        if (!fontPreload) {
            fontPreload = preloadProjectFonts(items, state.templates || [], false);
            exportFontPreloads.set(items, fontPreload);
        }
        await fontPreload;
        if (window.CanvasCompositor && window.CanvasCompositor.compositeTimelineFrame) {
            await window.CanvasCompositor.compositeTimelineFrame(
                stage, ctx, nowMs, width, height, baseW, baseH, null, null
            );
        }
        return 0; // ready
    }
    function drawTimelineFrame(ctx, width, height, nowMs, ec) {
        drawTimelineFrameAsync(ctx, width, height, nowMs, ec);
    }
    function resetAll() {
        pauseAllMedia();
        mediaPool.clear();
        if (window.ResourceSystem && typeof window.ResourceSystem.clearProjectAliases === 'function') {
            window.ResourceSystem.clearProjectAliases(true);
        }
        resetRenderStats();
        bindCompiledTimeline([]);
    }
    // ------------------------------------------------------------------------
    // 6. PUBLIC API EXPORTS
    // ------------------------------------------------------------------------
    const TimelineEngine = {
        resetProject() {
            for (const rec of mediaPool.values()) {
                if (rec && rec.el) {
                    rec.el.pause();
                    rec.el.src = '';
                }
            }
            mediaPool.clear();
            if (window.ResourceSystem && typeof window.ResourceSystem.clearProjectAliases === 'function') {
                window.ResourceSystem.clearProjectAliases(true);
            }
            resetRenderStats();
            bindCompiledTimeline([]);
            state.timelineMeta = {};
            state.durationMs = 0;
            state.bassEnvelope = null;
        },
        resetRenderStats,
        loadProjectBuffer: loadTimelineProjectBuffer,
        parseProject: parseTimelineProject,
        resetStageCache: () => {},
        renderFrame: renderTimelineFrame,
        drawFrame: drawTimelineFrame,
        drawFrameAsync: drawTimelineFrameAsync,
        drawTextFrame: drawTimelineFrame,
        disposeExport: () => {},
        applyJsonMove,
        mutateSlotReg,
        mutateSlotBit,
        mutateFxParam,
        mutateFxBit,
        preloadAssets,
        prepareBass,
        buildExportAudio,
        buildWaveformBuffer,
        buildHighResAudioBuffer,
        audioSources,
        getDurationMs,
        registerAssetBlob,
        unregisterAssetBlob,
        getAssetBlob,
        getAssetUrlMap,
        getAssetFileMap,
        getFxState: () => ({}),
        FX_BIT: {},
        reset: resetAll,
        resolvePreviewResolution,
        getPreviewResolution: (cfg) => {
            const rc = state.renderConfig || {};
            return resolvePreviewResolution(cfg || state.config, rc.baseW || 1920, rc.baseH || 1080, 1, 1);
        },
        isGLEffect: () => true,
        dirtyStats,
        computeFrameZobrist: () => 0n,
        pauseMedia: pauseAllMedia,
        setPlaybackRate: setAllPlaybackRate,
        getTimelineItem: (slot) => (state.timeline && state.timeline[slot]) || null,
        hasTimelineItems: () => Array.isArray(state.timeline) && state.timeline.length > 0,
        getStage: () => stage,
        getExportStage: () => stage,
        resolveSrc,
        syncMedia,
        unlockAudio,
        preloadProjectFonts,
        loadProject: parseTimelineProject,
        parseProject: parseTimelineProject,
        getPlaybackMediaTimeMs,
        applyVolumeEnvelope,
        mediaPool,
        options: OPT,
        refreshFx: () => {}
    };
    global.renderTimelineFrame = renderTimelineFrame;
    global.parseTimelineProject = parseTimelineProject;
    global.TimelineEngine = TimelineEngine;
    if (typeof module !== 'undefined' && module.exports) {
        module.exports = TimelineEngine;
    }
})();
