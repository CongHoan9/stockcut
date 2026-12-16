// ============================================================================
// js/media-drawer.js — Virtualized Global Media Store (10,000+ Media Scale)
//   • O(viewport) DOM recycling via StockCutUI.VirtualGrid (Video, Image, Audio)
//   • O(1) lookup Maps (zero O(N^2) .some() / querySelectorAll scans)
//   • Deferred idle hydration for fast cold startup
//   • Kind-agnostic missing-file reporting (console-only via ResourceSystem)
//   • Static-web-first + C:/.stockcut unified link_map & IndexedDB user_vault
// ============================================================================
(function (global) {
    'use strict';

    const mediaStore = {
        video: [],
        image: [],
        audio: []
    };
    const mediaByPath = {
        video: new Map(),
        image: new Map(),
        audio: new Map()
    };
    const filteredStore = {
        video: [],
        image: [],
        audio: []
    };
    const virtualGrids = {
        video: null,
        image: null,
        audio: null
    };

    let activeTab = 'video';
    let mediaSearchQuery = '';
    let audioGenreFilter = 'all';
    let audioSearchQuery = '';
    let previewAudio = null;
    let playingAudioPath = '';
    let playingAudioRow = null;
    let activeVideoPreview = null;
    let activeVideoPreviewCard = null;
    let isDbInitialized = false;
    let initStorePromise = null;
    let pendingRefreshRaf = 0;
    const dirtyTabs = new Set();

    const ASSET_EXTENSIONS = {
        video: new Set(['mp4', 'webm', 'mov', 'mkv', 'avi', 'm4v']),
        image: new Set(['png', 'jpg', 'jpeg', 'webp', 'gif', 'svg', 'bmp', 'avif']),
        audio: new Set(['mp3', 'wav', 'm4a', 'ogg', 'flac', 'aac', 'wma', 'opus'])
    };

    const AUDIO_CARD_GRADIENTS = [
        'linear-gradient(135deg, #1e3a8a, #06b6d4)',
        'linear-gradient(135deg, #7c2d12, #f59e0b)',
        'linear-gradient(135deg, #4c1d95, #ec4899)',
        'linear-gradient(135deg, #064e3b, #10b981)',
        'linear-gradient(135deg, #831843, #f43f5e)'
    ];

    function inferMediaType(item, fallback = 'video') {
        const ext = String(item && (item.name || item.path || item.src) || '').split('?')[0].split('.').pop().toLowerCase();
        if (ASSET_EXTENSIONS.audio.has(ext)) return 'audio';
        if (ASSET_EXTENSIONS.image.has(ext)) return 'image';
        if (ASSET_EXTENSIONS.video.has(ext)) return 'video';
        const t = String(item && (item.type || item.kind) || '').toLowerCase();
        if (t === 'video' || t === 'image' || t === 'audio') return t;
        return fallback;
    }

    function normalizeMediaKey(p) {
        return String(p || '').trim().replace(/\\/g, '/');
    }

    function prepareSearchFields(item) {
        if (!item) return;
        const name = item.name || '';
        const title = item.title || '';
        const artist = item.artist || '';
        const genre = item.genre || item.audioGenre || '';
        item._search = `${name} ${title} ${artist} ${genre}`.toLowerCase();
        item._genreLower = String(genre || item.type || 'all').toLowerCase();
        item._artistLower = String(artist || '').toLowerCase();
    }

    function stopVideoPreview() {
        if (!activeVideoPreview) return;
        try {
            activeVideoPreview.pause();
            activeVideoPreview.removeAttribute('src');
            activeVideoPreview.load();
        } catch (_) {}
        activeVideoPreview.style.display = 'none';
        activeVideoPreview = null;
        activeVideoPreviewCard = null;
    }

    // ========================================================================
    // 1. PERSISTENCE (.stockcut DiskBridge + Unified LinkMap + IndexedDB Vault)
    // ========================================================================
    async function dbSaveItem(item) {
        if (!item) return;
        const isBuiltin = Boolean(item.isAsset) || (typeof window.isBuiltinServerAsset === 'function'
            ? window.isBuiltinServerAsset(item.path)
            : /^\/?Asset\//i.test(item.path || ''));
        if (window.ResourceSystem && window.ResourceSystem.linkMap && item.path) {
            window.ResourceSystem.linkMap.upsert({
                key: item.path,
                kind: item.type,
                origin: item.isOnline ? 'url' : (isBuiltin ? 'builtin' : (item.fileHandle ? 'handle' : 'disk')),
                target: (item.url && !item.url.startsWith('blob:')) ? item.url : '',
                absPath: item.path,
                name: item.name,
                size: item.size || 0,
                missing: false
            }, !isBuiltin);
        }
        if (isBuiltin) return;
        if (item.fileHandle && window.ResourceSystem && typeof window.ResourceSystem.persistUserVaultEntry === 'function') {
            window.ResourceSystem.persistUserVaultEntry({
                key: item.path,
                path: item.path,
                name: item.name,
                type: item.type,
                size: item.size || 0,
                handle: item.fileHandle,
                url: (item.url && !item.url.startsWith('blob:')) ? item.url : ''
            }).catch(() => {});
        }
        if (!window.StockCutDiskBridge || !window.StockCutDiskBridge.isAvailable || !window.StockCutDiskBridge.isAvailable()) return;
        const record = {
            id: item.id,
            name: item.name,
            path: item.path,
            src: item.src || item.path,
            type: item.type,
            size: item.size || 0,
            duration: item.duration || 0,
            title: item.title || item.name,
            artist: item.artist || '',
            thumb: (item.thumb && !item.thumb.startsWith('blob:')) ? item.thumb : null,
            isOnline: !!item.isOnline,
            scope: 'local',
            addedAt: item.addedAt || Date.now()
        };
        await window.StockCutDiskBridge.addLinks(record).catch(() => {});
    }

    async function dbGetAllItems() {
        if (!window.StockCutDiskBridge || typeof window.StockCutDiskBridge.bootstrap !== 'function') {
            return [];
        }
        const boot = await window.StockCutDiskBridge.bootstrap();
        if (!boot) return [];
        const media = Array.isArray(boot.media) ? boot.media : [];
        const audio = Array.isArray(boot.audio) ? boot.audio : [];
        return [...media, ...audio];
    }

    async function dbDeleteItem(idOrPath) {
        if (!idOrPath) return;
        if (window.ResourceSystem && window.ResourceSystem.linkMap) {
            window.ResourceSystem.linkMap.remove(idOrPath);
        }
        if (window.StockCutDiskBridge && window.StockCutDiskBridge.isAvailable && window.StockCutDiskBridge.isAvailable()) {
            await window.StockCutDiskBridge.removeLink(idOrPath).catch(() => {});
        }
    }

    function registerAssetWithEngine(path, name, blobUrl, descriptor = null, activateStream = false) {
        if (activateStream && path && /\.(mp4|mov|m4v|webm|mkv)$/i.test(path) &&
            window.WasmBridge && window.WasmBridge.stream && typeof window.WasmBridge.stream.registerSource === 'function') {
            try {
                const desc = descriptor || { url: blobUrl || path };
                window.WasmBridge.stream.registerSource(path, desc);
            } catch (err) {
                console.warn('[MediaDrawer] Stream registerSource warning:', err);
            }
        }
        if (!window.TimelineEngine || typeof window.TimelineEngine.registerAssetBlob !== 'function' || !blobUrl) return;
        if (path) {
            window.TimelineEngine.registerAssetBlob(path, blobUrl, descriptor || undefined);
        } else if (name) {
            window.TimelineEngine.registerAssetBlob(name, blobUrl, descriptor || undefined);
        }
    }

    function unregisterAssetWithEngine(path, name) {
        if (!window.TimelineEngine || typeof window.TimelineEngine.unregisterAssetBlob !== 'function') return;
        if (path) window.TimelineEngine.unregisterAssetBlob(path);
        if (name) window.TimelineEngine.unregisterAssetBlob(name);
        if (path && path.startsWith('/')) window.TimelineEngine.unregisterAssetBlob(path.substring(1));
        if (path && path.startsWith('/Asset/')) window.TimelineEngine.unregisterAssetBlob(path.replace(/^\/Asset\//, ''));
    }

    // ========================================================================
    // 2. O(1) STORE INSERTION & BATCHED VIRTUAL GRID REFRESH
    // ========================================================================
    function addItemToStore(item, prepend = false) {
        if (!item || !item.path) return false;
        const type = inferMediaType(item, item.type || 'video');
        if (!mediaStore[type]) return false;
        item.type = type;
        const key = normalizeMediaKey(item.path);
        if (!key) return false;
        if (item.missingOnDisk) {
            if (window.ResourceSystem && typeof window.ResourceSystem.reportMissingResource === 'function') {
                window.ResourceSystem.reportMissingResource(item.path, item.url || item.path, 'deleted_on_disk', false, type);
            }
            return false;
        }
        prepareSearchFields(item);
        const map = mediaByPath[type];
        if (map.has(key)) {
            if (!prepend) return false;
            const existing = map.get(key);
            const idx = mediaStore[type].indexOf(existing);
            if (idx >= 0) mediaStore[type].splice(idx, 1);
        }
        map.set(key, item);
        if (prepend) mediaStore[type].unshift(item);
        else mediaStore[type].push(item);
        scheduleTabRefresh(type);
        return true;
    }

    function removeItemFromStore(type, pathOrId) {
        if (!mediaStore[type] || !pathOrId) return false;
        const key = normalizeMediaKey(pathOrId);
        let target = mediaByPath[type].get(key);
        if (!target) {
            target = mediaStore[type].find(x => x.id === pathOrId || normalizeMediaKey(x.path) === key);
        }
        if (!target) return false;
        mediaByPath[type].delete(normalizeMediaKey(target.path));
        const idx = mediaStore[type].indexOf(target);
        if (idx >= 0) mediaStore[type].splice(idx, 1);
        scheduleTabRefresh(type);
        return true;
    }

    function scheduleTabRefresh(type) {
        dirtyTabs.add(type);
        if (pendingRefreshRaf) return;
        pendingRefreshRaf = requestAnimationFrame(() => {
            pendingRefreshRaf = 0;
            const list = Array.from(dirtyTabs);
            dirtyTabs.clear();
            for (let i = 0; i < list.length; i++) {
                refreshVirtualTab(list[i], false);
            }
        });
    }

    function computeFilteredList(type) {
        const src = mediaStore[type] || [];
        if (type === 'audio') {
            const g = audioGenreFilter;
            const q = audioSearchQuery;
            if ((!g || g === 'all' || g === 'recommend' || g === 'recommended') && !q) {
                filteredStore.audio = src;
                return src;
            }
            const out = [];
            for (let i = 0; i < src.length; i++) {
                const it = src[i];
                const genreOk = (!g || g === 'all' || g === 'recommend' || g === 'recommended') ||
                    it._genreLower === g ||
                    it._genreLower.includes(g) ||
                    it._artistLower.includes(g);
                const queryOk = !q || it._search.includes(q);
                if (genreOk && queryOk) out.push(it);
            }
            filteredStore.audio = out;
            return out;
        }
        const q = mediaSearchQuery;
        if (!q) {
            filteredStore[type] = src;
            return src;
        }
        const out = [];
        for (let i = 0; i < src.length; i++) {
            if (src[i]._search.includes(q)) out.push(src[i]);
        }
        filteredStore[type] = out;
        return out;
    }

    function refreshItemInGrid(type, item) {
        const vg = virtualGrids[type];
        if (!vg || !item) return;
        const list = filteredStore[type];
        const idx = list.indexOf(item);
        if (idx >= 0) vg.refreshItem(idx);
    }

    // ========================================================================
    // 3. METADATA & PARSER HELPERS
    // ========================================================================
    function formatTime(sec) {
        if (!Number.isFinite(sec) || sec <= 0) return '--:--';
        const m = Math.floor(sec / 60);
        const s = Math.floor(sec % 60);
        return `${m}:${s < 10 ? '0' : ''}${s}`;
    }

    function parseAudioMeta(fileName) {
        const clean = String(fileName || '').replace(/\.[^/.]+$/, '').trim();
        const sepMatch = clean.match(/\s+[-–—]\s+/);
        if (sepMatch) {
            const idx = sepMatch.index;
            const artist = clean.substring(0, idx).trim();
            const title = clean.substring(idx + sepMatch[0].length).trim();
            if (artist && title) return { artist, title };
        }
        return {
            artist: 'Unknown Artist',
            title: clean || 'Unknown Audio'
        };
    }

    async function readId3v1(file) {
        if (!file || file.size < 128) return null;
        try {
            const slice = file.slice(file.size - 128, file.size);
            const buffer = await slice.arrayBuffer();
            const bytes = new Uint8Array(buffer);
            const tag = String.fromCharCode(bytes[0], bytes[1], bytes[2]);
            if (tag === 'TAG') {
                const dec = new TextDecoder('utf-8');
                const title = dec.decode(bytes.subarray(3, 33)).replace(/\0+$/, '').trim();
                const artist = dec.decode(bytes.subarray(33, 63)).replace(/\0+$/, '').trim();
                if (title) return { title, artist: artist || 'Unknown Artist' };
            }
        } catch (_) {}
        return null;
    }

    function getAudioDuration(url, rawPath = '') {
        return new Promise((resolve) => {
            const isFileObj = (url instanceof File || url instanceof Blob);
            const resolvedUrl = isFileObj ? URL.createObjectURL(url) : url;
            const a = new Audio();
            a.preload = 'metadata';
            let done = false;
            const finish = (d) => {
                if (done) return;
                done = true;
                clearTimeout(timer);
                a.onloadedmetadata = null;
                a.onerror = null;
                a.removeAttribute('src');
                a.load();
                if (isFileObj) {
                    try { URL.revokeObjectURL(resolvedUrl); } catch (_) {}
                }
                resolve(Number.isFinite(d) && d > 0 ? d : 0);
            };
            a.onloadedmetadata = () => finish(a.duration);
            a.onerror = () => {
                if (!isFileObj && window.ResourceSystem && typeof window.ResourceSystem.reportMissingResource === 'function') {
                    window.ResourceSystem.reportMissingResource(rawPath || resolvedUrl, resolvedUrl, 'audio_metadata_error', false, 'audio');
                }
                finish(0);
            };
            const timer = setTimeout(() => finish(0), 2500);
            a.src = resolvedUrl;
        });
    }

    function getVideoMeta(url, rawPath = '') {
        return new Promise((resolve) => {
            const isFileObj = (url instanceof File || url instanceof Blob);
            const resolvedUrl = isFileObj ? URL.createObjectURL(url) : url;
            const v = document.createElement('video');
            v.preload = 'metadata';
            v.muted = true;
            v.playsInline = true;
            if (!isFileObj && resolvedUrl && (resolvedUrl.startsWith('http://') || resolvedUrl.startsWith('https://'))) {
                try {
                    if (new URL(resolvedUrl).origin !== window.location.origin) {
                        v.crossOrigin = 'anonymous';
                    }
                } catch (_) {}
            }
            let done = false;
            let capturedFallback = null;
            const captureCurrentFrame = () => {
                if (v.readyState < 2 || v.videoWidth <= 0 || v.videoHeight <= 0) return null;
                try {
                    const cv = document.createElement('canvas');
                    cv.width = 160;
                    cv.height = 90;
                    const ctx = cv.getContext('2d');
                    ctx.drawImage(v, 0, 0, cv.width, cv.height);
                    return cv.toDataURL('image/jpeg', 0.72);
                } catch (drawErr) {
                    console.warn('[MediaDrawer] Video thumbnail draw skipped:', drawErr);
                    return null;
                }
            };
            const finish = (meta) => {
                if (done) return;
                done = true;
                clearTimeout(timer);
                v.onloadedmetadata = null;
                v.onloadeddata = null;
                v.onseeked = null;
                v.onerror = null;
                v.removeAttribute('src');
                v.load();
                if (isFileObj) {
                    try { URL.revokeObjectURL(resolvedUrl); } catch (revErr) { console.warn('[MediaDrawer] Revoke warning:', revErr); }
                }
                resolve(meta);
            };
            let seekIssued = false;
            v.onloadedmetadata = () => {
                const dur = Number.isFinite(v.duration) && v.duration > 0 ? v.duration : 0;
                const targetTime = Math.min(0.8, dur * 0.15);
                if (targetTime > 0.02) {
                    seekIssued = true;
                    v.currentTime = targetTime;
                }
            };
            v.onloadeddata = () => {
                if (!capturedFallback) capturedFallback = captureCurrentFrame();
                if (!seekIssued && capturedFallback) {
                    finish({ duration: v.duration || 0, thumb: capturedFallback });
                }
            };
            v.onseeked = () => {
                const finalizeSeek = () => {
                    const thumb = captureCurrentFrame() || capturedFallback;
                    finish({ duration: v.duration || 0, thumb });
                };
                if (typeof v.requestVideoFrameCallback === 'function') {
                    v.requestVideoFrameCallback(finalizeSeek);
                } else {
                    finalizeSeek();
                }
            };
            v.onerror = () => {
                if (!isFileObj && window.ResourceSystem && typeof window.ResourceSystem.reportMissingResource === 'function') {
                    window.ResourceSystem.reportMissingResource(rawPath || resolvedUrl, resolvedUrl, 'video_metadata_error', false, 'video');
                }
                finish({ duration: 0, thumb: null });
            };
            const timer = setTimeout(() => finish({ duration: v.duration || 0, thumb: capturedFallback || captureCurrentFrame() }), 3500);
            v.src = resolvedUrl;
        });
    }

    async function readId3MetaAndPicture(fileOrUrl) {
        if (!fileOrUrl) return null;
        try {
            let buffer;
            if (fileOrUrl instanceof File || fileOrUrl instanceof Blob) {
                buffer = await fileOrUrl.slice(0, 524288).arrayBuffer();
            } else if (typeof fileOrUrl === 'string') {
                const resp = await fetch(fileOrUrl, { headers: { Range: 'bytes=0-262143' } });
                if (!resp.ok) return null;
                buffer = await resp.arrayBuffer();
            } else {
                return null;
            }
            const bytes = new Uint8Array(buffer);
            if (bytes[0] === 0x49 && bytes[1] === 0x44 && bytes[2] === 0x33) {
                const version = bytes[3];
                const tagSize = ((bytes[6] & 0x7F) << 21) | ((bytes[7] & 0x7F) << 14) | ((bytes[8] & 0x7F) << 7) | (bytes[9] & 0x7F);
                let offset = 10;
                const maxOffset = Math.min(bytes.length, 10 + tagSize);
                let title = null;
                let artist = null;
                let coverUrl = null;
                while (offset + 10 < maxOffset) {
                    const frameId = String.fromCharCode(bytes[offset], bytes[offset + 1], bytes[offset + 2], bytes[offset + 3]);
                    let frameSize = version === 4
                        ? ((bytes[offset + 4] & 0x7F) << 21) | ((bytes[offset + 5] & 0x7F) << 14) | ((bytes[offset + 6] & 0x7F) << 7) | (bytes[offset + 7] & 0x7F)
                        : (bytes[offset + 4] << 24) | (bytes[offset + 5] << 16) | (bytes[offset + 6] << 8) | bytes[offset + 7];
                    offset += 10;
                    if (frameSize <= 0 || offset + frameSize > bytes.length) break;
                    if (frameId === 'APIC') {
                        const enc = bytes[offset];
                        let p = offset + 1;
                        let mimeEnd = p;
                        while (mimeEnd < offset + frameSize && bytes[mimeEnd] !== 0) mimeEnd++;
                        const mime = new TextDecoder('iso-8859-1').decode(bytes.subarray(p, mimeEnd)) || 'image/jpeg';
                        p = mimeEnd + 2;
                        if (enc === 1 || enc === 2) {
                            while (p + 1 < offset + frameSize && !(bytes[p] === 0 && bytes[p + 1] === 0)) p += 2;
                            p += 2;
                        } else {
                            while (p < offset + frameSize && bytes[p] !== 0) p++;
                            p += 1;
                        }
                        if (p < offset + frameSize) {
                            const blob = new Blob([bytes.subarray(p, offset + frameSize)], { type: mime });
                            coverUrl = URL.createObjectURL(blob);
                        }
                    } else if (frameId === 'TIT2') {
                        title = new TextDecoder('utf-8').decode(bytes.subarray(offset + 1, offset + frameSize)).replace(/\0+$/, '').trim();
                    } else if (frameId === 'TPE1') {
                        artist = new TextDecoder('utf-8').decode(bytes.subarray(offset + 1, offset + frameSize)).replace(/\0+$/, '').trim();
                    }
                    offset += frameSize;
                }
                return { title, artist, coverUrl };
            }
        } catch (_) {}
        return null;
    }

    // ========================================================================
    // 4. INDEPENDENT PER-TYPE ASYNC METADATA QUEUES (ZERO CROSS-LIST BLOCKING)
    // ========================================================================
    let mediaStartupSettled = true;
    const mediaMetaQueues = {
        video: null,
        audio: null
    };

    function isElementVisibleInLayout(el) {
        return Boolean(el && el.isConnected && el.offsetParent !== null);
    }

    function isItemMetaReady(item) {
        if (!item || item._metaLoaded || item._synthetic) return true;
        if (item.type === 'image') {
            item._metaLoaded = true;
            return true;
        }
        if ((item.type === 'video' && item.duration && item.thumb) ||
            (item.type === 'audio' && item.duration && item.thumb)) {
            item._metaLoaded = true;
            return true;
        }
        return false;
    }

    function runItemMetaProbe(item) {
        if (!item || item._metaLoading || isItemMetaReady(item)) return Promise.resolve();
        if (window.ResourceSystem && typeof window.ResourceSystem.isResourceMissing === 'function' && window.ResourceSystem.isResourceMissing(item.path)) {
            item._metaLoaded = true;
            return Promise.resolve();
        }
        const rawSrc = item.file || item.blobUrl || item.path;
        if (!rawSrc) return Promise.resolve();
        const src = (rawSrc instanceof File || rawSrc instanceof Blob)
            ? rawSrc
            : ((window.resolveFileUrl ? window.resolveFileUrl(rawSrc) : rawSrc) || rawSrc);

        if (item.type === 'video' && (!item.duration || !item.thumb)) {
            item._metaLoading = true;
            return getVideoMeta(src, item.path).then(meta => {
                item._metaLoading = false;
                item._metaLoaded = true;
                let updated = false;
                if (meta.duration && !item.duration) { item.duration = meta.duration; updated = true; }
                if (meta.thumb && !item.thumb) { item.thumb = meta.thumb; updated = true; }
                if (updated) {
                    refreshItemInGrid('video', item);
                    // Persist metadata in background — NEVER block the next video thumbnail slot on disk POST!
                    if (!item.isAsset) {
                        dbSaveItem(item).catch((saveErr) => {
                            console.warn('[MediaDrawer] Background video meta persist warning:', saveErr);
                        });
                    }
                }
            }, (err) => {
                item._metaLoading = false;
                console.warn('[MediaDrawer] Video meta probe failed:', src, err);
            });
        }
        if (item.type === 'audio' && (!item.duration || !item.thumb)) {
            item._metaLoading = true;
            // Probe duration & ID3 cover concurrently (0 serial wait between duration and ID3!)
            return Promise.all([
                getAudioDuration(src, item.path),
                readId3MetaAndPicture(src)
            ]).then(([dur, meta]) => {
                item._metaLoading = false;
                item._metaLoaded = true;
                if (dur) item.duration = dur;
                if (meta) {
                    if (meta.title && (!item.title || item.title === 'Unknown Audio')) item.title = meta.title;
                    if (meta.artist && (!item.artist || item.artist === 'Unknown Artist')) item.artist = meta.artist;
                    if (meta.coverUrl && !item.thumb) item.thumb = meta.coverUrl;
                    prepareSearchFields(item);
                }
                refreshItemInGrid('audio', item);
                if (!item.isAsset) {
                    dbSaveItem(item).catch((saveErr) => {
                        console.warn('[MediaDrawer] Background audio meta persist warning:', saveErr);
                    });
                }
            }, (err) => {
                item._metaLoading = false;
                console.warn('[MediaDrawer] Audio meta probe failed:', src, err);
            });
        }
        item._metaLoaded = true;
        return Promise.resolve();
    }

    function ensureMediaMetaQueue(type) {
        const lane = (type === 'audio') ? 'audio' : 'video';
        if (mediaMetaQueues[lane]) return mediaMetaQueues[lane];
        mediaMetaQueues[lane] = (typeof window.createVisibleTaskQueue === 'function')
            ? window.createVisibleTaskQueue({
                concurrency: 3,
                rootMargin: '120px 0px',
                isVisible: (el) => mediaStartupSettled && (!el || isElementVisibleInLayout(el)),
                isDone: (item) => isItemMetaReady(item),
                runTask: (item) => runItemMetaProbe(item)
            })
            : null;
        return mediaMetaQueues[lane];
    }

    function flushVisibleMediaMeta() {
        if (!mediaStartupSettled) return;
        const vq = ensureMediaMetaQueue('video');
        if (vq) vq.flushDeferred();
        const aq = ensureMediaMetaQueue('audio');
        if (aq) aq.flushDeferred();
    }

    function enqueueItemMeta(item, el, highPriority = false) {
        if (isItemMetaReady(item) || item._metaLoading) return;
        if (highPriority) mediaStartupSettled = true;
        const q = ensureMediaMetaQueue(item.type);
        if (q) q.enqueue(item, el, highPriority);
        else runItemMetaProbe(item);
    }

    // ========================================================================
    // 5. INDEPENDENT NON-BLOCKING HYDRATION (EACH LIST STREAMS IMMEDIATELY!)
    // ========================================================================
    function syncGlobalUrlsToWorker() {
        if (window.CanvasCompositor && typeof window.CanvasCompositor.syncAssetUrls === 'function' &&
            window.ResourceSystem && typeof window.ResourceSystem.getAssetUrlMap === 'function') {
            const pctx = (window.state && window.state.projectContext) || {};
            window.CanvasCompositor.syncAssetUrls(
                window.ResourceSystem.getAssetUrlMap(),
                pctx.baseUrl || '',
                pctx.rootPath || '',
                window.ResourceSystem.getAssetFileMap()
            );
        }
    }

    async function loadRootAssetCatalog() {
        if (!window.ResourceSystem) return;
        await window.ResourceSystem.loadManifest('Asset/manifest.json');
        ['video', 'image', 'audio'].forEach((type) => {
            const list = window.ResourceSystem.list(type);
            for (let i = 0; i < list.length; i++) {
                const asset = list[i];
                if (!asset || !asset.path) continue;
                const realType = inferMediaType(asset, type);
                if (realType !== type) continue;
                addItemToStore(asset, false);
            }
            refreshVirtualTab(type, false);
        });
        syncGlobalUrlsToWorker();
    }

    async function initGlobalMediaStore(force = false) {
        if (initStorePromise && !force) return initStorePromise;
        if (isDbInitialized && !force) return Promise.resolve();
        isDbInitialized = true;
        if (force) {
            mediaStore.video = [];
            mediaStore.image = [];
            mediaStore.audio = [];
            mediaByPath.video.clear();
            mediaByPath.image.clear();
            mediaByPath.audio.clear();
        }
        initStorePromise = (async () => {
            // Stream A (User Disk Links from T=0 bootstrap) and Stream B (Built-in Asset Catalog)
            // run in parallel and EACH flushes its own tabs immediately without waiting for the other!
            const dbTask = (async () => {
                try {
                    const savedItems = await dbGetAllItems();
                    const touched = new Set();
                    for (let i = 0; i < savedItems.length; i++) {
                        const item = savedItems[i];
                        if (!item || !item.path) continue;
                        if (item.missingOnDisk) {
                            if (window.ResourceSystem && typeof window.ResourceSystem.reportMissingResource === 'function') {
                                window.ResourceSystem.reportMissingResource(item.path, item.url || item.path, 'deleted_on_disk', false, inferMediaType(item));
                            }
                            continue;
                        }
                        item.type = inferMediaType(item, item.type || 'video');
                        const streamUrl = (window.resolveFileUrl ? window.resolveFileUrl(item.path) : item.path) || item.path;
                        item.blobUrl = streamUrl;
                        item.url = streamUrl;
                        if (item.type === 'image' && !item.thumb) item.thumb = streamUrl;
                        registerAssetWithEngine(item.path, item.name, streamUrl, { url: streamUrl, isProjectFile: false });
                        if (addItemToStore(item, false)) touched.add(item.type);
                    }
                    touched.forEach((t) => refreshVirtualTab(t, false));
                    if (touched.size > 0) syncGlobalUrlsToWorker();
                } catch (e) {
                    console.warn('[MediaDrawer] Lỗi nạp store:', e);
                }
            })();
            const assetTask = loadRootAssetCatalog();
            await Promise.all([dbTask, assetTask]);
        })();
        return initStorePromise;
    }

    function ensureLoaded() {
        return initGlobalMediaStore(false);
    }

    // ========================================================================
    // 6. IMPORT FILES / PROJECT SCAN / ONLINE URL
    // ========================================================================
    async function importFiles(files, isUserAction = true) {
        if (!files || !files.length) return;
        await ensureLoaded();
        let lastType = activeTab;
        let count = 0;
        for (const file of Array.from(files)) {
            const type = inferMediaType({ name: file.name }, activeTab);
            lastType = type;

            let realDiskPath = file.path ? String(file.path).replace(/\\/g, '/') : '';
            if (!realDiskPath && window.StockCutDiskBridge && window.StockCutDiskBridge.isAvailable && window.StockCutDiskBridge.isAvailable()) {
                realDiskPath = await window.StockCutDiskBridge.resolveLocalFile(file.name, file.size || 0);
            }
            const absPath = realDiskPath || `local/${type}/${file.name}`;
            const streamUrl = realDiskPath
                ? (window.resolveFileUrl ? window.resolveFileUrl(realDiskPath) : `/@fs/${realDiskPath}`)
                : URL.createObjectURL(file);
            if (!realDiskPath && window.registerUserFileUrl) {
                window.registerUserFileUrl(absPath, streamUrl);
            }
            registerAssetWithEngine(absPath, file.name, streamUrl, {
                url: streamUrl,
                file,
                blob: file,
                size: file.size || 0,
                isProjectFile: false
            });
            const item = {
                id: 'media_' + Date.now() + '_' + Math.random().toString(36).slice(2, 7),
                name: file.name,
                path: absPath,
                src: absPath,
                type,
                size: file.size,
                file,
                blobUrl: streamUrl,
                url: streamUrl,
                duration: 0,
                thumb: type === 'image' ? streamUrl : null,
                isOnline: false,
                isAsset: false,
                scope: 'local',
                addedAt: Date.now()
            };
            if (type === 'audio') {
                const parsed = parseAudioMeta(file.name);
                item.title = parsed.title;
                item.artist = parsed.artist;
                readId3v1(file).then(id3 => {
                    if (id3 && id3.title) item.title = id3.title;
                    if (id3 && id3.artist) item.artist = id3.artist;
                    prepareSearchFields(item);
                    dbSaveItem(item);
                    refreshItemInGrid('audio', item);
                }).catch(() => {});
            }
            addItemToStore(item, true);
            await dbSaveItem(item);
            count++;
        }
        if (lastType !== activeTab && files.length === 1) {
            switchTab(lastType);
        } else {
            refreshVirtualTab(activeTab, true);
        }
        if (isUserAction && UI.statusText && count > 0) {
            UI.statusText.innerText = `Đã lưu ${count} tài nguyên vào .stockcut`;
            UI.statusText.classList.add('is-success');
            setTimeout(() => UI.statusText.classList.remove('is-success'), 3000);
        }
    }

    async function scanProjectFiles(dirHandle, onFileFound) {
        if (!dirHandle) return;
        try {
            for await (const [name, handle] of dirHandle.entries()) {
                if (name.startsWith('.') || name === 'node_modules' || name === '__pycache__') continue;
                if (handle.kind === 'directory') {
                    await scanProjectFiles(handle, onFileFound);
                } else if (handle.kind === 'file') {
                    const ext = name.split('.').pop().toLowerCase();
                    if (ASSET_EXTENSIONS.video.has(ext) || ASSET_EXTENSIONS.image.has(ext) || ASSET_EXTENSIONS.audio.has(ext)) {
                        try {
                            const f = await handle.getFile();
                            if (typeof onFileFound === 'function') await onFileFound(f, handle);
                        } catch (err) {
                            if (window.ResourceSystem && typeof window.ResourceSystem.reportMissingResource === 'function') {
                                window.ResourceSystem.reportMissingResource(`${dirHandle.name}/${name}`, '', err && err.name ? err.name : 'file_read_error');
                            }
                        }
                    }
                }
            }
        } catch (_) {}
    }

    async function syncProjectMedia(dirHandle) {
        if (!dirHandle) return;
        try {
            await scanProjectFiles(dirHandle, async (file, fileHandle) => {
                const type = inferMediaType({ name: file.name }, '');
                if (!type || !mediaStore[type]) return;
                const logicalPath = `${dirHandle.name || 'project'}/${file.name}`;
                if (mediaByPath[type].has(normalizeMediaKey(logicalPath))) return;
                const blobUrl = URL.createObjectURL(file);
                registerAssetWithEngine(logicalPath, file.name, blobUrl, {
                    handle: fileHandle || null,
                    file,
                    blob: file,
                    url: blobUrl,
                    size: file.size,
                    isProjectFile: false
                });
                const parsed = type === 'audio' ? parseAudioMeta(file.name) : { title: file.name, artist: '' };
                const record = {
                    id: 'proj_' + Date.now() + '_' + Math.random().toString(36).slice(2, 7),
                    name: file.name,
                    path: logicalPath,
                    src: logicalPath,
                    type,
                    size: file.size,
                    file,
                    fileHandle: fileHandle || null,
                    blobUrl,
                    url: blobUrl,
                    duration: 0,
                    thumb: type === 'image' ? blobUrl : null,
                    title: parsed.title,
                    artist: parsed.artist,
                    isOnline: false,
                    isProjectFile: false,
                    projectDir: dirHandle.name || 'project',
                    addedAt: Date.now()
                };
                addItemToStore(record, false);
                dbSaveItem(record);
                if (type === 'audio') {
                    readId3v1(file).then(id3 => {
                        if (id3 && id3.title) record.title = id3.title;
                        if (id3 && id3.artist) record.artist = id3.artist;
                        prepareSearchFields(record);
                        dbSaveItem(record);
                        refreshItemInGrid('audio', record);
                    }).catch(() => {});
                }
            });
        } catch (e) {
            console.warn('[MediaDrawer] syncProjectMedia error:', e);
        }
    }

    async function handleOnlineUrlInput(url) {
        if (!url || typeof url !== 'string') return;
        const clean = url.trim();
        if (!clean) return;
        if (!/^(https?:|data:|\/)/i.test(clean)) {
            console.warn('[MediaDrawer] Đường dẫn URL không hợp lệ:', clean);
            return;
        }
        await ensureLoaded();
        const noQuery = clean.split('?')[0].split('#')[0];
        const type = inferMediaType({ name: noQuery }, activeTab);
        let name = noQuery.split('/').filter(Boolean).pop() || `media_${Date.now()}`;
        if (!name.includes('.')) name += `_${type}`;
        const parsed = parseAudioMeta(name);
        const item = {
            id: 'url_' + Date.now() + '_' + Math.random().toString(36).slice(2, 7),
            name,
            path: clean,
            src: clean,
            type,
            size: 0,
            duration: 0,
            thumb: type === 'image' ? clean : null,
            title: parsed.title,
            artist: parsed.artist,
            blobUrl: clean,
            url: clean,
            isOnline: true,
            addedAt: Date.now()
        };
        registerAssetWithEngine(clean, name, clean, { url: clean, isProjectFile: false });
        addItemToStore(item, true);
        await dbSaveItem(item);
        if (type === 'video') {
            getVideoMeta(clean, clean).then(meta => {
                item.duration = meta.duration;
                if (meta.thumb) item.thumb = meta.thumb;
                dbSaveItem(item);
                refreshItemInGrid('video', item);
            }).catch(() => {});
        } else if (type === 'audio') {
            getAudioDuration(clean, clean).then(dur => {
                item.duration = dur;
                dbSaveItem(item);
                refreshItemInGrid('audio', item);
            }).catch(() => {});
        }
        if (type !== activeTab) switchTab(type);
        else refreshVirtualTab(type, true);
        if (UI.statusText) {
            UI.statusText.innerText = `Đã thêm link media online: "${name}"`;
            UI.statusText.classList.add('is-success');
            setTimeout(() => UI.statusText.classList.remove('is-success'), 3000);
        }
    }

    // ========================================================================
    // 7. ZERO-ALLOCATION VIRTUAL GRID POOL NODES (VIDEO / IMAGE / AUDIO)
    // ========================================================================
    function createPooledMediaCard(kind) {
        const card = document.createElement('div');
        card.className = 'media-card';
        const thumbWrap = document.createElement('div');
        thumbWrap.className = 'media-card-thumb-wrap';
        const img = document.createElement('img');
        img.className = 'media-card-thumb-img';
        img.alt = '';
        img.loading = 'lazy';
        img.style.display = 'none';
        thumbWrap.appendChild(img);

        let badge = null;
        if (kind === 'video') {
            badge = document.createElement('span');
            badge.className = 'media-card-badge';
            badge.style.display = 'none';
            thumbWrap.appendChild(badge);
        }

        const info = document.createElement('div');
        info.className = 'media-card-info';
        const nameEl = document.createElement('div');
        nameEl.className = 'media-card-name';
        info.appendChild(nameEl);

        card.appendChild(thumbWrap);
        card.appendChild(info);

        card._kind = kind;
        card._thumbWrap = thumbWrap;
        card._img = img;
        card._badge = badge;
        card._nameEl = nameEl;
        card._previewVideo = null;
        card._boundItem = null;

        img.onload = () => {
            if (img.naturalWidth > 0) img.style.display = 'block';
        };
        img.onerror = () => {
            img.style.display = 'none';
            const it = card._boundItem;
            if (it && !it._synthetic && img.src && window.ResourceSystem && typeof window.ResourceSystem.reportMissingResource === 'function') {
                window.ResourceSystem.reportMissingResource(it.path, img.src, `${it.type}_thumb_error`, false, it.type);
            }
        };

        if (kind === 'video') {
            card.addEventListener('mouseenter', () => {
                const v = card._boundItem;
                if (!v || v._synthetic) return;
                enqueueItemMeta(v, card, true);
                if (activeVideoPreviewCard === card) return;
                const rawPreview = v.blobUrl || v.url || v.path;
                const previewSrc = (window.resolveFileUrl ? window.resolveFileUrl(rawPreview) : rawPreview) || rawPreview;
                if (!previewSrc) return;
                stopVideoPreview();
                if (!card._previewVideo) {
                    const pv = document.createElement('video');
                    pv.className = 'media-card-preview';
                    pv.muted = true;
                    pv.playsInline = true;
                    pv.loop = true;
                    pv.preload = 'none';
                    card._thumbWrap.insertBefore(pv, card._badge || null);
                    card._previewVideo = pv;
                }
                const pv = card._previewVideo;
                pv.src = previewSrc;
                pv.style.display = 'block';
                activeVideoPreview = pv;
                activeVideoPreviewCard = card;
                const playback = pv.play();
                if (playback && typeof playback.catch === 'function') {
                    playback.catch((err) => {
                        if (activeVideoPreview === pv && err && err.name !== 'AbortError') {
                            if (window.ResourceSystem && typeof window.ResourceSystem.reportMissingResource === 'function') {
                                window.ResourceSystem.reportMissingResource(v.path, previewSrc, 'video_preview_error', false, 'video');
                            }
                            stopVideoPreview();
                        }
                    });
                }
            });
            card.addEventListener('mouseleave', () => {
                if (activeVideoPreviewCard === card) stopVideoPreview();
            });
        }

        card.addEventListener('click', () => {
            if (card._boundItem) addMediaToTimeline(card._boundItem, card);
        });
        return card;
    }

    function bindMediaCard(card, item) {
        if (!card || !item) return;
        card._boundItem = item;
        card.dataset.path = item.path || '';
        card._nameEl.textContent = item.name || '';
        card._nameEl.title = item.name || '';

        const durText = (item.type === 'video' && item.duration > 0) ? formatTime(item.duration) : '';
        card.title = `${item.name}${durText ? ' (' + durText + ')' : ''}\nClick để thêm vào Timeline`;

        const rawThumb = item.type === 'video' ? (item.thumb || '') : (item.thumb || item.blobUrl || item.url || item.path || '');
        const resolvedThumb = rawThumb ? ((window.resolveFileUrl ? window.resolveFileUrl(rawThumb) : rawThumb) || rawThumb) : '';
        if (resolvedThumb && !item._synthetic) {
            if (card._img.getAttribute('src') !== resolvedThumb) {
                card._img.style.display = 'none';
                card._img.src = resolvedThumb;
            } else if (card._img.complete && card._img.naturalWidth > 0) {
                card._img.style.display = 'block';
            }
        } else {
            card._img.removeAttribute('src');
            card._img.style.display = 'none';
        }

        if (card._badge) {
            if (durText && durText !== '--:--') {
                card._badge.textContent = durText;
                card._badge.style.display = 'block';
            } else {
                card._badge.textContent = '';
                card._badge.style.display = 'none';
            }
        }

        if (item.type === 'video' && !isItemMetaReady(item)) {
            enqueueItemMeta(item, card, false);
        }
    }

    function unbindMediaCard(card) {
        if (!card) return;
        if (activeVideoPreviewCard === card) stopVideoPreview();
        card._boundItem = null;
    }

    function setAudioCoverVisual(row, isPlaying) {
        if (!row || !row._cover) return;
        const item = row._boundItem;
        if (isPlaying) {
            row.classList.add('is-playing');
            row._cover.innerHTML = `<svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor" stroke="none"><rect x="6" y="4" width="4" height="16"></rect><rect x="14" y="4" width="4" height="16"></rect></svg>`;
            row._cover.style.background = 'rgba(16, 185, 129, 0.2)';
            row._cover.style.color = '#10b981';
            return;
        }
        row.classList.remove('is-playing');
        row._cover.style.color = '';
        if (item && item.thumb) {
            row._cover.style.background = '';
            row._cover.innerHTML = `<img src="${item.thumb}" alt="" class="audio-track-img" onerror="this.style.display='none'">`;
        } else {
            const displayName = (item && (item.title || item.name)) || 'audio';
            let hash = 0;
            for (let i = 0; i < displayName.length; i++) hash += displayName.charCodeAt(i);
            const bgGrad = AUDIO_CARD_GRADIENTS[Math.abs(hash) % AUDIO_CARD_GRADIENTS.length];
            row._cover.style.background = bgGrad;
            row._cover.innerHTML = `<svg class="audio-note-icon" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#ffffff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 18V5l12-2v13"></path><circle cx="6" cy="18" r="3"></circle><circle cx="18" cy="16" r="3"></circle></svg>`;
        }
    }

    function createPooledAudioRow() {
        const row = document.createElement('div');
        row.className = 'audio-track-item';
        row.innerHTML = `
            <div class="audio-track-cover" title="Click để nghe thử"></div>
            <div class="audio-track-meta">
                <span class="audio-track-title"></span>
                <span class="audio-track-sub"></span>
            </div>
            <div class="audio-track-actions">
                <button type="button" class="audio-track-btn add-btn audio-add-btn" title="Thêm vào timeline">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><line x1="12" y1="5" x2="12" y2="19"></line><line x1="5" y1="12" x2="19" y2="12"></line></svg>
                </button>
            </div>
        `;
        row._cover = row.querySelector('.audio-track-cover');
        row._titleEl = row.querySelector('.audio-track-title');
        row._subEl = row.querySelector('.audio-track-sub');
        row._addBtn = row.querySelector('.add-btn');
        row._boundItem = null;

        row._cover.addEventListener('click', (e) => {
            e.stopPropagation();
            if (row._boundItem) toggleAudioPreview(row._boundItem, row);
        });
        row._addBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            if (row._boundItem) addMediaToTimeline(row._boundItem, row);
        });
        row.addEventListener('click', () => {
            if (row._boundItem) addMediaToTimeline(row._boundItem, row);
        });
        row.addEventListener('mouseenter', () => {
            if (row._boundItem && !isItemMetaReady(row._boundItem)) {
                enqueueItemMeta(row._boundItem, row, true);
            }
        });
        return row;
    }

    function bindAudioRow(row, item) {
        if (!row || !item) return;
        row._boundItem = item;
        const displayName = item.title || (item.name ? item.name.replace(/\.[^/.]+$/, '') : 'audio');
        const trackKey = item.path || item.src || item.name || '';
        row.dataset.path = trackKey;
        row.dataset.trackPath = trackKey;
        row.dataset.genre = item._genreLower || 'all';
        row.dataset.title = displayName.toLowerCase();
        row.dataset.artist = item._artistLower || '';
        row.title = `Click để thêm "${displayName}" vào timeline`;

        row._titleEl.textContent = displayName;
        let durStr = '';
        if (typeof item.duration === 'number' && item.duration > 0) durStr = formatTime(item.duration);
        else if (typeof item.duration === 'string' && item.duration !== '00:00' && item.duration !== '--:--') durStr = item.duration;
        const rawArtist = item.artist || '';
        const artistStr = (rawArtist && rawArtist !== 'Audio' && rawArtist !== 'Unknown Artist' && rawArtist !== 'BUNE Music') ? rawArtist : '';
        const parts = [durStr, artistStr].filter(Boolean);
        row._subEl.textContent = parts.join(' · ');
        row._subEl.style.display = parts.length ? '' : 'none';

        const isPlaying = Boolean(playingAudioPath && playingAudioPath === trackKey && previewAudio && !previewAudio.paused);
        if (isPlaying) playingAudioRow = row;
        setAudioCoverVisual(row, isPlaying);

        if (!isItemMetaReady(item)) {
            enqueueItemMeta(item, row, false);
        }
    }

    function unbindAudioRow(row) {
        if (!row) return;
        if (playingAudioRow === row) playingAudioRow = null;
        row.classList.remove('is-playing');
        row._boundItem = null;
    }

    function ensureVirtualGrid(type) {
        if (virtualGrids[type]) return virtualGrids[type];
        const containerId = type === 'video' ? 'media-video-grid' : (type === 'image' ? 'media-image-grid' : 'media-audio-list');
        const container = document.getElementById(containerId);
        if (!container || !window.StockCutUI || !window.StockCutUI.VirtualGrid) return null;
        const scrollEl = container.closest('.pane-scroll-area') || container.closest('.media-drawer-body') || container.parentElement;
        if (!scrollEl) return null;

        container.innerHTML = '';
        if (type === 'audio') {
            virtualGrids.audio = new window.StockCutUI.VirtualGrid({
                scrollEl,
                contentEl: container,
                cols: 1,
                gapX: 0,
                gapY: 2,
                rowHeight: 52,
                overscanRows: 3,
                createNode: createPooledAudioRow,
                bindNode: (node, item) => bindAudioRow(node, item),
                unbindNode: (node) => unbindAudioRow(node)
            });
        } else {
            virtualGrids[type] = new window.StockCutUI.VirtualGrid({
                scrollEl,
                contentEl: container,
                cols: 2,
                gapX: 8,
                gapY: 8,
                rowHeight: 112,
                getRowHeight: (cellW) => Math.ceil(cellW * 9 / 16) + 28,
                overscanRows: 2,
                createNode: () => createPooledMediaCard(type),
                bindNode: (node, item) => bindMediaCard(node, item),
                unbindNode: (node) => unbindMediaCard(node)
            });
        }
        return virtualGrids[type];
    }

    function refreshVirtualTab(type, resetScroll = false) {
        const list = computeFilteredList(type);
        const emptyId = type === 'video' ? 'media-video-empty' : (type === 'image' ? 'media-image-empty' : 'media-audio-empty');
        const emptyEl = document.getElementById(emptyId);
        if (emptyEl) emptyEl.style.display = list.length === 0 ? 'block' : 'none';
        const vg = ensureVirtualGrid(type);
        if (vg) {
            vg.setItems(list, resetScroll);
        }
    }

    function renderVideoBatch(reset = false) {
        ensureLoaded();
        refreshVirtualTab('video', reset);
    }

    function renderImageBatch(reset = false) {
        ensureLoaded();
        refreshVirtualTab('image', reset);
    }

    function renderAudioBatch(reset = false) {
        ensureLoaded();
        refreshVirtualTab('audio', reset);
    }

    function renderCurrentTab(reset = false) {
        if (activeTab === 'video') renderVideoBatch(reset);
        else if (activeTab === 'image') renderImageBatch(reset);
        else if (activeTab === 'audio') renderAudioBatch(reset);
    }

    function setMediaSearch(query) {
        mediaSearchQuery = String(query || '').trim().toLowerCase();
        refreshVirtualTab('video', true);
        refreshVirtualTab('image', true);
    }

    function setAudioFilter(genre, query) {
        if (genre !== undefined && genre !== null) {
            audioGenreFilter = String(genre).trim().toLowerCase() || 'all';
        }
        if (query !== undefined && query !== null) {
            audioSearchQuery = String(query).trim().toLowerCase();
        }
        ensureLoaded().then(() => refreshVirtualTab('audio', true));
        refreshVirtualTab('audio', true);
    }

    function toggleAudioPreview(aud, row) {
        const trackKey = aud.path || aud.src || aud.name || '';
        if (previewAudio && playingAudioPath === trackKey) {
            stopAudioPreview();
            return;
        }
        stopAudioPreview();
        const rawSrc = aud.blobUrl || aud.url || aud.path;
        const src = (window.ResourceSystem ? window.ResourceSystem.resolveUrl(rawSrc) : (window.resolveFileUrl ? window.resolveFileUrl(rawSrc) : rawSrc)) || rawSrc;
        if (!src) return;
        previewAudio = new Audio(src);
        playingAudioPath = trackKey;
        playingAudioRow = row;
        setAudioCoverVisual(row, true);
        previewAudio.onended = () => stopAudioPreview();
        previewAudio.onerror = () => {
            if (window.ResourceSystem && typeof window.ResourceSystem.reportMissingResource === 'function') {
                window.ResourceSystem.reportMissingResource(trackKey, src, 'audio_preview_error', false, 'audio');
            }
            stopAudioPreview();
        };
        previewAudio.play().catch(() => stopAudioPreview());
    }

    function stopAudioPreview() {
        if (previewAudio) {
            try {
                previewAudio.pause();
                previewAudio.currentTime = 0;
            } catch (_) {}
            previewAudio = null;
        }
        playingAudioPath = '';
        if (playingAudioRow) {
            setAudioCoverVisual(playingAudioRow, false);
            playingAudioRow = null;
        }
    }

    // ========================================================================
    // 8. CHÈN VÀO TIMELINE JSON
    // ========================================================================
    function addMediaToTimeline(mediaItem, elItem) {
        const curMs = Math.max(0, Math.round(typeof getAccurateTimeMs === 'function' ? getAccurateTimeMs() : (state.currentTimeMs || 0)));
        const start = curMs;
        let end;
        let newItem;
        const durMs = (typeof mediaItem.duration === 'number' && mediaItem.duration > 0) ? Math.round(mediaItem.duration * 1000) : 0;
        const absSrc = mediaItem.path;
        if (mediaItem.type === 'video') {
            end = start + (durMs > 0 ? durMs : 5000);
            newItem = { type: 'video', src: absSrc, start, end, width: '100%', height: '100%', objectFit: 'cover', volume: 1 };
        } else if (mediaItem.type === 'image') {
            end = start + 5000;
            newItem = { type: 'image', src: absSrc, start, end, width: '100%', height: '100%', objectFit: 'cover' };
        } else if (mediaItem.type === 'audio') {
            end = start + (durMs > 0 ? durMs : 30000);
            newItem = { type: 'audio', src: absSrc, start, end, volume: 1 };
        }
        const rawTimeline = (typeof window.getProjectTabData === 'function')
            ? window.getProjectTabData('timeline')
            : (state && Array.isArray(state.timeline) ? state.timeline : []);
        const timelineList = Array.isArray(rawTimeline) ? [...rawTimeline] : [];
        let insertIdx = timelineList.length;
        for (let i = 0; i < timelineList.length; i++) {
            const it = timelineList[i];
            const s = (it && typeof it.start === 'number') ? it.start : 0;
            if (s > start) {
                insertIdx = i;
                break;
            }
        }
        timelineList.splice(insertIdx, 0, newItem);
        if (mediaItem.blobUrl || mediaItem.path) {
            registerAssetWithEngine(mediaItem.path, mediaItem.name, mediaItem.blobUrl || mediaItem.path, {
                url: mediaItem.blobUrl || mediaItem.path,
                file: mediaItem.file || null,
                size: mediaItem.size || 0,
                isProjectFile: false
            }, true);
        }
        const targetSnippet = `"src": "${mediaItem.path}"`;
        if (typeof window.updateProjectTabData === 'function') {
            window.updateProjectTabData('timeline', timelineList, {
                highlightSnippet: targetSnippet,
                startMs: start,
                focusEditor: false
            });
        }
        if (elItem) {
            elItem.classList.add('added-flash');
            setTimeout(() => elItem.classList.remove('added-flash'), 400);
        }
        if (UI.statusText) {
            const typeLabel = mediaItem.type === 'video' ? 'video' : (mediaItem.type === 'audio' ? 'âm thanh' : 'hình ảnh');
            const durSec = Math.round((end - start) / 1000);
            UI.statusText.innerText = `Đã thêm ${typeLabel} "${mediaItem.name}" (+${durSec}s tại ${start}ms)`;
            UI.statusText.classList.add('is-success');
            setTimeout(() => UI.statusText.classList.remove('is-success'), 3000);
        }
    }

    // ========================================================================
    // 9. TAB SWITCHING & DRAWER EVENTS
    // ========================================================================
    function updateRailButtons(isOpen) {
        const railMedia = document.getElementById('act-media-btn');
        const railAudio = document.getElementById('act-audio-btn');
        const railText = document.getElementById('act-text-btn');
        const railEffect = document.getElementById('act-effect-btn');
        if (!railMedia && !railAudio && !railText && !railEffect) return;
        if (!isOpen) {
            if (railMedia) railMedia.classList.remove('active');
            if (railAudio) railAudio.classList.remove('active');
            if (railText) railText.classList.remove('active');
            if (railEffect) railEffect.classList.remove('active');
            return;
        }
        if (railMedia) railMedia.classList.toggle('active', activeTab === 'video' || activeTab === 'image');
        if (railAudio) railAudio.classList.toggle('active', activeTab === 'audio');
        if (railText) railText.classList.toggle('active', activeTab === 'font');
        if (railEffect) railEffect.classList.toggle('active', activeTab === 'effect');
    }

    function switchTab(tab, force = false) {
        if (!tab) return;
        ensureLoaded();
        const tabBtns = document.querySelectorAll('.media-tab-btn');
        tabBtns.forEach(b => b.classList.toggle('active', b.dataset.tab === tab));
        const targetPaneId = (tab === 'font') ? 'media-tab-fonts' : (tab === 'effect') ? 'media-tab-effects' : `media-tab-${tab}`;
        const panes = document.querySelectorAll('.media-tab-pane');
        panes.forEach(p => p.classList.toggle('active', p.id === targetPaneId));
        activeTab = tab;
        updateRailButtons(true);
        stopAudioPreview();
        stopVideoPreview();
        if (tab === 'video' || tab === 'image' || tab === 'audio') {
            refreshVirtualTab(tab, force);
            if (virtualGrids[tab]) virtualGrids[tab].updateLayout();
        }
    }

    function toggleMediaDrawer() {
        const drawer = document.getElementById('media-drawer');
        const mediaBtn = document.getElementById('media-btn');
        if (!drawer) return;
        const willOpen = !drawer.classList.contains('is-open');
        const aiDrawer = document.getElementById('ai-lyrics-drawer');
        const exportDrawer = document.getElementById('export-drawer');
        const styleDrawer = document.getElementById('style-drawer');
        const aiBtn = document.getElementById('ai-lyrics-btn');
        const exportBtn = document.getElementById('export-btn');
        const styleBtn = document.getElementById('style-btn');
        if (willOpen) {
            if (aiDrawer) aiDrawer.classList.remove('is-open');
            if (exportDrawer) exportDrawer.classList.remove('is-open');
            if (styleDrawer) styleDrawer.classList.remove('is-open');
            if (aiBtn) aiBtn.classList.remove('is-active');
            if (exportBtn) exportBtn.classList.remove('is-active');
            if (styleBtn) {
                styleBtn.classList.remove('is-active');
                styleBtn.setAttribute('aria-expanded', 'false');
            }
            ensureLoaded();
        } else {
            stopAudioPreview();
            stopVideoPreview();
        }
        drawer.classList.toggle('is-open', willOpen);
        if (mediaBtn) mediaBtn.classList.toggle('is-active', willOpen);
        updateRailButtons(willOpen);
        if (willOpen) renderCurrentTab(false);
        setTimeout(() => {
            if (typeof refreshViewport === 'function') refreshViewport();
        }, 280);
    }

    function openTab(tab) {
        const drawer = document.getElementById('media-drawer');
        if (!drawer) return;
        const isOpen = drawer.classList.contains('is-open');
        if (isOpen && activeTab === tab) {
            toggleMediaDrawer();
        } else {
            if (!isOpen) toggleMediaDrawer();
            if (tab && tab !== activeTab) switchTab(tab);
            else updateRailButtons(true);
        }
    }

    function initMediaDrawer() {
        const mediaBtn = document.getElementById('media-btn');
        if (mediaBtn) mediaBtn.addEventListener('click', toggleMediaDrawer);

        document.querySelectorAll('.media-tab-btn').forEach(btn => {
            btn.addEventListener('click', () => switchTab(btn.dataset.tab));
        });

        const urlInput = document.getElementById('media-url-input');
        if (urlInput) {
            urlInput.addEventListener('keydown', (e) => {
                if (e.key === 'Enter') {
                    e.preventDefault();
                    handleOnlineUrlInput(urlInput.value);
                }
            });
        }

        const fileInput = document.getElementById('media-file-input');
        if (fileInput) {
            fileInput.addEventListener('change', () => {
                const files = Array.from(fileInput.files || []);
                if (files.length) importFiles(files, true);
                fileInput.value = '';
            });
        }

        const drawerBody = document.querySelector('.media-drawer-body');
        if (drawerBody) {
            drawerBody.addEventListener('dblclick', (e) => {
                if (e.target.closest('.media-card, .audio-track-item, .media-audio-item, button, input')) return;
                if (fileInput) fileInput.click();
            });
            let dragCounter = 0;
            const dragOverlay = document.getElementById('media-drag-overlay');
            const dragText = document.getElementById('media-drag-text');
            drawerBody.addEventListener('dragenter', (e) => {
                e.preventDefault();
                dragCounter++;
                if (dragOverlay) {
                    let fileName = '';
                    if (e.dataTransfer && e.dataTransfer.items) {
                        for (const it of e.dataTransfer.items) {
                            if (it.kind === 'file') {
                                const f = it.getAsFile ? it.getAsFile() : null;
                                if (f && f.name) { fileName = f.name; break; }
                            }
                        }
                    }
                    if (!fileName && e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) {
                        fileName = e.dataTransfer.files[0].name;
                    }
                    if (dragText) dragText.textContent = fileName ? `insert file ${fileName}..` : 'insert file..';
                    dragOverlay.classList.add('is-active');
                }
            });
            drawerBody.addEventListener('dragover', (e) => {
                e.preventDefault();
                if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
            });
            drawerBody.addEventListener('dragleave', (e) => {
                e.preventDefault();
                dragCounter--;
                if (dragCounter <= 0) {
                    dragCounter = 0;
                    if (dragOverlay) dragOverlay.classList.remove('is-active');
                }
            });
            drawerBody.addEventListener('drop', async (e) => {
                e.preventDefault();
                dragCounter = 0;
                if (dragOverlay) dragOverlay.classList.remove('is-active');
                const files = Array.from(e.dataTransfer ? e.dataTransfer.files : []);
                if (files.length) await importFiles(files, true);
            });
        }

        window.addEventListener('project-loaded', async (e) => {
            const handle = (e.detail && e.detail.dirHandle) || (state && state.dirHandle);
            if (handle) await syncProjectMedia(handle);
        });

        // Khởi chạy nạp kho media bất đồng bộ ngay lập tức (dùng lại T=0 bootstrap, KHÔNG chờ 600ms idle hay danh sách khác!)
        initGlobalMediaStore(false);

        if (window.ResourceSystem) {
            window.ResourceSystem.on('add', (desc) => {
                if (!desc || !desc.path) return;
                const type = inferMediaType(desc, '');
                if (type === 'video' || type === 'image' || type === 'audio') {
                    desc.type = type;
                    addItemToStore(desc, false);
                }
            });
            window.ResourceSystem.on('remove', (desc) => {
                if (!desc) return;
                const type = inferMediaType(desc, desc.type || '');
                if (mediaStore[type]) removeItemFromStore(type, desc.path || desc.id);
            });
        }
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', initMediaDrawer, { once: true });
    } else {
        initMediaDrawer();
    }

    const SFX_ITEMS = [
        { name: 'Swish', duration: 1.2, cat: 'BCD Studio · Transition', path: '/Asset/audio/swish.mp3' },
        { name: 'Vine Boom', duration: 1.5, cat: 'Meme SFX · Impact', path: '/Asset/audio/vine-boom.mp3' },
        { name: 'Magic Reveal', duration: 2.1, cat: 'BCD Studio · Magic', path: '/Asset/audio/magic-reveal.mp3' },
        { name: 'Crowded People (Indoors)', duration: 104, cat: 'Ai-tomo · Ambience', path: '/Asset/audio/crowd.mp3' },
        { name: 'Whoosh Air Fast', duration: 0.8, cat: 'Action · Whoosh', path: '/Asset/audio/whoosh.mp3' },
        { name: 'Camera Shutter', duration: 1.1, cat: 'Foley · Click', path: '/Asset/audio/shutter.mp3' },
        { name: 'Pop Bubble', duration: 0.5, cat: 'Interface · Pop', path: '/Asset/audio/pop.mp3' },
        { name: 'Sub Bass Drop', duration: 2.5, cat: 'Impact · Bass', path: '/Asset/audio/bass-drop.mp3' }
    ];

    function renderSfxList() {
        const sfxContainer = document.getElementById('media-sfx-list');
        if (!sfxContainer || sfxContainer.children.length > 0) return;
        const frag = document.createDocumentFragment();
        SFX_ITEMS.forEach(sfx => {
            const item = { type: 'audio', name: sfx.name, title: sfx.name, artist: sfx.cat, duration: sfx.duration, path: sfx.path };
            const row = document.createElement('div');
            row.className = 'audio-track-item';
            row.title = `Click để thêm hiệu ứng âm thanh "${sfx.name}" vào video`;
            row.innerHTML = `
                <div class="audio-track-cover" style="background: rgba(255, 255, 255, 0.06);">
                    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#828294" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M9 18V5l12-2v13"></path>
                        <circle cx="6" cy="18" r="3"></circle>
                        <circle cx="18" cy="16" r="3"></circle>
                    </svg>
                </div>
                <div class="audio-track-meta">
                    <span class="audio-track-title">${sfx.name}</span>
                    <span class="audio-track-sub">${formatTime(sfx.duration)} · ${sfx.cat}</span>
                </div>
                <div class="audio-track-actions">
                    <button type="button" class="audio-track-btn" title="Thêm vào video">
                        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><line x1="12" y1="5" x2="12" y2="19"></line><line x1="5" y1="12" x2="19" y2="12"></line></svg>
                    </button>
                </div>
            `;
            row.addEventListener('click', () => addMediaToTimeline(item, row));
            frag.appendChild(row);
        });
        sfxContainer.appendChild(frag);
    }

    global.MediaDrawer = {
        importFiles,
        importUrl: handleOnlineUrlInput,
        toggle: toggleMediaDrawer,
        addMedia: addMediaToTimeline,
        openTab,
        switchTab,
        renderVideoBatch,
        renderImageBatch,
        renderAudioBatch,
        renderSfxList,
        flushVisibleMediaMeta,
        setMediaSearch,
        setAudioFilter,
        ensureLoaded,
        getCounts: () => ({
            video: mediaStore.video.length,
            image: mediaStore.image.length,
            audio: mediaStore.audio.length
        }),
        getMountedCounts: () => ({
            video: virtualGrids.video ? virtualGrids.video.mountedCount : 0,
            image: virtualGrids.image ? virtualGrids.image.mountedCount : 0,
            audio: virtualGrids.audio ? virtualGrids.audio.mountedCount : 0
        }),
        appendMediaItems(type, items) {
            if (!mediaStore[type] || !Array.isArray(items)) return 0;
            let added = 0;
            for (let i = 0; i < items.length; i++) {
                const it = items[i];
                if (!it || !it.path) continue;
                it.type = type;
                const key = normalizeMediaKey(it.path);
                if (mediaByPath[type].has(key)) continue;
                prepareSearchFields(it);
                mediaByPath[type].set(key, it);
                mediaStore[type].push(it);
                added++;
            }
            if (added > 0) refreshVirtualTab(type, false);
            return added;
        }
    };
})(typeof window !== 'undefined' ? window : globalThis);
