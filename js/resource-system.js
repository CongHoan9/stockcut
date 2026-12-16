// ============================================================================
// js/resource-system.js — LỚP MÀNG SIÊU MỎNG (ULTRA-THIN JS ADAPTER)
// CHO TRUNG TÂM QUẢN LÝ TÀI NGUYÊN C++ (STOCKCUT RESOURCE REGISTRY)
//
// Tuân thủ triệt để Quy tắc 9 (GEMINI.md):
//   • C++ LÀ BỘ NÃO DUY NHẤT: Toàn bộ bảng từ điển tài nguyên (ResourceEntry),
//     khóa băm Zobrist 64-bit, cấu trúc MultiArray 64-byte căn lề, quản lý tuổi thọ
//     thế hệ (LRU Generation Aging), hạn mức RAM Budget 256MB và lập lịch byte-range
//     nằm 100% trong C++ Core (native/core/resource_registry.cpp & stream_pipeline.cpp).
//   • JS KHÔNG NẮM NGHIỆP VỤ: JS chỉ là lớp màng mỏng chuyển tiếp lời gọi từ trình duyệt,
//     lắng nghe sự kiện (ADD, REMOVE, UPDATE, EVICT) từ C++ và cập nhật DOM tương ứng.
//   • ZERO-BULK-PRELOAD: Tuyệt đối không nạp nguyên file media vào RAM. Mọi tệp trên ổ
//     cứng (C:/..., D:/..., /Asset/...) được ánh xạ stream trực tiếp qua Range Requests (206).
// ============================================================================

(function (global) {
    'use strict';

    // ------------------------------------------------------------------------
    // 1. RESOLVER ĐƯỜNG DẪN STREAMING TRỰC TIẾP TỪ Ổ ĐĨA (OLIVE / RANGE HTTP)
    // ------------------------------------------------------------------------

    function normalizePath(rawPath) {
        if (!rawPath || typeof rawPath !== 'string') return '';
        let s = rawPath.trim().replace(/\\/g, '/');
        if (s.startsWith('data:') || s.startsWith('blob:') || s.startsWith('http://') || s.startsWith('https://')) {
            return s;
        }
        if (s.startsWith('file:///')) {
            s = s.slice(8);
        }
        if (/^\/[a-zA-Z]:/.test(s)) {
            s = s.slice(1);
        }
        return s;
    }

    // Bộ đệm URL người dùng cấp quyền truy cập thư mục (File System Access API & Blob mapping)
    const _userHandleUrlMap = new Map();
    let _workspaceRootPath = 'C:/Users/84352/Desktop/Video';

    function registerUserFileUrl(absolutePath, objectUrl) {
        if (!absolutePath || !objectUrl) return;
        const norm = normalizePath(absolutePath);
        _userHandleUrlMap.set(norm, objectUrl);
        _userHandleUrlMap.set(norm.toLowerCase(), objectUrl);
        const fileName = norm.split('/').filter(Boolean).pop();
        if (fileName) {
            _userHandleUrlMap.set(fileName, objectUrl);
            _userHandleUrlMap.set(fileName.toLowerCase(), objectUrl);
        }
    }

    function setWorkspaceRoot(rootPath) {
        if (!rootPath || typeof rootPath !== 'string') return;
        _workspaceRootPath = normalizePath(rootPath).replace(/\/+$/, '');
    }

    function getWorkspaceRoot() {
        return _workspaceRootPath;
    }

    // Phân loại chính xác Built-in Server Asset (/Asset/ dùng chung cho mọi người dùng)
    // vs thư mục cục bộ bất kỳ của người dùng (ví dụ D:/MyGame/Asset/hero.png KHÔNG bị cướp về /Asset/!).
    function isBuiltinServerAsset(rawPath, workspaceRoot = _workspaceRootPath) {
        if (!rawPath || typeof rawPath !== 'string') return false;
        let p = rawPath.trim().replace(/\\/g, '/');
        if (p.startsWith('file:///')) p = p.slice(8);
        if (/^\/[a-zA-Z]:/.test(p)) p = p.slice(1);
        const low = p.toLowerCase();
        if (low.startsWith('/asset/') || low.startsWith('asset/')) return true;
        if (workspaceRoot) {
            const ws = workspaceRoot.replace(/\\/g, '/').replace(/\/+$/, '').toLowerCase();
            if (ws && low.startsWith(ws + '/asset/')) return true;
        }
        return false;
    }

    // Tự động phát hiện thư mục gốc workspace từ danh sách manifest
    function detectWorkspaceRootFromManifest(manifestData, manifestUrl) {
        if (!manifestData || typeof manifestData !== 'object') return;
        let samplePath = '';
        const types = ['video', 'image', 'audio', 'font'];
        for (const t of types) {
            const list = manifestData[t];
            if (Array.isArray(list) && list.length > 0) {
                const item = list[0];
                const p = (typeof item === 'string') ? item : (item.path || item.src);
                if (p && /^[a-zA-Z]:/.test(p)) {
                    samplePath = p.replace(/\\/g, '/');
                    break;
                }
            }
        }
        if (samplePath) {
            const mNorm = (manifestUrl || 'Asset/manifest.json').replace(/\\/g, '/').replace(/^\/+/, '');
            const mFolder = mNorm.includes('/') ? mNorm.slice(0, mNorm.lastIndexOf('/')) : '';
            if (mFolder && samplePath.includes('/' + mFolder + '/')) {
                const idx = samplePath.indexOf('/' + mFolder + '/');
                _workspaceRootPath = samplePath.slice(0, idx);
            }
        }
    }

    function resolveFileUrl(src) {
        if (!src || typeof src !== 'string') return '';
        const s = src.trim();
        if (s.startsWith('http://') || s.startsWith('https://') || s.startsWith('data:') || s.startsWith('blob:')) {
            return s;
        }
        let path = s.replace(/\\/g, '/');
        if (path.startsWith('file:///')) {
            path = path.slice(8);
        }
        if (/^\/[a-zA-Z]:/.test(path)) {
            path = path.slice(1);
        }
        // 1. Kiểm tra xem đường dẫn này đã có Blob URL từ File System Access API hay chưa (cho bất kỳ thư mục nào ngoài ổ đĩa)
        if (_userHandleUrlMap.has(path)) {
            return _userHandleUrlMap.get(path);
        }
        if (_userHandleUrlMap.has(path.toLowerCase())) {
            return _userHandleUrlMap.get(path.toLowerCase());
        }
        const fileName = path.split('/').filter(Boolean).pop();
        if (fileName && _userHandleUrlMap.has(fileName.toLowerCase())) {
            return _userHandleUrlMap.get(fileName.toLowerCase());
        }
        // 2. Built-in Server /Asset/ dùng chung cho mọi người dùng (chỉ khớp đường dẫn tương đối Asset/, /Asset/
        //    hoặc tuyệt đối nằm trong _workspaceRootPath/Asset/ — tuyệt đối không cướp thư mục Asset/ riêng trên ổ đĩa người dùng!)
        const lowPath = path.toLowerCase();
        if (lowPath.startsWith('/asset/')) {
            return '/Asset/' + path.slice(7);
        }
        if (lowPath.startsWith('asset/')) {
            return '/Asset/' + path.slice(6);
        }
        if (_workspaceRootPath) {
            const wsLow = _workspaceRootPath.toLowerCase();
            if (lowPath.startsWith(wsLow + '/')) {
                const rel = path.slice(_workspaceRootPath.length);
                if (rel.toLowerCase().startsWith('/asset/')) {
                    return '/Asset/' + rel.slice(7);
                }
                return rel.startsWith('/') ? rel : '/' + rel;
            }
        }
        if (lowPath.startsWith('/src/') || lowPath.startsWith('src/')) {
            return path.startsWith('/') ? path : '/' + path;
        }
        if (path.startsWith('/@fs/')) {
            return path;
        }
        // 4. Đường dẫn tuyệt đối ngoài workspace: fallback streaming qua endpoint server /@fs/
        const driveMatch = path.match(/^([a-zA-Z]:)(.*)$/);
        if (driveMatch) {
            const drive = driveMatch[1];
            const rest = driveMatch[2];
            return `/@fs/${drive}${rest}`;
        }
        return path;
    }

    // Trình hỗ trợ mở & cấp quyền thư mục người dùng bất kỳ (File System Access API)
    async function openDirectoryPicker() {
        if (!window.showDirectoryPicker) {
            console.warn('[ResourceSystem] File System Access API không được hỗ trợ trên trình duyệt này');
            return null;
        }
        try {
            const dirHandle = await window.showDirectoryPicker({ mode: 'read' });
            async function scanDir(handle, currentPath) {
                for await (const entry of handle.values()) {
                    if (entry.kind === 'file') {
                        const file = await entry.getFile();
                        const blobUrl = URL.createObjectURL(file);
                        const fullPath = (currentPath + '/' + entry.name).replace(/\\/g, '/');
                        registerUserFileUrl(fullPath, blobUrl);
                        registerUserFileUrl(entry.name, blobUrl);
                    } else if (entry.kind === 'directory') {
                        await scanDir(entry, currentPath + '/' + entry.name);
                    }
                }
            }
            await scanDir(dirHandle, dirHandle.name);
            console.log(`[ResourceSystem] Đã nạp thành công thư mục người dùng: ${dirHandle.name}`);
            return dirHandle;
        } catch (e) {
            if (e.name !== 'AbortError') {
                console.warn('[ResourceSystem] Lỗi khi mở thư mục người dùng:', e);
            }
            return null;
        }
    }

    // Phân loại tài nguyên đồng nhất cho MỌI định dạng (KHÔNG hardcode riêng image!)
    function inferResourceKind(pathOrName, explicitKind = '') {
        if (explicitKind && typeof explicitKind === 'string') {
            const k = explicitKind.trim().toLowerCase();
            if (['video', 'image', 'audio', 'font', 'effect', 'text', 'mask', 'project', 'file'].includes(k)) {
                return k;
            }
            if (k === 'lyric' || k === 'lyrics') return 'text';
        }
        const raw = String(pathOrName || '').split('?')[0].split('#')[0];
        const ext = raw.includes('.') ? raw.split('.').pop().toLowerCase() : '';
        if (['mp4', 'webm', 'mov', 'mkv', 'avi', 'm4v'].includes(ext)) return 'video';
        if (['png', 'jpg', 'jpeg', 'webp', 'gif', 'svg', 'bmp', 'avif'].includes(ext)) return 'image';
        if (['mp3', 'wav', 'm4a', 'ogg', 'flac', 'aac', 'wma', 'opus'].includes(ext)) return 'audio';
        if (['ttf', 'otf', 'woff', 'woff2'].includes(ext)) return 'font';
        if (['zip', 'glsl'].includes(ext)) return 'effect';
        if (['txt', 'lrc', 'srt', 'vtt'].includes(ext)) return 'text';
        return 'file';
    }

    // ------------------------------------------------------------------------
    // 1B. CAPABILITY-PROBED STORAGE BRIDGE (HOST-AGNOSTIC: STATIC CDN, LAN, DESKTOP, LOCAL)
    //     - Không hardcode hostname (localhost/127.0.0.1)!
    //     - Thăm dò duy nhất 1 lần /@stockcut/bootstrap (trừ khi <meta name="stockcut-mode" content="static">).
    //     - Nếu bridge hoạt động -> đồng bộ với C:/.stockcut (config/settings.json + registry/link_map.json).
    //     - Nếu web tĩnh thuần túy -> tự khóa bridge ngay lập tức (0 lần gọi lặp 404) & dùng IndexedDB .stockcut mirror!
    // ------------------------------------------------------------------------
    let _bootstrapPromise = null;
    let _bootstrapCache = null;
    function _isExplicitStaticMode() {
        if (typeof global !== 'undefined' && global.STOCKCUT_STATIC_ONLY === true) return true;
        if (typeof window !== 'undefined' && window.location && window.location.protocol === 'file:') return true;
        if (typeof document !== 'undefined' && document.querySelector) {
            const meta = document.querySelector('meta[name="stockcut-mode"]');
            if (meta && String(meta.getAttribute('content') || '').trim().toLowerCase() === 'static') return true;
        }
        return false;
    }
    // null = chưa thăm dò; false = web tĩnh thuần túy; true = có bridge lưu trữ .stockcut
    let _diskBridgeAvailable = _isExplicitStaticMode() ? false : null;

    async function _fetchDiskBridgeJson(url, options, notPresentValue, isProbe = false) {
        if (_diskBridgeAvailable === false) return notPresentValue;
        try {
            const resp = await fetch(url, options);
            if (resp.status === 404 || resp.status === 501 || resp.status === 405) {
                if (isProbe || _diskBridgeAvailable === null) _diskBridgeAvailable = false;
                return notPresentValue;
            }
            if (!resp.ok) {
                throw new Error(`[DiskBridge] HTTP ${resp.status} for ${url}`);
            }
            const ct = (resp.headers && resp.headers.get('content-type')) || '';
            if (isProbe && ct && !ct.toLowerCase().includes('json')) {
                _diskBridgeAvailable = false;
                return notPresentValue;
            }
            if (isProbe) _diskBridgeAvailable = true;
            return await resp.json();
        } catch (err) {
            if (isProbe) {
                _diskBridgeAvailable = false;
                return notPresentValue;
            }
            throw err;
        }
    }

    const StockCutDiskBridge = {
        get cachedBootstrap() {
            return _bootstrapCache;
        },
        isAvailable() {
            return _diskBridgeAvailable === true;
        },
        isStaticWeb() {
            return _diskBridgeAvailable === false;
        },
        async bootstrap(force = false) {
            if (_diskBridgeAvailable === false) return null;
            if (_bootstrapCache && !force) return _bootstrapCache;
            if (_bootstrapPromise && !force) return _bootstrapPromise;
            // Reuse T=0 <head> pre-flight fetch if already in flight (0ms head-start overlap!)
            const boot = global.__STOCKCUT_BOOT__;
            let rawPromise;
            if (!force && boot && boot.bootstrapPromise) {
                const prefetchedRespP = boot.bootstrapPromise;
                boot.bootstrapPromise = null;
                rawPromise = Promise.resolve(prefetchedRespP).then((resp) => {
                    if (!resp) {
                        _diskBridgeAvailable = false;
                        return null;
                    }
                    if (resp.status === 404 || resp.status === 501 || resp.status === 405) {
                        _diskBridgeAvailable = false;
                        return null;
                    }
                    if (!resp.ok) {
                        throw new Error(`[DiskBridge] HTTP ${resp.status} for /@stockcut/bootstrap`);
                    }
                    const ct = (resp.headers && resp.headers.get('content-type')) || '';
                    if (ct && !ct.toLowerCase().includes('json')) {
                        _diskBridgeAvailable = false;
                        return null;
                    }
                    _diskBridgeAvailable = true;
                    return resp.json();
                }, () => {
                    _diskBridgeAvailable = false;
                    return null;
                });
            } else {
                rawPromise = _fetchDiskBridgeJson('/@stockcut/bootstrap', { cache: 'no-store' }, null, true);
            }
            _bootstrapPromise = rawPromise.then((data) => {
                if (data && data.anchor && data.anchor.workspaceRoot) {
                    setWorkspaceRoot(data.anchor.workspaceRoot);
                }
                _bootstrapCache = data;
                if (data && typeof StockCutProfile !== 'undefined' && StockCutProfile._absorbBootstrap) {
                    StockCutProfile._absorbBootstrap(data);
                }
                return data;
            });
            return _bootstrapPromise;
        },
        async loadProject(pathOrName) {
            if (!pathOrName || _diskBridgeAvailable === false) return null;
            const res = await _fetchDiskBridgeJson(
                `/@stockcut/project?path=${encodeURIComponent(pathOrName)}`,
                { cache: 'no-store' },
                null
            );
            return (res && res.ok) ? res.project : null;
        },
        async saveProject(payload) {
            if (_diskBridgeAvailable === false) return { ok: false };
            return await _fetchDiskBridgeJson('/@stockcut/project/save', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload || {})
            }, { ok: false });
        },
        async updateWorkspace(updates) {
            if (_diskBridgeAvailable === false) return { ok: false };
            return await _fetchDiskBridgeJson('/@stockcut/workspace', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(updates || {})
            }, { ok: false });
        },
        async updateSettings(updates) {
            if (_diskBridgeAvailable === false) return { ok: false };
            return await _fetchDiskBridgeJson('/@stockcut/settings', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(updates || {})
            }, { ok: false });
        },
        async upsertLinkMap(items) {
            if (_diskBridgeAvailable === false) return { ok: false };
            const list = Array.isArray(items) ? items : [items];
            return await _fetchDiskBridgeJson('/@stockcut/link-map', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ items: list })
            }, { ok: false });
        },
        async addLinks(items) {
            if (_diskBridgeAvailable === false) return { ok: false, items: [] };
            const list = Array.isArray(items) ? items : [items];
            return await _fetchDiskBridgeJson('/@stockcut/links/add', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ items: list })
            }, { ok: false, items: [] });
        },
        async removeLink(pathOrId) {
            if (_diskBridgeAvailable === false) return { ok: false };
            return await _fetchDiskBridgeJson('/@stockcut/links/remove', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ path: pathOrId, id: pathOrId })
            }, { ok: false });
        },
        async resolveLocalFile(name, size) {
            if (_diskBridgeAvailable === false) return '';
            const data = await _fetchDiskBridgeJson('/@stockcut/links/resolve', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ name, size: size || 0 })
            }, null);
            return (data && data.ok) ? data.path : '';
        },
        toFsUrl(absPath) {
            return resolveFileUrl(absPath);
        },
        resolveFilePath(name, size) {
            return this.resolveLocalFile(name, size);
        },
        addLink(item) {
            return this.addLinks(item);
        }
    };

    // ------------------------------------------------------------------------
    // 1B-2. UNIFIED SOFTWARE PROFILE (.stockcut/config/settings.json + registry/link_map.json)
    //       Đồng nhất giữa ổ đĩa C:/.stockcut (khi có bridge) và IndexedDB stockcut_profile (web tĩnh 100%)
    // ------------------------------------------------------------------------
    const StockCutProfile = (() => {
        const DEFAULT_SETTINGS = {
            engine: 'StockCut WASM SIMD + WebGL2',
            targetFps: 60,
            zeroRamPreload: true,
            directDiskStream: true,
            httpRangeStreaming: true,
            defaultAspectRatio: 'original',
            autoSaveOnEdit: true,
            effectPreviewLruLimit: 96
        };
        let _settings = { ...DEFAULT_SETTINGS };
        const _linkMap = new Map(); // canonicalKey -> { key, kind, origin, target, absPath, name, size, missing, updatedAt }
        let _hydrated = false;
        let _hydratePromise = null;
        let _idbSaveTimer = null;
        let _bridgeSyncQueue = [];
        let _bridgeSyncTimer = null;

        function _schedulePersistLinkMapToIdb() {
            if (typeof global.saveProfileItem !== 'function') return;
            if (!_hydrated) {
                // Must merge existing IndexedDB link_map before ever writing back (prevents boot clobber!)
                hydrate().then(() => _schedulePersistLinkMapToIdb()).catch(() => {});
                return;
            }
            if (_idbSaveTimer) return;
            _idbSaveTimer = setTimeout(() => {
                _idbSaveTimer = null;
                const obj = {};
                for (const [k, v] of _linkMap.entries()) obj[k] = v;
                global.saveProfileItem('link_map', { version: 1, updatedAt: Date.now(), entries: obj }).catch(() => {});
            }, 200);
        }

        function _scheduleBridgeLinkSync(entry) {
            if (!StockCutDiskBridge.isAvailable()) return;
            _bridgeSyncQueue.push(entry);
            if (_bridgeSyncTimer) return;
            _bridgeSyncTimer = setTimeout(() => {
                _bridgeSyncTimer = null;
                const batch = _bridgeSyncQueue.splice(0, _bridgeSyncQueue.length);
                if (batch.length > 0) {
                    StockCutDiskBridge.upsertLinkMap(batch).catch(() => {});
                }
            }, 300);
        }

        function _absorbBootstrap(boot) {
            if (!boot || typeof boot !== 'object') return;
            if (boot.settings && typeof boot.settings === 'object') {
                _settings = { ..._settings, ...boot.settings };
                if (typeof global.saveProfileItem === 'function') {
                    global.saveProfileItem('settings', _settings).catch(() => {});
                }
            }
            if (boot.linkMap && typeof boot.linkMap === 'object') {
                for (const [k, v] of Object.entries(boot.linkMap)) {
                    if (k && v && typeof v === 'object') {
                        _linkMap.set(normalizePath(k), { ...v, key: normalizePath(k) });
                    }
                }
                _schedulePersistLinkMapToIdb();
            }
        }

        async function hydrate() {
            if (_hydrated) return { settings: _settings, linkCount: _linkMap.size };
            if (_hydratePromise) return _hydratePromise;
            _hydratePromise = (async () => {
                if (typeof global.getProfileItem === 'function') {
                    try {
                        const [savedSettings, savedLinkMap] = await Promise.all([
                            global.getProfileItem('settings'),
                            global.getProfileItem('link_map')
                        ]);
                        if (savedSettings && typeof savedSettings === 'object') {
                            _settings = { ...DEFAULT_SETTINGS, ...savedSettings, ...(_bootstrapCache && _bootstrapCache.settings ? _bootstrapCache.settings : {}) };
                        }
                        if (savedLinkMap && savedLinkMap.entries && typeof savedLinkMap.entries === 'object') {
                            for (const [k, v] of Object.entries(savedLinkMap.entries)) {
                                const nk = normalizePath(k);
                                if (nk && v && !_linkMap.has(nk)) {
                                    _linkMap.set(nk, { ...v, key: nk });
                                }
                            }
                        }
                    } catch (err) {
                        console.warn('[StockCutProfile] IndexedDB profile hydrate warning:', err);
                    }
                }
                _hydrated = true;
                if (_bootstrapCache) _absorbBootstrap(_bootstrapCache);
                return { settings: _settings, linkCount: _linkMap.size };
            })();
            return _hydratePromise;
        }

        const settings = {
            get(key, fallback = undefined) {
                return (key in _settings) ? _settings[key] : fallback;
            },
            getAll() {
                return { ..._settings };
            },
            async set(updates) {
                if (!updates || typeof updates !== 'object') return { ..._settings };
                if (!_hydrated) await hydrate();
                _settings = { ..._settings, ...updates, updatedAt: Date.now() };
                if (typeof global.saveProfileItem === 'function') {
                    await global.saveProfileItem('settings', _settings);
                }
                if (StockCutDiskBridge.isAvailable()) {
                    await StockCutDiskBridge.updateSettings(updates).catch(() => {});
                }
                return { ..._settings };
            }
        };

        const linkMap = {
            upsert(entry, syncToDisk = true) {
                if (!entry || typeof entry !== 'object') return null;
                const rawKey = entry.key || entry.absPath || entry.path || entry.src || '';
                const key = normalizePath(rawKey);
                if (!key) return null;
                const prev = _linkMap.get(key) || {};
                const kind = inferResourceKind(key, entry.kind || entry.type || prev.kind || '');
                const isBuiltin = entry.origin === 'builtin' || isBuiltinServerAsset(key);
                const origin = entry.origin || prev.origin || (
                    key.startsWith('http://') || key.startsWith('https://') ? 'url' :
                    isBuiltin ? 'builtin' :
                    entry.hasHandle ? 'handle' : 'disk'
                );
                const rawTarget = entry.target || entry.url || prev.target || resolveFileUrl(key);
                const cleanTarget = (typeof rawTarget === 'string' && !rawTarget.startsWith('blob:')) ? rawTarget : (prev.target || '');
                const rec = {
                    key,
                    kind,
                    origin,
                    target: cleanTarget,
                    absPath: normalizePath(entry.absPath || prev.absPath || key),
                    name: entry.name || prev.name || key.split('/').filter(Boolean).pop() || key,
                    size: Number(entry.size ?? prev.size ?? 0) || 0,
                    missing: entry.missing !== undefined ? Boolean(entry.missing) : Boolean(prev.missing),
                    updatedAt: Date.now()
                };
                _linkMap.set(key, rec);
                _schedulePersistLinkMapToIdb();
                if (syncToDisk && !rec.key.startsWith('blob:') && !rec.key.startsWith('data:')) {
                    _scheduleBridgeLinkSync(rec);
                }
                return rec;
            },
            get(pathOrKey) {
                const key = normalizePath(pathOrKey);
                return key ? (_linkMap.get(key) || null) : null;
            },
            remove(pathOrKey, syncToDisk = true) {
                const key = normalizePath(pathOrKey);
                if (!key) return false;
                const existed = _linkMap.delete(key);
                if (existed) _schedulePersistLinkMapToIdb();
                if (syncToDisk && StockCutDiskBridge.isAvailable()) {
                    _scheduleBridgeLinkSync({ key, remove: true });
                }
                return existed;
            },
            markMissing(pathOrKey, reason = 'not_found', kind = '') {
                const key = normalizePath(pathOrKey);
                if (!key) return null;
                const prev = _linkMap.get(key);
                const rec = this.upsert({
                    ...(prev || {}),
                    key,
                    kind: kind || (prev && prev.kind) || inferResourceKind(key),
                    missing: true,
                    reason
                }, false);
                return rec;
            },
            list(kind = null) {
                const out = [];
                const filterKind = kind ? String(kind).toLowerCase() : null;
                for (const v of _linkMap.values()) {
                    if (!filterKind || v.kind === filterKind) out.push(v);
                }
                return out;
            },
            getAll() {
                const obj = {};
                for (const [k, v] of _linkMap.entries()) obj[k] = v;
                return obj;
            },
            get size() {
                return _linkMap.size;
            }
        };

        return { hydrate, settings, linkMap, _absorbBootstrap };
    })();
    global.StockCutProfile = StockCutProfile;
    global.inferResourceKind = inferResourceKind;

    // ------------------------------------------------------------------------
    // 1C-0. UNIFIED O(1) BOUNDED LRU CACHE & O(VIEWPORT) DOM-RECYCLING VIRTUAL GRID
    //       1 shared primitive powering Effects (10,000+), Media (10,000+), Fonts (1,000+)!
    // ------------------------------------------------------------------------
    class BoundedLruCache {
        constructor(maxEntries = 96, onEvict = null) {
            this.maxEntries = Math.max(1, Number(maxEntries) || 96);
            this.onEvict = typeof onEvict === 'function' ? onEvict : null;
            this._map = new Map();
        }
        get size() { return this._map.size; }
        has(key) { return this._map.has(key); }
        get(key) {
            if (!this._map.has(key)) return undefined;
            const val = this._map.get(key);
            this._map.delete(key);
            this._map.set(key, val);
            return val;
        }
        set(key, val) {
            if (this._map.has(key)) {
                const prev = this._map.get(key);
                this._map.delete(key);
                if (prev !== val && this.onEvict) this.onEvict(prev, key);
            }
            this._map.set(key, val);
            while (this._map.size > this.maxEntries) {
                const oldestKey = this._map.keys().next().value;
                const oldestVal = this._map.get(oldestKey);
                this._map.delete(oldestKey);
                if (this.onEvict) this.onEvict(oldestVal, oldestKey);
            }
            return val;
        }
        delete(key) {
            if (!this._map.has(key)) return false;
            const val = this._map.get(key);
            this._map.delete(key);
            if (this.onEvict) this.onEvict(val, key);
            return true;
        }
        clear() {
            if (this.onEvict) {
                for (const [k, v] of this._map.entries()) this.onEvict(v, k);
            }
            this._map.clear();
        }
    }

    // Zero-Allocation DOM-Recycling VirtualGrid (maintains O(viewport) live DOM nodes for 10,000+ items)
    class VirtualGrid {
        constructor(opts) {
            this.scrollEl = opts.scrollEl;
            this.contentEl = opts.contentEl;
            this.fixedCols = Math.max(0, Number(opts.cols) || 0);
            this.minColWidth = Math.max(40, Number(opts.minColWidth) || 96);
            this.rowHeight = Math.max(24, Number(opts.rowHeight) || 110);
            this.getRowHeight = typeof opts.getRowHeight === 'function' ? opts.getRowHeight : null;
            this.gapX = Number(opts.gapX ?? opts.gap ?? 8);
            this.gapY = Number(opts.gapY ?? opts.gap ?? 8);
            this.overscanRows = Math.max(1, Number(opts.overscanRows) || 2);
            this.createNode = opts.createNode;
            this.bindNode = opts.bindNode;
            this.unbindNode = typeof opts.unbindNode === 'function' ? opts.unbindNode : null;
            this.onVisibleRange = typeof opts.onVisibleRange === 'function' ? opts.onVisibleRange : null;

            this._items = [];
            this._active = new Map(); // itemIndex -> DOM node
            this._pool = [];          // recycled hidden DOM nodes
            this._rafId = 0;
            this._cols = this.fixedCols || 2;
            this._cellW = 0;
            this._rowH = this.rowHeight;
            this._lastStart = -1;
            this._lastEnd = -1;
            this._lastCols = -1;
            this._lastCellW = -1;
            this._lastRowH = -1;
            this._lastTotal = -1;
            this._destroyed = false;

            if (this.contentEl) {
                this.contentEl.style.setProperty('position', 'relative', 'important');
                this.contentEl.style.setProperty('display', 'block', 'important');
                this.contentEl.style.setProperty('min-height', '0px', 'important');
            }

            this._onScroll = () => this._scheduleRender();
            if (this.scrollEl) {
                this.scrollEl.addEventListener('scroll', this._onScroll, { passive: true });
            }
            if (typeof ResizeObserver !== 'undefined' && this.contentEl) {
                this._ro = new ResizeObserver(() => this._scheduleRender(true));
                this._ro.observe(this.contentEl);
                if (this.scrollEl && this.scrollEl !== this.contentEl) {
                    this._ro.observe(this.scrollEl);
                }
            }
        }

        get mountedCount() {
            return this._active.size;
        }

        get totalCount() {
            return this._items.length;
        }

        getActiveNode(index) {
            return this._active.get(index) || null;
        }

        forEachActive(fn) {
            for (const [idx, node] of this._active.entries()) {
                fn(node, this._items[idx], idx);
            }
        }

        _hideNode(node) {
            node.style.setProperty('display', 'none', 'important');
        }

        _positionNode(node, x, y, cellW, rowH) {
            node.style.removeProperty('display');
            node.style.setProperty('position', 'absolute', 'important');
            node.style.setProperty('left', x + 'px', 'important');
            node.style.setProperty('top', y + 'px', 'important');
            node.style.setProperty('width', cellW + 'px', 'important');
            node.style.setProperty('height', rowH + 'px', 'important');
            node.style.setProperty('min-height', '0px', 'important');
            node.style.setProperty('box-sizing', 'border-box', 'important');
        }

        setItems(items, resetScroll = false) {
            this._items = Array.isArray(items) ? items : [];
            if (resetScroll && this.scrollEl) this.scrollEl.scrollTop = 0;
            for (const [idx, node] of this._active.entries()) {
                if (this.unbindNode) this.unbindNode(node, idx);
                this._hideNode(node);
                this._pool.push(node);
            }
            this._active.clear();
            this._lastStart = -1;
            this._lastEnd = -1;
            this._lastTotal = -1;
            this.renderNow(true);
        }

        refreshItem(index) {
            const node = this._active.get(index);
            if (node && index >= 0 && index < this._items.length) {
                this.bindNode(node, this._items[index], index);
            }
        }

        updateLayout() {
            this.renderNow(true);
        }

        _scheduleRender(forceLayout = false) {
            if (this._destroyed) return;
            if (forceLayout) {
                this._lastCols = -1;
                this._lastCellW = -1;
            }
            if (this._rafId) return;
            this._rafId = requestAnimationFrame(() => {
                this._rafId = 0;
                this.renderNow(forceLayout);
            });
        }

        renderNow(force = false) {
            if (this._destroyed || !this.contentEl || !this.scrollEl) return;
            const total = this._items.length;
            const width = this.contentEl.clientWidth || this.scrollEl.clientWidth || 0;
            const viewH = this.scrollEl.clientHeight || 0;
            if (total === 0) {
                this.contentEl.style.setProperty('height', '0px', 'important');
                for (const [idx, node] of this._active.entries()) {
                    if (this.unbindNode) this.unbindNode(node, idx);
                    this._hideNode(node);
                    this._pool.push(node);
                }
                this._active.clear();
                this._lastStart = 0;
                this._lastEnd = 0;
                this._lastTotal = 0;
                return;
            }
            if (width <= 0 || viewH <= 0) return;

            const cols = this.fixedCols > 0
                ? this.fixedCols
                : Math.max(1, Math.floor((width + this.gapX) / (this.minColWidth + this.gapX)));
            const cellW = Math.max(1, (width - this.gapX * (cols - 1)) / cols);
            const rowH = this.getRowHeight ? Math.max(24, Number(this.getRowHeight(cellW)) || this.rowHeight) : this.rowHeight;
            const rowStride = rowH + this.gapY;
            const totalRows = Math.ceil(total / cols);
            const totalH = Math.max(0, totalRows * rowStride - this.gapY);

            this._cols = cols;
            this._cellW = cellW;
            this._rowH = rowH;
            this.contentEl.style.setProperty('height', totalH + 'px', 'important');

            let offsetTop = 0;
            let cur = this.contentEl;
            while (cur && cur !== this.scrollEl) {
                offsetTop += cur.offsetTop || 0;
                cur = cur.offsetParent;
            }
            const scrollRel = Math.max(0, (this.scrollEl.scrollTop || 0) - offsetTop);
            const firstRow = Math.max(0, Math.floor(scrollRel / rowStride) - this.overscanRows);
            const lastRow = Math.min(totalRows - 1, Math.ceil((scrollRel + viewH) / rowStride) + this.overscanRows);
            const startIdx = firstRow * cols;
            const endIdx = Math.min(total, (lastRow + 1) * cols);

            const geomChanged = force || cols !== this._lastCols || Math.abs(cellW - this._lastCellW) > 0.5 || Math.abs(rowH - this._lastRowH) > 0.5 || total !== this._lastTotal;
            if (!geomChanged && startIdx === this._lastStart && endIdx === this._lastEnd) return;

            // 1. Recycle nodes outside [startIdx, endIdx)
            for (const [idx, node] of this._active.entries()) {
                if (idx < startIdx || idx >= endIdx) {
                    if (this.unbindNode) this.unbindNode(node, idx);
                    this._hideNode(node);
                    this._pool.push(node);
                    this._active.delete(idx);
                }
            }

            // 2. Mount or reposition visible window
            const frag = document.createDocumentFragment();
            let appended = false;
            for (let idx = startIdx; idx < endIdx; idx++) {
                const row = (idx / cols) | 0;
                const col = idx - row * cols;
                const x = col * (cellW + this.gapX);
                const y = row * rowStride;
                let node = this._active.get(idx);
                if (!node) {
                    node = this._pool.pop();
                    if (!node) {
                        node = this.createNode();
                        frag.appendChild(node);
                        appended = true;
                    }
                    this._positionNode(node, x, y, cellW, rowH);
                    this.bindNode(node, this._items[idx], idx);
                    this._active.set(idx, node);
                } else if (geomChanged) {
                    this._positionNode(node, x, y, cellW, rowH);
                }
            }
            if (appended) this.contentEl.appendChild(frag);

            this._lastStart = startIdx;
            this._lastEnd = endIdx;
            this._lastCols = cols;
            this._lastCellW = cellW;
            this._lastRowH = rowH;
            this._lastTotal = total;
            if (this.onVisibleRange) this.onVisibleRange(startIdx, endIdx);
        }

        destroy() {
            this._destroyed = true;
            if (this._rafId) cancelAnimationFrame(this._rafId);
            if (this.scrollEl) this.scrollEl.removeEventListener('scroll', this._onScroll);
            if (this._ro) this._ro.disconnect();
            this._active.clear();
            this._pool.length = 0;
        }
    }

    global.StockCutUI = {
        BoundedLruCache,
        VirtualGrid
    };

    // ------------------------------------------------------------------------
    // 1C. UNIFIED VISIBLE LAZY TASK QUEUE (1 Abstraction cho moi UI Panels)
    // ------------------------------------------------------------------------
    function createVisibleTaskQueue(opts = {}) {
        const concurrency = Math.max(1, Number(opts.concurrency) || 2);
        const rootMargin = opts.rootMargin || '120px 0px';
        const isVisibleFn = typeof opts.isVisible === 'function' ? opts.isVisible : (() => true);
        const isDoneFn = typeof opts.isDone === 'function' ? opts.isDone : (() => false);
        const getGenFn = typeof opts.getGeneration === 'function' ? opts.getGeneration : (() => 0);
        const runTaskFn = typeof opts.runTask === 'function' ? opts.runTask : (() => Promise.resolve());

        const pending = [];
        const deferred = [];
        const queuedKeys = new WeakSet();
        let activeCount = 0;
        let observer = null;

        function ensureObserver() {
            if (observer || typeof IntersectionObserver !== 'function') return observer;
            observer = new IntersectionObserver((entries) => {
                for (const ent of entries) {
                    if (!ent.isIntersecting) continue;
                    const el = ent.target;
                    const payload = el._visibleTaskPayload;
                    if (!payload || isDoneFn(payload.item, el)) {
                        observer.unobserve(el);
                        continue;
                    }
                    if (!isVisibleFn(el)) {
                        if (!deferred.some(d => d.el === el)) {
                            deferred.push({ item: payload.item, el });
                        }
                        continue;
                    }
                    observer.unobserve(el);
                    enqueue(payload.item, el, false);
                }
            }, { root: null, rootMargin });
            return observer;
        }

        function drain() {
            while (activeCount < concurrency && pending.length > 0) {
                const job = pending.shift();
                if (!job || isDoneFn(job.item, job.el)) continue;
                const genAtStart = getGenFn();
                activeCount++;
                Promise.resolve()
                    .then(() => runTaskFn(job.item, job.el, job.highPriority, genAtStart))
                    .catch((err) => {
                        if (err && err.name !== 'AbortError') {
                            console.warn('[VisibleTaskQueue] task error:', err);
                        }
                    })
                    .finally(() => {
                        activeCount = Math.max(0, activeCount - 1);
                        drain();
                    });
            }
        }

        function enqueue(item, el, highPriority = false) {
            if (!item || isDoneFn(item, el)) return;
            if (!highPriority && !isVisibleFn(el)) {
                if (el && !deferred.some(d => d.el === el)) {
                    deferred.push({ item, el });
                }
                return;
            }
            const dedupKey = (typeof item === 'object' && item !== null) ? item : el;
            if (dedupKey && queuedKeys.has(dedupKey) && !highPriority) return;
            if (dedupKey) queuedKeys.add(dedupKey);
            const job = { item, el, highPriority };
            if (highPriority) pending.unshift(job);
            else pending.push(job);
            drain();
        }

        function observe(el, item) {
            if (!el || isDoneFn(item, el)) return;
            el._visibleTaskPayload = { item };
            const obs = ensureObserver();
            if (obs) {
                obs.observe(el);
            } else {
                enqueue(item, el, false);
            }
        }

        function flushDeferred() {
            for (let i = deferred.length - 1; i >= 0; i--) {
                const entry = deferred[i];
                if (!entry || !entry.el || !entry.el.isConnected || isDoneFn(entry.item, entry.el)) {
                    deferred.splice(i, 1);
                    continue;
                }
                if (isVisibleFn(entry.el)) {
                    deferred.splice(i, 1);
                    if (observer) observer.unobserve(entry.el);
                    enqueue(entry.item, entry.el, false);
                }
            }
        }

        function clear() {
            pending.length = 0;
            deferred.length = 0;
        }

        return { observe, enqueue, flushDeferred, clear, drain };
    }
    global.createVisibleTaskQueue = createVisibleTaskQueue;

    // Khởi chạy bootstrap ngay lập tức song song với quá trình tải trang
    if (typeof window !== 'undefined' && window.location && window.location.protocol !== 'file:') {
        StockCutDiskBridge.bootstrap();
    }

    global.resolveFileUrl = resolveFileUrl;
    global.isBuiltinServerAsset = isBuiltinServerAsset;
    global.registerUserFileUrl = registerUserFileUrl;
    global.setWorkspaceRoot = setWorkspaceRoot;
    global.getWorkspaceRoot = getWorkspaceRoot;
    global.openDirectoryPicker = openDirectoryPicker;
    global.StockCutDiskBridge = StockCutDiskBridge;

    const MEDIA_TYPE_MAP = {
        video: 0,
        image: 1,
        audio: 2,
        font: 3
    };

    const TYPE_NAME_MAP = ['video', 'image', 'audio', 'font'];

    // ------------------------------------------------------------------------
    // 2. ULTRA-THIN RESOURCE ADAPTER (DELEGATING TO C++ RESOURCE REGISTRY)
    // ------------------------------------------------------------------------

    class StockCutResourceAdapter {
        constructor() {
            // SSOT 2 tang kho tai nguyen:
            // - Global repo (Asset/ cua server + moi file/thu muc nguoi dung tung nap): khong bi xoa khi doi du an
            // - Project scope (file cuc bo cua du an dang mo): duoc don khi doi du an
            this._globalAssetUrls = new Map();
            this._globalAssetFiles = new Map();
            this._assetUrls = new Map();
            this._assetFiles = new Map();
            this._missingResources = new Map();       // canonicalKey -> { src, url, reason, reportedAt }
            // Bo dem giai ma hinh anh & am thanh nhe (Chi nap khi render frame hoac playback)
            this._imageCache = new Map();             // url -> { img, bytes }
            this._audioBufferCache = new Map();       // url -> AudioBuffer
            this._arrayBufferCache = new Map();       // url -> ArrayBuffer
            this._inFlightArrayBuffers = new Map();   // url -> Promise<ArrayBuffer>
            this._inFlightDecodedAudio = new Map();   // url -> Promise<AudioBuffer>
            this._bassBakeCache = new Map();          // key -> { envelope }
            this.createVisibleTaskQueue = createVisibleTaskQueue;

            // Thùng dữ liệu dự phòng trước khi WASM tải xong
            this._earlyQueue = [];
            this._earlyCatalog = {
                type: ['All', 'Phonk', 'Background music', 'Pop', 'Chill', 'R&B', 'High Tempo'],
                Categories: ['RECOMMEND', 'POP', 'R&B', 'HEALING', 'WARM', 'HIGH TEMPO'],
                Recommended: []
            };

            this._listeners = {
                add: new Set(),
                remove: new Set(),
                change: new Set()
            };

            this._isManifestLoaded = false;
            this._projectEpoch = 1;

            // Tự động kết nối với C++ WasmBridge khi khởi tạo xong
            this._initNativeBinding();
        }

        async _initNativeBinding() {
            if (global.WasmBridge && typeof global.WasmBridge.whenReady === 'function') {
                try {
                    await global.WasmBridge.whenReady();
                    // Flush toàn bộ các mục nạp sớm vào C++ Core
                    if (this._earlyQueue.length > 0 && global.WasmBridge.resources) {
                        for (const item of this._earlyQueue) {
                            this._registerToCpp(item.item, item.extra);
                        }
                        this._earlyQueue = [];
                    }
                    // Bơm sự kiện từ C++ sang JS
                    this.pollEvents();
                } catch (e) {
                    console.warn('[ResourceAdapter] Native binding warning:', e);
                }
            }
        }

        // --- Event Subscription ---
        on(event, fn) {
            if (this._listeners[event]) this._listeners[event].add(fn);
        }

        off(event, fn) {
            if (this._listeners[event]) this._listeners[event].delete(fn);
        }

        _emit(event, data) {
            if (this._listeners[event]) {
                for (const fn of this._listeners[event]) {
                    try { fn(data); } catch (e) { console.warn(`[ResourceAdapter] Event '${event}' handler error:`, e); }
                }
            }
        }

        // --- C++ Event Poller ---
        pollEvents() {
            if (!global.WasmBridge || !global.WasmBridge.resources || typeof global.WasmBridge.resources.pollEvent !== 'function') {
                return;
            }
            let ev;
            while ((ev = global.WasmBridge.resources.pollEvent())) {
                const entry = global.WasmBridge.resources.getEntry(ev.resourceId);
                if (!entry) continue;
                this._decorateEntry(entry);
                if (ev.eventType === 1) { // ADD
                    this._emit('add', entry);
                } else if (ev.eventType === 2) { // REMOVE
                    this._emit('remove', entry);
                } else if (ev.eventType === 3) { // UPDATE
                    this._emit('change', entry);
                } else if (ev.eventType === 4) { // EVICT (C++ ra lệnh thu hồi RAM)
                    this._evictDecodedMemory(entry.url, entry.key);
                }
            }
        }

        _decorateEntry(entry) {
            entry.url = resolveFileUrl(entry.path);
            entry.blobUrl = entry.url;
            entry.thumb = entry.type === 'image' ? entry.url : null;
            entry.audioGenre = entry.genre || 'All';
            return entry;
        }

        _registerToCpp(item, extra = {}) {
            if (!global.WasmBridge || !global.WasmBridge.resources) return null;
            const rawPath = item.path || item.src || (extra && extra.path) || '';
            const canonicalPath = normalizePath(rawPath);
            if (!canonicalPath) return null;

            const fileName = item.name || canonicalPath.split('/').filter(Boolean).pop() || 'resource';
            const ext = fileName.split('.').pop().toLowerCase();

            let mediaType = 0;
            if (item.type) {
                mediaType = MEDIA_TYPE_MAP[item.type] ?? 0;
            } else {
                if (['png', 'jpg', 'jpeg', 'webp', 'gif', 'svg', 'bmp'].includes(ext)) mediaType = 1;
                else if (['mp3', 'wav', 'm4a', 'ogg', 'flac', 'aac', 'wma'].includes(ext)) mediaType = 2;
                else if (['ttf', 'otf', 'woff', 'woff2'].includes(ext)) mediaType = 3;
            }

            let flags = 0;
            if (item.isAsset || isBuiltinServerAsset(canonicalPath)) flags |= 1; // RES_FLAG_IS_ASSET
            if (item.isProjectFile) flags |= 2; // RES_FLAG_IS_PROJECT
            flags |= 8; // RES_FLAG_STREAMABLE

            const size = item.size || extra.size || (extra.file && extra.file.size) || 0;
            const durationMs = item.durationMs || (item.duration ? Math.round(item.duration * 1000) : 0);
            const title = item.title || item.name || fileName;
            const artist = item.artist || item.cat || (mediaType === 2 ? 'Audio' : '');
            const genre = item.genre || item.audioGenre || item.type || 'All';

            const resId = global.WasmBridge.resources.register(
                mediaType,
                canonicalPath,
                fileName,
                title,
                artist,
                genre,
                size,
                durationMs,
                item.width || 0,
                item.height || 0,
                flags
            );

            if (resId) {
                const entry = global.WasmBridge.resources.getEntry(resId);
                if (entry) {
                    this._decorateEntry(entry);
                    if (extra.blob || extra.file) entry.blob = extra.blob || extra.file;
                    if (extra.handle) entry.handle = extra.handle;
                    return entry;
                }
            }
            return null;
        }

        // --- Core Resource Lifecycle (Zero Business in JS, 100% C++) ---
        register(item, extra = {}) {
            if (!item) return null;
            if (!item.type) {
                const ext = (item.name || item.path || item.src || '').split('.').pop().toLowerCase();
                if (['png', 'jpg', 'jpeg', 'webp', 'gif', 'svg', 'bmp'].includes(ext)) item.type = 'image';
                else if (['mp3', 'wav', 'm4a', 'ogg', 'flac', 'aac', 'wma'].includes(ext)) item.type = 'audio';
                else if (['ttf', 'otf', 'woff', 'woff2'].includes(ext)) item.type = 'font';
                else if (['mp4', 'webm', 'mov', 'mkv', 'avi', 'm4v'].includes(ext)) item.type = 'video';
            }
            if (global.WasmBridge && global.WasmBridge.isReady() && global.WasmBridge.resources) {
                const entry = this._registerToCpp(item, extra);
                this.pollEvents();
                return entry;
            }

            // Lưu tạm vào earlyQueue nếu WASM chưa sẵn sàng
            this._earlyQueue.push({ item, extra });
            const rawPath = item.path || item.src || '';
            const canonicalPath = normalizePath(rawPath);
            const fileName = item.name || canonicalPath.split('/').filter(Boolean).pop() || 'resource';
            const streamUrl = resolveFileUrl(canonicalPath);
            const entry = {
                id: `res_${item.type || 'video'}_${fileName.replace(/[^a-zA-Z0-9]/g, '_')}`,
                key: canonicalPath,
                path: rawPath,
                name: fileName,
                title: item.title || fileName,
                artist: item.artist || '',
                genre: item.genre || item.type || 'All',
                type: item.type || 'video',
                size: item.size || 0,
                duration: item.duration || 0,
                url: streamUrl,
                blobUrl: streamUrl,
                thumb: item.type === 'image' ? streamUrl : null,
                isDisk: true,
                isAsset: !!(item.isAsset || isBuiltinServerAsset(canonicalPath)),
                isProjectFile: !!item.isProjectFile
            };
            this._emit('add', entry);
            return entry;
        }

        unregister(keyOrId) {
            if (!keyOrId) return false;
            if (global.WasmBridge && global.WasmBridge.isReady() && global.WasmBridge.resources) {
                let resId = 0;
                if (typeof keyOrId === 'number') {
                    resId = keyOrId;
                } else {
                    resId = global.WasmBridge.resources.findByPath(normalizePath(keyOrId));
                }
                if (resId) {
                    const ok = global.WasmBridge.resources.unregister(resId);
                    this.pollEvents();
                    return ok;
                }
            }
            return false;
        }

        resolveDescriptor(src) {
            if (!src) return null;
            const norm = normalizePath(src);
            if (global.WasmBridge && global.WasmBridge.isReady() && global.WasmBridge.resources) {
                let resId = global.WasmBridge.resources.findByPath(norm);
                if (!resId && norm !== src) {
                    resId = global.WasmBridge.resources.findByPath(src);
                }
                if (!resId && global.WasmBridge.resources.findByName) {
                    resId = global.WasmBridge.resources.findByName(src);
                }
                if (resId) {
                    const entry = global.WasmBridge.resources.getEntry(resId);
                    return entry ? this._decorateEntry(entry) : null;
                }
            }
            for (const q of this._earlyQueue) {
                if (normalizePath(q.item.path) === norm || q.item.name === src) {
                    return {
                        key: norm,
                        path: q.item.path,
                        url: resolveFileUrl(q.item.path),
                        name: q.item.name,
                        type: q.item.type
                    };
                }
            }
            return null;
        }

        _setMapAliases(map, path, value) {
            if (!path || value === undefined || value === null) return;
            map.set(path, value);
            const clean = String(path).replace(/^\/+/, '');
            map.set(clean, value);
            map.set('/' + clean, value);
            if (clean.toLowerCase().startsWith('project/')) {
                const sub = clean.slice(8);
                map.set(sub, value);
                map.set('/' + sub, value);
            }
            const baseName = clean.split('/').filter(Boolean).pop();
            if (baseName) {
                map.set(baseName, value);
                map.set('/' + baseName, value);
            }
        }

        _lookupAlias(map, src) {
            if (!src) return null;
            if (map.has(src)) return map.get(src);
            const clean = String(src).replace(/^\/+/, '');
            if (map.has(clean)) return map.get(clean);
            if (map.has('/' + clean)) return map.get('/' + clean);
            if (clean.toLowerCase().startsWith('project/')) {
                const sub = clean.slice(8);
                if (map.has(sub)) return map.get(sub);
                if (map.has('/' + sub)) return map.get('/' + sub);
            }
            return null;
        }

        get settings() {
            return StockCutProfile.settings;
        }

        get linkMap() {
            return StockCutProfile.linkMap;
        }

        getWorkspaceRoot() {
            return getWorkspaceRoot();
        }

        isBuiltinServerAsset(src) {
            return isBuiltinServerAsset(src);
        }

        reportMissingResource(src, url = '', reason = 'not_found', silent = false, kind = '') {
            const key = normalizePath(src || url);
            if (!key) return null;
            const prev = this._missingResources.get(key);
            if (prev) return prev;
            const resolvedKind = inferResourceKind(src || url, kind);
            const rec = {
                key,
                kind: resolvedKind,
                src: src || url,
                url: url || '',
                reason: String(reason || 'not_found'),
                reportedAt: Date.now()
            };
            this._missingResources.set(key, rec);
            StockCutProfile.linkMap.markMissing(key, rec.reason, resolvedKind);
            if (!silent) {
                console.warn(
                    `[ResourceSystem] Không tải được tài nguyên (${resolvedKind}, file không tồn tại hoặc đã bị xóa): "${rec.src}"` +
                    (rec.url && rec.url !== rec.src ? ` -> ${rec.url}` : '') +
                    (rec.reason ? ` (${rec.reason})` : '')
                );
            }
            return rec;
        }

        clearMissingResource(src) {
            const key = normalizePath(src);
            if (key) this._missingResources.delete(key);
        }

        isResourceMissing(src) {
            const key = normalizePath(src);
            return Boolean(key && this._missingResources.has(key));
        }

        getMissingResources() {
            return Array.from(this._missingResources.values());
        }

        getAssetUrl(src) {
            return this._lookupAlias(this._assetUrls, src) || this._lookupAlias(this._globalAssetUrls, src);
        }

        getAssetFile(src) {
            return this._lookupAlias(this._assetFiles, src) || this._lookupAlias(this._globalAssetFiles, src);
        }

        getAssetUrlMap() {
            const out = {};
            for (const [k, v] of this._globalAssetUrls.entries()) {
                if (k && typeof v === 'string' && v) out[k] = v;
            }
            for (const [k, v] of this._assetUrls.entries()) {
                if (k && typeof v === 'string' && v) out[k] = v;
            }
            return out;
        }

        getAssetFileMap() {
            const out = {};
            const append = (map) => {
                for (const [k, v] of map.entries()) {
                    if (!k || !v) continue;
                    if ((typeof File !== 'undefined' && v instanceof File) ||
                        (typeof Blob !== 'undefined' && v instanceof Blob) ||
                        (typeof v.getFile === 'function')) {
                        out[k] = v;
                    }
                }
            };
            append(this._globalAssetFiles);
            append(this._assetFiles);
            return out;
        }

        resolveUrl(src) {
            if (!src) return '';
            const aliased = this.getAssetUrl(src);
            if (aliased) return aliased;
            const fileObj = this.getAssetFile(src);
            if (fileObj && typeof Blob !== 'undefined' && fileObj instanceof Blob) {
                const lazyUrl = URL.createObjectURL(fileObj);
                this._setMapAliases(this._assetUrls, src, lazyUrl);
                return lazyUrl;
            }
            const desc = this.resolveDescriptor(src);
            if (desc && desc.url) return desc.url;
            return resolveFileUrl(src);
        }

        list(type) {
            const mType = MEDIA_TYPE_MAP[type] ?? 0;
            if (global.WasmBridge && global.WasmBridge.isReady() && global.WasmBridge.resources) {
                const count = global.WasmBridge.resources.getCountByType(mType);
                const out = [];
                for (let i = 0; i < count; i++) {
                    const resId = global.WasmBridge.resources.getIdByTypeIndex(mType, i);
                    if (resId) {
                        const entry = global.WasmBridge.resources.getEntry(resId);
                        if (entry) out.push(this._decorateEntry(entry));
                    }
                }
                return out;
            }
            // Fallback danh sách nạp sớm (Phân loại chính xác theo đuôi file)
            return this._earlyQueue
                .filter(q => {
                    let t = q.item.type;
                    if (!t) {
                        const ext = (q.item.name || q.item.path || q.item.src || '').split('.').pop().toLowerCase();
                        if (['png', 'jpg', 'jpeg', 'webp', 'gif', 'svg', 'bmp'].includes(ext)) t = 'image';
                        else if (['mp3', 'wav', 'm4a', 'ogg', 'flac', 'aac', 'wma'].includes(ext)) t = 'audio';
                        else if (['ttf', 'otf', 'woff', 'woff2'].includes(ext)) t = 'font';
                        else if (['mp4', 'webm', 'mov', 'mkv', 'avi', 'm4v'].includes(ext)) t = 'video';
                        else t = 'video';
                    }
                    return t === type;
                })
                .map(q => {
                    const p = normalizePath(q.item.path);
                    return {
                        id: `early_${type}_${q.item.name}`,
                        key: p,
                        path: q.item.path,
                        name: q.item.name,
                        title: q.item.title || q.item.name,
                        artist: q.item.artist || '',
                        type,
                        size: q.item.size || 0,
                        duration: q.item.duration || 0,
                        url: resolveFileUrl(p),
                        blobUrl: resolveFileUrl(p),
                        thumb: type === 'image' ? resolveFileUrl(p) : null
                    };
                });
        }

        getAudioCatalog() {
            const recommended = this.list('audio');
            return {
                type: [...this._earlyCatalog.type],
                Categories: [...this._earlyCatalog.Categories],
                Recommended: recommended.length > 0 ? recommended : [...this._earlyCatalog.Recommended]
            };
        }

        async persistUserVaultEntry(entry) {
            if (!entry || (!entry.key && !entry.path)) return;
            const kind = inferResourceKind(entry.path || entry.key, entry.type || entry.kind || '');
            StockCutProfile.linkMap.upsert({
                key: entry.path || entry.key,
                kind,
                origin: entry.handle ? 'handle' : 'disk',
                target: (typeof entry.url === 'string' && !entry.url.startsWith('blob:')) ? entry.url : '',
                absPath: entry.absPath || entry.path || entry.key,
                name: entry.name || String(entry.path || entry.key).split('/').pop() || '',
                size: entry.size || 0,
                missing: false
            });
            if (typeof global.saveVaultEntries !== 'function') return;
            try {
                await global.saveVaultEntries([{
                    key: normalizePath(entry.key || entry.path),
                    path: entry.path || entry.key,
                    name: entry.name || String(entry.path || entry.key).split('/').pop() || '',
                    folderName: entry.folderName || '',
                    type: kind,
                    size: entry.size || 0,
                    lastModified: entry.lastModified || 0,
                    handle: entry.handle || null,
                    url: (typeof entry.url === 'string' && !entry.url.startsWith('blob:')) ? entry.url : ''
                }]);
            } catch (err) {
                console.warn('[ResourceSystem] Không thể lưu mục vào user_vault IndexedDB:', err);
            }
        }

        async hydrateUserVault() {
            if (this._vaultHydrated || typeof global.getVaultEntries !== 'function') return [];
            this._vaultHydrated = true;
            try {
                const entries = await global.getVaultEntries();
                if (!Array.isArray(entries) || entries.length === 0) return [];
                // Parallelize handle permission & file probes (O(1) wall time instead of O(N) serial awaits!)
                const hydrated = [];
                await Promise.all(entries.map(async (e) => {
                    if (!e || !e.path) return;
                    const kind = inferResourceKind(e.path, e.type || e.kind || '');
                    let valid = true;
                    let liveFile = null;
                    if (e.handle && typeof e.handle.getFile === 'function') {
                        try {
                            let perm = 'granted';
                            if (typeof e.handle.queryPermission === 'function') {
                                perm = await e.handle.queryPermission({ mode: 'read' });
                            }
                            if (perm === 'granted') {
                                liveFile = await e.handle.getFile();
                            }
                        } catch (handleErr) {
                            valid = false;
                            this.reportMissingResource(e.path, e.url || e.path, handleErr && handleErr.name ? handleErr.name : 'deleted_or_inaccessible', false, kind);
                        }
                    }
                    if (!valid) return;
                    if (liveFile) {
                        this._setMapAliases(this._globalAssetFiles, e.path, liveFile);
                    } else if (e.handle) {
                        this._setMapAliases(this._globalAssetFiles, e.path, e.handle);
                    }
                    const resolvedUrl = e.url ? resolveFileUrl(e.url) : resolveFileUrl(e.path);
                    if (resolvedUrl) {
                        this._setMapAliases(this._globalAssetUrls, e.path, resolvedUrl);
                    }
                    StockCutProfile.linkMap.upsert({
                        key: e.path,
                        kind,
                        origin: e.handle ? 'handle' : 'disk',
                        target: resolvedUrl,
                        absPath: e.path,
                        name: e.name,
                        size: (liveFile && liveFile.size) || e.size || 0,
                        missing: false
                    }, false);
                    this.register({
                        path: e.path,
                        src: e.path,
                        name: e.name,
                        type: kind,
                        size: (liveFile && liveFile.size) || e.size || 0,
                        isAsset: false,
                        isProjectFile: false,
                        scope: 'local'
                    }, {
                        file: liveFile,
                        handle: e.handle || null,
                        url: resolvedUrl
                    });
                    hydrated.push(e);
                }));
                return hydrated;
            } catch (err) {
                console.warn('[ResourceSystem] Không thể đọc user_vault IndexedDB:', err);
                return [];
            }
        }

        // --- Manifest Reader (Nạp bất đồng bộ, tách biệt: KHÔNG chờ IndexedDB Profile hay User Vault!) ---
        async loadManifest(manifestUrl = 'Asset/manifest.json') {
            if (this._isManifestLoaded) {
                return this.getAudioCatalog();
            }
            if (this._manifestLoadPromise) {
                return this._manifestLoadPromise;
            }
            this._manifestLoadPromise = (async () => {
                try {
                    // Kick off IndexedDB profile hydration independently (never stalls media/audio/image lists!)
                    StockCutProfile.hydrate().then(() => {
                        for (const ent of StockCutProfile.linkMap.list()) {
                            if (!ent || !ent.key || ent.missing) continue;
                            if (ent.target) this._setMapAliases(this._globalAssetUrls, ent.key, ent.target);
                        }
                    }, (err) => {
                        console.warn('[ResourceAdapter] Profile hydrate warning:', err);
                    });

                    let data = null;
                    const boot = await StockCutDiskBridge.bootstrap();
                    if (boot && boot.builtinManifest) {
                        data = boot.builtinManifest;
                    } else {
                        const res = await fetch(new URL(manifestUrl, document.baseURI).href);
                        if (!res.ok) throw new Error(`HTTP ${res.status}`);
                        data = await res.json();
                    }
                    if (!data) return null;
                    detectWorkspaceRootFromManifest(data, manifestUrl);

                    // 1. Đăng ký tài nguyên cấp sẵn (/Asset/... - Built-in Cloud Assets cho GitHub/Render)
                    if (Array.isArray(data.video)) {
                        for (const v of data.video) {
                            this.register({ ...v, type: 'video', isAsset: true, scope: 'builtin' });
                        }
                    }
                    if (Array.isArray(data.image)) {
                        for (const im of data.image) {
                            this.register({ ...im, type: 'image', isAsset: true, scope: 'builtin' });
                        }
                    }
                    if (data.audio) {
                        let audioConf = Array.isArray(data.audio) ? data.audio[0] : data.audio;
                        if (audioConf) {
                            if (Array.isArray(audioConf.type)) this._earlyCatalog.type = audioConf.type;
                            if (Array.isArray(audioConf.Categories)) this._earlyCatalog.Categories = audioConf.Categories;
                            if (Array.isArray(audioConf.Recommended)) {
                                for (const aud of audioConf.Recommended) {
                                    this.register({ ...aud, type: 'audio', isAsset: true, scope: 'builtin' });
                                }
                            }
                        }
                    }

                    // 2. Đăng ký các link tuyệt đối của người dùng từ C:/.stockcut/ (kind-agnostic: link_map + media/audio/text)
                    if (boot) {
                        if (Array.isArray(boot.missingLinks)) {
                            for (const miss of boot.missingLinks) {
                                if (miss && miss.path) {
                                    this.reportMissingResource(miss.path, resolveFileUrl(miss.path), 'deleted_on_disk', false, miss.kind || miss.type || '');
                                }
                            }
                        }
                        if (Array.isArray(boot.media)) {
                            for (const m of boot.media) {
                                const p = m && (m.path || m.absPath || m.src);
                                const kind = inferResourceKind(p, m && (m.kind || m.type));
                                if (m && m.missingOnDisk) {
                                    this.reportMissingResource(p, resolveFileUrl(p), 'deleted_on_disk', false, kind);
                                    continue;
                                }
                                this.register({ ...m, type: kind, isAsset: false, scope: 'local' });
                                if (p) this._setMapAliases(this._globalAssetUrls, p, resolveFileUrl(p));
                            }
                        }
                        if (Array.isArray(boot.audio)) {
                            for (const a of boot.audio) {
                                const p = a && (a.path || a.absPath || a.src);
                                if (a && a.missingOnDisk) {
                                    this.reportMissingResource(p, resolveFileUrl(p), 'deleted_on_disk', false, 'audio');
                                    continue;
                                }
                                this.register({ ...a, type: 'audio', isAsset: false, scope: 'local' });
                                if (p) this._setMapAliases(this._globalAssetUrls, p, resolveFileUrl(p));
                            }
                        }
                    }

                    // 3. Đồng bộ linkMap sẵn có vào global URL map
                    for (const ent of StockCutProfile.linkMap.list()) {
                        if (!ent || !ent.key || ent.missing) continue;
                        if (ent.target) this._setMapAliases(this._globalAssetUrls, ent.key, ent.target);
                    }

                    this._isManifestLoaded = true;
                    this.pollEvents();
                    global.AudioCatalog = this.getAudioCatalog();

                    // 4. Khôi phục kho handle thư mục/file cục bộ từ IndexedDB chạy độc lập ở nền (KHÔNG chặn danh sách Video/Image/Audio!)
                    this.hydrateUserVault().catch((vaultErr) => {
                        console.warn('[ResourceAdapter] Async user_vault hydrate warning:', vaultErr);
                    });

                    return data;
                } catch (e) {
                    console.warn('[ResourceAdapter] loadManifest warning:', e);
                    return null;
                } finally {
                    this._manifestLoadPromise = null;
                }
            })();
            return this._manifestLoadPromise;
        }

        // --- Memory Decoded Cache Eviction (Enforced by C++ Aging) ---
        _evictDecodedMemory(url, key) {
            if (url && this._imageCache.has(url)) {
                this._imageCache.delete(url);
            }
            if (url && this._audioBufferCache.has(url)) {
                this._audioBufferCache.delete(url);
            }
            if (url && this._arrayBufferCache.has(url)) {
                this._arrayBufferCache.delete(url);
            }
        }

        // --- On-Demand Decoded Media Access (Only when requested) ---
        async loadArrayBuffer(src) {
            if (!src) throw new Error('Empty asset source');
            const desc = this.resolveDescriptor(src);
            const ssotFile = this.getAssetFile(src);
            const directBlob = (ssotFile instanceof Blob ? ssotFile : null)
                || (desc && (desc.file instanceof Blob ? desc.file : (desc.blob instanceof Blob ? desc.blob : null)))
                || null;
            const url = this.resolveUrl(src) || String(src);
            if (this._arrayBufferCache.has(url)) {
                return this._arrayBufferCache.get(url).slice(0);
            }
            if (this._inFlightArrayBuffers.has(url)) {
                const sharedAb = await this._inFlightArrayBuffers.get(url);
                return sharedAb.slice(0);
            }
            const job = (async () => {
                let ab = null;
                if (directBlob) {
                    ab = await directBlob.arrayBuffer();
                } else {
                    const res = await fetch(url);
                    if (!res.ok) {
                        this.reportMissingResource(src, url, `HTTP ${res.status}`);
                        throw new Error(`HTTP ${res.status} for ${url}`);
                    }
                    ab = await res.arrayBuffer();
                }
                if (ab && ab.byteLength > 0 && ab.byteLength <= 32 * 1024 * 1024) {
                    this._arrayBufferCache.set(url, ab);
                    if (desc && desc.resourceId && global.WasmBridge && global.WasmBridge.resources) {
                        global.WasmBridge.resources.setMemoryLoaded(desc.resourceId, ab.byteLength);
                    }
                }
                return ab;
            })();
            this._inFlightArrayBuffers.set(url, job);
            try {
                const ab = await job;
                return ab.slice(0);
            } finally {
                this._inFlightArrayBuffers.delete(url);
            }
        }

        async loadDecodedAudio(src, decodeCtx) {
            if (!src) throw new Error('Empty audio source');
            const url = this.resolveUrl(src) || String(src);
            if (this._audioBufferCache.has(url)) {
                return this._audioBufferCache.get(url);
            }
            if (this._inFlightDecodedAudio.has(url)) {
                return this._inFlightDecodedAudio.get(url);
            }
            const job = (async () => {
                const ab = await this.loadArrayBuffer(src);
                const OAC = global.OfflineAudioContext || global.webkitOfflineAudioContext;
                const AC = global.AudioContext || global.webkitAudioContext;
                const ctx = decodeCtx || (OAC ? new OAC(2, 44100, 44100) : (AC ? new AC() : null));
                if (!ctx) throw new Error('WebAudio Context unavailable');
                const audioBuf = await ctx.decodeAudioData(ab);
                this._audioBufferCache.set(url, audioBuf);
                this._arrayBufferCache.delete(url);
                const bytes = audioBuf.length * audioBuf.numberOfChannels * 4;
                const desc = this.resolveDescriptor(src);
                if (desc && desc.resourceId && global.WasmBridge && global.WasmBridge.resources) {
                    global.WasmBridge.resources.setMemoryLoaded(desc.resourceId, bytes);
                }
                return audioBuf;
            })();
            this._inFlightDecodedAudio.set(url, job);
            try {
                return await job;
            } finally {
                this._inFlightDecodedAudio.delete(url);
            }
        }

        getCachedImage(src) {
            if (!src) return null;
            const url = this.resolveUrl(src);
            const img = this._imageCache.get(url) || this._imageCache.get(src);
            if (img && img.complete && img.naturalWidth > 0) {
                const desc = this.resolveDescriptor(src);
                if (desc && desc.resourceId && global.WasmBridge && global.WasmBridge.resources) {
                    global.WasmBridge.resources.touch(desc.resourceId);
                }
                return img;
            }
            return null;
        }

        async loadDecodedImage(src, onLoaded) {
            if (!src) return null;
            const url = this.resolveUrl(src);
            const existing = this._imageCache.get(url);
            if (existing && existing.complete && existing.naturalWidth > 0) {
                if (typeof onLoaded === 'function') onLoaded(existing);
                return existing;
            }

            return new Promise((resolve) => {
                const im = new Image();
                im.crossOrigin = 'anonymous';
                const finish = (ok) => {
                    if (ok && im.naturalWidth > 0) {
                        this._imageCache.set(url, im);
                        this._imageCache.set(src, im);
                        const bytes = im.naturalWidth * im.naturalHeight * 4;
                        const desc = this.resolveDescriptor(src);
                        if (desc && desc.resourceId && global.WasmBridge && global.WasmBridge.resources) {
                            global.WasmBridge.resources.setMemoryLoaded(desc.resourceId, bytes);
                        }
                        if (typeof onLoaded === 'function') onLoaded(im);
                        resolve(im);
                    } else {
                        resolve(null);
                    }
                };
                im.onload = () => {
                    if (typeof im.decode === 'function') {
                        im.decode().then(() => finish(true)).catch(() => finish(true));
                    } else {
                        finish(true);
                    }
                };
                im.onerror = () => {
                    this.reportMissingResource(src, url, 'image_load_error', false, 'image');
                    finish(false);
                };
                im.src = url;
            });
        }

        // --- Project Session Management ---
        nextProjectEpoch() {
            return ++this._projectEpoch;
        }

        currentProjectEpoch() {
            return this._projectEpoch;
        }

        clearProjectAliases(revokeBlobs = false) {
            if (revokeBlobs) {
                for (const url of this._assetUrls.values()) {
                    if (url && typeof url === 'string' && url.startsWith('blob:')) {
                        URL.revokeObjectURL(url);
                    }
                }
            }
            this._assetUrls.clear();
            this._assetFiles.clear();
            if (global.WasmBridge && global.WasmBridge.isReady() && global.WasmBridge.resources) {
                global.WasmBridge.resources.clearProjectFiles();
                this.pollEvents();
            }
        }

        // Ultra-thin forwarding helpers to C++ ResReg zero-copy intermediary (0 JS state duplication)
        stateOfResource(resourceId) {
            const mod = global.WasmBridge && global.WasmBridge.getModule ? global.WasmBridge.getModule() : null;
            if (!mod || !mod._wasm_res_state_of || !resourceId) return 0;
            return mod._wasm_res_state_of(resourceId >>> 0) >>> 0;
        }

        invalidateResource(resourceId) {
            const mod = global.WasmBridge && global.WasmBridge.getModule ? global.WasmBridge.getModule() : null;
            if (mod && mod._wasm_res_invalidate && resourceId) {
                mod._wasm_res_invalidate(resourceId >>> 0);
            }
        }

        unregisterAsset(pathOrKey) {
            if (!pathOrKey) return false;
            const clean = String(pathOrKey).replace(/^\/+/, '');
            for (const map of [this._assetUrls, this._globalAssetUrls]) {
                for (const key of [pathOrKey, clean, '/' + clean]) {
                    const url = map.get(key);
                    if (url && typeof url === 'string' && url.startsWith('blob:')) {
                        URL.revokeObjectURL(url);
                    }
                    map.delete(key);
                }
            }
            for (const map of [this._assetFiles, this._globalAssetFiles]) {
                for (const key of [pathOrKey, clean, '/' + clean]) {
                    map.delete(key);
                }
            }
            return this.unregister(pathOrKey);
        }

        exportSessionAssetEntries() {
            return [];
        }

        get bassBakeCache() {
            return this._bassBakeCache;
        }

        registerAsset(pathOrKey, urlOrBlob, extra = {}) {
            let blob = extra.blob || extra.file || extra.handle || null;
            let url = typeof urlOrBlob === 'string' ? urlOrBlob : '';
            if (urlOrBlob instanceof Blob) {
                blob = urlOrBlob;
            }
            const isProj = extra.isProjectFile === true;
            const urlTarget = isProj ? this._assetUrls : this._globalAssetUrls;
            const fileTarget = isProj ? this._assetFiles : this._globalAssetFiles;
            if (blob) {
                this._setMapAliases(fileTarget, pathOrKey, blob);
                this.clearMissingResource(pathOrKey);
            }
            if (url) {
                this._setMapAliases(urlTarget, pathOrKey, url);
                this.clearMissingResource(pathOrKey);
            }
            const fileName = extra.name || (typeof pathOrKey === 'string' ? pathOrKey.split('/').pop() : '');
            const inferredType = inferResourceKind(pathOrKey || fileName, extra.kind || extra.type || '');
            const linkKey = extra.absPath || pathOrKey;
            if (linkKey && typeof linkKey === 'string' && !linkKey.startsWith('blob:') && !linkKey.startsWith('data:')) {
                StockCutProfile.linkMap.upsert({
                    key: linkKey,
                    kind: inferredType,
                    origin: isBuiltinServerAsset(linkKey) ? 'builtin' : (linkKey.startsWith('http://') || linkKey.startsWith('https://') ? 'url' : (extra.handle ? 'handle' : 'disk')),
                    target: (url && !url.startsWith('blob:')) ? url : resolveFileUrl(linkKey),
                    absPath: extra.absPath || linkKey,
                    name: fileName,
                    size: (blob && blob.size) || extra.byteLength || 0,
                    missing: false
                }, !isProj);
            }
            return this.register({
                path: pathOrKey,
                src: pathOrKey,
                name: fileName,
                type: inferredType,
                size: (blob && blob.size) || extra.byteLength || 0,
                duration: extra.duration || 0,
                isProjectFile: !!extra.isProjectFile
            }, {
                blob,
                url,
                file: extra.file,
                handle: extra.handle
            });
        }
    }

    const instance = new StockCutResourceAdapter();
    global.ResourceSystem = instance;
    global.StockCutResourceAdapter = StockCutResourceAdapter;

})(typeof window !== 'undefined' ? window : this);
