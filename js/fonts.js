// ============================================================================
// FONTS — Tải font dựa trên Asset/font/fonts.json + Panel quản trị font
//   Phụ thuộc : ui.js, editor (qua sự kiện 'input' của UI.jsonEditor)
//   Cung cấp  : loadGoogleFont, loadFontList, applyFontToConfig
//   Đặc điểm  :
//     • Đọc 100% theo manifest fonts.json (Zero-Bulk-Font-Load: KHÔNG tải toàn bộ kho .ttf lúc mở trang).
//     • Chỉ tải nhị phân .ttf/.otf on-demand khi project hoặc người dùng sử dụng họ font đó.
//     • Danh sách Font tải lười theo từng chunk (15 items/chunk), tải xong item nào appendChild ngay vào cha,
//       chỉ khi scroll tới đáy mới tải tiếp chunk kế tiếp.
// ============================================================================
let localFontCatalogLoaded = false;
const NativeFontAssets = (() => {
    let entries = [];
    const byExact = new Map();
    const byNorm = new Map();
    const byVariantFile = new Map();
    const byVariantBase = new Map();
    const cssFontRequests = new Map();
    const binaryFontRequests = new Map();
    const MANIFEST_PATH = 'Asset/font/fonts.json';
    const normalizeFontKey = (s) => String(s || '')
        .replace(/^\/?(Asset\/)?font\//i, '')
        .split(/[\/\\]/)[0]
        .replace(/\.(ttf|otf|woff2|woff)$/i, '')
        .replace(/[-_\s]/g, '')
        .replace(/variablefont(wght|wdth)$/i, '')
        .toLowerCase();

    const rebuildFontIndexes = (list) => {
        byExact.clear();
        byNorm.clear();
        byVariantFile.clear();
        byVariantBase.clear();
        for (let i = 0; i < list.length; i++) {
            const f = list[i];
            if (!f) continue;
            if (f.fontPath && !byExact.has(f.fontPath)) byExact.set(f.fontPath, f);
            if (f.family && !byExact.has(f.family)) byExact.set(f.family, f);
            if (f.dir && !byExact.has(f.dir)) byExact.set(f.dir, f);
            if (f.src && !byExact.has(f.src)) byExact.set(f.src, f);
            const nf = normalizeFontKey(f.family);
            const nd = normalizeFontKey(f.dir);
            if (nf && !byNorm.has(nf)) byNorm.set(nf, f);
            if (nd && !byNorm.has(nd)) byNorm.set(nd, f);
            if (Array.isArray(f.variantFiles)) {
                for (let j = 0; j < f.variantFiles.length; j++) {
                    const vf = f.variantFiles[j];
                    if (!vf) continue;
                    if (!byVariantFile.has(vf)) byVariantFile.set(vf, f);
                    const base = vf.split('/').pop();
                    if (base && !byVariantBase.has(base)) byVariantBase.set(base, f);
                }
            }
        }
    };

    const ensureSingleBinaryFile = (filePath) => {
        if (!filePath) return Promise.resolve(false);
        if (binaryFontRequests.has(filePath)) return binaryFontRequests.get(filePath);
        const req = (async () => {
            const targetUrl = (window.resolveFileUrl ? window.resolveFileUrl(filePath) : '') ||
                new URL(filePath, document.baseURI).href;
            try {
                // Start network fetch immediately in parallel with WASM init (zero serial wait on WASM!)
                const fetchPromise = fetch(targetUrl);
                const wasmPromise = (window.WasmBridge && window.WasmBridge.whenReady)
                    ? window.WasmBridge.whenReady()
                    : Promise.resolve(true);
                const fileResp = await fetchPromise;
                if (!fileResp.ok) {
                    if (window.ResourceSystem && typeof window.ResourceSystem.reportMissingResource === 'function') {
                        window.ResourceSystem.reportMissingResource(filePath, targetUrl, `HTTP ${fileResp.status}`, false, 'font');
                    } else {
                        console.warn(`[NativeFontAssets] Không tải được file font nhị phân "${filePath}": HTTP ${fileResp.status}`);
                    }
                    return false;
                }
                const [buf] = await Promise.all([fileResp.arrayBuffer(), wasmPromise]);
                if (window.WasmBridge && window.WasmBridge.fontMap) {
                    window.WasmBridge.fontMap.registerFile(filePath, new Uint8Array(buf));
                    return true;
                }
            } catch (err) {
                if (window.ResourceSystem && typeof window.ResourceSystem.reportMissingResource === 'function') {
                    window.ResourceSystem.reportMissingResource(filePath, targetUrl, err && err.message ? err.message : 'font_fetch_error', false, 'font');
                } else {
                    console.warn(`[NativeFontAssets] Lỗi khi nạp file font nhị phân "${filePath}":`, err);
                }
            }
            return false;
        })();
        binaryFontRequests.set(filePath, req);
        return req;
    };
    // 1. Chỉ phân tích fonts.json (vài KB), KHÔNG chờ tải toàn bộ kho .ttf & KHÔNG chờ Main WASM
    const initFromManifest = async () => {
        try {
            let jsonText = '';
            const boot = window.__STOCKCUT_BOOT__;
            if (boot && boot.fontManifestPromise) {
                jsonText = await Promise.resolve(boot.fontManifestPromise).then(t => t || '', () => '');
            }
            if (!jsonText) {
                const manifestUrl = new URL(MANIFEST_PATH, document.baseURI).href;
                const resp = await fetch(manifestUrl);
                if (!resp.ok) {
                    console.error(`[NativeFontAssets] Không thể tải ${MANIFEST_PATH}: HTTP ${resp.status}`);
                    return [];
                }
                jsonText = await resp.text();
            }
            // Push manifest straight to RenderWorker IMMEDIATELY (does NOT block on Main Thread WASM!)
            if (window.CanvasCompositor && window.CanvasCompositor.WorkerPresenter &&
                typeof window.CanvasCompositor.WorkerPresenter.loadFontManifest === 'function') {
                window.CanvasCompositor.WorkerPresenter.loadFontManifest(jsonText);
            }
            // Mirror asynchronously into Main Thread FontMapRegistry once Main WASM is ready (non-blocking)
            if (window.WasmBridge && window.WasmBridge.whenReady) {
                window.WasmBridge.whenReady().then(() => {
                    if (window.WasmBridge && window.WasmBridge.fontMap) {
                        window.WasmBridge.fontMap.loadManifest(jsonText, { skipWorkerForward: true });
                    }
                }, (err) => {
                    console.warn('[NativeFontAssets] Main WASM font manifest sync warning:', err);
                });
            }
            const familyList = JSON.parse(jsonText);
            const resultEntries = [];
            for (const item of familyList) {
                const familyName = item.family;
                const dirName = item.dir || familyName;
                const variants = item.variants || [];
                if (!familyName || variants.length === 0) continue;
                const variantFiles = [];
                const resolvedVariants = [];
                for (const v of variants) {
                    const filePath = v.file.startsWith('Asset/font/')
                        ? v.file
                        : `Asset/font/${dirName}/${v.file}`;
                    if (!variantFiles.includes(filePath)) {
                        variantFiles.push(filePath);
                    }
                    resolvedVariants.push({
                        weight: Number(v.weight || 400),
                        italic: Boolean(v.italic),
                        file: filePath
                    });
                }
                let bestVar = resolvedVariants[0];
                let bestDist = 99999;
                for (const v of resolvedVariants) {
                    const dist = Math.abs(v.weight - 450) + (v.italic ? 1000 : 0);
                    if (dist < bestDist) {
                        bestDist = dist;
                        bestVar = v;
                    }
                }
                const previewFile = bestVar.file;
                const ext = previewFile.slice(previewFile.lastIndexOf('.') + 1).toLowerCase() || 'ttf';
                resultEntries.push({
                    family: familyName,
                    dir: dirName,
                    displayName: familyName,
                    fontPath: familyName,
                    extension: ext,
                    url: previewFile ? new URL(previewFile, document.baseURI).href : '',
                    src: previewFile,
                    variantFiles,
                    variants: resolvedVariants
                });
            }
            return resultEntries;
        } catch (err) {
            console.error('[NativeFontAssets] Lỗi khởi tạo danh mục font:', err);
            return [];
        }
    };
    const ready = initFromManifest()
        .then(fonts => {
            entries = fonts;
            rebuildFontIndexes(entries);
            localFontCatalogLoaded = true;
            if (window.state && window.state.timeline && window.TimelineEngine && typeof window.TimelineEngine.preloadProjectFonts === 'function') {
                window.TimelineEngine.preloadProjectFonts(window.state.timeline, window.state.templates || []);
            }
            return entries;
        })
        .catch(err => {
            console.error('[NativeFontAssets] Thất bại khi load danh mục font:', err);
            entries = [];
            rebuildFontIndexes(entries);
            localFontCatalogLoaded = true;
            return entries;
        });
    return {
        ready,
        get loaded() {
            return localFontCatalogLoaded;
        },
        getDefaultFamily() {
            return (entries.length > 0 && entries[0].family) ? entries[0].family : '';
        },
        ensureSingleBinaryFile(filePath) {
            return ensureSingleBinaryFile(filePath);
        },
        getEntries() {
            return [...entries];
        },
        findByFontPath(fontPath) {
            const path = String(fontPath || '').trim();
            if (!path || path === 'sans-serif' || path === 'default' || path === 'system-ui') {
                return (entries.length > 0 ? entries[0] : null);
            }
            const exact = byExact.get(path);
            if (exact) return exact;
            const normTarget = normalizeFontKey(path);
            const normHit = normTarget ? byNorm.get(normTarget) : null;
            if (normHit) return normHit;
            const varExact = byVariantFile.get(path);
            if (varExact) return varExact;
            const base = path.split(/[\/\\]/).pop();
            const varBase = base ? byVariantBase.get(base) : null;
            if (varBase) return varBase;
            return (entries.length > 0 ? entries[0] : null);
        },
        pickVariantFile(font, weight = 400, isItalic = false) {
            if (!font || !Array.isArray(font.variants) || font.variants.length === 0) {
                return (font && font.src) || '';
            }
            const targetW = Number(weight) || 400;
            const targetIt = Boolean(isItalic);
            let best = font.variants[0];
            let bestScore = Infinity;
            for (const v of font.variants) {
                const itPenalty = (Boolean(v.italic) === targetIt) ? 0 : 10000;
                const wDiff = Math.abs((Number(v.weight) || 400) - targetW);
                const score = itPenalty + wDiff;
                if (score < bestScore) {
                    bestScore = score;
                    best = v;
                }
            }
            return (best && best.file) || font.src || '';
        },
        async ensureNativeBinary(fontOrFamily, weight = 400, isItalic = false, allVariants = false) {
            await ready;
            const font = (typeof fontOrFamily === 'string')
                ? this.findByFontPath(fontOrFamily)
                : fontOrFamily;
            if (!font || !Array.isArray(font.variantFiles)) return false;
            if (allVariants) {
                await Promise.all(font.variantFiles.map(fp => ensureSingleBinaryFile(fp)));
                return true;
            }
            let filePath = '';
            if (window.WasmBridge && window.WasmBridge.isReady() && window.WasmBridge.fontMap && typeof window.WasmBridge.fontMap.lookup === 'function') {
                const famName = typeof fontOrFamily === 'string' ? fontOrFamily : (font.family || '');
                const match = window.WasmBridge.fontMap.lookup(famName, weight, isItalic);
                if (match && match.path) filePath = match.path;
            }
            if (!filePath) {
                filePath = this.pickVariantFile(font, weight, isItalic) || font.variantFiles[0];
            }
            if (!filePath) return false;
            return ensureSingleBinaryFile(filePath);
        },
        // Tải CSS Font on-demand cho riêng chữ preview "ART" trong thẻ mà không ảnh hưởng UI Lexend
        async loadCssFont(font, familyName = (font && font.family) || 'CustomFont', descriptors = {}) {
            if (!font) return false;
            const targetUrl = font.url || (font.src ? new URL(font.src, document.baseURI).href : '');
            if (!targetUrl || typeof FontFace === 'undefined') return false;
            if (cssFontRequests.has(familyName)) return cssFontRequests.get(familyName);
            const req = (async () => {
                try {
                    if (document.fonts && document.fonts.check(`12px "${familyName}"`)) return true;
                    const face = new FontFace(familyName, `url("${targetUrl}")`, descriptors);
                    const loadedFace = await face.load();
                    document.fonts.add(loadedFace);
                    return true;
                } catch (_) {
                    return false;
                }
            })();
            cssFontRequests.set(familyName, req);
            return req;
        }
    };
})();
window.NativeFontAssets = NativeFontAssets;
// Tải font on-demand cho project (vừa nạp CSS Font vừa nạp đúng file .ttf vào C++ FontMapRegistry)
async function loadGoogleFont(fontFamily) {
    // 100% Native font handling in C++ Core
    return Promise.resolve();
}
let allFonts = [];
let filteredFonts = [];
let activeFontFamily = '';
let fontVirtualGrid = null;
let fontTaskQueue = null;
function isFontListPaneVisible() {
    const pane = document.getElementById('pane-text');
    const sub = document.getElementById('text-sub-fonts');
    return Boolean(pane && pane.classList.contains('active') && pane.style.display !== 'none' &&
        sub && sub.classList.contains('active') && sub.style.display !== 'none');
}
function ensureFontTaskQueue() {
    if (fontTaskQueue) return fontTaskQueue;
    if (typeof window.createVisibleTaskQueue === 'function') {
        fontTaskQueue = window.createVisibleTaskQueue({
            concurrency: 3,
            rootMargin: '120px 0px',
            isVisible: () => isFontListPaneVisible(),
            isDone: (font) => Boolean(!font || font._cssLoaded),
            runTask: (font) => NativeFontAssets.loadCssFont(font, font.family).then(() => { font._cssLoaded = true; })
        });
    }
    return fontTaskQueue;
}
function createPooledFontCard() {
    const el = document.createElement('div');
    el.className = 'effect-card font-card';
    el.innerHTML = `
        <div class="effect-card-preview-wrap">
            <span class="font-card-preview">ART</span>
        </div>
        <span class="effect-card-title"></span>
    `;
    el._previewSpan = el.querySelector('.font-card-preview');
    el._titleSpan = el.querySelector('.effect-card-title');
    el._fontAsset = null;
    el.addEventListener('click', (e) => {
        if (e) e.stopPropagation();
        const font = el._fontAsset;
        if (!font) return;
        activeFontFamily = font.family;
        if (fontVirtualGrid) {
            fontVirtualGrid.forEachActive((node, item) => {
                node.classList.toggle('active', Boolean(item && item.family === activeFontFamily));
            });
        }
        el.classList.add('added-flash');
        setTimeout(() => el.classList.remove('added-flash'), 400);
        applyFontToConfig(font);
    });
    return el;
}
function bindFontCard(el, font) {
    if (!el || !font) return;
    el._fontAsset = font;
    el.dataset.family = font.family;
    el.title = font.family;
    el.classList.toggle('active', font.family === activeFontFamily);
    el._previewSpan.style.fontFamily = `'${font.family}', sans-serif`;
    el._titleSpan.textContent = font.family;
    el._titleSpan.title = font.family;
    if (isFontListPaneVisible() && !font._cssLoaded) {
        const q = ensureFontTaskQueue();
        if (q) q.enqueue(font, el, false);
        else NativeFontAssets.loadCssFont(font, font.family).then(() => { font._cssLoaded = true; });
    }
}
function unbindFontCard(el) {
    if (el) el._fontAsset = null;
}
function ensureFontEmptyEl(container, show) {
    if (!container || !container.parentElement) return;
    let emptyEl = document.getElementById('font-search-empty');
    if (show) {
        if (!emptyEl) {
            emptyEl = document.createElement('div');
            emptyEl.id = 'font-search-empty';
            emptyEl.className = 'tab-search-empty';
            emptyEl.textContent = 'Không tìm thấy font chữ phù hợp';
            container.parentElement.appendChild(emptyEl);
        }
        emptyEl.style.display = '';
    } else if (emptyEl) {
        emptyEl.style.display = 'none';
    }
}
function initFontSearch() {
    const searchInput = document.getElementById('font-search-input');
    if (!searchInput || searchInput._hasListener) return;
    searchInput._hasListener = true;
    searchInput.addEventListener('input', (e) => {
        const query = e.target.value.trim().toLowerCase();
        if (!query) {
            filteredFonts = allFonts;
        } else {
            filteredFonts = allFonts.filter(font =>
                (font._search || `${font.family} ${font.src}`.toLowerCase()).includes(query));
        }
        const container = UI.fontListContainer || document.getElementById('font-list-container');
        ensureFontEmptyEl(container, filteredFonts.length === 0);
        if (fontVirtualGrid) {
            fontVirtualGrid.setItems(filteredFonts, true);
        }
    });
}
async function loadFontList() {
    const container = UI.fontListContainer || document.getElementById('font-list-container');
    if (!container) return;
    try {
        allFonts = await NativeFontAssets.ready;
        for (let i = 0; i < allFonts.length; i++) {
            allFonts[i]._search = `${allFonts[i].family} ${allFonts[i].src}`.toLowerCase();
        }
        filteredFonts = allFonts;
        initFontSearch();
        if (allFonts.length === 0) {
            container.textContent = 'Không tìm thấy font trong Asset/font/fonts.json.';
            return;
        }
        if (!fontVirtualGrid && window.StockCutUI && window.StockCutUI.VirtualGrid) {
            const scrollParent = container.closest('.pane-scroll-area') || container.closest('.tab-content') || container.parentElement;
            container.innerHTML = '';
            fontVirtualGrid = new window.StockCutUI.VirtualGrid({
                scrollEl: scrollParent,
                contentEl: container,
                cols: 3,
                gapX: 8,
                gapY: 10,
                rowHeight: 98,
                getRowHeight: (cellW) => Math.ceil(cellW) + 23,
                overscanRows: 2,
                createNode: createPooledFontCard,
                bindNode: bindFontCard,
                unbindNode: unbindFontCard
            });
        }
        ensureFontEmptyEl(container, false);
        if (fontVirtualGrid) {
            fontVirtualGrid.setItems(filteredFonts, false);
        }
    } catch (e) {
        const err = document.createElement('p');
        err.className = 'font-list-error';
        err.textContent = `Không thể nạp font: ${e.message}`;
        container.replaceChildren(err);
    }
}
window.ensureFontListLoaded = function () {
    const container = UI.fontListContainer || document.getElementById('font-list-container');
    if (!container) return;
    if (allFonts.length === 0 || !fontVirtualGrid) {
        loadFontList();
    } else {
        fontVirtualGrid.updateLayout();
        if (isFontListPaneVisible()) {
            const q = ensureFontTaskQueue();
            fontVirtualGrid.forEachActive((el, font) => {
                if (font && !font._cssLoaded) {
                    if (q) q.enqueue(font, el, false);
                    else NativeFontAssets.loadCssFont(font, font.family).then(() => { font._cssLoaded = true; });
                }
            });
            if (q) q.flushDeferred();
        }
    }
};
async function applyFontToConfig(font, variantStyle = null) {
    try {
        const targetFamilyName = (typeof font === 'string') ? font : (font && font.family ? font.family : '');
        if (!targetFamilyName) return;
        const targetW = (variantStyle && variantStyle.weight) ? (Number(variantStyle.weight) || 400) : 400;
        const targetIt = Boolean(variantStyle && variantStyle.style === 'italic');
        if (typeof font === 'object' && font) {
            NativeFontAssets.loadCssFont(font, targetFamilyName).catch(error => {
                console.error(`[Fonts] Lỗi khi nạp preview "${font.src}":`, error);
            });
        }
        // Fire-and-forget font binary load: JSON update & render proceed immediately without waiting!
        NativeFontAssets.ensureNativeBinary(font, targetW, targetIt).then(() => {
            if (window.WasmBridge && window.WasmBridge.renderer && typeof window.WasmBridge.renderer.invalidateTextCaches === 'function') {
                window.WasmBridge.renderer.invalidateTextCaches();
            }
            if (typeof window.updateFrame === 'function') {
                window.updateFrame();
            }
        }).catch(() => {});

        const rawTemplate = (typeof window.getProjectTabData === 'function')
            ? window.getProjectTabData('controls')
            : (window.state && Array.isArray(window.state.templates) ? window.state.templates : []);
        const tmplList = Array.isArray(rawTemplate) ? [...rawTemplate] : [];

        const updateItem = (item) => {
            item['font-family'] = targetFamilyName;
            delete item.fontFamily;
            if (variantStyle && variantStyle.weight) {
                item['font-weight'] = Number(variantStyle.weight) || variantStyle.weight;
                delete item.fontWeight;
            } else {
                delete item['font-weight'];
                delete item.fontWeight;
            }
            if (variantStyle && variantStyle.style) {
                item['font-style'] = variantStyle.style;
                delete item.fontStyle;
            } else {
                delete item['font-style'];
                delete item.fontStyle;
            }
            for (const subKey of ['style', 'css', 'params']) {
                if (item[subKey] && typeof item[subKey] === 'object') {
                    delete item[subKey]['font-family'];
                    delete item[subKey].fontFamily;
                    delete item[subKey]['font-weight'];
                    delete item[subKey].fontWeight;
                    delete item[subKey]['font-style'];
                    delete item[subKey].fontStyle;
                }
            }
        };

        let textStyle = tmplList.find(it => it && String(it.type).toLowerCase() === 'text' && String(it.class || '').split(/\s+/).includes('lyric'))
            || tmplList.find(it => it && String(it.type).toLowerCase() === 'text' && !it.class && !it.name && !it.id);
        if (textStyle) {
            updateItem(textStyle);
        } else {
            const newText = { type: "text", class: "lyric" };
            updateItem(newText);
            tmplList.push(newText);
        }

        if (typeof window.updateProjectTabData === 'function') {
            window.updateProjectTabData('controls', tmplList, {
                highlightSnippet: `"font-family": "${targetFamilyName}"`,
                focusEditor: false,
                debounceMs: 0
            });
        }

        if (window.WasmBridge && window.WasmBridge.renderer && typeof window.WasmBridge.renderer.invalidateTextCaches === 'function') {
            window.WasmBridge.renderer.invalidateTextCaches();
        }
        if (typeof window.updateFrame === 'function') {
            window.updateFrame();
        }
        if (window.UI && UI.statusText) {
            UI.statusText.innerText = `Da ap dung font "${targetFamilyName}" vao controls.json`;
            UI.statusText.classList.add('is-success');
            setTimeout(() => UI.statusText.classList.remove('is-success'), 2500);
        }
    } catch (e) {
        console.error('[Fonts] applyFontToConfig error:', e);
    }
}
window.applyFontToLyricTemplate = applyFontToConfig;
// Khởi chạy độc lập (không chặn bất kỳ danh sách nào khác)
loadFontList();
// ============================================================================
// BUNE STUDIO - SSOT 2-AXIS TEXT PRESETS (READ 100% FROM C++ WASM CATALOG!)
//   - Axis 1 (Visual Templates): WasmBridge.textPresets.getCatalog().visuals
//   - Axis 2 (Motion In / Loop / Out): WasmBridge.textPresets.getCatalog().motions
//   - Shared .effect-card style; zero JS duplication; zero icons/emoji (GEMINI.md Rule 1 & Rule 9).
// ============================================================================
function toCardTitleLabel(raw) {
    return String(raw || '')
        .trim()
        .toLowerCase()
        .replace(/\b[a-z]/g, c => c.toUpperCase());
}

async function getNativeTextPresetCatalog() {
    if (window.WasmBridge && window.WasmBridge.whenReady) {
        try {
            await window.WasmBridge.whenReady();
        } catch (_) {}
    }
    if (window.WasmBridge && window.WasmBridge.textPresets && typeof window.WasmBridge.textPresets.getCatalog === 'function') {
        return window.WasmBridge.textPresets.getCatalog();
    }
    return null;
}

function isControlsEditorTabActive() {
    const activeTab = document.querySelector('.editor-tab-btn.active, .json-tab-btn.active');
    if (activeTab) {
        const key = String(activeTab.dataset.tab || activeTab.dataset.file || activeTab.textContent || '').trim().toLowerCase();
        if (key === 'controls') return true;
    }
    return Boolean(window.state && String(window.state.activeEditorTab || '').toLowerCase() === 'controls');
}

function findOrCreateLyricControl(tmplList) {
    let ctrl = tmplList.find(it => it && String(it.type).toLowerCase() === 'text' && String(it.class || '').split(/\s+/).includes('lyric'))
        || tmplList.find(it => it && String(it.type).toLowerCase() === 'text' && !it.class && !it.name && !it.id)
        || tmplList.find(it => it && String(it.type).toLowerCase() === 'text');
    if (!ctrl) {
        ctrl = { type: 'text', class: 'lyric' };
        tmplList.push(ctrl);
    }
    return ctrl;
}

async function applyVisualPreset(vp) {
    if (!vp || !vp.id) return;
    if (vp.fontFamily) {
        NativeFontAssets.ensureNativeBinary(vp.fontFamily, Number(vp.fontWeight) || 400, Boolean(vp.italic)).catch(() => false);
    }
    const curMs = Math.max(0, Math.round(typeof getAccurateTimeMs === 'function' ? getAccurateTimeMs() : (window.state?.currentTimeMs || 0)));

    if (isControlsEditorTabActive()) {
        const rawCtrl = (typeof window.getProjectTabData === 'function')
            ? window.getProjectTabData('controls')
            : (window.state && Array.isArray(window.state.templates) ? window.state.templates : []);
        const ctrlList = Array.isArray(rawCtrl) ? [...rawCtrl] : [];
        const targetCtrl = findOrCreateLyricControl(ctrlList);
        targetCtrl.preset = vp.id;
        if (typeof window.updateProjectTabData === 'function') {
            window.updateProjectTabData('controls', ctrlList, {
                highlightSnippet: `"preset": "${vp.id}"`,
                focusEditor: false,
                debounceMs: 0
            });
        }
        if (window.UI && UI.statusText) {
            UI.statusText.innerText = `Da ap dung preset "${vp.id}" vao controls.json`;
        }
        return;
    }

    const start = curMs;
    const end = start + 4000;
    const rawTimeline = (typeof window.getProjectTabData === 'function')
        ? window.getProjectTabData('timeline')
        : (window.state && Array.isArray(window.state.timeline) ? window.state.timeline : []);
    const timelineList = Array.isArray(rawTimeline) ? [...rawTimeline] : [];
    const newTextItem = {
        type: 'text',
        content: vp.label,
        preset: vp.id,
        start,
        end,
        left: '50cqw',
        top: '50cqh',
        'z-index': 10
    };
    let insertIdx = timelineList.length;
    for (let i = 0; i < timelineList.length; i++) {
        const it = timelineList[i];
        const s = (it && typeof it.start === 'number') ? it.start : 0;
        if (s > start) {
            insertIdx = i;
            break;
        }
    }
    timelineList.splice(insertIdx, 0, newTextItem);
    if (typeof window.updateProjectTabData === 'function') {
        window.updateProjectTabData('timeline', timelineList, {
            highlightSnippet: `"preset": "${vp.id}"`,
            startMs: start,
            focusEditor: false,
            debounceMs: 0
        });
    }
    if (window.UI && UI.statusText) {
        UI.statusText.innerText = `Da them text preset "${vp.id}" (${vp.fontFamily})`;
    }
}

async function applyMotionPreset(mp) {
    if (!mp || !mp.id || !mp.phase) return;
    const phaseKey = String(mp.phase).toLowerCase(); // 'in' | 'loop' | 'out'

    if (isControlsEditorTabActive()) {
        const rawCtrl = (typeof window.getProjectTabData === 'function')
            ? window.getProjectTabData('controls')
            : (window.state && Array.isArray(window.state.templates) ? window.state.templates : []);
        const ctrlList = Array.isArray(rawCtrl) ? [...rawCtrl] : [];
        const targetCtrl = findOrCreateLyricControl(ctrlList);
        if (targetCtrl[phaseKey] === mp.id) {
            delete targetCtrl[phaseKey];
        } else {
            targetCtrl[phaseKey] = mp.id;
        }
        if (typeof window.updateProjectTabData === 'function') {
            window.updateProjectTabData('controls', ctrlList, {
                highlightSnippet: `"${phaseKey}": "${mp.id}"`,
                focusEditor: false,
                debounceMs: 0
            });
        }
        if (window.UI && UI.statusText) {
            UI.statusText.innerText = `Da cap nhat "${phaseKey}": "${mp.id}" trong controls.json`;
        }
        return;
    }

    const curMs = Math.max(0, Math.round(typeof getAccurateTimeMs === 'function' ? getAccurateTimeMs() : (window.state?.currentTimeMs || 0)));
    const rawTimeline = (typeof window.getProjectTabData === 'function')
        ? window.getProjectTabData('timeline')
        : (window.state && Array.isArray(window.state.timeline) ? window.state.timeline : []);
    const timelineList = Array.isArray(rawTimeline) ? [...rawTimeline] : [];

    // Prefer a text item active at playhead, else last text item; if none exists, insert a new text item.
    let targetItem = null;
    for (let i = timelineList.length - 1; i >= 0; i--) {
        const it = timelineList[i];
        if (it && String(it.type).toLowerCase() === 'text') {
            const s = Number(it.start || 0);
            const e = Number(it.end || 0);
            if (curMs >= s && curMs <= e) {
                targetItem = it;
                break;
            }
            if (!targetItem) targetItem = it;
        }
    }
    if (targetItem) {
        if (targetItem[phaseKey] === mp.id) {
            delete targetItem[phaseKey];
        } else {
            targetItem[phaseKey] = mp.id;
        }
    } else {
        const defFam = NativeFontAssets.getDefaultFamily() || 'Roboto Condensed';
        targetItem = {
            type: 'text',
            content: mp.label,
            start: curMs,
            end: curMs + 4000,
            left: '50cqw',
            top: '50cqh',
            'font-size': 120,
            'font-family': defFam,
            color: '#ffffff',
            'z-index': 10,
            [phaseKey]: mp.id
        };
        timelineList.push(targetItem);
    }
    if (typeof window.updateProjectTabData === 'function') {
        window.updateProjectTabData('timeline', timelineList, {
            highlightSnippet: `"${phaseKey}": "${mp.id}"`,
            startMs: Number(targetItem.start || curMs),
            focusEditor: false,
            debounceMs: 0
        });
    }
    if (window.UI && UI.statusText) {
        UI.statusText.innerText = `Da ap dung ${phaseKey.toUpperCase()} "${mp.id}"`;
    }
}

function addTextLayerToTimeline(isHeading = true, customFont = null) {
    const curMs = Math.max(0, Math.round(typeof getAccurateTimeMs === 'function' ? getAccurateTimeMs() : (window.state?.currentTimeMs || 0)));
    const start = curMs;
    const end = start + 5000;
    const rawTimeline = (typeof window.getProjectTabData === 'function')
        ? window.getProjectTabData('timeline')
        : (window.state && Array.isArray(window.state.timeline) ? window.state.timeline : []);
    const timelineList = Array.isArray(rawTimeline) ? [...rawTimeline] : [];
    const family = customFont || NativeFontAssets.getDefaultFamily() || 'Roboto Condensed';
    const newTextItem = {
        type: 'text',
        content: isHeading ? 'ADD HEADING' : 'Add body text',
        start,
        end,
        left: '50cqw',
        top: '50cqh',
        'font-size': isHeading ? 120 : 64,
        'font-weight': isHeading ? '700' : '400',
        'font-family': family,
        color: '#ffffff',
        'z-index': 10
    };
    let insertIdx = timelineList.length;
    for (let i = 0; i < timelineList.length; i++) {
        const it = timelineList[i];
        const s = (it && typeof it.start === 'number') ? it.start : 0;
        if (s > start) {
            insertIdx = i;
            break;
        }
    }
    timelineList.splice(insertIdx, 0, newTextItem);
    if (typeof window.updateProjectTabData === 'function') {
        window.updateProjectTabData('timeline', timelineList, {
            highlightSnippet: `"content": "${newTextItem.content}"`,
            startMs: start,
            focusEditor: false,
            debounceMs: 0
        });
    }
}

function applyFontFamilyToActiveText(fontFamily) {
    applyFontToConfig(fontFamily);
}

const UNIT_MOTION_IDS = new Set(['typewriter', 'wave-in', 'wave']);
const MOTION_PREVIEW_TARGETS = []; // [{ motionIdx, isUnits, el, chars }]
let motionPreviewRafId = 0;

function isMotionPreviewActive() {
    if (activeTextStyleView !== 'effect') return false;
    const paneText = document.getElementById('pane-text');
    const subTpl = document.getElementById('text-sub-templates');
    if (!paneText || !subTpl) return false;
    return paneText.classList.contains('active') &&
           paneText.style.display !== 'none' &&
           subTpl.classList.contains('active');
}

function stepMotionPreviewFromCpp(nowMs) {
    if (!window.WasmBridge || !window.WasmBridge.textPresets || typeof window.WasmBridge.textPresets.evalMotionPreviews !== 'function') {
        return;
    }
    const res = window.WasmBridge.textPresets.evalMotionPreviews(nowMs);
    if (!res || !res.data) return;
    const { data, stride } = res;
    for (let k = 0; k < MOTION_PREVIEW_TARGETS.length; k++) {
        const tgt = MOTION_PREVIEW_TARGETS[k];
        const base = tgt.motionIdx * stride;
        if (tgt.isUnits && tgt.chars) {
            for (let u = 0; u < tgt.chars.length && u < 4; u++) {
                const off = base + u * 6;
                const dx = data[off];
                const dy = data[off + 1];
                const sx = data[off + 2];
                const sy = data[off + 3];
                const rot = data[off + 4];
                const alpha = data[off + 5];
                const ch = tgt.chars[u];
                ch.style.transform = `translate3d(${dx.toFixed(2)}px, ${dy.toFixed(2)}px, 0) scale(${sx.toFixed(3)}, ${sy.toFixed(3)}) rotate(${rot.toFixed(4)}rad)`;
                ch.style.opacity = alpha.toFixed(3);
            }
        } else if (tgt.el) {
            const dx = data[base];
            const dy = data[base + 1];
            const sx = data[base + 2];
            const sy = data[base + 3];
            const rot = data[base + 4];
            const alpha = data[base + 5];
            tgt.el.style.transform = `translate3d(${dx.toFixed(2)}px, ${dy.toFixed(2)}px, 0) scale(${sx.toFixed(3)}, ${sy.toFixed(3)}) rotate(${rot.toFixed(4)}rad)`;
            tgt.el.style.opacity = alpha.toFixed(3);
        }
    }
}

function syncTextMotionPreviewLoop() {
    if (!isMotionPreviewActive() || MOTION_PREVIEW_TARGETS.length === 0) {
        if (motionPreviewRafId) {
            cancelAnimationFrame(motionPreviewRafId);
            motionPreviewRafId = 0;
        }
        return;
    }
    if (motionPreviewRafId) return;
    function tick(now) {
        if (!isMotionPreviewActive() || MOTION_PREVIEW_TARGETS.length === 0) {
            motionPreviewRafId = 0;
            return;
        }
        stepMotionPreviewFromCpp(now);
        motionPreviewRafId = requestAnimationFrame(tick);
    }
    motionPreviewRafId = requestAnimationFrame(tick);
}
window.syncTextMotionPreviewLoop = syncTextMotionPreviewLoop;

// Shared WebGL2 + Native C++ FreeType runner for REAL C++ EffectRegistry GLSL ES 3.00 VisualPreset thumbnails (Zero 2D Canvas!)
const VisualPreviewGlRenderer = (() => {
    const W = 160, H = 160;
    let glCanvas = null;
    let gl = null;
    let srcTex = null;
    let noiseTex = null;
    let quadVao = null;
    const progCache = new Map();

    const VS_SRC = `#version 300 es
    in vec2 a_pos;
    out vec2 v_uv;
    void main() {
        v_uv = a_pos * 0.5 + 0.5;
        gl_Position = vec4(a_pos, 0.0, 1.0);
    }`;

    const PASSTHROUGH_FS = `#version 300 es
    precision highp float;
    uniform sampler2D u_srcTex;
    in vec2 v_uv;
    out vec4 fragColor;
    void main() {
        fragColor = texture(u_srcTex, v_uv);
    }`;

    function parseCssHexOrRgbaU32(raw, defaultVal = 0xFFFFFFFF) {
        if (!raw) return defaultVal >>> 0;
        const s = String(raw).trim().toLowerCase();
        if (s[0] === '#') {
            const hex = s.slice(1);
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
        return defaultVal >>> 0;
    }

    function ensureGl() {
        if (gl) return gl;
        glCanvas = (typeof OffscreenCanvas !== 'undefined')
            ? new OffscreenCanvas(W, H)
            : Object.assign(document.createElement('canvas'), { width: W, height: H });
        gl = glCanvas.getContext('webgl2', { alpha: true, premultipliedAlpha: true, antialias: true });
        if (!gl) return null;

        const buf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
        quadVao = gl.createVertexArray();
        gl.bindVertexArray(quadVao);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
        gl.bindVertexArray(null);

        srcTex = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, srcTex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

        noiseTex = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, noiseTex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([128, 128, 128, 255]));
        return gl;
    }

    function compileProgram(fsSrc) {
        if (progCache.has(fsSrc)) return progCache.get(fsSrc);
        const ctx = ensureGl();
        if (!ctx) return null;
        const vs = ctx.createShader(ctx.VERTEX_SHADER);
        ctx.shaderSource(vs, VS_SRC);
        ctx.compileShader(vs);
        const fs = ctx.createShader(ctx.FRAGMENT_SHADER);
        ctx.shaderSource(fs, fsSrc);
        ctx.compileShader(fs);
        if (!ctx.getShaderParameter(fs, ctx.COMPILE_STATUS)) {
            console.warn('[TextPreset GLSL Preview Compile Error]', ctx.getShaderInfoLog(fs));
            ctx.deleteShader(vs);
            ctx.deleteShader(fs);
            progCache.set(fsSrc, null);
            return null;
        }
        const prog = ctx.createProgram();
        ctx.bindAttribLocation(prog, 0, 'a_pos');
        ctx.attachShader(prog, vs);
        ctx.attachShader(prog, fs);
        ctx.linkProgram(prog);
        ctx.deleteShader(vs);
        ctx.deleteShader(fs);
        if (!ctx.getProgramParameter(prog, ctx.LINK_STATUS)) {
            console.warn('[TextPreset GLSL Preview Link Error]', ctx.getProgramInfoLog(prog));
            ctx.deleteProgram(prog);
            progCache.set(fsSrc, null);
            return null;
        }
        const info = {
            prog,
            uSrc: ctx.getUniformLocation(prog, 'u_srcTex'),
            uNoise: ctx.getUniformLocation(prog, 'u_noiseAtlas'),
            uRes: ctx.getUniformLocation(prog, 'u_res'),
            uTape: ctx.getUniformLocation(prog, 'u_tape'),
        };
        progCache.set(fsSrc, info);
        return info;
    }

    function renderToCanvas(outCanvas, vp, visualIdx) {
        const outCtx = outCanvas._bmpCtx || (outCanvas._bmpCtx = outCanvas.getContext('bitmaprenderer'));
        const ctx = ensureGl();
        if (!outCtx || !ctx) return;

        const text = vp.uppercase ? String(vp.label || '').toUpperCase() : String(vp.label || '');
        let pxSize = 28;
        if (text.length >= 10) pxSize = 21;
        else if (text.length >= 8) pxSize = 24;

        const textRgba = parseCssHexOrRgbaU32(vp.color || '#ffffff', 0xFFFFFFFF);
        const bgRgba = vp.bg ? parseCssHexOrRgbaU32(vp.bg, 0) : 0;

        const rgbaBytes = (window.WasmBridge && window.WasmBridge.nativeFont &&
                           typeof window.WasmBridge.nativeFont.renderPreviewRgba === 'function')
            ? window.WasmBridge.nativeFont.renderPreviewRgba(
                vp.fontFamily || '', vp.fontWeight || 400, !!vp.italic, text, W, H, pxSize, textRgba, bgRgba)
            : null;
        if (!rgbaBytes) return;

        const shaderSpec = (vp.hasFx && window.WasmBridge && window.WasmBridge.textPresets &&
                            typeof window.WasmBridge.textPresets.getVisualPreviewShader === 'function')
            ? window.WasmBridge.textPresets.getVisualPreviewShader(visualIdx)
            : null;
        const progInfo = compileProgram((shaderSpec && shaderSpec.glsl) ? shaderSpec.glsl : PASSTHROUGH_FS);
        if (!progInfo) return;

        ctx.viewport(0, 0, W, H);
        ctx.clearColor(0, 0, 0, 0);
        ctx.clear(ctx.COLOR_BUFFER_BIT);
        ctx.useProgram(progInfo.prog);

        ctx.activeTexture(ctx.TEXTURE0);
        ctx.bindTexture(ctx.TEXTURE_2D, srcTex);
        ctx.pixelStorei(ctx.UNPACK_FLIP_Y_WEBGL, true);
        ctx.pixelStorei(ctx.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
        ctx.texImage2D(ctx.TEXTURE_2D, 0, ctx.RGBA, W, H, 0, ctx.RGBA, ctx.UNSIGNED_BYTE, rgbaBytes);
        if (progInfo.uSrc) ctx.uniform1i(progInfo.uSrc, 0);

        if (progInfo.uNoise) {
            ctx.activeTexture(ctx.TEXTURE1);
            ctx.bindTexture(ctx.TEXTURE_2D, noiseTex);
            ctx.uniform1i(progInfo.uNoise, 1);
        }
        if (progInfo.uRes) ctx.uniform2f(progInfo.uRes, 360.0, 360.0);
        if (progInfo.uTape && shaderSpec && shaderSpec.tape) ctx.uniform4fv(progInfo.uTape, shaderSpec.tape);

        ctx.bindVertexArray(quadVao);
        ctx.drawArrays(ctx.TRIANGLE_STRIP, 0, 4);
        ctx.bindVertexArray(null);

        if (typeof glCanvas.transferToImageBitmap === 'function') {
            outCtx.transferFromImageBitmap(glCanvas.transferToImageBitmap());
        } else if (typeof createImageBitmap === 'function') {
            createImageBitmap(glCanvas).then((bmp) => outCtx.transferFromImageBitmap(bmp));
        }
    }

    return { renderToCanvas };
})();

function buildMotionPreviewElement(motionId, motionIdx) {
    if (UNIT_MOTION_IDS.has(motionId)) {
        const wrap = document.createElement('span');
        wrap.className = 'text-motion-preview text-motion-units';
        wrap.dataset.motionAnim = motionId;
        const word = 'Text';
        const chars = [];
        for (let i = 0; i < word.length; i++) {
            const ch = document.createElement('span');
            ch.className = 'text-motion-char';
            ch.textContent = word[i];
            wrap.appendChild(ch);
            chars.push(ch);
        }
        MOTION_PREVIEW_TARGETS.push({ motionIdx, isUnits: true, el: wrap, chars });
        return wrap;
    }
    const span = document.createElement('span');
    span.className = 'text-motion-preview';
    span.dataset.motionAnim = motionId;
    span.textContent = 'Text';
    MOTION_PREVIEW_TARGETS.push({ motionIdx, isUnits: false, el: span, chars: null });
    return span;
}

function createMotionCard(mp, motionIdx, phaseGrid) {
    const labelText = toCardTitleLabel(mp.label);
    const card = document.createElement('div');
    card.className = 'effect-card text-motion-card';
    card.dataset.motionKey = mp.id;
    card.dataset.motionPhase = mp.phase;
    card.title = `${labelText} ("${mp.phase}": "${mp.id}")`;

    const previewWrap = document.createElement('div');
    previewWrap.className = 'effect-card-preview-wrap';
    previewWrap.appendChild(buildMotionPreviewElement(mp.id, motionIdx));

    const title = document.createElement('span');
    title.className = 'effect-card-title';
    title.textContent = labelText;

    card.appendChild(previewWrap);
    card.appendChild(title);
    card.addEventListener('click', () => {
        const wasActive = card.classList.contains('active');
        phaseGrid.querySelectorAll('.text-motion-card').forEach(c => c.classList.remove('active'));
        if (!wasActive) card.classList.add('active');
        card.classList.add('added-flash');
        setTimeout(() => card.classList.remove('added-flash'), 350);
        applyMotionPreset(mp);
    });
    return card;
}

function isTextStylePaneVisible() {
    const paneText = document.getElementById('pane-text');
    return Boolean(paneText && paneText.classList.contains('active') && paneText.style.display !== 'none');
}

function hydrateVisualTemplatePreviews(templatesGrid) {
    if (!templatesGrid) return;
    const jobs = Array.from(templatesGrid.querySelectorAll('.text-template-card'));
    jobs.forEach((card) => {
        const vp = card._visualPreset;
        const canvas = card._previewCanvas;
        const vIdx = card._visualIdx;
        if (!vp || !canvas || canvas.dataset.glPreviewed === '1') return;
        canvas.dataset.glPreviewed = '1';
        VisualPreviewGlRenderer.renderToCanvas(canvas, vp, vIdx);
        NativeFontAssets.ensureNativeBinary(vp.fontFamily, Number(vp.fontWeight) || 400, Boolean(vp.italic))
            .then(() => {
                VisualPreviewGlRenderer.renderToCanvas(canvas, vp, vIdx);
            })
            .catch((err) => {
                console.warn(`[Fonts] Native preview font load failed (${vp.fontFamily}):`, err && err.message ? err.message : err);
            });
    });
}

async function renderFontArtGrids(opts = null) {
    const templatesGrid = document.getElementById('text-templates-grid');
    const inGrid = document.getElementById('text-in-grid');
    const loopGrid = document.getElementById('text-loop-grid');
    const outGrid = document.getElementById('text-out-grid');
    const wantPreviews = (opts && typeof opts.previews === 'boolean') ? opts.previews : isTextStylePaneVisible();

    const catalog = await getNativeTextPresetCatalog();
    if (catalog) {
        if (templatesGrid) {
            const visuals = Array.isArray(catalog.visuals) ? catalog.visuals : [];
            if (templatesGrid.children.length === 0) {
                visuals.forEach((vp, vIdx) => {
                    const labelText = toCardTitleLabel(vp.label);
                    const card = document.createElement('div');
                    card.className = 'effect-card text-template-card';
                    card.dataset.presetKey = vp.id;
                    card.title = `${labelText} (${vp.fontFamily}) — preset: "${vp.id}"`;

                    const previewWrap = document.createElement('div');
                    previewWrap.className = 'effect-card-preview-wrap';

                    const canvas = document.createElement('canvas');
                    canvas.className = 'effect-card-canvas';
                    canvas.width = 160;
                    canvas.height = 160;
                    previewWrap.appendChild(canvas);

                    const title = document.createElement('span');
                    title.className = 'effect-card-title';
                    title.textContent = labelText;

                    card._visualPreset = vp;
                    card._previewCanvas = canvas;
                    card._visualIdx = vIdx;
                    card.appendChild(previewWrap);
                    card.appendChild(title);
                    card.addEventListener('click', () => {
                        templatesGrid.querySelectorAll('.text-template-card').forEach(c => c.classList.remove('active'));
                        card.classList.add('active');
                        card.classList.add('added-flash');
                        setTimeout(() => card.classList.remove('added-flash'), 350);
                        applyVisualPreset(vp);
                    });
                    templatesGrid.appendChild(card);
                });
            }
            if (wantPreviews) {
                hydrateVisualTemplatePreviews(templatesGrid);
            }
        }

        const motions = Array.isArray(catalog.motions) ? catalog.motions : [];
        if (MOTION_PREVIEW_TARGETS.length === 0) {
            const phaseGrids = { in: inGrid, loop: loopGrid, out: outGrid };
            Object.values(phaseGrids).forEach(g => { if (g) g.replaceChildren(); });
            motions.forEach((mp, mIdx) => {
                const ph = String(mp.phase || '').toLowerCase();
                const targetGrid = phaseGrids[ph];
                if (targetGrid) {
                    targetGrid.appendChild(createMotionCard(mp, mIdx, targetGrid));
                }
            });
        }
        if (wantPreviews) {
            stepMotionPreviewFromCpp(performance.now());
            syncTextMotionPreviewLoop();
        }
    }
}

let activeTextStyleView = 'effect'; // 'effect' | 'template'

function applyTextStyleSectionVisibility() {
    const tplSec = document.getElementById('text-templates-section');
    const inSec = document.getElementById('text-in-section');
    const loopSec = document.getElementById('text-loop-section');
    const outSec = document.getElementById('text-out-section');
    const isTemplate = (activeTextStyleView === 'template');
    if (tplSec) tplSec.style.display = isTemplate ? '' : 'none';
    if (inSec) inSec.style.display = isTemplate ? 'none' : '';
    if (loopSec) loopSec.style.display = isTemplate ? 'none' : '';
    if (outSec) outSec.style.display = isTemplate ? 'none' : '';
    syncTextMotionPreviewLoop();
}

function initTextStyleFilterBar() {
    const bar = document.getElementById('text-style-filter-bar');
    if (!bar || bar._bound) return;
    bar._bound = true;
    bar.querySelectorAll('.text-style-sub-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            bar.querySelectorAll('.text-style-sub-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            activeTextStyleView = String(btn.dataset.textView || 'effect').toLowerCase();
            applyTextStyleSectionVisibility();
        });
    });
    applyTextStyleSectionVisibility();
}

// Khởi tạo các nút Basic Text (Add heading & Add body text) + C++ Preset Catalog Grids
function initTextAddButtons() {
    const btnHeading = document.getElementById('btn-add-heading');
    if (btnHeading && !btnHeading._hasAddListener) {
        btnHeading._hasAddListener = true;
        btnHeading.addEventListener('click', () => {
            addTextLayerToTimeline(true);
        });
    }
    const btnBody = document.getElementById('btn-add-body');
    if (btnBody && !btnBody._hasAddListener) {
        btnBody._hasAddListener = true;
        btnBody.addEventListener('click', () => {
            addTextLayerToTimeline(false);
        });
    }
    initTextStyleFilterBar();
    renderFontArtGrids({ previews: isTextStylePaneVisible() });
}
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initTextAddButtons);
} else {
    initTextAddButtons();
}
window.renderFontArtGrids = renderFontArtGrids;
