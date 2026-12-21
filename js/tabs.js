// ============================================================================
// TABS — Virtualized Effect Catalog (10,000+ Effects, Lazy Boot, Bounded LRU)
//   Phụ thuộc : resource-system.js (StockCutUI), ui.js, state.js, clock.js, wasm-bridge.js
//   Cung cấp  : addEffectToTimeline, AVAILABLE_EFFECTS, renderAllCardThumbnails, window.EffectsCatalog
// ============================================================================
const tabBtns = document.querySelectorAll('.tab-btn[data-target]');
const tabContents = document.querySelectorAll('.tab-content');
tabBtns.forEach(btn => {
    btn.addEventListener('click', () => {
        if (!btn.dataset.target) return;
        const targetEl = document.getElementById(btn.dataset.target);
        if (!targetEl) return;
        tabBtns.forEach(b => b.classList.remove('active'));
        tabContents.forEach(c => c.classList.remove('active'));
        btn.classList.add('active');
        tabBtns.forEach(b => b.setAttribute('aria-selected', String(b === btn)));
        targetEl.classList.add('active');
        const fontSearch = document.getElementById('font-search-input');
        const effectSearch = document.getElementById('effect-search-input');
        if (btn.dataset.target === 'tab-fonts') {
            if (fontSearch) fontSearch.style.display = '';
            if (effectSearch) effectSearch.style.display = 'none';
        } else if (btn.dataset.target === 'tab-effects') {
            if (fontSearch) fontSearch.style.display = 'none';
            if (effectSearch) effectSearch.style.display = '';
            renderAllCardThumbnails();
        }
    });
});

// Tạo object hiệu ứng từ thông số mặc định C++ Core (Zero JS hardcode)
function createEffectFromNativeDefaults(id, start, end) {
    if (window.WasmBridge &&
        typeof window.WasmBridge.isReady === 'function' &&
        window.WasmBridge.isReady() &&
        window.WasmBridge.effects &&
        typeof window.WasmBridge.effects.createDefault === 'function') {
        return window.WasmBridge.effects.createDefault(id, start, end);
    }
    return { type: 'effect', effect: id, start, end };
}

function canonEffectId(raw) {
    if (window.WasmBridge && window.WasmBridge.fxRegistry && typeof window.WasmBridge.fxRegistry.canonKey === 'function') {
        return window.WasmBridge.fxRegistry.canonKey(raw);
    }
    return String(raw || '').trim().toLowerCase().replace(/[- ]/g, '_');
}

function formatEffectDisplayName(key) {
    return String(key || '')
        .replace(/[_-]+/g, ' ')
        .replace(/\b\w/g, (ch) => ch.toUpperCase())
        .trim() || 'Effect';
}

function makeEffectRecord(raw) {
    const id = String(raw.id || raw.name || '').trim();
    const name = String(raw.displayName || raw.name || formatEffectDisplayName(id));
    const tag = String(raw.tag || raw.category || 'FX');
    const desc = String(raw.desc || '');
    return {
        id,
        name,
        tag,
        desc,
        _canon: canonEffectId(id),
        _search: `${name} ${tag} ${id} ${desc}`.toLowerCase(),
        create: (start, end) => createEffectFromNativeDefaults(id, start, end)
    };
}

const BUILTIN_EFFECT_SEEDS = [
    { id: 'zoom',         name: 'Zoom',         tag: 'Frame',    desc: 'Phóng to thu nhỏ tuần hoàn theo nhịp' },
    { id: 'zoom-bass',    name: 'Zoom',         tag: 'Sound',    desc: 'Phóng khung hình đập theo nhịp bass' },
    { id: 'shake',        name: 'Shake',        tag: 'Frame',    desc: 'Rung lắc toàn màn hình, không lộ viền' },
    { id: 'camera',       name: 'Camera',       tag: 'Frame',    desc: 'Chuyển động máy quay cầm tay 4-DOF lặp mượt ABI_UV zero-FBO' },
    { id: 'glitch',       name: 'Glitch',       tag: 'Particle', desc: 'Cắt sọc ngang dịch trái & khối copy-paste' },
    { id: 'matrix',       name: 'Matrix',       tag: 'Frame',    desc: 'Số nhòe, chuỗi ký tự pixel & vạch quét' },
    { id: 'rain-drop',    name: 'Rain Drop',    tag: 'Water',    desc: 'Hiệu ứng giọt nước mưa trên kính toàn phần 5 tầng' },
    { id: 'water',        name: 'Water',        tag: 'Water',    desc: 'Gợn sóng mặt nước FBM ABI_UV zero-FBO' },
    { id: 'heat_wave',    name: 'Heat Wave',    tag: 'Water',    desc: 'Sóng nhiệt khúc xạ không khí ABI_UV zero-FBO' },
    { id: 'glow',         name: 'Glow',         tag: 'Light',    desc: 'Tỏa sáng kim tự tháp 4-pass HDR Separable 5+5' },
    { id: 'soft_glow',    name: 'Soft Glow',    tag: 'Light',    desc: 'Ánh sáng dịu mềm Gaussian Screen Blend' },
    { id: 'turbulent',    name: 'Turbulent',    tag: 'Distort',  desc: 'Dòng chảy hỗn loạn bẻ cong bề mặt hữu cơ' },
    { id: 'lens',         name: 'Lens Distort', tag: 'Distort',  desc: 'Thấu kính quang học mắt cá Fisheye & viền tán sắc' },
    { id: 'twirl',        name: 'Twirl',        tag: 'Distort',  desc: 'Xoáy vặn lốc xoáy quanh tâm màn hình' },
    { id: 'chromatic',    name: 'Chromatic',    tag: 'Color',    desc: 'Phân tách 3 kênh màu RGB tán sắc lăng kính' },
    { id: 'pinch',        name: 'Pinch/Bulge',  tag: 'Distort',  desc: 'Phình to kính lúp hoặc hút lõm hố đen' },
    { id: 'zoom-blur',    name: 'Zoom Blur',    tag: 'Frame',    desc: 'Phóng mờ hướng tâm đa mẫu lượn sóng' },
    { id: 'motion-blur',  name: 'Motion Blur',  tag: 'Frame',    desc: 'Làm nhòe vệt chuyển động hướng tốc' },
    { id: 'glitch-rgb',   name: 'RGB Prism',    tag: 'Particle', desc: 'Glitch tán sắc lăng kính quang phổ đa tầng' },
    { id: 'cyber-scan',   name: 'Cyber Scan',   tag: 'Frame',    desc: 'Quét vệt sóng biến dạng & bóng đổ nếp gấp' },
    { id: 'fire',         name: 'Fire Flame',   tag: 'Light',    desc: 'Lửa bốc cháy hữu cơ FBM hoặc viền lửa 4 cạnh' },
    { id: 'rain-bokeh',   name: 'Drive Home',   tag: 'Light',    desc: 'Mưa đêm kính xe & đèn bokeh giao thông 3D' },
    { id: 'bloom',        name: 'Bloom HDR',    tag: 'Light',    desc: 'Glow tỏa sáng siêu mịn 6-LOD Bilinear ReinhardExtLuma' },
    { id: 'film-burn',    name: 'Film Burn',    tag: 'Frame',    desc: 'Cháy màng phim than hồng tan chảy chuyển cảnh' },
    { id: 'fxaa',         name: 'FXAA',         tag: 'Frame',    desc: 'Khử răng cưa toàn diện NVIDIA FXAA 3.11' },
    { id: 'flicker',      name: 'Flicker',      tag: 'Light',    desc: 'Nhấp nháy sáng tối đều đặn tuần hoàn' },
    { id: 'flicker-bass', name: 'Flicker',      tag: 'Sound',    desc: 'Nhấp nháy sáng bùng theo nhịp bass' },
    { id: 'bg-bass',      name: 'Background',   tag: 'Sound',    desc: 'Đảo màu nền & chữ theo từng nhịp bass tuần hoàn' },
    { id: 'intro',        name: 'Intro',        tag: 'Switch',   desc: 'Hố đen, dải ngang răng lược & vòng sáng' },
    { id: 'outro',        name: 'Outro',        tag: 'Switch',   desc: 'Thu hẹp hố đen, dải ngang & chấm sáng' }
];

const AVAILABLE_EFFECTS = BUILTIN_EFFECT_SEEDS.map(makeEffectRecord);
const effectById = new Map();
const effectByCanon = new Map();

function indexEffectRecord(rec) {
    if (!rec || !rec.id) return;
    effectById.set(rec.id, rec);
    if (rec._canon) effectByCanon.set(rec._canon, rec);
}
for (let i = 0; i < AVAILABLE_EFFECTS.length; i++) {
    indexEffectRecord(AVAILABLE_EFFECTS[i]);
}

// Bounded GPU/RAM ImageBitmap LRU Cache (evicted bitmaps immediately close()!)
const PREVIEW_SRC_URL = 'Asset/image/hoannaoh.png';
const PREVIEW_W = 160;
const PREVIEW_H = 160;
const PREVIEW_LRU_CAP = (window.ResourceSystem && window.ResourceSystem.settings)
    ? Number(window.ResourceSystem.settings.get('effectPreviewLruLimit', 96)) || 96
    : 96;

const staticPreviewCache = (window.StockCutUI && window.StockCutUI.BoundedLruCache)
    ? new window.StockCutUI.BoundedLruCache(PREVIEW_LRU_CAP, (bmp) => {
        if (bmp && typeof bmp.close === 'function') {
            try { bmp.close(); } catch (_) {}
        }
    })
    : new Map();

let previewIndexPromise = null;
let catalogHydratedFromIndex = false;
let effectsListInitialized = false;
let effectVirtualGrid = null;
let filteredEffects = AVAILABLE_EFFECTS;
let currentSearchQuery = '';
let activePreviewWorkers = 0;
const MAX_PREVIEW_CONCURRENCY = 4;
const queuedPreviewCards = new Set();
const previewQueue = [];

function isEffectPaneVisible() {
    const pane = document.getElementById('pane-effect');
    const subVideo = document.getElementById('effect-sub-video');
    return Boolean(
        pane &&
        pane.classList.contains('active') &&
        pane.style.display !== 'none' &&
        (!subVideo || (subVideo.classList.contains('active') && subVideo.style.display !== 'none'))
    );
}

function mergeEffectsFromIndex(idx) {
    if (!idx || !idx.effects || typeof idx.effects !== 'object') return 0;
    const aliases = (idx.aliases && typeof idx.aliases === 'object') ? idx.aliases : {};
    // Map existing curated entries to their canonical target keys too so we never duplicate aliases
    const coveredTargets = new Set();
    for (let i = 0; i < AVAILABLE_EFFECTS.length; i++) {
        const c = AVAILABLE_EFFECTS[i]._canon;
        coveredTargets.add(c);
        if (aliases[c]) coveredTargets.add(aliases[c]);
    }
    let added = 0;
    const keys = Object.keys(idx.effects);
    for (let i = 0; i < keys.length; i++) {
        const key = keys[i];
        const canon = canonEffectId(key);
        if (!canon || coveredTargets.has(canon) || effectById.has(key) || effectByCanon.has(canon)) continue;
        const meta = idx.effects[key] || {};
        const rec = makeEffectRecord({
            id: key,
            displayName: meta.displayName || formatEffectDisplayName(key),
            category: meta.category || (meta.shader && meta.shader.includes('/') ? meta.shader.split('/').slice(-2, -1)[0] : 'FX'),
            desc: meta.desc || ''
        });
        AVAILABLE_EFFECTS.push(rec);
        indexEffectRecord(rec);
        coveredTargets.add(canon);
        added++;
    }
    return added;
}

function ensureEffectIndexReady() {
    if (previewIndexPromise) return previewIndexPromise;
    const bridge = window.WasmBridge;
    if (!bridge || !bridge.fxRegistry || typeof bridge.fxRegistry.fetchEffectIndex !== 'function') {
        return Promise.resolve(null);
    }
    previewIndexPromise = bridge.fxRegistry.fetchEffectIndex(false)
        .then((idx) => {
            if (idx && idx.ok && !catalogHydratedFromIndex) {
                catalogHydratedFromIndex = true;
                const added = mergeEffectsFromIndex(idx);
                if (added > 0 && effectsListInitialized) {
                    applyEffectFilter(currentSearchQuery, false);
                }
            }
            return idx;
        })
        .catch(() => null)
        .finally(() => {
            if (!catalogHydratedFromIndex) previewIndexPromise = null;
        });
    return previewIndexPromise;
}

function ensureSingleEffectSchema(effId) {
    const bridge = window.WasmBridge;
    if (!bridge || !bridge.isReady || !bridge.isReady() || !bridge.fxRegistry || typeof bridge.fxRegistry.ensureEffectIdsLoaded !== 'function') {
        return Promise.resolve(0);
    }
    return bridge.fxRegistry.ensureEffectIdsLoaded([effId]).catch(() => 0);
}

function paintBitmapOnCard(canvas, bmp) {
    if (!canvas || !bmp) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const w = canvas.width || PREVIEW_W;
    const h = canvas.height || PREVIEW_H;
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(bmp, 0, 0, w, h);
    canvas.dataset.previewRendered = '1';
}

function clearCardCanvas(canvas) {
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (ctx) ctx.clearRect(0, 0, canvas.width || PREVIEW_W, canvas.height || PREVIEW_H);
    delete canvas.dataset.previewRendered;
}

function getReadyWorkerPresenter() {
    const cc = window.CanvasCompositor;
    const wp = (cc && cc.WorkerPresenter) || window.WorkerPresenter;
    return (wp && wp.ready && typeof wp.renderEffectPreview === 'function') ? wp : null;
}

// Render 1 frame xem trước của hiệu ứng trực tiếp từ C++ Render Engine lên canvas thẻ
async function renderCardFrame(card, canvas, eff, tMs, expectedBindGen) {
    if (!canvas || !eff) return false;
    const w = canvas.width || PREVIEW_W;
    const h = canvas.height || PREVIEW_H;
    const isStatic = (tMs === 400);
    const sampleMs = (eff.id === 'intro' && isStatic) ? 700 : tMs;

    if (isStatic && staticPreviewCache.has(eff.id)) {
        const cached = staticPreviewCache.get(eff.id);
        if (!card || card._bindGen === expectedBindGen) {
            paintBitmapOnCard(canvas, cached);
        }
        return true;
    }

    const wp = getReadyWorkerPresenter();
    if (!wp) return false;

    const reqGen = (canvas._previewGen = (canvas._previewGen || 0) + 1);
    const bmp = await wp.renderEffectPreview(eff.id, PREVIEW_SRC_URL, sampleMs, 1000, w, h, isStatic ? 15000 : 2000);
    if (!bmp) return false;

    if (isStatic) {
        staticPreviewCache.set(eff.id, bmp);
        if ((canvas._previewGen || 0) === reqGen && (!card || card._bindGen === expectedBindGen)) {
            paintBitmapOnCard(canvas, bmp);
        }
    } else {
        if ((canvas._previewGen || 0) === reqGen && currentHoverCard === card && card._boundEffect === eff) {
            paintBitmapOnCard(canvas, bmp);
        }
        if (typeof bmp.close === 'function') bmp.close();
    }
    return true;
}

function pumpPreviewQueue() {
    if (!isEffectPaneVisible() || !getReadyWorkerPresenter()) return;
    while (activePreviewWorkers < MAX_PREVIEW_CONCURRENCY && previewQueue.length > 0) {
        const job = previewQueue.shift();
        if (!job || !job.card || !job.eff) continue;
        queuedPreviewCards.delete(job.card);
        if (job.card._bindGen !== job.bindGen || job.card._boundEffect !== job.eff) continue;
        if (staticPreviewCache.has(job.eff.id)) {
            paintBitmapOnCard(job.canvas, staticPreviewCache.get(job.eff.id));
            continue;
        }
        activePreviewWorkers++;
        (async () => {
            try {
                await ensureEffectIndexReady();
                if (job.card._bindGen !== job.bindGen || job.card._boundEffect !== job.eff) return;
                await ensureSingleEffectSchema(job.eff.id);
                if (job.card._bindGen !== job.bindGen || job.card._boundEffect !== job.eff) return;
                await renderCardFrame(job.card, job.canvas, job.eff, 400, job.bindGen);
            } catch (err) {
                if (job.card._bindGen === job.bindGen) {
                    console.warn(`[EffectsTab] Preview render failed for '${job.eff.id}':`, err);
                }
            } finally {
                activePreviewWorkers = Math.max(0, activePreviewWorkers - 1);
                pumpPreviewQueue();
            }
        })();
    }
}

function enqueueCardThumbnail(card, eff) {
    if (!card || !eff || !card._canvas) return;
    if (staticPreviewCache.has(eff.id)) {
        paintBitmapOnCard(card._canvas, staticPreviewCache.get(eff.id));
        return;
    }
    if (!isEffectPaneVisible() || !getReadyWorkerPresenter()) return;
    if (queuedPreviewCards.has(card)) return;
    queuedPreviewCards.add(card);
    previewQueue.push({ card, canvas: card._canvas, eff, bindGen: card._bindGen });
    pumpPreviewQueue();
}

let currentHoverCard = null;
let hoverRafId = null;
let hoverDebounceTimer = null;

function startHoverPreview(card) {
    if (!card || !card._boundEffect || !card._canvas || currentHoverCard === card) return;
    const eff = card._boundEffect;
    const canvas = card._canvas;
    const bindGen = card._bindGen;
    if (hoverDebounceTimer) {
        clearTimeout(hoverDebounceTimer);
        hoverDebounceTimer = null;
    }
    stopHoverPreview();
    hoverDebounceTimer = setTimeout(async () => {
        hoverDebounceTimer = null;
        if (card._bindGen !== bindGen || card._boundEffect !== eff) return;
        try {
            const schemaId = await ensureSingleEffectSchema(eff.id);
            if (!schemaId || card._bindGen !== bindGen || card._boundEffect !== eff) return;
        } catch (err) {
            console.warn(`[EffectsTab] Hover schema load failed for '${eff.id}':`, err);
            return;
        }
        currentHoverCard = card;
        const startT = performance.now();
        let inFlight = false;
        async function stepHoverFrame(now) {
            if (currentHoverCard !== card || card._bindGen !== bindGen) return;
            if (!inFlight) {
                inFlight = true;
                const tMs = (now - startT) % 1000;
                try {
                    await renderCardFrame(card, canvas, eff, tMs, bindGen);
                } catch (err) {
                    console.warn(`[EffectsTab] Hover preview failed for '${eff.id}':`, err);
                    stopHoverPreview();
                    return;
                } finally {
                    inFlight = false;
                }
            }
            if (currentHoverCard === card && card._bindGen === bindGen) {
                hoverRafId = requestAnimationFrame(stepHoverFrame);
            }
        }
        hoverRafId = requestAnimationFrame(stepHoverFrame);
    }, 50);
}

function stopHoverPreview() {
    if (hoverDebounceTimer) {
        clearTimeout(hoverDebounceTimer);
        hoverDebounceTimer = null;
    }
    if (hoverRafId) {
        cancelAnimationFrame(hoverRafId);
        hoverRafId = null;
    }
    if (currentHoverCard) {
        const prevCard = currentHoverCard;
        currentHoverCard = null;
        const eff = prevCard._boundEffect;
        const canvas = prevCard._canvas;
        if (eff && canvas) {
            void renderCardFrame(prevCard, canvas, eff, 400, prevCard._bindGen);
        }
    }
}

function createPooledEffectCard() {
    const card = document.createElement('div');
    card.className = 'effect-card';
    const previewWrap = document.createElement('div');
    previewWrap.className = 'effect-card-preview-wrap';
    const canvas = document.createElement('canvas');
    canvas.className = 'effect-card-canvas';
    canvas.width = PREVIEW_W;
    canvas.height = PREVIEW_H;
    previewWrap.appendChild(canvas);
    const title = document.createElement('span');
    title.className = 'effect-card-title';
    card.appendChild(previewWrap);
    card.appendChild(title);

    card._canvas = canvas;
    card._titleEl = title;
    card._boundEffect = null;
    card._bindGen = 0;

    card.addEventListener('mouseenter', () => startHoverPreview(card));
    card.addEventListener('mouseleave', () => stopHoverPreview());
    card.addEventListener('click', () => {
        if (card._boundEffect) addEffectToTimeline(card._boundEffect, card);
    });
    return card;
}

function bindEffectCard(card, eff) {
    if (!card || !eff) return;
    card._bindGen = (card._bindGen || 0) + 1;
    card._boundEffect = eff;
    card.dataset.effectId = eff.id;
    card._titleEl.textContent = eff.name;
    card._titleEl.title = eff.desc ? `${eff.name} (${eff.tag}) — ${eff.desc}` : `${eff.name} (${eff.tag})`;

    if (staticPreviewCache.has(eff.id)) {
        paintBitmapOnCard(card._canvas, staticPreviewCache.get(eff.id));
    } else {
        clearCardCanvas(card._canvas);
        enqueueCardThumbnail(card, eff);
    }
}

function unbindEffectCard(card) {
    if (!card) return;
    if (currentHoverCard === card) stopHoverPreview();
    card._bindGen = (card._bindGen || 0) + 1;
    card._boundEffect = null;
    queuedPreviewCards.delete(card);
}

function ensureEffectEmptyState(container, show) {
    if (!container) return;
    let emptyEl = document.getElementById('effect-search-empty');
    if (show) {
        if (!emptyEl) {
            emptyEl = document.createElement('div');
            emptyEl.id = 'effect-search-empty';
            emptyEl.className = 'tab-search-empty';
            emptyEl.textContent = 'Không tìm thấy hiệu ứng phù hợp';
            container.parentElement.appendChild(emptyEl);
        }
        emptyEl.style.display = '';
    } else if (emptyEl) {
        emptyEl.style.display = 'none';
    }
}

function applyEffectFilter(query, resetScroll = true) {
    currentSearchQuery = String(query || '').trim().toLowerCase();
    if (!currentSearchQuery) {
        filteredEffects = AVAILABLE_EFFECTS;
    } else {
        const out = [];
        for (let i = 0; i < AVAILABLE_EFFECTS.length; i++) {
            const eff = AVAILABLE_EFFECTS[i];
            if (eff._search.includes(currentSearchQuery)) out.push(eff);
        }
        filteredEffects = out;
    }
    const container = document.getElementById('effect-list-container');
    ensureEffectEmptyState(container, filteredEffects.length === 0);
    previewQueue.length = 0;
    queuedPreviewCards.clear();
    if (effectVirtualGrid) {
        effectVirtualGrid.setItems(filteredEffects, resetScroll);
    }
}

function initEffectSearch() {
    const searchInput = document.getElementById('effect-search-input');
    if (!searchInput || searchInput._hasListener) return;
    searchInput._hasListener = true;
    searchInput.addEventListener('input', (e) => {
        ensureEffectsListInitialized();
        applyEffectFilter(e.target.value, true);
    });
}

function ensureEffectsListInitialized() {
    if (effectsListInitialized) return true;
    const container = document.getElementById('effect-list-container');
    if (!container) return false;
    const scrollParent = container.closest('.pane-scroll-area') || container.closest('.tab-content') || container.parentElement;
    if (!scrollParent) return false;

    effectsListInitialized = true;
    container.innerHTML = '';
    initEffectSearch();

    if (window.StockCutUI && window.StockCutUI.VirtualGrid) {
        effectVirtualGrid = new window.StockCutUI.VirtualGrid({
            scrollEl: scrollParent,
            contentEl: container,
            cols: 4,
            gapX: 10,
            gapY: 10,
            rowHeight: 96,
            getRowHeight: (cellW) => Math.ceil(cellW) + 23,
            overscanRows: 2,
            createNode: createPooledEffectCard,
            bindNode: (node, item) => bindEffectCard(node, item),
            unbindNode: (node) => unbindEffectCard(node)
        });
        effectVirtualGrid.setItems(filteredEffects, false);
    }
    return true;
}

function initEffectsList() {
    ensureEffectsListInitialized();
    applyEffectFilter(currentSearchQuery, false);
    tryStartAllCardThumbnails();
}

// Khởi chạy lười: chỉ nạp index + render thumbnail cho đúng các thẻ đang nằm trong viewport khi mở tab Effect
async function renderAllCardThumbnails() {
    if (!ensureEffectsListInitialized()) return;
    await ensureEffectIndexReady();
    if (effectVirtualGrid) {
        effectVirtualGrid.updateLayout();
        if (isEffectPaneVisible() && getReadyWorkerPresenter()) {
            effectVirtualGrid.forEachActive((node, eff) => {
                enqueueCardThumbnail(node, eff);
            });
            pumpPreviewQueue();
        }
    }
}

function tryStartAllCardThumbnails() {
    if (!isEffectPaneVisible()) return;
    const bridge = window.WasmBridge;
    if (!bridge || !bridge.isReady || !bridge.isReady()) return;
    if (!getReadyWorkerPresenter()) return;
    renderAllCardThumbnails();
}

window.addEventListener('wasm-ready', () => {
    // Pha 1 (Web Startup): tiền nạp danh mục effects/index.json ngay khi engine sẵn sàng,
    // tách biệt hoàn toàn với việc mở tab Effect hay nạp JSON dự án.
    // Thumbnail GPU & DOM VirtualGrid vẫn giữ lười cho tới khi người dùng mở tab Effect.
    ensureEffectIndexReady();
    tryStartAllCardThumbnails();
});
window.addEventListener('render-worker-ready', tryStartAllCardThumbnails);

function addEffectToTimeline(eff, elItem) {
    const curMs = Math.max(0, Math.round(getAccurateTimeMs()));
    const start = curMs;
    const end = curMs + 1000;
    const newEffect = eff.create(start, end);
    const escAttr = (v) => String(v).replace(/&/g, '&amp;').replace(/"/g, '&quot;');
    const isBg = String(newEffect.type || '').toLowerCase() === 'background';
    const attrs = [];
    if (!isBg && newEffect.effect) attrs.push(`use="${escAttr(newEffect.effect)}"`);
    attrs.push(`start="${start}"`, `end="${end}"`);
    const skipKeys = new Set(['type', 'effect', 'start', 'end', 'params', 'inlines']);
    for (const [k, v] of Object.entries(newEffect)) {
        if (skipKeys.has(k) || v === undefined || v === null || typeof v === 'object') continue;
        attrs.push(`${k}="${escAttr(v)}"`);
    }
    if (newEffect.params && typeof newEffect.params === 'object') {
        for (const [k, v] of Object.entries(newEffect.params)) {
            if (v === undefined || v === null || typeof v === 'object') continue;
            attrs.push(`${k}="${escAttr(v)}"`);
        }
    }
    const snippet = isBg
        ? `<background ${attrs.join(' ')}></background>`
        : `<effect ${attrs.join(' ')}></effect>`;
    const targetSnippet = newEffect.effect
        ? `use="${newEffect.effect}"`
        : (newEffect.source === 'bass' ? `source="bass"` : `<background`);
    if (typeof window.appendToTimelineHtml === 'function') {
        window.appendToTimelineHtml(snippet, {
            highlightSnippet: targetSnippet,
            focusEditor: false
        });
    }
    if (elItem) {
        elItem.classList.add('added-flash');
        setTimeout(() => elItem.classList.remove('added-flash'), 400);
    }
    if (UI.statusText) {
        const prevText = UI.statusText.innerText;
        const durSec = Math.round((newEffect.end - newEffect.start) / 1000);
        const msg = `Đã thêm ${eff.name} (+${durSec}s tại ${start}ms)`;
        UI.statusText.innerText = msg;
        UI.statusText.classList.add('is-success');
        setTimeout(() => {
            if (UI.statusText.innerText === msg) {
                UI.statusText.innerText = prevText;
                UI.statusText.classList.remove('is-success');
            }
        }, 2500);
    }
}

// Gắn sự kiện tìm kiếm + nạp danh mục effects/index.json độc lập ngay lúc tải trang (tái sử dụng T=0 pre-flight, KHÔNG chờ wasm-ready hay danh sách khác!)
const bootEffectsCatalog = () => {
    initEffectSearch();
    ensureEffectIndexReady();
};
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', bootEffectsCatalog, { once: true });
} else {
    bootEffectsCatalog();
}

window.EffectsCatalog = {
    ensureInitialized: () => ensureEffectsListInitialized(),
    hydrateIndex: () => ensureEffectIndexReady(),
    search: (q) => {
        ensureEffectsListInitialized();
        applyEffectFilter(q, true);
        return filteredEffects.length;
    },
    getCount: () => AVAILABLE_EFFECTS.length,
    getFilteredCount: () => filteredEffects.length,
    getMountedCount: () => (effectVirtualGrid ? effectVirtualGrid.mountedCount : 0),
    getPreviewCacheSize: () => staticPreviewCache.size,
    getEffectById: (id) => effectById.get(id) || effectByCanon.get(canonEffectId(id)) || null,
    appendEffects(list) {
        if (!Array.isArray(list) || list.length === 0) return 0;
        let added = 0;
        for (let i = 0; i < list.length; i++) {
            const raw = list[i];
            if (!raw || !raw.id) continue;
            if (effectById.has(raw.id)) continue;
            const rec = makeEffectRecord(raw);
            AVAILABLE_EFFECTS.push(rec);
            indexEffectRecord(rec);
            added++;
        }
        if (added > 0 && effectsListInitialized) {
            applyEffectFilter(currentSearchQuery, false);
        }
        return added;
    }
};
