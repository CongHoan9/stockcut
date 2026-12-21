// ============================================================================
// WEB-NATIVE CODE IDE EDITOR (O(Delta) Incremental C++ Lexer + 5 Independent Tabs)
//   Tabs     : config.html | timeline.html | style.css | main.js | shader.glsl
//   Single-Source Engine: native/lang/edit.cpp via WasmBridge.edit (ZERO JSON!)
//   On every 1-line edit: computes minimal O(Delta) byte splice -> C++ re-lexes
//   ONLY affected lines until lexer state converges -> highlights ONLY dirty lines.
// ============================================================================
const WEB_TAB_LIST = ['config', 'timeline', 'style', 'js', 'shader'];
const WEB_TAB_FILES = {
    config: 'config.html',
    timeline: 'timeline.html',
    style: 'style.css',
    js: 'main.js',
    shader: 'shader.glsl'
};
const WEB_TAB_IDS = { config: 0, timeline: 1, style: 2, js: 3, shader: 4 };
const IDE_TOK_CLASSES = [
    '',                           // 0 PLAIN
    'hl-comment',                 // 1 COMMENT
    'hl-string',                  // 2 STRING
    'hl-number',                  // 3 NUMBER
    'hl-bool',                    // 4 KEYWORD
    'hl-root-timeline',           // 5 TAG
    'hl-key',                     // 6 ATTR
    'hl-key',                     // 7 PROP
    'hl-bracket hl-bracket-0',    // 8 PUNCT
    'hl-root-config'              // 9 DIRECT
];
const _ideUtf8Encoder = new TextEncoder();

let currentCodeTab = 'timeline';
let tabTextBuffers = { config: '', timeline: '', style: '', js: '', shader: '' };
let prevCxxTabText = { config: '', timeline: '', style: '', js: '', shader: '' };
let cxxTabHydrated = { config: false, timeline: false, style: false, js: false, shader: false };
let tabHasError = { config: false, timeline: false, style: false, js: false, shader: false };
let tabDiagMsg = { config: '', timeline: '', style: '', js: '', shader: '' };
let tabFoldedStarts = {
    config: new Set(),
    timeline: new Set(),
    style: new Set(),
    js: new Set(),
    shader: new Set()
};
let tabLineHtmlCache = { config: [], timeline: [], style: [], js: [], shader: [] };
let lastDeltaStats = { errCount: 0, errLine: 0, errCol: 0, errCode: 0, errMsg: '', linesRelexed: 0, totalLines: 1, dirtyTabMask: 0, tabRevision: 0 };

// Lightweight attribute reader for `<config ...>` (ZERO JSON!)
function parseConfigAttrsFromHtml(configHtml) {
    const out = { aspectRatio: 'original' };
    const src = String(configHtml || '');
    const mTag = src.match(/<config\b([^>]*)>/i);
    if (!mTag) return out;
    const attrStr = mTag[1] || '';
    const rx = /([a-zA-Z0-9_-]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+))/g;
    let vp = null;
    let m;
    while ((m = rx.exec(attrStr)) !== null) {
        const k = m[1].toLowerCase();
        const v = (m[2] !== undefined ? m[2] : (m[3] !== undefined ? m[3] : m[4])) || '';
        if (k === 'aspect-ratio') out.aspectRatio = v || 'original';
        else if (k === 'preview-resolution') out.previewResolution = v;
        else if (k === 'width') { const n = parseInt(v, 10); if (n > 0) out.width = n; }
        else if (k === 'height') { const n = parseInt(v, 10); if (n > 0) out.height = n; }
        else if (k === 'duration' || k === 'duration-ms') {
            const n = parseFloat(v);
            if (Number.isFinite(n) && n > 0) out.durationMs = /s$/i.test(v) && !/ms$/i.test(v) ? n * 1000 : n;
        } else if (k === 'viewport-x') { vp = vp || {}; vp.x = parseFloat(v) || 0; }
        else if (k === 'viewport-y') { vp = vp || {}; vp.y = parseFloat(v) || 0; }
        else if (k === 'viewport-zoom') { vp = vp || {}; vp.zoom = (v === 'fit') ? 'fit' : (parseFloat(v) || 100); }
        else if (k === 'font-family') out['font-family'] = v;
        else if (k === 'fps') { const n = parseFloat(v); if (n > 0) out.fps = n; }
    }
    if (vp) out.viewport = vp;
    return out;
}
window.parseConfigAttrsFromHtml = parseConfigAttrsFromHtml;

function getProjectSourceBytes(tabsOverride = null) {
    const t = tabsOverride || (state.ram && state.ram.tabs) || tabTextBuffers;
    const lyricsTxt = (state.ram && typeof state.ram.lyricsTxt === 'string') ? state.ram.lyricsTxt : '';
    if (window.WasmBridge && window.WasmBridge.stk && typeof window.WasmBridge.stk.packTabs === 'function') {
        return window.WasmBridge.stk.packTabs({
            config: t.config || '',
            timeline: t.timeline || '',
            style: t.style || '',
            js: t.js || '',
            shader: t.shader || '',
            lyrics: lyricsTxt
        });
    }
    // Single combined HTML fallback only before WasmBridge.stk initializes
    const parts = [];
    if (t.config) parts.push(t.config);
    if (t.style) parts.push(`<style>\n${t.style}\n</style>`);
    if (t.shader) parts.push(`<shader>\n${t.shader}\n</shader>`);
    if (t.timeline) parts.push(t.timeline);
    if (t.js) parts.push(`<script>\n${t.js}\n</script>`);
    return _ideUtf8Encoder.encode(parts.join('\n'));
}
window.getProjectSourceBytes = getProjectSourceBytes;

function escapeCodeHtml(text) {
    return String(text || '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;');
}

// Compute minimal UTF-8 byte splice `(byteStart, delByteLen, insText, firstDirtyLine)` in O(Delta)
function computeMinimalSplice(prevStr, nextStr) {
    const prevLen = prevStr.length;
    const nextLen = nextStr.length;
    const minLen = prevLen < nextLen ? prevLen : nextLen;
    let pref = 0;
    while (pref < minLen && prevStr.charCodeAt(pref) === nextStr.charCodeAt(pref)) pref++;
    let suff = 0;
    const maxSuff = minLen - pref;
    while (suff < maxSuff && prevStr.charCodeAt(prevLen - 1 - suff) === nextStr.charCodeAt(nextLen - 1 - suff)) suff++;
    const delText = prevStr.slice(pref, prevLen - suff);
    const insText = nextStr.slice(pref, nextLen - suff);
    const prefixStr = prevStr.slice(0, pref);
    const byteStart = _ideUtf8Encoder.encode(prefixStr).length;
    const delByteLen = delText.length ? _ideUtf8Encoder.encode(delText).length : 0;
    let firstDirtyLine = 0;
    for (let i = 0; i < pref; i++) {
        if (prevStr.charCodeAt(i) === 10) firstDirtyLine++;
    }
    return { byteStart, delByteLen, insText, firstDirtyLine, delNewlines: (delText.match(/\n/g) || []).length, insNewlines: (insText.match(/\n/g) || []).length };
}

// Render ONE line's HTML using C++ incremental lexer tokens (O(line_length), ZERO full-file regex!)
function highlightSingleLineFromCxx(tabName, lineIdx0, lineText) {
    if (!lineText) return '';
    const bridge = window.WasmBridge;
    if (!bridge || !bridge.isReady() || !bridge.edit || !cxxTabHydrated[tabName]) {
        return escapeCodeHtml(lineText);
    }
    const toks = bridge.edit.getLineTokens(WEB_TAB_IDS[tabName], lineIdx0);
    if (!toks || toks.length === 0) {
        return escapeCodeHtml(lineText);
    }
    // Map UTF-8 byte offsets from C++ IdeToken -> UTF-16 code units cleanly for ASCII & multi-byte UTF-8
    const lineBytes = _ideUtf8Encoder.encode(lineText);
    const asciiFast = (lineBytes.length === lineText.length);
    let byteToChar = null;
    if (!asciiFast) {
        byteToChar = new Int32Array(lineBytes.length + 1);
        let b = 0;
        for (let ci = 0; ci < lineText.length; ci++) {
            const cp = lineText.codePointAt(ci);
            const utf8Len = cp < 0x80 ? 1 : (cp < 0x800 ? 2 : (cp < 0x10000 ? 3 : 4));
            for (let k = 0; k < utf8Len && b <= lineBytes.length; k++) byteToChar[b++] = ci;
            if (cp >= 0x10000) ci++;
        }
        while (b <= lineBytes.length) byteToChar[b++] = lineText.length;
    }
    let out = '';
    let curChar = 0;
    for (let i = 0; i < toks.length; i++) {
        const w = toks[i] >>> 0;
        const kind = w & 0xF;
        const bStart = (w >>> 4) & 0x3FFF;
        const bEnd = bStart + ((w >>> 18) & 0x3FFF);
        const cStart = asciiFast ? Math.min(bStart, lineText.length) : byteToChar[Math.min(bStart, lineBytes.length)];
        const cEnd = asciiFast ? Math.min(bEnd, lineText.length) : byteToChar[Math.min(bEnd, lineBytes.length)];
        if (cStart > curChar) {
            out += escapeCodeHtml(lineText.slice(curChar, cStart));
        }
        const slice = lineText.slice(cStart, cEnd);
        const cls = IDE_TOK_CLASSES[kind] || '';
        if (cls) out += `<span class="${cls}">${escapeCodeHtml(slice)}</span>`;
        else out += escapeCodeHtml(slice);
        curChar = Math.max(curChar, cEnd);
    }
    if (curChar < lineText.length) {
        out += escapeCodeHtml(lineText.slice(curChar));
    }
    return out;
}

function hydrateAllTabsIntoCxx() {
    const bridge = window.WasmBridge;
    if (!bridge || !bridge.isReady() || !bridge.edit) return false;
    for (const tab of WEB_TAB_LIST) {
        const text = tabTextBuffers[tab] || '';
        bridge.edit.setTab(WEB_TAB_IDS[tab], text);
        prevCxxTabText[tab] = text;
        cxxTabHydrated[tab] = true;
        const stats = bridge.edit.getStats(WEB_TAB_IDS[tab]);
        updateTabDiagFromStats(tab, stats);
        const lines = text.split('\n');
        const cache = new Array(lines.length);
        for (let i = 0; i < lines.length; i++) {
            cache[i] = highlightSingleLineFromCxx(tab, i, lines[i]);
        }
        tabLineHtmlCache[tab] = cache;
    }
    return true;
}

function updateTabDiagFromStats(tabName, stats) {
    if (!stats) return;
    lastDeltaStats = stats;
    const hasErr = (stats.errCount > 0);
    tabHasError[tabName] = hasErr;
    if (hasErr) {
        const detail = stats.errMsg ? ` ${stats.errMsg}` : ` Syntax error (code ${stats.errCode})`;
        tabDiagMsg[tabName] = `[${WEB_TAB_FILES[tabName]}:${stats.errLine}:${stats.errCol}]${detail}`;
    } else {
        tabDiagMsg[tabName] = '';
    }
}

// Push ONLY O(Delta) splice into C++ native/lang/edit.cpp & update ONLY dirty cached lines!
function syncTabDeltaToCxx(tabName, nextText) {
    const bridge = window.WasmBridge;
    const lines = nextText.split('\n');
    if (!bridge || !bridge.isReady() || !bridge.edit) {
        tabLineHtmlCache[tabName] = lines.map(escapeCodeHtml);
        return { stats: null, dirtyStart: 0, dirtyCount: lines.length };
    }
    if (!cxxTabHydrated[tabName]) {
        bridge.edit.setTab(WEB_TAB_IDS[tabName], nextText);
        prevCxxTabText[tabName] = nextText;
        cxxTabHydrated[tabName] = true;
        const stats = bridge.edit.getStats(WEB_TAB_IDS[tabName]);
        updateTabDiagFromStats(tabName, stats);
        const cache = new Array(lines.length);
        for (let i = 0; i < lines.length; i++) {
            cache[i] = highlightSingleLineFromCxx(tabName, i, lines[i]);
        }
        tabLineHtmlCache[tabName] = cache;
        return { stats, dirtyStart: 0, dirtyCount: lines.length };
    }
    const prevText = prevCxxTabText[tabName] || '';
    if (prevText === nextText) {
        return { stats: bridge.edit.getStats(WEB_TAB_IDS[tabName]), dirtyStart: 0, dirtyCount: 0 };
    }
    const sp = computeMinimalSplice(prevText, nextText);
    const stats = bridge.edit.applyDelta(WEB_TAB_IDS[tabName], sp.byteStart, sp.delByteLen, sp.insText);
    if (!stats) {
        // Large paste (> IDE delta staging capacity): resync full tab cleanly so C++ and JS stay 1:1.
        const fullStats = bridge.edit.setTab(WEB_TAB_IDS[tabName], nextText);
        prevCxxTabText[tabName] = nextText;
        updateTabDiagFromStats(tabName, fullStats);
        const fullCache = new Array(lines.length);
        for (let i = 0; i < lines.length; i++) {
            fullCache[i] = highlightSingleLineFromCxx(tabName, i, lines[i]);
        }
        tabLineHtmlCache[tabName] = fullCache;
        return { stats: fullStats, dirtyStart: 0, dirtyCount: lines.length };
    }
    prevCxxTabText[tabName] = nextText;
    updateTabDiagFromStats(tabName, stats);

    // Splice per-line HTML cache in O(Delta) so untouched lines are NEVER re-tokenized!
    const cache = tabLineHtmlCache[tabName] || [];
    const oldLineCount = cache.length;
    const lineDelta = lines.length - oldLineCount;
    if (lineDelta > 0) {
        const inserted = new Array(lineDelta).fill('');
        cache.splice(sp.firstDirtyLine, 0, ...inserted);
    } else if (lineDelta < 0) {
        cache.splice(sp.firstDirtyLine, -lineDelta);
    }
    const dirtySpan = Math.max(1, (stats ? stats.linesRelexed : 1), sp.insNewlines + 1);
    const dirtyEnd = Math.min(lines.length, sp.firstDirtyLine + dirtySpan);
    for (let li = sp.firstDirtyLine; li < dirtyEnd; li++) {
        cache[li] = highlightSingleLineFromCxx(tabName, li, lines[li]);
    }
    tabLineHtmlCache[tabName] = cache;
    return { stats, dirtyStart: sp.firstDirtyLine, dirtyCount: dirtyEnd - sp.firstDirtyLine };
}

function syncProjectTabsFromRam(tabsOverride = null) {
    const src = (tabsOverride && typeof tabsOverride === 'object')
        ? tabsOverride
        : ((state.ram && state.ram.tabs) || {});
    if (!state.ram) state.ram = { tabs: {}, lyricsTxt: '', isDirty: false, isLyricsDirty: false };
    if (!state.ram.tabs) state.ram.tabs = { config: '', timeline: '', style: '', js: '', shader: '' };
    for (const tab of WEB_TAB_LIST) {
        const text = typeof src[tab] === 'string' ? src[tab] : (state.ram.tabs[tab] || '');
        tabTextBuffers[tab] = text;
        state.ram.tabs[tab] = text;
        tabHasError[tab] = false;
        tabDiagMsg[tab] = '';
        tabFoldedStarts[tab].clear();
        cxxTabHydrated[tab] = false;
    }
    state.config = parseConfigAttrsFromHtml(tabTextBuffers.config);
    hydrateAllTabsIntoCxx();
    if (UI.jsonEditor) {
        UI.jsonEditor.value = tabTextBuffers[currentCodeTab] || '';
        UI.jsonEditor.classList.toggle('error', Boolean(tabHasError[currentCodeTab]));
    }
}
window.syncProjectTabsFromRam = syncProjectTabsFromRam;

if (window.WasmBridge && typeof window.WasmBridge.whenReady === 'function') {
    window.WasmBridge.whenReady().then(() => {
        if (hydrateAllTabsIntoCxx() && typeof window.renderHighlightedJson === 'function') {
            window.renderHighlightedJson();
        }
    }).catch((err) => {
        console.warn('[Editor] WasmBridge IDE hydration warning:', err);
    });
}

function getProjectTabText(tab) {
    const key = WEB_TAB_LIST.includes(tab) ? tab : 'timeline';
    return tabTextBuffers[key] || '';
}
window.getProjectTabText = getProjectTabText;

function switchCodeTab(tabName) {
    if (!WEB_TAB_LIST.includes(tabName)) return;
    if (UI.jsonEditor && currentCodeTab) {
        tabTextBuffers[currentCodeTab] = UI.jsonEditor.value;
    }
    currentCodeTab = tabName;
    if (state) state.activeEditorTab = tabName;
    document.querySelectorAll('.editor-tab-btn').forEach(btn => {
        const t = btn.getAttribute('data-code-tab');
        const isActive = t === currentCodeTab;
        btn.classList.toggle('active', isActive);
        btn.setAttribute('aria-selected', isActive ? 'true' : 'false');
    });
    if (UI.jsonEditor) {
        UI.jsonEditor.value = tabTextBuffers[currentCodeTab] || '';
        UI.jsonEditor.classList.toggle('error', Boolean(tabHasError[currentCodeTab]));
    }
    const searchInput = UI.jsonSearchInput || document.getElementById('json-search-input');
    if (searchInput && searchInput.value) {
        searchKeyword(searchInput.value, 0, false);
    }
}
window.setCodeEditorTab = switchCodeTab;

function initCodeTabs() {
    document.querySelectorAll('.editor-tab-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            e.preventDefault();
            const tabName = btn.getAttribute('data-code-tab');
            switchCodeTab(tabName);
        });
    });
    // Wire EXPORT .STK & OPEN .STK buttons
    const exportStkBtn = document.getElementById('export-stk-btn');
    if (exportStkBtn && !exportStkBtn._wired) {
        exportStkBtn._wired = true;
        exportStkBtn.addEventListener('click', () => {
            if (UI.jsonEditor && currentCodeTab) {
                tabTextBuffers[currentCodeTab] = UI.jsonEditor.value;
                state.ram.tabs[currentCodeTab] = tabTextBuffers[currentCodeTab];
            }
            const stkBytes = getProjectSourceBytes(tabTextBuffers);
            const blob = new Blob([stkBytes], { type: 'application/octet-stream' });
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `${(state.sessionProjectName || 'project').replace(/[\\/:*?"<>|]+/g, '_')}.stk`;
            document.body.appendChild(a);
            a.click();
            a.remove();
            setTimeout(() => URL.revokeObjectURL(url), 1000);
        });
    }
    const openStkBtn = document.getElementById('open-stk-btn');
    const openStkInput = document.getElementById('open-stk-input');
    if (openStkBtn && openStkInput && !openStkBtn._wired) {
        openStkBtn._wired = true;
        openStkBtn.addEventListener('click', () => {
            openStkInput.value = '';
            openStkInput.click();
        });
        openStkInput.addEventListener('change', (e) => {
            const f = e.target.files && e.target.files[0];
            if (f && typeof window.loadProjectFromStkFile === 'function') {
                window.loadProjectFromStkFile(f);
            }
        });
    }
}
if (document.readyState === 'loading') {
    window.addEventListener('DOMContentLoaded', initCodeTabs);
} else {
    initCodeTabs();
}

let engineCommitTimeout = null;
let sessionSnapshotTimeout = null;

function queueSessionSnapshotSave() {
    clearTimeout(sessionSnapshotTimeout);
    sessionSnapshotTimeout = setTimeout(() => {
        if (typeof persistSessionProject === 'function') {
            persistSessionProject(state.sessionProjectName, state.ram.tabs, state.ram.lyricsTxt);
        }
    }, 400);
}

function scheduleEngineSync(delayMs = 45) {
    clearTimeout(engineCommitTimeout);
    engineCommitTimeout = setTimeout(async () => {
        try {
            // Do not commit while active tab has a live C++ syntax error
            const anyErrTab = WEB_TAB_LIST.find(t => tabHasError[t]);
            if (anyErrTab) {
                if (UI.statusText && tabDiagMsg[anyErrTab]) {
                    UI.statusText.textContent = tabDiagMsg[anyErrTab];
                }
                return;
            }
            state.config = parseConfigAttrsFromHtml(tabTextBuffers.config);
            const curRatio = state.config.aspectRatio || 'original';
            if (typeof window.updateAspectRatioBtn === 'function') {
                window.updateAspectRatioBtn(curRatio);
            }
            const ratioPanel = document.getElementById('aspect-ratio-panel');
            if (ratioPanel) {
                ratioPanel.querySelectorAll('.ratio-option').forEach(o => {
                    o.classList.toggle('active', o.dataset.ratio === curRatio);
                });
            }
            if (typeof buildRenderConfig === 'function') {
                await buildRenderConfig(state.config);
            }
            if (typeof window.restoreViewportFromConfig === 'function') {
                window.restoreViewportFromConfig();
            } else if (typeof initViewportSize === 'function') {
                initViewportSize();
            }
            const stkBytes = getProjectSourceBytes(tabTextBuffers);
            state.ram.stkBytes = stkBytes;
            const moveResult = TimelineEngine.applyProjectMove(stkBytes, {
                fromIdeTabs: Boolean(window.WasmBridge && window.WasmBridge.isReady() && cxxTabHydrated[currentCodeTab]),
                timelineHtml: tabTextBuffers.timeline
            });
            state.timeline = moveResult.timeline;
            const compileErr = (moveResult && moveResult.compileError)
                || (window.WasmBridge && window.WasmBridge.manager && window.WasmBridge.manager.getCompileError
                    ? window.WasmBridge.manager.getCompileError()
                    : '');
            if (UI.jsonEditor) {
                UI.jsonEditor.classList.toggle('error', Boolean(compileErr));
            }
            if (UI.statusText) {
                UI.statusText.textContent = compileErr || state.sessionProjectName || '';
            }
            updateFrame(getAccurateTimeMs());
            if (typeof initVirtualPlayerUI === 'function') initVirtualPlayerUI();
            if (state.projectContext && state.projectContext.baseUrl && typeof window.registerProjectBaseUrlAssets === 'function') {
                window.registerProjectBaseUrlAssets(state.timeline, state.projectContext.baseUrl);
            }
            TimelineEngine.preloadAssets(state.dirHandle || null).then(() => {
                refreshTimelineWaveform();
                if (!state.isPlaying) updateFrame(getAccurateTimeMs());
            }).catch((err) => {
                console.warn('[Editor] Asset preload warning:', err);
            });
        } catch (e) {
            console.error('[Editor Commit / Sync Error]', e);
            if (UI.statusText) UI.statusText.textContent = e && e.message ? e.message : String(e);
        }
    }, delayMs);
}

// Programmatic tab setter (used by all UI drawers: media, effects, fonts, viewport, AI lyrics, wiki)
function setProjectTabText(tabName, nextText, options = {}) {
    if (!WEB_TAB_LIST.includes(tabName)) return;
    const str = String(nextText || '');
    tabTextBuffers[tabName] = str;
    if (!state.ram.tabs) state.ram.tabs = { config: '', timeline: '', style: '', js: '', shader: '' };
    state.ram.tabs[tabName] = str;
    state.ram.isDirty = true;
    syncTabDeltaToCxx(tabName, str);
    if (tabName === 'config') {
        state.config = parseConfigAttrsFromHtml(str);
    }
    queueSessionSnapshotSave();
    if (currentCodeTab === tabName && UI.jsonEditor) {
        UI.jsonEditor.value = str;
        UI.jsonEditor.classList.toggle('error', Boolean(tabHasError[tabName]));
        UI.jsonEditor.classList.add('flash-ok');
        setTimeout(() => UI.jsonEditor.classList.remove('flash-ok'), 450);
        if (options.highlightSnippet) {
            setTimeout(() => {
                const idx = str.lastIndexOf(options.highlightSnippet);
                if (idx !== -1 && typeof window.jumpToJsonMatch === 'function') {
                    window.jumpToJsonMatch(idx, idx + options.highlightSnippet.length, Boolean(options.focusEditor));
                }
            }, 50);
        }
    }
    if (options.syncEngine !== false) {
        scheduleEngineSync(options.debounceMs !== undefined ? options.debounceMs : 20);
    }
}
window.setProjectTabText = setProjectTabText;

// Insert a canonical HTML element snippet before `</timeline>` inside `timeline.html`
function appendToTimelineHtml(snippetHtml, options = {}) {
    const cur = getProjectTabText('timeline');
    const cleanSnippet = String(snippetHtml || '').trim();
    if (!cleanSnippet) return;
    let next;
    const closeIdx = cur.search(/<\/timeline\s*>/i);
    if (closeIdx !== -1) {
        const before = cur.slice(0, closeIdx).replace(/\s*$/, '');
        const after = cur.slice(closeIdx);
        next = `${before}\n  ${cleanSnippet}\n${after}`;
    } else if (cur.trim()) {
        next = `<timeline>\n${cur.trim()}\n  ${cleanSnippet}\n</timeline>\n`;
    } else {
        next = `<timeline>\n  ${cleanSnippet}\n</timeline>\n`;
    }
    setProjectTabText('timeline', next, options);
}
window.appendToTimelineHtml = appendToTimelineHtml;

// Update/add/remove an attribute on `<config ...>` inside `config.html`
function upsertConfigAttr(attrName, value, options = {}) {
    const k = String(attrName || '').trim();
    if (!k) return;
    let cur = getProjectTabText('config').trim();
    if (!/<config\b/i.test(cur)) {
        cur = '<config aspect-ratio="original"></config>\n';
    }
    const attrRx = new RegExp(`\\s+${k.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\s*=\\s*(?:"[^"]*"|'[^']*'|[^\\s"'>]+)`, 'i');
    const escVal = (value === null || value === undefined) ? '' : String(value).replace(/"/g, '&quot;');
    const next = cur.replace(/<config\b([^>]*)>/i, (full, inner) => {
        let attrs = (inner || '').replace(attrRx, '');
        const selfClosing = /\/\s*$/.test(attrs);
        if (selfClosing) attrs = attrs.replace(/\/\s*$/, '').trimEnd();
        if (value !== null && value !== undefined && value !== '') {
            attrs = `${attrs.trimEnd()} ${k}="${escVal}"`;
        }
        return selfClosing ? `<config${attrs} />` : `<config${attrs}>`;
    });
    setProjectTabText('config', next.endsWith('\n') ? next : `${next}\n`, options);
}
window.upsertConfigAttr = upsertConfigAttr;

// Upsert CSS declarations inside a rule selector in `style.css`
function upsertCssRule(selector, declsObj, options = {}) {
    const sel = String(selector || '').trim();
    if (!sel || !declsObj || typeof declsObj !== 'object') return;
    let cur = getProjectTabText('style');
    const escSel = sel.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const blockRx = new RegExp(`(^|\\n)(\\s*${escSel}\\s*\\{)([^}]*)(\\})`, 'm');
    const applyDecls = (bodyStr) => {
        const lines = bodyStr.split(';').map(s => s.trim()).filter(Boolean);
        const map = new Map();
        for (const l of lines) {
            const ci = l.indexOf(':');
            if (ci > 0) map.set(l.slice(0, ci).trim().toLowerCase(), l.slice(ci + 1).trim());
        }
        for (const [pk, pv] of Object.entries(declsObj)) {
            const normK = pk.trim().toLowerCase();
            if (pv === null || pv === undefined || pv === '') map.delete(normK);
            else map.set(normK, String(pv));
        }
        const rendered = [];
        for (const [pk, pv] of map.entries()) rendered.push(`  ${pk}: ${pv};`);
        return `\n${rendered.join('\n')}\n`;
    };
    let next;
    if (blockRx.test(cur)) {
        next = cur.replace(blockRx, (_, lead, open, body, close) => `${lead}${open}${applyDecls(body)}${close}`);
    } else {
        const pad = cur.trim() ? `${cur.trimEnd()}\n\n` : '';
        next = `${pad}${sel} {${applyDecls('')}}\n`;
    }
    setProjectTabText('style', next, options);
}
window.upsertCssRule = upsertCssRule;

// Live O(Delta) input handler: pushes ONLY byte delta to C++ native/lang/edit.cpp!
UI.jsonEditor.addEventListener('input', () => {
    const searchInput = UI.jsonSearchInput || document.getElementById('json-search-input');
    const kw = searchInput ? searchInput.value.trim() : '';
    if (kw) {
        currentMatches = computeSearchMatches(kw);
        const curCursor = UI.jsonEditor.selectionStart || 0;
        let idx = currentMatches.findIndex(m => curCursor >= m.start && curCursor <= m.end);
        if (idx === -1) idx = currentMatches.findIndex(m => m.start >= curCursor);
        if (idx === -1 && currentMatches.length > 0) idx = 0;
        currentMatchIndex = idx;
        updateSearchCountUI(kw);
    } else {
        currentMatches = [];
        currentMatchIndex = -1;
        updateSearchCountUI('');
    }
    const currentText = UI.jsonEditor.value;
    tabTextBuffers[currentCodeTab] = currentText;
    if (!state.ram.tabs) state.ram.tabs = { config: '', timeline: '', style: '', js: '', shader: '' };
    state.ram.tabs[currentCodeTab] = currentText;
    state.ram.isDirty = true;

    const deltaInfo = syncTabDeltaToCxx(currentCodeTab, currentText);
    const hasErr = Boolean(tabHasError[currentCodeTab]);
    UI.jsonEditor.classList.toggle('error', hasErr);
    if (UI.statusText) {
        if (hasErr) {
            UI.statusText.textContent = tabDiagMsg[currentCodeTab];
        } else if (deltaInfo && deltaInfo.stats) {
            UI.statusText.textContent = `${state.sessionProjectName || WEB_TAB_FILES[currentCodeTab]} (O(Delta): ${deltaInfo.stats.linesRelexed}/${deltaInfo.stats.totalLines}L)`;
        }
    }
    if (currentCodeTab === 'config') {
        state.config = parseConfigAttrsFromHtml(currentText);
    }
    queueSessionSnapshotSave();
    if (!hasErr) {
        scheduleEngineSync(45);
    }
});

UI.jsonEditor.addEventListener('keydown', (e) => {
    if (e.key === 'Tab') {
        e.preventDefault();
        const start = UI.jsonEditor.selectionStart;
        const end = UI.jsonEditor.selectionEnd;
        if (typeof UI.jsonEditor.setRangeText === 'function') {
            UI.jsonEditor.setRangeText('  ', start, end, 'end');
        } else {
            UI.jsonEditor.value = UI.jsonEditor.value.substring(0, start) + '  ' + UI.jsonEditor.value.substring(end);
            UI.jsonEditor.selectionStart = UI.jsonEditor.selectionEnd = start + 2;
        }
        UI.jsonEditor.dispatchEvent(new Event('input'));
    }
});

// Direct File System Access API Save for all 5 Web-Native files
async function ensureWritableProjectHandles() {
    if (state.configFileHandle && state.timelineFileHandle && state.styleFileHandle &&
        state.jsFileHandle && state.shaderFileHandle && state.lyricsFileHandle) {
        return true;
    }
    if (!state.dirHandle) return false;
    try {
        if (typeof state.dirHandle.queryPermission === 'function') {
            let perm = await state.dirHandle.queryPermission({ mode: 'readwrite' });
            if (perm !== 'granted' && typeof state.dirHandle.requestPermission === 'function') {
                perm = await state.dirHandle.requestPermission({ mode: 'readwrite' });
            }
            if (perm !== 'granted') return false;
        }
        if (!state.configFileHandle)   state.configFileHandle   = await state.dirHandle.getFileHandle('config.html',   { create: true });
        if (!state.timelineFileHandle) state.timelineFileHandle = await state.dirHandle.getFileHandle('timeline.html', { create: true });
        if (!state.styleFileHandle)    state.styleFileHandle    = await state.dirHandle.getFileHandle('style.css',     { create: true });
        if (!state.jsFileHandle)       state.jsFileHandle       = await state.dirHandle.getFileHandle('main.js',       { create: true });
        if (!state.shaderFileHandle)   state.shaderFileHandle   = await state.dirHandle.getFileHandle('shader.glsl',   { create: true });
        if (!state.lyricsFileHandle)   state.lyricsFileHandle   = await state.dirHandle.getFileHandle('lyrics.txt',    { create: true });
        return true;
    } catch (e) {
        console.warn('[Editor] Không thể cấp quyền ghi thư mục:', e);
        return false;
    }
}

const saveProjectDirectly = async (showNotification = true) => {
    if (window.ReloadShield) window.ReloadShield.lockSave(8000);
    try {
        if (UI.jsonEditor && currentCodeTab) {
            tabTextBuffers[currentCodeTab] = UI.jsonEditor.value;
            state.ram.tabs[currentCodeTab] = tabTextBuffers[currentCodeTab];
        }
        state.ram.isDirty = false;
        await ensureWritableProjectHandles();
        const writes = [
            [state.configFileHandle,   tabTextBuffers.config],
            [state.timelineFileHandle, tabTextBuffers.timeline],
            [state.styleFileHandle,    tabTextBuffers.style],
            [state.jsFileHandle,       tabTextBuffers.js],
            [state.shaderFileHandle,   tabTextBuffers.shader]
        ];
        for (const [handle, content] of writes) {
            if (!handle) continue;
            const w = await handle.createWritable();
            await w.write(content || '');
            await w.close();
        }
        if (window.ReloadShield) window.ReloadShield.lockSave(8000);
        if (window.StockCutDiskBridge && typeof window.StockCutDiskBridge.saveProject === 'function') {
            const ctx = state.projectContext || {};
            const diskSaved = await window.StockCutDiskBridge.saveProject({
                name: state.sessionProjectName || ctx.name || 'Project',
                rootPath: ctx.rootPath || '',
                tabs: { ...tabTextBuffers },
                lyricsTxt: state.ram ? state.ram.lyricsTxt : undefined,
                playheadMs: typeof getAccurateTimeMs === 'function' ? getAccurateTimeMs() : 0
            });
            if (diskSaved && diskSaved.rootPath && state.projectContext) {
                state.projectContext.rootPath = diskSaved.rootPath;
            }
        }
        if (typeof persistSessionProject === 'function') {
            await persistSessionProject(state.sessionProjectName, state.ram.tabs, state.ram.lyricsTxt, { isDirty: false });
        }
        if (showNotification && UI.statusText) {
            const originalText = UI.statusText.innerText;
            UI.statusText.innerText = 'Đã lưu!';
            UI.statusText.classList.add('is-success');
            setTimeout(() => {
                UI.statusText.innerText = originalText;
                UI.statusText.classList.remove('is-success');
            }, 2000);
        }
    } catch (err) {
        console.error('[Editor] saveProjectDirectly error:', err);
        alert('Lỗi: ' + err.message);
    }
};
window.saveProjectDirectly = saveProjectDirectly;

const saveLyricsDirectly = async (showNotification = true) => {
    if (window.ReloadShield) window.ReloadShield.lockSave(8000);
    try {
        const lyricsEl = document.getElementById('ai-lyrics-text');
        const lyricsStr = lyricsEl ? lyricsEl.value : state.ram.lyricsTxt;
        state.ram.lyricsTxt = lyricsStr;
        state.ram.isLyricsDirty = false;
        await ensureWritableProjectHandles();
        if (state.lyricsFileHandle) {
            const writable = await state.lyricsFileHandle.createWritable();
            await writable.write(lyricsStr);
            await writable.close();
            if (window.ReloadShield) window.ReloadShield.lockSave(8000);
        }
        if (window.StockCutDiskBridge && typeof window.StockCutDiskBridge.saveProject === 'function') {
            const ctx = state.projectContext || {};
            await window.StockCutDiskBridge.saveProject({
                name: state.sessionProjectName || ctx.name || 'Project',
                rootPath: ctx.rootPath || '',
                lyricsTxt: lyricsStr,
                playheadMs: typeof getAccurateTimeMs === 'function' ? getAccurateTimeMs() : 0
            });
        }
        if (typeof persistSessionProject === 'function') {
            await persistSessionProject(state.sessionProjectName, state.ram.tabs, state.ram.lyricsTxt, { isLyricsDirty: false });
        }
        if (showNotification && UI.statusText) {
            const originalText = UI.statusText.innerText;
            UI.statusText.innerText = 'Đã lưu thay đổi vào lyrics.txt';
            UI.statusText.classList.add('is-success');
            setTimeout(() => {
                UI.statusText.innerText = originalText;
                UI.statusText.classList.remove('is-success');
            }, 2000);
        }
    } catch (err) {
        console.error('Không thể lưu lyrics.txt:', err);
    }
};
window.saveLyricsDirectly = saveLyricsDirectly;

const setupLyricsEditorEvents = () => {
    const lyricsEl = document.getElementById('ai-lyrics-text');
    if (!lyricsEl || lyricsEl._hasRamListener) return;
    lyricsEl._hasRamListener = true;
    lyricsEl.addEventListener('input', () => {
        state.ram.lyricsTxt = lyricsEl.value;
        state.ram.isLyricsDirty = true;
        queueSessionSnapshotSave();
    });
    lyricsEl.addEventListener('wheel', (e) => {
        if (!e.deltaY) return;
        e.preventDefault();
        let delta = e.deltaY;
        if (e.deltaMode === 1) delta *= 20;
        else if (e.deltaMode === 2) delta *= 200;
        lyricsEl.scrollTop += delta * 0.35;
    }, { passive: false });
};
if (document.readyState === 'loading') {
    window.addEventListener('DOMContentLoaded', setupLyricsEditorEvents);
} else {
    setupLyricsEditorEvents();
}

window.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && (e.key === 's' || e.key === 'S')) {
        e.preventDefault();
        const active = document.activeElement;
        const lyricsEl = document.getElementById('ai-lyrics-text');
        if (active && active === lyricsEl) {
            saveLyricsDirectly(true);
        } else if (active && active === UI.jsonEditor) {
            saveProjectDirectly(true);
        } else {
            saveProjectDirectly(true);
            if (state.lyricsFileHandle || (state.ram && state.ram.isLyricsDirty)) saveLyricsDirectly(false);
        }
    }
});

// ============================================================================
// SEARCH & JUMP (ZERO FOCUS STEAL)
// ============================================================================
let currentMatches = [];
let currentMatchIndex = -1;
function computeSearchMatches(keyword) {
    const editor = UI.jsonEditor;
    if (!editor) return [];
    const text = editor.value || '';
    const lowerText = text.toLowerCase();
    const lowerKeyword = (keyword || '').toLowerCase().trim();
    const matches = [];
    if (lowerKeyword) {
        let pos = 0;
        while ((pos = lowerText.indexOf(lowerKeyword, pos)) !== -1) {
            matches.push({ start: pos, end: pos + lowerKeyword.length });
            pos += lowerKeyword.length;
        }
    }
    return matches;
}
function updateSearchCountUI(keyword) {
    const countEl = UI.jsonSearchCount || document.getElementById('json-search-count');
    if (!countEl) return;
    const lowerKeyword = (keyword || '').toLowerCase().trim();
    if (!lowerKeyword || currentMatches.length === 0) {
        countEl.textContent = lowerKeyword ? '0/0' : '';
    } else {
        countEl.textContent = `${currentMatchIndex + 1}/${currentMatches.length}`;
    }
}
function jumpToMatch(startIdx, endIdx, shouldFocus = false) {
    const editor = UI.jsonEditor;
    if (!editor) return;
    if (window.__jsonIdeController && typeof window.__jsonIdeController.revealAndSelectLogicalRange === 'function') {
        window.__jsonIdeController.revealAndSelectLogicalRange(startIdx, endIdx, shouldFocus);
        return;
    }
    if (shouldFocus) editor.focus();
    editor.setSelectionRange(startIdx, endIdx);
    const lineCount = editor.value.substring(0, startIdx).split('\n').length;
    const computedLineHeight = parseFloat(window.getComputedStyle(editor).lineHeight) || 20;
    const visibleLines = Math.floor(editor.clientHeight / computedLineHeight) || 15;
    editor.scrollTop = Math.max(0, lineCount - Math.floor(visibleLines / 2)) * computedLineHeight;
}
window.jumpToJsonMatch = jumpToMatch;

function searchKeyword(keyword, direction = 0, shouldFocus = false) {
    const editor = UI.jsonEditor;
    if (!editor) return;
    const lowerKeyword = (keyword || '').toLowerCase().trim();
    currentMatches = computeSearchMatches(lowerKeyword);
    if (currentMatches.length === 0) {
        currentMatchIndex = -1;
        updateSearchCountUI(lowerKeyword);
        if (typeof window.renderHighlightedJson === 'function') window.renderHighlightedJson();
        return;
    }
    if (direction === 0) {
        let curCursor = editor.selectionStart || 0;
        if (window.__jsonIdeController && typeof window.__jsonIdeController.viewOffsetToLogicalOffset === 'function') {
            curCursor = window.__jsonIdeController.viewOffsetToLogicalOffset(curCursor);
        }
        let idx = currentMatches.findIndex(m => m.start >= curCursor);
        if (idx === -1) idx = 0;
        currentMatchIndex = idx;
    } else if (direction > 0) {
        currentMatchIndex = (currentMatchIndex + 1) % currentMatches.length;
    } else {
        currentMatchIndex = (currentMatchIndex - 1 + currentMatches.length) % currentMatches.length;
    }
    updateSearchCountUI(lowerKeyword);
    if (typeof window.renderHighlightedJson === 'function') window.renderHighlightedJson();
    const m = currentMatches[currentMatchIndex];
    if (m) jumpToMatch(m.start, m.end, shouldFocus);
}
window.searchKeyword = searchKeyword;

const searchInput = UI.jsonSearchInput || document.getElementById('json-search-input');
const prevBtn = UI.jsonSearchPrevBtn || document.getElementById('json-search-prev-btn');
const nextBtn = UI.jsonSearchNextBtn || document.getElementById('json-search-next-btn');
if (searchInput) {
    searchInput.addEventListener('input', () => searchKeyword(searchInput.value, 0, false));
    searchInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
            e.preventDefault();
            searchKeyword(searchInput.value, e.shiftKey ? -1 : 1, false);
        } else if (e.key === 'Escape') {
            searchInput.value = '';
            searchKeyword('', 0, false);
            UI.jsonEditor.focus();
        }
    });
}
if (prevBtn) prevBtn.addEventListener('click', () => searchKeyword(searchInput ? searchInput.value : '', -1, false));
if (nextBtn) nextBtn.addEventListener('click', () => searchKeyword(searchInput ? searchInput.value : '', 1, false));
window.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && (e.key === 'f' || e.key === 'F')) {
        e.preventDefault();
        if (searchInput) { searchInput.focus(); searchInput.select(); }
    }
});

// ============================================================================
// IDE 3-COLUMN CODE VIEWPORT (Line Numbers + Code Folding + C++ O(Delta) Backdrop + Minimap)
// ============================================================================
(() => {
    const editor = (window.UI && UI.jsonEditor) || document.getElementById('json-editor');
    if (!editor || editor._hasHighlighter) return;
    editor._hasHighlighter = true;
    editor.wrap = 'off';

    let wrapper = editor.closest('.json-hl-wrapper');
    let codeCol = wrapper ? wrapper.querySelector('.json-code-col') : null;
    let backdrop = wrapper ? wrapper.querySelector('.json-hl-backdrop') : null;
    let linesCol = wrapper ? wrapper.querySelector('.json-gutter-lines') : null;
    let linesTrack = wrapper ? wrapper.querySelector('#json-gutter-lines-track') : null;
    let foldsCol = wrapper ? wrapper.querySelector('.json-gutter-folds') : null;
    let foldsTrack = wrapper ? wrapper.querySelector('#json-gutter-folds-track') : null;

    if (!wrapper) {
        wrapper = document.createElement('div');
        wrapper.className = 'json-hl-wrapper';
        wrapper.id = 'json-hl-wrapper';
        editor.parentNode.insertBefore(wrapper, editor);
    }
    if (!linesCol) {
        linesCol = document.createElement('div');
        linesCol.className = 'json-gutter-lines';
        linesCol.id = 'json-gutter-lines';
        linesCol.setAttribute('aria-hidden', 'true');
        linesTrack = document.createElement('div');
        linesTrack.className = 'json-gutter-track';
        linesTrack.id = 'json-gutter-lines-track';
        linesCol.appendChild(linesTrack);
        wrapper.prepend(linesCol);
    } else if (!linesTrack) {
        linesTrack = document.createElement('div');
        linesTrack.className = 'json-gutter-track';
        linesTrack.id = 'json-gutter-lines-track';
        linesCol.appendChild(linesTrack);
    }
    if (!foldsCol) {
        foldsCol = document.createElement('div');
        foldsCol.className = 'json-gutter-folds';
        foldsCol.id = 'json-gutter-folds';
        foldsTrack = document.createElement('div');
        foldsTrack.className = 'json-gutter-track';
        foldsTrack.id = 'json-gutter-folds-track';
        foldsCol.appendChild(foldsTrack);
        linesCol.after(foldsCol);
    } else if (!foldsTrack) {
        foldsTrack = document.createElement('div');
        foldsTrack.className = 'json-gutter-track';
        foldsTrack.id = 'json-gutter-folds-track';
        foldsCol.appendChild(foldsTrack);
    }
    if (!codeCol) {
        codeCol = document.createElement('div');
        codeCol.className = 'json-code-col';
        codeCol.id = 'json-code-col';
        foldsCol.after(codeCol);
    }
    let minimapCol = wrapper.querySelector('.json-minimap-col');
    if (!minimapCol) {
        minimapCol = document.createElement('div');
        minimapCol.className = 'json-minimap-col';
        minimapCol.id = 'json-minimap-col';
        minimapCol.setAttribute('aria-hidden', 'true');
        minimapCol.innerHTML = `
            <canvas class="json-minimap-canvas" id="json-minimap-canvas"></canvas>
            <div class="json-minimap-slider" id="json-minimap-slider"></div>
        `;
        codeCol.after(minimapCol);
    }
    const minimapCanvas = minimapCol.querySelector('.json-minimap-canvas');
    const minimapSlider = minimapCol.querySelector('.json-minimap-slider');
    const minimapCtx = minimapCanvas ? minimapCanvas.getContext('2d', { alpha: false }) : null;
    if (!backdrop) {
        backdrop = document.createElement('pre');
        backdrop.className = 'json-hl-backdrop';
        backdrop.setAttribute('aria-hidden', 'true');
    }
    if (backdrop.parentNode !== codeCol) codeCol.appendChild(backdrop);
    if (editor.parentNode !== codeCol) codeCol.appendChild(editor);
    editor.classList.add('json-hl-textarea');

    const valueDescriptor = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value');
    const getRawDomValue = () => (valueDescriptor && valueDescriptor.get ? valueDescriptor.get.call(editor) : '');
    const setRawDomValue = (v) => { if (valueDescriptor && valueDescriptor.set) valueDescriptor.set.call(editor, v); };

    let logicalText = getRawDomValue() || '';
    let logicalLines = logicalText.split('\n');
    let foldMap = new Map();
    let visibleRows = [];
    let lastProjectedViewText = logicalText;
    let activeVisibleLine = -1;

    function getActiveFoldedSet() {
        if (!tabFoldedStarts[currentCodeTab]) tabFoldedStarts[currentCodeTab] = new Set();
        return tabFoldedStarts[currentCodeTab];
    }

    // Multi-language fold range discovery ({...} for CSS/JS/GLSL + <tag>...</tag> for HTML)
    function computeFoldRanges(lines) {
        const map = new Map();
        const isHtmlTab = (currentCodeTab === 'config' || currentCodeTab === 'timeline');
        const stack = [];
        for (let lineIdx = 0; lineIdx < lines.length; lineIdx++) {
            const line = lines[lineIdx];
            if (isHtmlTab) {
                const openM = line.match(/<([a-zA-Z][\w-]*)(?:\s[^>]*)?>\s*$/);
                const closeM = line.match(/^\s*<\/([a-zA-Z][\w-]*)\s*>/);
                if (openM && !line.includes('/>') && !new RegExp(`</${openM[1]}\\s*>`, 'i').test(line)) {
                    stack.push({ line: lineIdx, key: openM[1].toLowerCase() });
                } else if (closeM) {
                    const ck = closeM[1].toLowerCase();
                    for (let s = stack.length - 1; s >= 0; s--) {
                        if (stack[s].key === ck) {
                            if (lineIdx - stack[s].line >= 2) map.set(stack[s].line, lineIdx);
                            stack.length = s;
                            break;
                        }
                    }
                }
                continue;
            }
            let inStr = '';
            let esc = false;
            for (let c = 0; c < line.length; c++) {
                const ch = line[c];
                if (inStr) {
                    if (esc) esc = false;
                    else if (ch === '\\') esc = true;
                    else if (ch === inStr) inStr = '';
                    continue;
                }
                if (ch === '"' || ch === "'" || ch === '`') inStr = ch;
                else if (ch === '/' && line[c + 1] === '/') break;
                else if (ch === '{' || ch === '[') stack.push({ line: lineIdx, key: ch });
                else if (ch === '}' || ch === ']') {
                    const expected = ch === '}' ? '{' : '[';
                    for (let s = stack.length - 1; s >= 0; s--) {
                        if (stack[s].key === expected) {
                            if (lineIdx - stack[s].line >= 2) map.set(stack[s].line, lineIdx);
                            stack.length = s;
                            break;
                        }
                    }
                }
            }
        }
        return map;
    }

    function buildProjection() {
        logicalLines = logicalText.split('\n');
        foldMap = computeFoldRanges(logicalLines);
        const foldedSet = getActiveFoldedSet();
        for (const startLine of Array.from(foldedSet)) {
            if (!foldMap.has(startLine)) foldedSet.delete(startLine);
        }
        const logicalStarts = new Array(logicalLines.length);
        let charAcc = 0;
        for (let i = 0; i < logicalLines.length; i++) {
            logicalStarts[i] = charAcc;
            charAcc += logicalLines[i].length + 1;
        }
        const rows = [];
        let viewCharAcc = 0;
        for (let i = 0; i < logicalLines.length; i++) {
            const isFoldable = foldMap.has(i);
            const isCollapsed = isFoldable && foldedSet.has(i);
            const foldEnd = isFoldable ? foldMap.get(i) : -1;
            const text = logicalLines[i];
            if (isCollapsed && foldEnd > i + 1) {
                rows.push({
                    logicalLine: i, text, isFoldable: true, isCollapsed: true,
                    hiddenLines: logicalLines.slice(i + 1, foldEnd), foldEnd,
                    logicalCharStart: logicalStarts[i], viewCharStart: viewCharAcc
                });
                viewCharAcc += text.length + 1;
                i = foldEnd - 1;
            } else {
                rows.push({
                    logicalLine: i, text, isFoldable, isCollapsed: false,
                    hiddenLines: null, foldEnd,
                    logicalCharStart: logicalStarts[i], viewCharStart: viewCharAcc
                });
                viewCharAcc += text.length + 1;
            }
        }
        visibleRows = rows;
        return rows.map(r => r.text).join('\n');
    }

    function reconcileViewEditToModel() {
        const raw = getRawDomValue();
        if (raw === lastProjectedViewText) return false;
        const foldedSet = getActiveFoldedSet();
        if (foldedSet.size === 0 || visibleRows.length === 0) {
            logicalText = raw;
            lastProjectedViewText = buildProjection();
            return true;
        }
        const oldVLines = visibleRows.map(r => r.text);
        const newVLines = raw.split('\n');
        let prefix = 0;
        const minLen = Math.min(oldVLines.length, newVLines.length);
        while (prefix < minLen && oldVLines[prefix] === newVLines[prefix]) prefix++;
        let suffix = 0;
        while (suffix < (minLen - prefix) && oldVLines[oldVLines.length - 1 - suffix] === newVLines[newVLines.length - 1 - suffix]) suffix++;
        const newLogicalLines = [];
        const nextFoldedSet = new Set();
        let needsDomReproject = false;
        for (let v = 0; v < prefix; v++) {
            const row = visibleRows[v];
            newLogicalLines.push(row.text);
            if (row.hiddenLines) {
                nextFoldedSet.add(newLogicalLines.length - 1);
                for (let k = 0; k < row.hiddenLines.length; k++) newLogicalLines.push(row.hiddenLines[k]);
            }
        }
        const oldMidEnd = oldVLines.length - suffix;
        const newMidEnd = newVLines.length - suffix;
        const preservedHidden = [];
        for (let v = prefix; v < oldMidEnd; v++) {
            if (visibleRows[v] && visibleRows[v].hiddenLines) {
                preservedHidden.push(...visibleRows[v].hiddenLines);
                needsDomReproject = true;
            }
        }
        for (let v = prefix; v < newMidEnd; v++) newLogicalLines.push(newVLines[v]);
        for (let k = 0; k < preservedHidden.length; k++) newLogicalLines.push(preservedHidden[k]);
        for (let v = oldVLines.length - suffix; v < oldVLines.length; v++) {
            const row = visibleRows[v];
            newLogicalLines.push(row.text);
            if (row.hiddenLines) {
                nextFoldedSet.add(newLogicalLines.length - 1);
                for (let k = 0; k < row.hiddenLines.length; k++) newLogicalLines.push(row.hiddenLines[k]);
            }
        }
        logicalText = newLogicalLines.join('\n');
        foldedSet.clear();
        for (const s of nextFoldedSet) foldedSet.add(s);
        const prevCaretStart = editor.selectionStart;
        const prevCaretEnd = editor.selectionEnd;
        const prevScrollTop = editor.scrollTop;
        const prevScrollLeft = editor.scrollLeft;
        const projected = buildProjection();
        if (needsDomReproject || projected !== raw) {
            setRawDomValue(projected);
            lastProjectedViewText = projected;
            editor.setSelectionRange(Math.min(prevCaretStart, projected.length), Math.min(prevCaretEnd, projected.length));
            editor.scrollTop = prevScrollTop;
            editor.scrollLeft = prevScrollLeft;
        } else {
            lastProjectedViewText = raw;
        }
        return true;
    }

    function computeActiveVisibleLine() {
        const pos = editor.selectionStart || 0;
        const n = visibleRows.length;
        if (n === 0) return 0;
        let lo = 0, hi = n - 1;
        while (lo < hi) {
            const mid = (lo + hi + 1) >> 1;
            if (visibleRows[mid].viewCharStart <= pos) lo = mid;
            else hi = mid - 1;
        }
        return lo;
    }
    function updateActiveLineHighlight() {
        const nextActive = computeActiveVisibleLine();
        if (nextActive === activeVisibleLine) return;
        const prevEl = linesTrack.children[activeVisibleLine];
        if (prevEl) prevEl.classList.remove('is-active');
        const nextEl = linesTrack.children[nextActive];
        if (nextEl) nextEl.classList.add('is-active');
        activeVisibleLine = nextActive;
    }
    let activeLineRafId = 0;
    function scheduleActiveLineHighlight() {
        if (activeLineRafId) return;
        activeLineRafId = requestAnimationFrame(() => {
            activeLineRafId = 0;
            updateActiveLineHighlight();
        });
    }
    function syncScrollAll() {
        const st = editor.scrollTop;
        const sl = editor.scrollLeft;
        backdrop.style.transform = `translate(${-sl}px, ${-st}px)`;
        linesTrack.style.transform = `translateY(${-st}px)`;
        foldsTrack.style.transform = `translateY(${-st}px)`;
        requestMinimapRender();
    }

    function applySearchMarkToLine(lineText, logicalLineStart, kw) {
        const sliceEnd = logicalLineStart + lineText.length;
        let out = '';
        let pos = logicalLineStart;
        for (let i = 0; i < currentMatches.length; i++) {
            const m = currentMatches[i];
            if (m.end <= logicalLineStart) continue;
            if (m.start >= sliceEnd) break;
            const mStart = Math.max(pos, m.start);
            const mEnd = Math.min(sliceEnd, m.end);
            if (mStart > pos) out += escapeCodeHtml(logicalText.slice(pos, mStart));
            const isActive = (i === currentMatchIndex);
            out += `<mark class="json-match-hl${isActive ? ' active' : ''}">${escapeCodeHtml(logicalText.slice(mStart, mEnd))}</mark>`;
            pos = mEnd;
        }
        if (pos < sliceEnd) out += escapeCodeHtml(logicalText.slice(pos, sliceEnd));
        return out;
    }

    function renderHighlightedCode() {
        reconcileViewEditToModel();
        if (visibleRows.length === 0) {
            const projected = buildProjection();
            if (getRawDomValue() !== projected) setRawDomValue(projected);
            lastProjectedViewText = projected;
        }
        const sInput = UI.jsonSearchInput || document.getElementById('json-search-input');
        const kw = (sInput && sInput.value) ? sInput.value.toLowerCase().trim() : '';
        if (kw) {
            currentMatches = computeSearchMatches(kw);
        } else {
            currentMatches = [];
        }
        // Ensure per-line cache matches current logical line count (O(1) when synced via applyDelta!)
        let cache = tabLineHtmlCache[currentCodeTab];
        if (!cache || cache.length !== logicalLines.length) {
            cache = new Array(logicalLines.length);
            for (let i = 0; i < logicalLines.length; i++) {
                cache[i] = highlightSingleLineFromCxx(currentCodeTab, i, logicalLines[i]);
            }
            tabLineHtmlCache[currentCodeTab] = cache;
        }
        const curActive = computeActiveVisibleLine();
        activeVisibleLine = curActive;
        const codeHtmlParts = new Array(visibleRows.length);
        const linesHtmlParts = new Array(visibleRows.length);
        const foldsHtmlParts = new Array(visibleRows.length);
        for (let vIdx = 0; vIdx < visibleRows.length; vIdx++) {
            const row = visibleRows[vIdx];
            const activeCls = vIdx === curActive ? ' is-active' : '';
            linesHtmlParts[vIdx] = `<div class="json-ln-row${activeCls}" data-vline="${vIdx}">${row.logicalLine + 1}</div>`;
            if (row.isFoldable) {
                const collapsedCls = row.isCollapsed ? ' is-collapsed' : '';
                const label = row.isCollapsed ? 'Expand' : 'Collapse';
                foldsHtmlParts[vIdx] = `<div class="json-fold-row"><button type="button" class="json-fold-btn${collapsedCls}" data-line="${row.logicalLine}" title="${label}" aria-label="${label}"></button></div>`;
            } else {
                foldsHtmlParts[vIdx] = `<div class="json-fold-row"></div>`;
            }
            let lineHtml = (kw && currentMatches.length > 0 && row.text.toLowerCase().includes(kw))
                ? applySearchMarkToLine(row.text, row.logicalCharStart, kw)
                : (cache[row.logicalLine] !== undefined ? cache[row.logicalLine] : escapeCodeHtml(row.text));
            if (row.isCollapsed) lineHtml += `<span class="json-fold-ellipsis"> ...</span>`;
            codeHtmlParts[vIdx] = lineHtml;
        }
        linesTrack.innerHTML = linesHtmlParts.join('');
        foldsTrack.innerHTML = foldsHtmlParts.join('');
        backdrop.innerHTML = `${codeHtmlParts.join('\n')}\n`;
        syncScrollAll();
        requestMinimapRender();
    }
    window.renderHighlightedJson = renderHighlightedCode;

    function applyProjectionAndRender(preserveScroll = true) {
        const prevScrollTop = editor.scrollTop;
        const prevScrollLeft = editor.scrollLeft;
        const projected = buildProjection();
        setRawDomValue(projected);
        lastProjectedViewText = projected;
        renderHighlightedCode();
        if (preserveScroll) {
            editor.scrollTop = prevScrollTop;
            editor.scrollLeft = prevScrollLeft;
        }
        syncScrollAll();
    }

    // Minimap
    const MINIMAP_LINE_H = 2.0;
    const EDITOR_LINE_H = 20;
    const EDITOR_PAD_TOP = 15;
    function getMinimapGeometry(h) {
        const k = MINIMAP_LINE_H / EDITOR_LINE_H;
        const scrollH = Math.max(1, editor.scrollHeight);
        const clientH = Math.max(1, editor.clientHeight);
        const maxScroll = Math.max(1, scrollH - clientH);
        const ratio = Math.max(0, Math.min(1, editor.scrollTop / maxScroll));
        const contentH = scrollH * k;
        const visibleH = Math.min(contentH, h);
        const sliderH = Math.min(visibleH, Math.max(8, clientH * k));
        const sliderTravel = Math.max(0, visibleH - sliderH);
        const minimapScrollY = contentH > h ? ratio * (contentH - h) : 0;
        return { k, topPad: EDITOR_PAD_TOP * k, maxScroll, sliderH, sliderTravel, sliderVisualTop: ratio * sliderTravel, minimapScrollY };
    }
    let minimapRafId = null;
    function requestMinimapRender() {
        if (minimapRafId) cancelAnimationFrame(minimapRafId);
        minimapRafId = requestAnimationFrame(renderMinimap);
    }
    function renderMinimap() {
        minimapRafId = null;
        if (!minimapCanvas || !minimapCol || !minimapCtx) return;
        const rect = minimapCol.getBoundingClientRect();
        const w = rect.width, h = rect.height;
        if (w <= 0 || h <= 0) return;
        const dpr = window.devicePixelRatio || 1;
        const targetW = Math.round(w * dpr), targetH = Math.round(h * dpr);
        if (minimapCanvas.width !== targetW || minimapCanvas.height !== targetH) {
            minimapCanvas.width = targetW;
            minimapCanvas.height = targetH;
        }
        minimapCtx.save();
        minimapCtx.scale(dpr, dpr);
        minimapCtx.fillStyle = getComputedStyle(wrapper).backgroundColor || '#141418';
        minimapCtx.fillRect(0, 0, w, h);
        const numRows = visibleRows.length;
        if (numRows === 0) {
            minimapCtx.restore();
            if (minimapSlider) minimapSlider.style.display = 'none';
            return;
        }
        const geo = getMinimapGeometry(h);
        if (editor.scrollHeight <= editor.clientHeight) {
            minimapSlider.style.display = 'none';
        } else {
            minimapSlider.style.display = 'block';
            minimapSlider.style.height = `${geo.sliderH}px`;
            minimapSlider.style.top = `${geo.sliderVisualTop}px`;
        }
        const startLineIdx = Math.max(0, Math.floor((geo.minimapScrollY - geo.topPad) / MINIMAP_LINE_H));
        const endLineIdx = Math.min(numRows, Math.ceil((geo.minimapScrollY + h) / MINIMAP_LINE_H) + 1);
        for (let i = startLineIdx; i < endLineIdx; i++) {
            const text = visibleRows[i].text;
            const y = (geo.topPad + i * MINIMAP_LINE_H) - geo.minimapScrollY;
            if (y + MINIMAP_LINE_H < 0 || y > h) continue;
            let indent = 0;
            while (indent < text.length && (text.charCodeAt(indent) === 32 || text.charCodeAt(indent) === 9)) {
                indent += (text.charCodeAt(indent) === 9 ? 4 : 1);
            }
            const trimmed = text.trim();
            if (!trimmed) continue;
            const x = 4 + Math.min(indent, 24);
            const barW = Math.max(2, Math.min(w - x - 4, trimmed.length));
            minimapCtx.fillStyle = trimmed.startsWith('<!--') || trimmed.startsWith('//') || trimmed.startsWith('/*')
                ? '#545464'
                : (trimmed.startsWith('<') ? '#7ee787' : '#9ca3af');
            minimapCtx.fillRect(x, y, barW, 1.4);
        }
        if (currentMatches && currentMatches.length > 0) {
            minimapCtx.fillStyle = '#f2cc60';
            for (let m = 0; m < currentMatches.length; m++) {
                const mPos = currentMatches[m].start;
                let rIdx = 0;
                for (let r = 0; r < numRows; r++) {
                    if (visibleRows[r].logicalCharStart <= mPos) rIdx = r;
                    else break;
                }
                const my = (geo.topPad + rIdx * MINIMAP_LINE_H) - geo.minimapScrollY;
                if (my >= 0 && my <= h) minimapCtx.fillRect(w - 5, my, 4, Math.max(2, MINIMAP_LINE_H));
            }
        }
        minimapCtx.restore();
    }

    let isDraggingMinimap = false, dragStartY = 0, dragStartScrollTop = 0;
    minimapCol.addEventListener('mousedown', (e) => {
        const rect = minimapCol.getBoundingClientRect();
        if (e.target !== minimapSlider) {
            const geo = getMinimapGeometry(rect.height);
            const editorY = (e.clientY - rect.top + geo.minimapScrollY) / geo.k;
            editor.scrollTop = Math.max(0, Math.min(geo.maxScroll, editorY - editor.clientHeight / 2));
        }
        isDraggingMinimap = true;
        dragStartY = e.clientY;
        dragStartScrollTop = editor.scrollTop;
        minimapCol.classList.add('is-dragging');
        if (minimapSlider) minimapSlider.classList.add('is-dragging');
        e.preventDefault();
    });
    window.addEventListener('mousemove', (e) => {
        if (!isDraggingMinimap || !minimapCol) return;
        const geo = getMinimapGeometry(minimapCol.getBoundingClientRect().height);
        if (geo.sliderTravel <= 0) return;
        editor.scrollTop = Math.max(0, Math.min(geo.maxScroll, dragStartScrollTop + ((e.clientY - dragStartY) / geo.sliderTravel) * geo.maxScroll));
    });
    window.addEventListener('mouseup', () => {
        if (isDraggingMinimap) {
            isDraggingMinimap = false;
            minimapCol.classList.remove('is-dragging');
            if (minimapSlider) minimapSlider.classList.remove('is-dragging');
        }
    });
    minimapCol.addEventListener('wheel', (e) => { editor.scrollTop += e.deltaY; e.preventDefault(); }, { passive: false });
    window.addEventListener('resize', requestMinimapRender);

    function toggleFold(logicalLine) {
        reconcileViewEditToModel();
        const foldedSet = getActiveFoldedSet();
        if (!foldMap.has(logicalLine)) return;
        if (foldedSet.has(logicalLine)) foldedSet.delete(logicalLine);
        else foldedSet.add(logicalLine);
        applyProjectionAndRender(true);
    }
    function viewOffsetToLogicalOffset(viewOffset) {
        for (let i = 0; i < visibleRows.length; i++) {
            const row = visibleRows[i];
            if (viewOffset <= row.viewCharStart + row.text.length || i === visibleRows.length - 1) {
                return row.logicalCharStart + Math.max(0, Math.min(row.text.length, viewOffset - row.viewCharStart));
            }
        }
        return viewOffset;
    }
    function revealAndSelectLogicalRange(startIdx, endIdx, shouldFocus = false) {
        reconcileViewEditToModel();
        let targetLogicalLine = 0, acc = 0;
        for (let i = 0; i < logicalLines.length; i++) {
            const nextAcc = acc + logicalLines[i].length + 1;
            if (startIdx < nextAcc || i === logicalLines.length - 1) { targetLogicalLine = i; break; }
            acc = nextAcc;
        }
        const foldedSet = getActiveFoldedSet();
        let didUnfold = false;
        for (const s of Array.from(foldedSet)) {
            const e = foldMap.get(s);
            if (e !== undefined && s < targetLogicalLine && targetLogicalLine < e) { foldedSet.delete(s); didUnfold = true; }
        }
        if (didUnfold) applyProjectionAndRender(false);
        let vStart = 0, vEnd = 0, targetVLine = 0;
        for (let i = 0; i < visibleRows.length; i++) {
            const row = visibleRows[i];
            const logEnd = row.logicalCharStart + row.text.length;
            if (startIdx >= row.logicalCharStart && startIdx <= logEnd) { vStart = row.viewCharStart + (startIdx - row.logicalCharStart); targetVLine = i; }
            if (endIdx >= row.logicalCharStart && endIdx <= logEnd) { vEnd = row.viewCharStart + (endIdx - row.logicalCharStart); break; }
        }
        if (vEnd < vStart) vEnd = vStart + Math.max(0, endIdx - startIdx);
        if (shouldFocus) editor.focus();
        editor.setSelectionRange(vStart, vEnd);
        const lh = parseFloat(window.getComputedStyle(editor).lineHeight) || 20;
        const visCount = Math.floor(editor.clientHeight / lh) || 15;
        editor.scrollTop = Math.max(0, targetVLine - Math.floor(visCount / 2)) * lh;
        syncScrollAll();
        updateActiveLineHighlight();
    }

    window.__jsonIdeController = {
        toggleFold,
        revealAndSelectLogicalRange,
        viewOffsetToLogicalOffset,
        getVisibleRowCount: () => visibleRows.length,
        getFoldMapSize: () => foldMap.size,
        getFoldedCount: () => getActiveFoldedSet().size,
        getLastDeltaStats: () => lastDeltaStats
    };

    foldsCol.addEventListener('mousedown', (e) => { if (e.target.closest('.json-fold-btn')) e.preventDefault(); });
    foldsCol.addEventListener('click', (e) => {
        const btn = e.target.closest('.json-fold-btn');
        if (!btn) return;
        const lineNum = parseInt(btn.getAttribute('data-line'), 10);
        if (!Number.isNaN(lineNum)) toggleFold(lineNum);
    });
    linesCol.addEventListener('click', (e) => {
        const rowEl = e.target.closest('.json-ln-row');
        if (!rowEl) return;
        const vIdx = parseInt(rowEl.getAttribute('data-vline'), 10);
        if (Number.isNaN(vIdx) || !visibleRows[vIdx]) return;
        const row = visibleRows[vIdx];
        editor.focus();
        editor.setSelectionRange(row.viewCharStart, row.viewCharStart + row.text.length);
        updateActiveLineHighlight();
    });
    const forwardGutterWheel = (e) => {
        if (!e.deltaY) return;
        e.preventDefault();
        let delta = e.deltaY;
        if (e.deltaMode === 1) delta *= 20;
        else if (e.deltaMode === 2) delta *= 200;
        editor.scrollTop += delta;
        syncScrollAll();
    };
    linesCol.addEventListener('wheel', forwardGutterWheel, { passive: false });
    foldsCol.addEventListener('wheel', forwardGutterWheel, { passive: false });

    editor.addEventListener('input', () => { reconcileViewEditToModel(); }, true);
    editor.addEventListener('input', renderHighlightedCode);
    editor.addEventListener('scroll', syncScrollAll, { passive: true });
    editor.addEventListener('mousedown', scheduleActiveLineHighlight);
    editor.addEventListener('keydown', scheduleActiveLineHighlight);
    editor.addEventListener('keyup', scheduleActiveLineHighlight);
    editor.addEventListener('mouseup', scheduleActiveLineHighlight);
    editor.addEventListener('focus', scheduleActiveLineHighlight);
    editor.addEventListener('selectionchange', scheduleActiveLineHighlight);
    document.addEventListener('selectionchange', () => {
        if (document.activeElement === editor) scheduleActiveLineHighlight();
    });

    if (valueDescriptor && valueDescriptor.get && valueDescriptor.set) {
        Object.defineProperty(editor, 'value', {
            configurable: true,
            get() {
                reconcileViewEditToModel();
                return logicalText;
            },
            set(value) {
                logicalText = (value === null || value === undefined) ? '' : String(value);
                const projected = buildProjection();
                setRawDomValue(projected);
                lastProjectedViewText = projected;
                renderHighlightedCode();
            }
        });
    }
    applyProjectionAndRender(false);
})();
