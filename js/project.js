// ============================================================================
// PROJECT & SESSION MANAGER (WEB-NATIVE 5-TAB HTML/CSS/JS/GLSL + .STK ARCHIVE)
//   ZERO legacy JSON project parsing!
//   Tabs: config.html | timeline.html | style.css | main.js | shader.glsl (+ lyrics.txt)
// ============================================================================
const DEFAULT_CONFIG_HTML = '<config aspect-ratio="original"></config>\n';
const DEFAULT_TIMELINE_HTML = '<timeline>\n</timeline>\n';

function normalizeTabsObj(raw) {
    const src = (raw && typeof raw === 'object') ? raw : {};
    return {
        config:   typeof src.config   === 'string' ? src.config   : '',
        timeline: typeof src.timeline === 'string' ? src.timeline : '',
        style:    typeof src.style    === 'string' ? src.style    : '',
        js:       typeof src.js       === 'string' ? src.js       : '',
        shader:   typeof src.shader   === 'string' ? src.shader   : ''
    };
}

function hasAnyTabContent(tabs) {
    if (!tabs || typeof tabs !== 'object') return false;
    return Boolean(
        (tabs.timeline && tabs.timeline.trim()) ||
        (tabs.js && tabs.js.trim()) ||
        (tabs.config && tabs.config.trim())
    );
}

// Extract external effect names from `use="..."` in `timeline.html` for parallel pre-fetch alongside WASM boot
function collectProjectEffectNamesFromHtml(timelineHtml) {
    const names = new Set();
    const src = String(timelineHtml || '');
    const rx = /<(?:effect|transition)\b[^>]*\b(?:use|effect)\s*=\s*(?:"([^"]+)"|'([^']+)')/gi;
    let m;
    while ((m = rx.exec(src)) !== null) {
        const nm = (m[1] || m[2] || '').trim();
        if (nm) names.add(nm);
    }
    return Array.from(names);
}

// Extract `src="..."` asset references directly from HTML for immediate baseUrl/rootPath registration before WASM boot
function collectAssetSrcsFromHtml(timelineHtml) {
    const srcs = [];
    const src = String(timelineHtml || '');
    const rx = /\bsrc\s*=\s*(?:"([^"]+)"|'([^']+)')/gi;
    let m;
    while ((m = rx.exec(src)) !== null) {
        const s = (m[1] || m[2] || '').trim();
        if (s) srcs.push({ src: s });
    }
    return srcs;
}

// 1. Persist Web-Native session snapshot into IndexedDB + DiskBridge workspace metadata
async function persistSessionProject(
    name,
    tabs = (state.ram && state.ram.tabs),
    lyricsTxt = (state.ram && state.ram.lyricsTxt),
    extra = {}
) {
    const cleanTabs = normalizeTabsObj(tabs);
    if (!hasAnyTabContent(cleanTabs)) return;
    const ctx = state.projectContext || {};
    const projName = name || state.sessionProjectName || ctx.name || 'Project';
    const rootPath = extra.rootPath !== undefined ? extra.rootPath : (ctx.rootPath || '');
    const playheadMs = (extra.playheadMs !== undefined)
        ? extra.playheadMs
        : (typeof getAccurateTimeMs === 'function' ? getAccurateTimeMs() : 0);
    const cleanPlayhead = Number.isFinite(playheadMs) && playheadMs >= 0 ? Math.round(playheadMs) : 0;
    if (window.StockCutDiskBridge && typeof window.StockCutDiskBridge.updateWorkspace === 'function') {
        window.StockCutDiskBridge.updateWorkspace({
            activeProjectName: projName,
            activeProjectPath: rootPath,
            playheadMs: cleanPlayhead,
            aspectRatio: (state.config && state.config.aspectRatio) || 'original'
        }).catch((err) => console.warn('[Project] Workspace update warning:', err));
    }
    if (typeof saveSessionProject !== 'function') return;
    try {
        await saveSessionProject({
            name: projName,
            sourceType: extra.sourceType || ctx.sourceType || (state.dirHandle ? 'handle' : 'demo'),
            baseUrl: extra.baseUrl !== undefined ? extra.baseUrl : (ctx.baseUrl || ''),
            rootPath,
            tabs: cleanTabs,
            lyricsTxt: lyricsTxt || '',
            isDirty: extra.isDirty !== undefined ? !!extra.isDirty : !!(state.ram && state.ram.isDirty),
            isLyricsDirty: extra.isLyricsDirty !== undefined ? !!extra.isLyricsDirty : !!(state.ram && state.ram.isLyricsDirty),
            playheadMs: cleanPlayhead
        });
    } catch (error) {
        console.warn('[Project] Không thể lưu snapshot phiên làm việc:', error);
    }
}

// 2. Clean active session state before mounting a new project
function resetActiveProjectSession(revokeBlobs = true) {
    if (window.ResourceSystem && typeof window.ResourceSystem.nextProjectEpoch === 'function') {
        window.ResourceSystem.nextProjectEpoch();
        if (revokeBlobs) {
            window.ResourceSystem.clearProjectAliases(true);
        }
    }
    stopVirtualClock();
    cancelAnimationFrame(state.animationFrameId);
    if (window.TimelineEngine && TimelineEngine.resetProject) TimelineEngine.resetProject();
    if (window.CanvasCompositor && CanvasCompositor.resetProject) CanvasCompositor.resetProject();
    if (window.WasmBridge && window.WasmBridge.isReady && window.WasmBridge.isReady() &&
        window.WasmBridge.manager && window.WasmBridge.manager.resetProjectState) {
        window.WasmBridge.manager.resetProjectState();
    }
    if (window.EngineClient && window.EngineClient.telemetry) {
        window.EngineClient.telemetry.reset();
    } else if (window.WasmBridge && window.WasmBridge.isReady && window.WasmBridge.isReady() && window.WasmBridge.resetTelemetry) {
        window.WasmBridge.resetTelemetry();
    }
    if (window.DebugInspector && window.DebugInspector.reset) window.DebugInspector.reset();
    window.dispatchEvent(new CustomEvent('project-reset'));
}

// 3. Register asset URLs relative to project baseUrl / rootPath
function registerProjectBaseUrlAssets(timelineItems, baseUrl, rootPath = '', syncToWorker = true) {
    if (!Array.isArray(timelineItems) || (!baseUrl && !rootPath)) return 0;
    const cleanBase = (baseUrl || '').replace(/\/+$/, '');
    const cleanRoot = (rootPath || '').replace(/\\/g, '/').replace(/\/+$/, '');
    let addedCount = 0;
    const visit = (items) => {
        if (!Array.isArray(items)) return;
        for (const it of items) {
            if (!it) continue;
            if (it.src && !it.src.startsWith('data:') && !it.src.startsWith('blob:') && !it.src.startsWith('http')) {
                const prevUrl = (window.TimelineEngine && TimelineEngine.getAssetBlob) ? TimelineEngine.getAssetBlob(it.src) : null;
                let mediaUrl = window.resolveFileUrl ? window.resolveFileUrl(it.src) : it.src;
                const normSrc = it.src.replace(/\\/g, '/');
                const cleanSrc = normSrc.replace(/^\/+/, '').replace(/^\.\//, '');
                if ((!mediaUrl || mediaUrl === it.src) && !mediaUrl.startsWith('/Asset/') && !mediaUrl.startsWith('/@fs/')) {
                    if (cleanRoot && window.StockCutDiskBridge) {
                        mediaUrl = window.StockCutDiskBridge.toFsUrl(`${cleanRoot}/${cleanSrc}`);
                    } else if (cleanBase) {
                        const encodedTail = cleanSrc.split('/').map(encodeURIComponent).join('/');
                        const rawJoined = `${cleanBase}/${encodedTail}`;
                        mediaUrl = (rawJoined.startsWith('/') || rawJoined.includes('://')) ? rawJoined : ('/' + rawJoined);
                    }
                }
                if (mediaUrl && window.TimelineEngine && TimelineEngine.registerAssetBlob) {
                    const isBuiltinAsset = (typeof window.isBuiltinServerAsset === 'function')
                        ? window.isBuiltinServerAsset(it.src)
                        : mediaUrl.startsWith('/Asset/');
                    TimelineEngine.registerAssetBlob(it.src, mediaUrl, {
                        isProjectFile: true,
                        absPath: (cleanRoot && !isBuiltinAsset && !/^[A-Za-z]:\//.test(normSrc)) ? `${cleanRoot}/${cleanSrc}` : ''
                    });
                    if (prevUrl !== mediaUrl) addedCount++;
                }
            }
            if (Array.isArray(it.spans)) visit(it.spans);
            if (Array.isArray(it.inlines)) visit(it.inlines);
        }
    };
    visit(timelineItems);
    if (syncToWorker && addedCount > 0 &&
        window.CanvasCompositor && typeof window.CanvasCompositor.syncAssetUrls === 'function' &&
        window.TimelineEngine && typeof window.TimelineEngine.getAssetUrlMap === 'function') {
        window.CanvasCompositor.syncAssetUrls(window.TimelineEngine.getAssetUrlMap(), baseUrl, rootPath);
    }
    return addedCount;
}

let _projectMountEpoch = 0;

// 4. Zero-Wait Stage-Overlapped Web-Native Project Mount Pipeline (.stk ZIP or 5 tabs)
async function mountProjectPayload(options) {
    const myMountEpoch = ++_projectMountEpoch;
    const {
        name = 'Project',
        sourceType = 'demo',
        baseUrl = '',
        rootPath = '',
        dirHandle = null,
        configFileHandle = null,
        timelineFileHandle = null,
        styleFileHandle = null,
        jsFileHandle = null,
        shaderFileHandle = null,
        lyricsFileHandle = null,
        tabs = null,
        sourceBytesOverride = null,
        lyricsText = '',
        isDirty = false,
        isLyricsDirty = false,
        playheadMs = 0
    } = options;
    const epoch = window.ResourceSystem ? window.ResourceSystem.currentProjectEpoch() : 0;
    const cleanTabs = normalizeTabsObj(tabs);
    state.dirHandle = dirHandle;
    state.configFileHandle = configFileHandle;
    state.timelineFileHandle = timelineFileHandle;
    state.styleFileHandle = styleFileHandle;
    state.jsFileHandle = jsFileHandle;
    state.shaderFileHandle = shaderFileHandle;
    state.lyricsFileHandle = lyricsFileHandle;
    state.sessionProjectName = name;
    state.projectContext = { name, sourceType, baseUrl, rootPath };
    state.ram.tabs = cleanTabs;
    state.ram.isDirty = !!isDirty;
    state.ram.lyricsTxt = lyricsText || '';
    state.ram.isLyricsDirty = !!isLyricsDirty;

    const aiLyricsTextarea = document.getElementById('ai-lyrics-text');
    if (aiLyricsTextarea) aiLyricsTextarea.value = state.ram.lyricsTxt;

    state.config = (typeof window.parseConfigAttrsFromHtml === 'function')
        ? window.parseConfigAttrsFromHtml(cleanTabs.config)
        : { aspectRatio: 'original' };

    const initialRatio = (state.config && state.config.aspectRatio) || 'original';
    if (typeof window.updateAspectRatioBtn === 'function') window.updateAspectRatioBtn(initialRatio);
    const ratioPanel = document.getElementById('aspect-ratio-panel');
    if (ratioPanel) {
        ratioPanel.querySelectorAll('.ratio-option').forEach(o => {
            o.classList.toggle('active', o.dataset.ratio === initialRatio);
        });
    }
    buildRenderConfig(state.config);
    if (typeof window.restoreViewportFromConfig === 'function') window.restoreViewportFromConfig();
    else initViewportSize();

    if (baseUrl || rootPath) {
        registerProjectBaseUrlAssets(collectAssetSrcsFromHtml(cleanTabs.timeline), baseUrl, rootPath, false);
    }

    const rc = state.renderConfig || {};
    const stageW = ((Number(rc.baseW) || (15 << 7)) + 1) & ~1;
    const stageH = ((Number(rc.baseH) || (135 << 3)) + 1) & ~1;
    const rawBytes = (sourceBytesOverride instanceof Uint8Array)
        ? sourceBytesOverride
        : ((typeof window.getProjectSourceBytes === 'function')
            ? window.getProjectSourceBytes(cleanTabs)
            : new TextEncoder().encode(cleanTabs.timeline || ''));
    state.ram.stkBytes = rawBytes;

    // Stage A-1: Pre-fetch external .zip/.glsl effects in parallel BEFORE/ALONGSIDE WASM boot
    const fxNames = collectProjectEffectNamesFromHtml(cleanTabs.timeline);
    if (fxNames.length > 0 && window.WasmBridge && window.WasmBridge.fxRegistry &&
        typeof window.WasmBridge.fxRegistry.preloadEffectNames === 'function') {
        window.WasmBridge.fxRegistry.preloadEffectNames(fxNames).catch((fxErr) => {
            console.warn('[Project] Parallel effect preload warning:', fxErr);
        });
    }

    // Stage A-2: Push `.stk` / Web-Native bytes straight into RenderWorker C++ IMMEDIATELY
    let workerDispatched = false;
    if (window.CanvasCompositor && typeof window.CanvasCompositor.setProjectSource === 'function') {
        const assetMap = (window.TimelineEngine && typeof window.TimelineEngine.getAssetUrlMap === 'function')
            ? window.TimelineEngine.getAssetUrlMap()
            : ((window.ResourceSystem && typeof window.ResourceSystem.getAssetUrlMap === 'function') ? window.ResourceSystem.getAssetUrlMap() : {});
        const assetFiles = (window.TimelineEngine && typeof window.TimelineEngine.getAssetFileMap === 'function')
            ? window.TimelineEngine.getAssetFileMap()
            : ((window.ResourceSystem && typeof window.ResourceSystem.getAssetFileMap === 'function') ? window.ResourceSystem.getAssetFileMap() : {});
        window.CanvasCompositor.setProjectSource(rawBytes, stageW, stageH, {
            baseUrl: baseUrl || '',
            rootPath: rootPath || '',
            assetMap,
            assetFiles
        });
        workerDispatched = Boolean(window.CanvasCompositor.WorkerPresenter && window.CanvasCompositor.WorkerPresenter.enabled);
    }

    const projectTitleEl = document.getElementById('header-project-title');
    if (projectTitleEl) projectTitleEl.textContent = name;
    UI.statusText.textContent = `${name}`;
    UI.exportBtn.disabled = false;
    const earlyTargetMs = (Number.isFinite(playheadMs) && playheadMs > 0) ? Math.round(playheadMs) : 0;
    const vc = typeof ensureVirtualClock === 'function' ? ensureVirtualClock() : null;
    if (vc) vc.baseMs = earlyTargetMs;
    if (workerDispatched) {
        updateFrame(earlyTargetMs);
        UI.timeDisplay.textContent = `${earlyTargetMs} ms`;
    }
    if (typeof window.syncProjectTabsFromRam === 'function') {
        window.syncProjectTabsFromRam(cleanTabs);
    } else if (UI.jsonEditor) {
        UI.jsonEditor.value = cleanTabs.timeline;
    }

    // Stage B: Wait for Main-Thread WASM asynchronously & mirror binary compilation
    if (window.WasmBridge && !window.WasmBridge.isReady() && typeof window.WasmBridge.whenReady === 'function') {
        await window.WasmBridge.whenReady();
    }
    if (myMountEpoch !== _projectMountEpoch) return;

    const compiled = TimelineEngine.loadProjectBuffer(rawBytes, stageW, stageH, {
        skipWorkerProjectPost: workerDispatched,
        timelineHtml: cleanTabs.timeline,
        suppressProjectLoadedEvent: true
    });
    state.timeline = compiled.timeline;

    // Register any embedded binary assets unpacked from `.stk` archive into ResourceSystem
    if (window.WasmBridge && window.WasmBridge.stk && typeof window.WasmBridge.stk.getEmbeddedAssets === 'function') {
        const embedded = window.WasmBridge.stk.getEmbeddedAssets();
        for (const ea of embedded) {
            const blob = new Blob([ea.bytes]);
            if (window.TimelineEngine && TimelineEngine.registerAssetBlob) {
                TimelineEngine.registerAssetBlob(ea.path, blob, { file: blob, blob, isProjectFile: true });
                if (ea.path.startsWith('assets/')) {
                    TimelineEngine.registerAssetBlob(ea.path.slice(7), blob, { file: blob, blob, isProjectFile: true });
                }
            }
        }
    }

    if (window.WasmBridge && window.WasmBridge.renderer && typeof window.WasmBridge.renderer.invalidateTextCaches === 'function') {
        window.WasmBridge.renderer.invalidateTextCaches();
    }
    if (baseUrl || rootPath) {
        registerProjectBaseUrlAssets(state.timeline, baseUrl, rootPath, true);
    }
    UI.statusText.textContent = compiled.compileError ? compiled.compileError : `${name}`;
    if (UI.jsonEditor) UI.jsonEditor.classList.toggle('error', Boolean(compiled.compileError));

    const targetMs = (Number.isFinite(playheadMs) && playheadMs > 0 && (!state.durationMs || playheadMs <= state.durationMs))
        ? Math.round(playheadMs)
        : 0;
    if (vc) vc.baseMs = targetMs;
    if (window.WasmBridge && window.WasmBridge.isReady() && window.WasmBridge.clock) {
        window.WasmBridge.clock.seek(targetMs);
    }
    resetWaveform();
    if (typeof initVirtualPlayerUI === 'function') initVirtualPlayerUI();
    if (!workerDispatched || targetMs !== earlyTargetMs) updateFrame(targetMs);
    UI.timeDisplay.textContent = `${targetMs} ms`;

    persistSessionProject(name, cleanTabs, lyricsText, {
        sourceType, baseUrl, rootPath, isDirty, isLyricsDirty, playheadMs: targetMs
    });
    window.dispatchEvent(new CustomEvent('project-loaded', {
        detail: { name, sourceType, rootPath, dirHandle }
    }));

    if (typeof refreshTimelineWaveform === 'function') {
        Promise.resolve().then(() => refreshTimelineWaveform()).catch((err) => console.warn('[Project] Waveform refresh warning:', err));
    }
    const workerOwnsRenderAssets = Boolean(window.CanvasCompositor && window.CanvasCompositor.WorkerPresenter && window.CanvasCompositor.WorkerPresenter.enabled);
    const fontPromise = (!workerOwnsRenderAssets && window.TimelineEngine && typeof window.TimelineEngine.preloadProjectFonts === 'function')
        ? window.TimelineEngine.preloadProjectFonts(state.timeline, [], false)
        : Promise.resolve([]);
    const assetPromise = (!workerOwnsRenderAssets && window.TimelineEngine && typeof window.TimelineEngine.preloadAssets === 'function')
        ? window.TimelineEngine.preloadAssets(dirHandle)
        : Promise.resolve([]);
    Promise.all([fontPromise, assetPromise]).then(() => {
        if (epoch && window.ResourceSystem && window.ResourceSystem.currentProjectEpoch() !== epoch) return;
        if (!workerOwnsRenderAssets) {
            if (window.WasmBridge && window.WasmBridge.renderer && typeof window.WasmBridge.renderer.invalidateTextCaches === 'function') {
                window.WasmBridge.renderer.invalidateTextCaches();
            }
            if (window.CanvasCompositor && CanvasCompositor.invalidateScene) {
                CanvasCompositor.invalidateScene('PRELOAD_COMPLETE');
            }
            updateFrame(typeof getAccurateTimeMs === 'function' ? getAccurateTimeMs() : targetMs);
        }
    }).catch((err) => console.warn('[Project] Preload warning:', err));
    setupDefaultLoadBtn();
}

// 5. Open a `.stk` single-file ZIP archive OR standalone `.html` project file
async function loadProjectFromStkFile(file) {
    if (!file) return;
    try {
        resetActiveProjectSession(true);
        const ab = await file.arrayBuffer();
        const bytes = new Uint8Array(ab);
        const projName = file.name.replace(/\.(stk|html?)$/i, '') || 'Project';
        const isZip = bytes.length >= 4 && bytes[0] === 0x50 && bytes[1] === 0x4B && bytes[2] === 0x03 && bytes[3] === 0x04;
        const tabs = { config: '', timeline: '', style: '', js: '', shader: '' };
        let lyricsText = '';
        if (isZip) {
            // Quick STORE ZIP directory reader in JS so all 5 IDE tabs hydrate instantly while C++ unpacks full archive
            const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
            const dec = new TextDecoder();
            let off = 0;
            while (off + 30 <= bytes.length && dv.getUint32(off, true) === 0x04034B50) {
                const method = dv.getUint16(off + 8, true);
                const compLen = dv.getUint32(off + 18, true);
                const nameLen = dv.getUint16(off + 26, true);
                const extraLen = dv.getUint16(off + 28, true);
                const nameStr = dec.decode(bytes.subarray(off + 30, off + 30 + nameLen));
                const dataOff = off + 30 + nameLen + extraLen;
                if (dataOff + compLen > bytes.length) break;
                const base = nameStr.split('/').pop().toLowerCase();
                if (method === 0) {
                    const slice = bytes.subarray(dataOff, dataOff + compLen);
                    if (base === 'config.html') tabs.config = dec.decode(slice);
                    else if (base === 'timeline.html') tabs.timeline = dec.decode(slice);
                    else if (base === 'style.css') tabs.style = dec.decode(slice);
                    else if (base === 'main.js') tabs.js = dec.decode(slice);
                    else if (base === 'shader.glsl') tabs.shader = dec.decode(slice);
                    else if (base === 'lyrics.txt') lyricsText = dec.decode(slice);
                }
                off = dataOff + compLen;
            }
        } else {
            tabs.timeline = new TextDecoder().decode(bytes);
        }
        await mountProjectPayload({
            name: projName,
            sourceType: 'stk',
            tabs,
            sourceBytesOverride: bytes,
            lyricsText
        });
    } catch (err) {
        UI.statusText.textContent = `Lỗi: ${err.message}`;
        console.error('[Project] Lỗi loadProjectFromStkFile:', err);
    }
}

// 6. Open project folder via DirectoryHandle (5 Web-Native files: config.html, timeline.html, style.css, main.js, shader.glsl)
async function loadProjectFromHandle(dirHandle, restoreOptions = null) {
    try {
        resetActiveProjectSession(true);
        if (typeof saveSessionHandle === 'function') {
            saveSessionHandle(dirHandle).catch((e) => console.warn('[Project] Save handle warning:', e));
        }
        const [configHandle, timelineHandle, styleHandle, jsHandle, shaderHandle, lyricsHandle] = await Promise.all([
            dirHandle.getFileHandle('config.html',   { create: true }),
            dirHandle.getFileHandle('timeline.html', { create: true }),
            dirHandle.getFileHandle('style.css',     { create: true }).catch(() => null),
            dirHandle.getFileHandle('main.js',       { create: true }).catch(() => null),
            dirHandle.getFileHandle('shader.glsl',   { create: true }).catch(() => null),
            dirHandle.getFileHandle('lyrics.txt',    { create: true }).catch(() => null)
        ]);
        const readHandle = async (h) => h ? (await (await h.getFile()).text()) : '';
        const [cfgTxt, tlTxt, styleTxt, jsTxt, shaderTxt, rawLyricsTxt] = await Promise.all([
            readHandle(configHandle),
            readHandle(timelineHandle),
            readHandle(styleHandle),
            readHandle(jsHandle),
            readHandle(shaderHandle),
            readHandle(lyricsHandle)
        ]);
        const tabs = {
            config:   cfgTxt.trim() ? cfgTxt : DEFAULT_CONFIG_HTML,
            timeline: tlTxt.trim()  ? tlTxt  : DEFAULT_TIMELINE_HTML,
            style:    styleTxt || '',
            js:       jsTxt || '',
            shader:   shaderTxt || ''
        };
        let isDirty = false;
        if (restoreOptions && restoreOptions.isDirty && restoreOptions.tabs) {
            Object.assign(tabs, normalizeTabsObj(restoreOptions.tabs));
            isDirty = true;
        }
        let lyricsText = rawLyricsTxt || '';
        let isLyricsDirty = false;
        if (restoreOptions && restoreOptions.isLyricsDirty && typeof restoreOptions.lyricsTxt === 'string') {
            lyricsText = restoreOptions.lyricsTxt;
            isLyricsDirty = true;
        }
        await mountProjectPayload({
            name: dirHandle.name,
            sourceType: 'handle',
            baseUrl: '',
            rootPath: (restoreOptions && restoreOptions.rootPath) || '',
            dirHandle,
            configFileHandle: configHandle,
            timelineFileHandle: timelineHandle,
            styleFileHandle: styleHandle,
            jsFileHandle: jsHandle,
            shaderFileHandle: shaderHandle,
            lyricsFileHandle: lyricsHandle,
            tabs,
            lyricsText,
            isDirty,
            isLyricsDirty,
            playheadMs: (restoreOptions && restoreOptions.playheadMs) || 0
        });
    } catch (error) {
        UI.statusText.textContent = `Lỗi: ${error.message}`;
        console.error('[Project] Lỗi loadProjectFromHandle:', error);
    }
}

// 7. Open project folder from FileList (<input type="file" webkitdirectory>)
async function loadProjectFromFileList(fileList, restoreOptions = null) {
    if (!fileList || fileList.length === 0) return;
    const files = Array.from(fileList);
    const stkFile = files.find(f => f.name.toLowerCase().endsWith('.stk'));
    const configFile   = files.find(f => f.name.toLowerCase() === 'config.html');
    const timelineFile = files.find(f => f.name.toLowerCase() === 'timeline.html');
    const styleFile    = files.find(f => f.name.toLowerCase() === 'style.css');
    const jsFile       = files.find(f => f.name.toLowerCase() === 'main.js');
    const shaderFile   = files.find(f => f.name.toLowerCase() === 'shader.glsl');
    const lyricsFile   = files.find(f => f.name.toLowerCase() === 'lyrics.txt');
    if (!timelineFile && !jsFile && stkFile) {
        await loadProjectFromStkFile(stkFile);
        return;
    }
    if (!timelineFile && !jsFile) {
        alert('Thư mục dự án phải có timeline.html (hoặc main.js / file .stk)!');
        return;
    }
    try {
        resetActiveProjectSession(true);
        const readF = (f) => f ? f.text() : Promise.resolve('');
        const [cfgTxt, tlTxt, styleTxt, jsTxt, shaderTxt, lyricsText] = await Promise.all([
            readF(configFile), readF(timelineFile), readF(styleFile), readF(jsFile), readF(shaderFile), readF(lyricsFile)
        ]);
        const tabs = {
            config:   cfgTxt.trim() ? cfgTxt : DEFAULT_CONFIG_HTML,
            timeline: tlTxt || '',
            style:    styleTxt || '',
            js:       jsTxt || '',
            shader:   shaderTxt || ''
        };
        const anchorFile = timelineFile || jsFile;
        const folderName = (restoreOptions && restoreOptions.name) ||
            (anchorFile.webkitRelativePath ? anchorFile.webkitRelativePath.split('/')[0] : 'Project');
        const resolvedRootPath = (restoreOptions && restoreOptions.rootPath) || '';
        const skipNames = new Set(['config.html', 'timeline.html', 'style.css', 'main.js', 'shader.glsl', 'lyrics.txt']);
        for (const f of files) {
            if (skipNames.has(f.name.toLowerCase())) continue;
            let rel = f.name;
            if (f.webkitRelativePath) {
                const parts = f.webkitRelativePath.split('/');
                if (parts.length > 1) parts.shift();
                rel = parts.join('/');
            }
            const diskAbsPath = resolvedRootPath ? `${resolvedRootPath}/${rel}` : '';
            const diskStreamUrl = (diskAbsPath && window.StockCutDiskBridge) ? window.StockCutDiskBridge.toFsUrl(diskAbsPath) : '';
            if (window.TimelineEngine && TimelineEngine.registerAssetBlob) {
                TimelineEngine.registerAssetBlob(rel, diskStreamUrl || f, {
                    file: f, blob: f, absPath: diskAbsPath || '', relPath: rel,
                    name: f.name, byteLength: f.size || 0, lastModified: f.lastModified || 0
                });
            }
        }
        await mountProjectPayload({
            name: folderName,
            sourceType: (restoreOptions && restoreOptions.sourceType) || 'filelist',
            baseUrl: (restoreOptions && restoreOptions.baseUrl) || '',
            rootPath: resolvedRootPath,
            dirHandle: (restoreOptions && restoreOptions.dirHandle) || null,
            tabs,
            lyricsText,
            isDirty: !!(restoreOptions && restoreOptions.isDirty),
            isLyricsDirty: !!(restoreOptions && restoreOptions.isLyricsDirty),
            playheadMs: (restoreOptions && restoreOptions.playheadMs) || 0
        });
    } catch (err) {
        UI.statusText.textContent = `Lỗi: ${err.message}`;
        console.error('[Project] Lỗi loadProjectFromFileList:', err);
    }
}

// 8. Load directly from ~/.stockcut DiskBridge payload (returns raw 5 Web-Native tab strings from serve.py!)
async function loadProjectFromDiskPayload(diskPayload, restoreOptions = null) {
    if (!diskPayload) return false;
    const tabs = normalizeTabsObj({
        config:   typeof diskPayload.config   === 'string' ? diskPayload.config   : '',
        timeline: typeof diskPayload.timeline === 'string' ? diskPayload.timeline : '',
        style:    typeof diskPayload.style    === 'string' ? diskPayload.style    : '',
        js:       typeof diskPayload.js       === 'string' ? diskPayload.js       : '',
        shader:   typeof diskPayload.shader   === 'string' ? diskPayload.shader   : ''
    });
    if (!hasAnyTabContent(tabs)) return false;
    try {
        resetActiveProjectSession(true);
        const projectName = diskPayload.name || 'Project';
        const rootPath = (diskPayload.rootPath || '').replace(/\\/g, '/');
        const baseUrl = `src/${encodeURIComponent(projectName)}`;
        let isDirty = false;
        if (restoreOptions && restoreOptions.isDirty && restoreOptions.tabs) {
            Object.assign(tabs, normalizeTabsObj(restoreOptions.tabs));
            isDirty = true;
        }
        let lyricsText = typeof diskPayload.lyricsText === 'string' ? diskPayload.lyricsText : '';
        let isLyricsDirty = false;
        if (restoreOptions && restoreOptions.isLyricsDirty && typeof restoreOptions.lyricsTxt === 'string') {
            lyricsText = restoreOptions.lyricsTxt;
            isLyricsDirty = true;
        }
        await mountProjectPayload({
            name: projectName,
            sourceType: 'disk',
            baseUrl,
            rootPath,
            dirHandle: null,
            tabs,
            lyricsText,
            isDirty,
            isLyricsDirty,
            playheadMs: (restoreOptions && restoreOptions.playheadMs) || 0
        });
        return true;
    } catch (err) {
        console.warn('[Project] Không thể nạp từ diskPayload:', err);
        return false;
    }
}

// 9. Restore from IndexedDB Web-Native Snapshot (ZERO legacy JSON snapshots!)
async function loadProjectFromSnapshot(snapshot, pendingDirHandle = null) {
    if (!snapshot || !snapshot.tabs || !hasAnyTabContent(snapshot.tabs)) return false;
    const snapshotName = snapshot.name || 'Project';
    const sourceType = snapshot.sourceType || 'demo';
    const baseUrl = snapshot.baseUrl || (sourceType === 'demo' ? `src/${encodeURIComponent(snapshotName)}` : '');
    const rootPath = snapshot.rootPath || '';
    try {
        resetActiveProjectSession(true);
        await mountProjectPayload({
            name: snapshotName,
            sourceType,
            baseUrl,
            rootPath,
            dirHandle: pendingDirHandle || null,
            tabs: normalizeTabsObj(snapshot.tabs),
            lyricsText: snapshot.lyricsTxt || '',
            isDirty: !!snapshot.isDirty,
            isLyricsDirty: !!snapshot.isLyricsDirty,
            playheadMs: snapshot.playheadMs || 0
        });
        return true;
    } catch (err) {
        console.warn('[Project] Không thể khôi phục từ snapshot:', err);
        return false;
    }
}

// 10. Load Demo project from DiskBridge or HTTP `src/<projectName>/{config.html,timeline.html,style.css,main.js,shader.glsl}`
async function loadDemoProject(projectName = 'Hotel Room', restoreOptions = null) {
    const loadEpoch = _projectMountEpoch;
    try {
        if (window.StockCutDiskBridge && typeof window.StockCutDiskBridge.loadProject === 'function') {
            const diskProj = await window.StockCutDiskBridge.loadProject(projectName);
            if (_projectMountEpoch !== loadEpoch) return;
            if (diskProj && await loadProjectFromDiskPayload(diskProj, restoreOptions)) return;
        }
        if (_projectMountEpoch !== loadEpoch) return;
        const baseUrl = `src/${encodeURIComponent(projectName)}`;
        const fetchText = async (fileName) => {
            for (const p of [`${baseUrl}/${fileName}`, `/${baseUrl}/${fileName}`]) {
                const res = await fetch(p).catch(() => null);
                if (res && res.ok) return await res.text();
            }
            return '';
        };
        const [cfgTxt, tlTxt, styleTxt, jsTxt, shaderTxt, fetchedLyrics] = await Promise.all([
            fetchText('config.html'),
            fetchText('timeline.html'),
            fetchText('style.css'),
            fetchText('main.js'),
            fetchText('shader.glsl'),
            fetchText('lyrics.txt')
        ]);
        if (_projectMountEpoch !== loadEpoch) return;
        const tabs = {
            config:   cfgTxt.trim() ? cfgTxt : DEFAULT_CONFIG_HTML,
            timeline: tlTxt,
            style:    styleTxt,
            js:       jsTxt,
            shader:   shaderTxt
        };
        if (!hasAnyTabContent(tabs)) {
            throw new Error(`Không tìm thấy file Web-Native (timeline.html / main.js) cho dự án ${projectName}`);
        }
        let isDirty = false;
        if (restoreOptions && restoreOptions.isDirty && restoreOptions.tabs) {
            Object.assign(tabs, normalizeTabsObj(restoreOptions.tabs));
            isDirty = true;
        }
        let lyricsText = fetchedLyrics || '';
        let isLyricsDirty = false;
        if (restoreOptions && restoreOptions.isLyricsDirty && typeof restoreOptions.lyricsTxt === 'string') {
            lyricsText = restoreOptions.lyricsTxt;
            isLyricsDirty = true;
        }
        resetActiveProjectSession(true);
        await mountProjectPayload({
            name: projectName,
            sourceType: 'demo',
            baseUrl,
            rootPath: '',
            dirHandle: null,
            tabs,
            lyricsText,
            isDirty,
            isLyricsDirty,
            playheadMs: (restoreOptions && restoreOptions.playheadMs) || 0
        });
    } catch (err) {
        console.warn('[Project] Không thể tự động nạp dự án demo:', err);
    }
}

async function handleOpenFolderClick() {
    try {
        if (window.showDirectoryPicker) {
            const dirHandle = await window.showDirectoryPicker();
            await loadProjectFromHandle(dirHandle);
            return;
        }
    } catch (err) {
        if (err && err.name === 'AbortError') return;
        console.warn('[Project] showDirectoryPicker không thành công, chuyển sang fallback input:', err);
    }
    const fallbackInput = document.getElementById('fallback-folder-input');
    if (fallbackInput) {
        fallbackInput.value = '';
        fallbackInput.click();
    }
}

function setupDefaultLoadBtn() {
    if (!UI.loadBtn) return;
    UI.loadBtn.textContent = 'Open Folder';
    UI.loadBtn.onclick = handleOpenFolderClick;
}

function setupFallbackFolderInput() {
    const input = document.getElementById('fallback-folder-input');
    if (input) {
        input.onchange = (e) => {
            if (e.target.files && e.target.files.length > 0) {
                loadProjectFromFileList(e.target.files);
            }
        };
    }
}

let _globalWebResourcesBooted = false;
function bootstrapGlobalWebResources() {
    if (_globalWebResourcesBooted) return;
    _globalWebResourcesBooted = true;
    if (window.EffectsCatalog && typeof window.EffectsCatalog.hydrateIndex === 'function') {
        window.EffectsCatalog.hydrateIndex().catch((err) => console.warn('[Project] Effect index hydrate warning:', err));
    } else if (window.WasmBridge && window.WasmBridge.fxRegistry && typeof window.WasmBridge.fxRegistry.fetchEffectIndex === 'function') {
        window.WasmBridge.fxRegistry.fetchEffectIndex(false).catch((err) => console.warn('[Project] Effect index fetch warning:', err));
    }
}

async function initProjectSession() {
    const bootEpoch = _projectMountEpoch;
    setupDefaultLoadBtn();
    setupFallbackFolderInput();
    bootstrapGlobalWebResources();
    if (window.WasmBridge && window.WasmBridge.whenReady) {
        window.WasmBridge.whenReady().catch((e) => {
            console.error('[Project] Lỗi khởi tạo WebAssembly:', e);
            if (UI && UI.statusText) UI.statusText.textContent = `Lỗi khởi tạo engine: ${e.message}`;
        });
    }
    const bootPromise = (window.StockCutDiskBridge && typeof window.StockCutDiskBridge.bootstrap === 'function')
        ? window.StockCutDiskBridge.bootstrap().catch((err) => { console.warn('[Project] Disk bootstrap unavailable:', err); return null; })
        : Promise.resolve(null);
    const snapshotPromise = (typeof getSessionProject === 'function')
        ? getSessionProject().catch((err) => { console.warn('[Project] Session snapshot load failed:', err); return null; })
        : Promise.resolve(null);
    const [boot, snapshot] = await Promise.all([bootPromise, snapshotPromise]);
    if (_projectMountEpoch !== bootEpoch) return;

    if (boot && boot.activeProject) {
        const ws = boot.workspace || {};
        const matchSnap = (snapshot && snapshot.name === boot.activeProject.name) ? snapshot : null;
        const restoreOpts = {
            playheadMs: (matchSnap && matchSnap.playheadMs) || ws.playheadMs || 0,
            isDirty: !!(matchSnap && matchSnap.isDirty),
            tabs: matchSnap ? matchSnap.tabs : undefined,
            isLyricsDirty: !!(matchSnap && matchSnap.isLyricsDirty),
            lyricsTxt: matchSnap ? matchSnap.lyricsTxt : undefined
        };
        if (await loadProjectFromDiskPayload(boot.activeProject, restoreOpts)) return;
    }
    if (snapshot && snapshot.sourceType === 'demo') {
        if (await loadProjectFromSnapshot(snapshot, null)) return;
    }
    const handle = (typeof getSessionHandle === 'function')
        ? await getSessionHandle().catch((err) => { console.warn('[Project] Session handle load failed:', err); return null; })
        : null;
    if (_projectMountEpoch !== bootEpoch) return;
    if (handle) {
        let perm = 'prompt';
        try {
            if (typeof handle.queryPermission === 'function') {
                perm = await handle.queryPermission({ mode: 'readwrite' });
            }
        } catch (e) {
            console.warn('[Project] Không kiểm tra được quyền thư mục:', e);
        }
        if (perm === 'granted') {
            const matchSnap = (snapshot && snapshot.name === handle.name) ? snapshot : null;
            await loadProjectFromHandle(handle, matchSnap);
            if (state.ram && hasAnyTabContent(state.ram.tabs)) return;
        } else if (snapshot) {
            state.pendingDirHandle = handle;
            if (await loadProjectFromSnapshot(snapshot, null)) return;
        }
    }
    if (snapshot && await loadProjectFromSnapshot(snapshot, null)) return;
    setupDefaultLoadBtn();
    if (!state.ram || !hasAnyTabContent(state.ram.tabs)) {
        await loadDemoProject('Hotel Room');
    }
}

window.addEventListener('beforeunload', () => {
    if (state.ram && hasAnyTabContent(state.ram.tabs)) {
        persistSessionProject(state.sessionProjectName, state.ram.tabs, state.ram.lyricsTxt);
    }
});

setupDefaultLoadBtn();
setupFallbackFolderInput();
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initProjectSession);
} else {
    initProjectSession();
}

window.loadProjectFromStkFile = loadProjectFromStkFile;
window.loadProjectFromHandle = loadProjectFromHandle;
window.loadProjectFromFileList = loadProjectFromFileList;
window.loadProjectFromDiskPayload = loadProjectFromDiskPayload;
window.loadDemoProject = loadDemoProject;
window.loadProjectFromSnapshot = loadProjectFromSnapshot;
window.persistSessionProject = persistSessionProject;
window.setupDefaultLoadBtn = setupDefaultLoadBtn;
window.handleOpenFolderClick = handleOpenFolderClick;
window.registerProjectBaseUrlAssets = registerProjectBaseUrlAssets;
