// ============================================================================
// PROJECT & SESSION MANAGER (NATRON / OLIVE / PIXIJS v8 ARCHITECTURE)
//   Tham chiếu kiến trúc:
//   - Natron (Natron-RB-2.6/Engine/Project.h): Canonical project environment + AutoSave/Session recovery
//   - Olive NLE (olive-master/app/node/project.h): Unified project lifecycle + CancelAtom epoch
//   - PixiJS v8 (pixijs-dev/src/assets): Centralized Asset Resolver & Deduplicated Cache
//
//   Phụ thuộc : ui.js, state.js, session-db.js, timeline-engine.js, render-config.js, clock.js, viewport.js, preview.js, waveform.js
//   Cung cấp  : loadProjectFromHandle, loadDemoProject, loadProjectFromFileList, setupDefaultLoadBtn, persistSessionProject
// ============================================================================
// 1. Lưu snapshot phiên làm việc đầy đủ vào IndexedDB (nhớ cả loại nguồn, baseUrl, trạng thái dirty và playhead)
async function persistSessionProject(
    name,
    projectJson = state.ram.projectJson,
    lyricsTxt = state.ram.lyricsTxt,
    extra = {}
) {
    if (!projectJson) return;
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
        }).catch(() => {});
    }
    if (typeof saveSessionProject !== 'function') return;
    try {
        await saveSessionProject({
            name: projName,
            sourceType: extra.sourceType || ctx.sourceType || (state.dirHandle ? 'handle' : 'demo'),
            baseUrl: extra.baseUrl !== undefined ? extra.baseUrl : (ctx.baseUrl || ''),
            rootPath,
            projectJson,
            lyricsTxt: lyricsTxt || '',
            isJsonDirty: extra.isJsonDirty !== undefined ? !!extra.isJsonDirty : !!(state.ram && state.ram.isJsonDirty),
            isLyricsDirty: extra.isLyricsDirty !== undefined ? !!extra.isLyricsDirty : !!(state.ram && state.ram.isLyricsDirty),
            playheadMs: cleanPlayhead
        });
    } catch (error) {
        console.warn('[Project] Không thể lưu snapshot phiên làm việc:', error);
    }
}
// 2. Dọn dẹp trạng thái dự án cũ trước khi nạp dự án mới (Chuẩn Olive Clear() / Natron resetProject())
function resetActiveProjectSession(revokeBlobs = true) {
    if (window.ResourceSystem && typeof window.ResourceSystem.nextProjectEpoch === 'function') {
        window.ResourceSystem.nextProjectEpoch();
        if (revokeBlobs) {
            window.ResourceSystem.clearProjectAliases(true);
        }
    }
    stopVirtualClock();
    cancelAnimationFrame(state.animationFrameId);
    if (window.TimelineEngine && TimelineEngine.resetProject) {
        TimelineEngine.resetProject();
    }
    if (window.CanvasCompositor && CanvasCompositor.resetProject) {
        CanvasCompositor.resetProject();
    }
    if (window.WasmBridge && window.WasmBridge.isReady && window.WasmBridge.isReady() && window.WasmBridge.manager && window.WasmBridge.manager.resetProjectState) {
        window.WasmBridge.manager.resetProjectState();
    }
    if (window.EngineClient && window.EngineClient.telemetry) {
        window.EngineClient.telemetry.reset();
    } else if (window.WasmBridge && window.WasmBridge.isReady && window.WasmBridge.isReady() && window.WasmBridge.resetTelemetry) {
        window.WasmBridge.resetTelemetry();
    }
    if (window.DebugInspector && window.DebugInspector.reset) {
        window.DebugInspector.reset();
    }
    window.dispatchEvent(new CustomEvent('project-reset'));
}
// 3. Ánh xạ tài nguyên cho dự án có baseUrl hoặc rootPath trên ổ cứng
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

// Extract external effect references from project JSON so .zip/.glsl downloads start at T~5ms
// IN PARALLEL with WASM boot (eliminating post-compile missing-effect recompile waves!).
function collectProjectEffectNames(timelineItems, controlsItems) {
    const names = new Set();
    const visit = (arr) => {
        if (!Array.isArray(arr)) return;
        for (let i = 0; i < arr.length; i++) {
            const it = arr[i];
            if (!it || typeof it !== 'object') continue;
            if (typeof it.effect === 'string' && it.effect.trim()) names.add(it.effect.trim());
            if (typeof it.transition === 'string' && it.transition.trim()) names.add(it.transition.trim());
            if (Array.isArray(it.effects)) {
                for (let j = 0; j < it.effects.length; j++) {
                    const fx = it.effects[j];
                    if (typeof fx === 'string' && fx.trim()) names.add(fx.trim());
                    else if (fx && typeof fx.effect === 'string' && fx.effect.trim()) names.add(fx.effect.trim());
                }
            }
            if (Array.isArray(it.inlines)) visit(it.inlines);
            if (Array.isArray(it.spans)) visit(it.spans);
        }
    };
    visit(controlsItems);
    visit(timelineItems);
    return Array.from(names);
}

// 4. Pipeline nạp dự án bất đồng bộ (True Zero-Wait Stage-Overlapped JS -> C++ Pipeline):
//    - Stage A (Immediate, 0 wait on Main WASM): dispatch project bytes + asset URLs + FX preloads
//      straight into RenderWorker C++ & paint Frame 0 as soon as shared WebAssembly.Module instantiates.
//    - Stage B (Async overlapped): mirror compile into Main Thread WasmBridge when Main WASM is ready,
//      without re-resetting or re-compiling RenderWorker!
async function mountProjectPayload(options) {
    const myMountEpoch = ++_projectMountEpoch;
    const {
        name = 'Project',
        sourceType = 'demo',
        baseUrl = '',
        rootPath = '',
        dirHandle = null,
        configFileHandle = null,
        controlsFileHandle = null,
        timelineFileHandle = null,
        styleFileHandle = null,
        lyricsFileHandle = null,
        arrayBuf = null,
        rawText = '',
        parsedData = null,
        lyricsText = '',
        isJsonDirty = false,
        isLyricsDirty = false,
        playheadMs = 0
    } = options;
    const epoch = window.ResourceSystem ? window.ResourceSystem.currentProjectEpoch() : 0;
    state.dirHandle = dirHandle;
    state.configFileHandle = configFileHandle;
    state.controlsFileHandle = controlsFileHandle;
    state.timelineFileHandle = timelineFileHandle;
    state.styleFileHandle = styleFileHandle;
    state.lyricsFileHandle = lyricsFileHandle;
    state.sessionProjectName = name;
    state.projectContext = {
        name,
        sourceType,
        baseUrl,
        rootPath
    };
    state.ram.projectJson = rawText;
    state.ram.isJsonDirty = !!isJsonDirty;
    state.ram.lyricsTxt = lyricsText || '';
    state.ram.isLyricsDirty = !!isLyricsDirty;
    const aiLyricsTextarea = document.getElementById('ai-lyrics-text');
    if (aiLyricsTextarea) {
        aiLyricsTextarea.value = state.ram.lyricsTxt;
    }
    let parsedObj = (parsedData && typeof parsedData === 'object') ? parsedData : null;
    let pTimeline = [];
    let pTemplates = [];
    try {
        if (!parsedObj && rawText) {
            parsedObj = JSON.parse(rawText);
        }
        state.config = (parsedObj && parsedObj.config) || {};
        state.templates = (parsedObj && Array.isArray(parsedObj.controls)) ? parsedObj.controls : [];
        pTimeline = (parsedObj && Array.isArray(parsedObj.timeline)) ? parsedObj.timeline : [];
        pTemplates = state.templates;
    } catch (parseErr) {
        console.warn('[Project] Failed to parse project JSON:', parseErr);
        state.config = {};
        state.templates = [];
    }
    const nativeRatio = (window.WasmBridge && window.WasmBridge.isReady() && window.WasmBridge.config)
        ? window.WasmBridge.config.getStr('aspectRatio')
        : null;
    const initialRatio = nativeRatio || (state.config && state.config.aspectRatio ? state.config.aspectRatio : 'original');
    if (typeof window.updateAspectRatioBtn === 'function') {
        window.updateAspectRatioBtn(initialRatio);
    }
    const ratioPanel = document.getElementById('aspect-ratio-panel');
    if (ratioPanel) {
        ratioPanel.querySelectorAll('.ratio-option').forEach(o => {
            o.classList.toggle('active', o.dataset.ratio === initialRatio);
        });
    }
    buildRenderConfig(parsedObj);
    if (typeof window.restoreViewportFromConfig === 'function') {
        window.restoreViewportFromConfig();
    } else {
        initViewportSize();
    }
    if (baseUrl || rootPath) {
        registerProjectBaseUrlAssets(pTimeline, baseUrl, rootPath, false);
    }
    const rc = state.renderConfig || {};
    const stageW = ((Number(rc.baseW) || (15 << 7)) + 1) & ~1;
    const stageH = ((Number(rc.baseH) || (135 << 3)) + 1) & ~1;
    const rawBytes = arrayBuf
        ? (arrayBuf instanceof Uint8Array ? arrayBuf : new Uint8Array(arrayBuf))
        : new TextEncoder().encode(rawText);
    const bufToLoad = rawBytes.buffer;

    // Stage A-1: Pre-fetch external .zip/.glsl effects in parallel BEFORE/ALONGSIDE WASM boot
    const fxNames = collectProjectEffectNames(pTimeline, pTemplates);
    if (fxNames.length > 0 && window.WasmBridge && window.WasmBridge.fxRegistry &&
        typeof window.WasmBridge.fxRegistry.preloadEffectNames === 'function') {
        window.WasmBridge.fxRegistry.preloadEffectNames(fxNames).catch((fxErr) => {
            console.warn('[Project] Parallel effect preload warning:', fxErr);
        });
    }

    // Stage A-2: Push project directly into Dedicated RenderWorker C++ IMMEDIATELY (0 wait on Main WASM!)
    let workerDispatched = false;
    if (window.CanvasCompositor && typeof window.CanvasCompositor.setProjectJson === 'function') {
        const assetMap = (window.TimelineEngine && typeof window.TimelineEngine.getAssetUrlMap === 'function')
            ? window.TimelineEngine.getAssetUrlMap()
            : ((window.ResourceSystem && typeof window.ResourceSystem.getAssetUrlMap === 'function')
                ? window.ResourceSystem.getAssetUrlMap()
                : {});
        const assetFiles = (window.TimelineEngine && typeof window.TimelineEngine.getAssetFileMap === 'function')
            ? window.TimelineEngine.getAssetFileMap()
            : ((window.ResourceSystem && typeof window.ResourceSystem.getAssetFileMap === 'function')
                ? window.ResourceSystem.getAssetFileMap()
                : {});
        window.CanvasCompositor.setProjectJson(rawBytes, stageW, stageH, {
            baseUrl: baseUrl || '',
            rootPath: rootPath || '',
            assetMap,
            assetFiles
        });
        workerDispatched = Boolean(window.CanvasCompositor.WorkerPresenter && window.CanvasCompositor.WorkerPresenter.enabled);
    }

    // Immediate non-blocking UI hydration while Worker compiles & renders Frame 0 on another core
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
        window.syncProjectTabsFromRam(state.ram.projectJson, parsedObj);
    } else if (UI.jsonEditor) {
        UI.jsonEditor.value = state.ram.projectJson;
    }

    // Stage B: Wait for Main Thread WASM asynchronously (already streaming-compiled from T=0!),
    // then bind Main-Thread mirror state without re-resetting or re-compiling RenderWorker!
    if (window.WasmBridge && !window.WasmBridge.isReady() && typeof window.WasmBridge.whenReady === 'function') {
        await window.WasmBridge.whenReady();
    }
    if (myMountEpoch !== _projectMountEpoch) return;
    if (window.WasmBridge && window.WasmBridge.isReady() && window.WasmBridge.config) {
        if (state.config && Object.keys(state.config).length > 0) {
            window.WasmBridge.config.setJson(JSON.stringify(state.config));
        }
    }
    const compiled = TimelineEngine.loadProjectBuffer(bufToLoad, stageW, stageH, {
        skipWorkerProjectPost: workerDispatched,
        rawJsonText: rawText,
        suppressProjectLoadedEvent: true
    });
    state.timeline = compiled.timeline;
    if (window.WasmBridge && window.WasmBridge.renderer && typeof window.WasmBridge.renderer.invalidateTextCaches === 'function') {
        window.WasmBridge.renderer.invalidateTextCaches();
    }
    if (baseUrl || rootPath) {
        registerProjectBaseUrlAssets(state.timeline, baseUrl, rootPath, true);
    }
    UI.statusText.textContent = compiled.compileError ? compiled.compileError : `${name}`;
    if (UI.jsonEditor) {
        UI.jsonEditor.classList.toggle('error', Boolean(compiled.compileError));
    }
    const targetMs = (Number.isFinite(playheadMs) && playheadMs > 0 && (!state.durationMs || playheadMs <= state.durationMs))
        ? Math.round(playheadMs)
        : 0;
    if (vc) vc.baseMs = targetMs;
    if (window.WasmBridge && window.WasmBridge.isReady() && window.WasmBridge.clock) {
        window.WasmBridge.clock.seek(targetMs);
    }
    resetWaveform();
    if (typeof initVirtualPlayerUI === 'function') initVirtualPlayerUI();
    if (!workerDispatched || targetMs !== earlyTargetMs) {
        updateFrame(targetMs);
    }
    UI.timeDisplay.textContent = `${targetMs} ms`;
    persistSessionProject(name, rawText, lyricsText, {
        sourceType,
        baseUrl,
        rootPath,
        isJsonDirty,
        isLyricsDirty,
        playheadMs: targetMs
    });
    window.dispatchEvent(new CustomEvent('project-loaded', {
        detail: { name, sourceType, rootPath, dirHandle }
    }));
    // Vẽ sóng âm ngay không chờ font/ảnh (tận dụng IndexedDB cache <5ms)
    if (typeof refreshTimelineWaveform === 'function') {
        Promise.resolve().then(() => refreshTimelineWaveform()).catch(() => {});
    }
    // Khi WorkerPresenter hoạt động, RenderWorker (C++ ResReg + multi-threaded loader pool) tự động nạp song song -> không nạp trùng trên Main Thread.
    const workerOwnsRenderAssets = Boolean(window.CanvasCompositor && window.CanvasCompositor.WorkerPresenter && window.CanvasCompositor.WorkerPresenter.enabled);
    const fontPromise = (!workerOwnsRenderAssets && window.TimelineEngine && typeof window.TimelineEngine.preloadProjectFonts === 'function')
        ? window.TimelineEngine.preloadProjectFonts(pTimeline, pTemplates, false)
        : Promise.resolve([]);
    const assetPromise = (!workerOwnsRenderAssets && window.TimelineEngine && typeof window.TimelineEngine.preloadAssets === 'function')
        ? window.TimelineEngine.preloadAssets(dirHandle)
        : Promise.resolve([]);
    Promise.all([fontPromise, assetPromise]).then(() => {
        if (epoch && window.ResourceSystem && window.ResourceSystem.currentProjectEpoch() !== epoch) {
            return;
        }
        if (!workerOwnsRenderAssets) {
            if (window.WasmBridge && window.WasmBridge.renderer && typeof window.WasmBridge.renderer.invalidateTextCaches === 'function') {
                window.WasmBridge.renderer.invalidateTextCaches();
            }
            if (window.CanvasCompositor && CanvasCompositor.invalidateScene) {
                CanvasCompositor.invalidateScene('PRELOAD_COMPLETE');
            }
            const curMs = typeof getAccurateTimeMs === 'function' ? getAccurateTimeMs() : targetMs;
            updateFrame(curMs);
        }
    }).catch(() => {});
    setupDefaultLoadBtn();
}
// 5. Mở thư mục bài hát từ DirectoryHandle của File System Access API (100% Parallel File I/O, Zero WASM Wait!)
async function loadProjectFromHandle(dirHandle, restoreOptions = null) {
    let rawText = "";
    try {
        resetActiveProjectSession(true);
        if (typeof saveSessionHandle === 'function') {
            saveSessionHandle(dirHandle).catch((sessionError) => {
                console.warn('[Project] Không thể lưu handle phiên làm việc:', sessionError);
            });
        }
        const [configHandle, templateHandle, timelineHandle, styleHandle, lyricsHandle] = await Promise.all([
            dirHandle.getFileHandle('config.json', { create: true }),
            dirHandle.getFileHandle('controls.json', { create: true }),
            dirHandle.getFileHandle('timeline.json', { create: true }),
            dirHandle.getFileHandle('style.json', { create: true }).catch(() => null),
            dirHandle.getFileHandle('lyrics.txt', { create: true }).catch((errLyrics) => {
                console.warn('[Project] Không thể nạp hoặc tạo lyrics.txt:', errLyrics);
                return null;
            })
        ]);
        const [configFile, templateFile, timelineFile, styleFile, lyricsFile] = await Promise.all([
            configHandle.getFile(),
            templateHandle.getFile(),
            timelineHandle.getFile(),
            styleHandle ? styleHandle.getFile().catch(() => null) : Promise.resolve(null),
            lyricsHandle ? lyricsHandle.getFile().catch(() => null) : Promise.resolve(null)
        ]);
        const [cfgTxt, tmplTxt, tlTxt, styleTxt, rawLyricsTxt] = await Promise.all([
            configFile.text(),
            templateFile.text(),
            timelineFile.text(),
            styleFile ? styleFile.text() : Promise.resolve(''),
            lyricsFile ? lyricsFile.text() : Promise.resolve('')
        ]);
        const parseJsonSection = (text, label, defaultVal) => {
            if (!text || !text.trim()) return defaultVal;
            try {
                return JSON.parse(text);
            } catch (parseErr) {
                throw new Error(`[Project] Invalid JSON in ${label}: ${parseErr.message}`);
            }
        };
        const ensureDefaultJson = async (handle, fallbackObj) => {
            if (!handle) return;
            const w = await handle.createWritable();
            await w.write(JSON.stringify(fallbackObj, null, " "));
            await w.close();
        };
        const defaultWrites = [];
        let cfgObj = { aspectRatio: "original" };
        if (cfgTxt.trim()) {
            cfgObj = parseJsonSection(cfgTxt, 'config.json', cfgObj);
            if (cfgObj && cfgObj.lyricSize !== undefined) delete cfgObj.lyricSize;
        } else {
            defaultWrites.push(ensureDefaultJson(configHandle, cfgObj));
        }
        let tmplObj = [];
        if (tmplTxt.trim()) tmplObj = parseJsonSection(tmplTxt, 'controls.json', tmplObj);
        else defaultWrites.push(ensureDefaultJson(templateHandle, tmplObj));
        let tlObj = [];
        if (tlTxt.trim()) tlObj = parseJsonSection(tlTxt, 'timeline.json', tlObj);
        else defaultWrites.push(ensureDefaultJson(timelineHandle, tlObj));
        let styleObj = [];
        if (styleFile) {
            if (styleTxt.trim()) styleObj = parseJsonSection(styleTxt, 'style.json', styleObj);
            else defaultWrites.push(ensureDefaultJson(styleHandle, styleObj));
        }
        let lyricsText = rawLyricsTxt || "";
        if (lyricsHandle && !lyricsText.trim()) {
            lyricsText = "Oh ooh\nwhoa\noh whoa\n";
            defaultWrites.push(
                lyricsHandle.createWritable().then(async (w) => {
                    await w.write(lyricsText);
                    await w.close();
                }).catch((errLyrics) => console.warn('[Project] Không thể ghi mặc định lyrics.txt:', errLyrics))
            );
        }
        if (defaultWrites.length > 0) {
            Promise.all(defaultWrites).catch((errW) => console.warn('[Project] Default file write warning:', errW));
        }
        const projectData = { config: cfgObj, controls: tmplObj, timeline: tlObj, style: styleObj };
        rawText = JSON.stringify(projectData, null, " ");
        let parsedForMount = projectData;
        let isJsonDirty = false;
        if (restoreOptions && restoreOptions.isJsonDirty && typeof restoreOptions.projectJson === 'string') {
            rawText = restoreOptions.projectJson;
            parsedForMount = null;
            isJsonDirty = true;
        }
        const arrayBuf = new TextEncoder().encode(rawText).buffer;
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
            controlsFileHandle: templateHandle,
            timelineFileHandle: timelineHandle,
            styleFileHandle: styleHandle,
            lyricsFileHandle: lyricsHandle,
            arrayBuf,
            rawText,
            parsedData: parsedForMount,
            lyricsText,
            isJsonDirty,
            isLyricsDirty,
            playheadMs: (restoreOptions && restoreOptions.playheadMs) || 0
        });
        // Khi có disk bridge (.stockcut): giải đường dẫn thư mục dự án thật trên ổ đĩa trong nền để F5 nhớ link trực tiếp
        if (window.StockCutDiskBridge && typeof window.StockCutDiskBridge.isAvailable === 'function' && window.StockCutDiskBridge.isAvailable()) {
            const curRoot = (state.projectContext && state.projectContext.rootPath) || '';
            if (!curRoot && configFile) {
                window.StockCutDiskBridge.resolveFilePath(configFile.name, configFile.size || 0)
                    .then((cfgAbs) => {
                        if (!cfgAbs) return;
                        const resolvedRoot = cfgAbs.replace(/\\/g, '/').replace(/\/[^/]+$/, '');
                        if (!resolvedRoot) return;
                        if (state.projectContext && state.projectContext.name === dirHandle.name) {
                            state.projectContext.rootPath = resolvedRoot;
                            persistSessionProject(dirHandle.name, rawText, lyricsText, {
                                sourceType: 'handle',
                                rootPath: resolvedRoot,
                                isJsonDirty,
                                isLyricsDirty
                            }).catch(() => {});
                        }
                        window.StockCutDiskBridge.saveProject({
                            name: dirHandle.name,
                            rootPath: resolvedRoot,
                            projectData,
                            lyricsTxt: lyricsText,
                            playheadMs: (restoreOptions && restoreOptions.playheadMs) || 0
                        }).catch(() => {});
                    })
                    .catch(() => {});
            }
        }
    } catch (error) {
        UI.statusText.textContent = `Lỗi: ${error.message}`;
        if (rawText) UI.jsonEditor.value = rawText;
        console.error('[Project] Lỗi loadProjectFromHandle:', error);
    }
}
// 6. Mở thư mục từ FileList (<input type="file" webkitdirectory>) theo chuẩn 3 file
async function loadProjectFromFileList(fileList, restoreOptions = null) {
    if (!fileList || fileList.length === 0) return;
    const files = Array.from(fileList);
    const configFile = files.find(f => f.name.toLowerCase() === 'config.json');
    const templateFile = files.find(f => f.name.toLowerCase() === 'controls.json');
    const timelineFile = files.find(f => f.name.toLowerCase() === 'timeline.json');
    const styleFile = files.find(f => f.name.toLowerCase() === 'style.json');
    if (!configFile || !timelineFile) {
        alert('Thư mục dự án bắt buộc phải có config.json và timeline.json!');
        return;
    }
    try {
        resetActiveProjectSession(true);
        const lyricsFile = files.find(f => f.name.toLowerCase() === 'lyrics.txt');
        const [cfgTxt, tmplTxt, tlTxt, styleTxt, lyricsText] = await Promise.all([
            configFile.text(),
            templateFile ? templateFile.text() : Promise.resolve(''),
            timelineFile.text(),
            styleFile ? styleFile.text() : Promise.resolve(''),
            lyricsFile ? lyricsFile.text() : Promise.resolve('')
        ]);
        const parseJsonFile = (txt, fname, def) => {
            if (!txt || !txt.trim()) return def;
            try {
                return JSON.parse(txt);
            } catch (err) {
                throw new Error(`[Project] Invalid JSON in ${fname}: ${err.message}`);
            }
        };
        let cfgObj = parseJsonFile(cfgTxt, 'config.json', { aspectRatio: "original" });
        if (cfgObj && cfgObj.lyricSize !== undefined) delete cfgObj.lyricSize;
        const tmplObj = parseJsonFile(tmplTxt, 'controls.json', []);
        const tlObj = parseJsonFile(tlTxt, 'timeline.json', []);
        const styleObj = parseJsonFile(styleTxt, 'style.json', []);
        const projectData = { config: cfgObj, controls: tmplObj, timeline: tlObj, style: styleObj };
        const rawText = JSON.stringify(projectData, null, " ");
        const arrayBuf = new TextEncoder().encode(rawText).buffer;
        const folderName = (restoreOptions && restoreOptions.name) ||
            (configFile.webkitRelativePath ? configFile.webkitRelativePath.split('/')[0] : 'Project');
        let resolvedRootPath = (restoreOptions && restoreOptions.rootPath) || '';
        const pendingDiskFiles = [];
        for (const f of files) {
            const lower = f.name.toLowerCase();
            if (['config.json', 'controls.json', 'timeline.json', 'style.json', 'lyrics.txt'].includes(lower)) continue;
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
                    file: f,
                    blob: f,
                    absPath: diskAbsPath || '',
                    relPath: rel,
                    name: f.name,
                    byteLength: f.size || 0,
                    lastModified: f.lastModified || 0
                });
            }
            if (window.StockCutDiskBridge && !diskStreamUrl) {
                pendingDiskFiles.push({ f, rel });
            }
        }
        if (typeof clearSessionHandle === 'function' && (!restoreOptions || !restoreOptions.keepHandle)) {
            clearSessionHandle().catch(() => {});
        }
        await mountProjectPayload({
            name: folderName,
            sourceType: (restoreOptions && restoreOptions.sourceType) || 'filelist',
            baseUrl: (restoreOptions && restoreOptions.baseUrl) || '',
            rootPath: resolvedRootPath,
            dirHandle: (restoreOptions && restoreOptions.dirHandle) || null,
            arrayBuf,
            rawText,
            parsedData: projectData,
            lyricsText,
            isJsonDirty: !!(restoreOptions && restoreOptions.isJsonDirty),
            isLyricsDirty: !!(restoreOptions && restoreOptions.isLyricsDirty),
            playheadMs: (restoreOptions && restoreOptions.playheadMs) || 0
        });
        // Đăng ký đường dẫn ổ cứng (~/.stockcut) trong nền sau khi scene đã hiển thị
        if (window.StockCutDiskBridge && (!resolvedRootPath || pendingDiskFiles.length > 0)) {
            (async () => {
                try {
                    if (!resolvedRootPath) {
                        const cfgAbs = await window.StockCutDiskBridge.resolveFilePath(configFile.name, configFile.size || 0);
                        if (cfgAbs) {
                            resolvedRootPath = cfgAbs.replace(/\\/g, '/').replace(/\/[^/]+$/, '');
                            if (state.projectContext) state.projectContext.rootPath = resolvedRootPath;
                            window.StockCutDiskBridge.saveProject({
                                name: folderName,
                                rootPath: resolvedRootPath,
                                projectData,
                                lyricsTxt: lyricsText,
                                playheadMs: (restoreOptions && restoreOptions.playheadMs) || 0
                            }).catch(() => {});
                        }
                    }
                    await Promise.all(pendingDiskFiles.map(async ({ f, rel }) => {
                        const absPath = resolvedRootPath
                            ? `${resolvedRootPath}/${rel}`
                            : await window.StockCutDiskBridge.resolveFilePath(f.name, f.size || 0);
                        if (!absPath) return;
                        const diskUrl = window.StockCutDiskBridge.toFsUrl(absPath);
                        if (diskUrl && window.TimelineEngine && TimelineEngine.registerAssetBlob) {
                            TimelineEngine.registerAssetBlob(rel, diskUrl, {
                                file: f,
                                blob: f,
                                absPath,
                                relPath: rel,
                                name: f.name,
                                byteLength: f.size || 0,
                                lastModified: f.lastModified || 0
                            });
                        }
                        window.StockCutDiskBridge.addLink({
                            absPath,
                            name: f.name,
                            size: f.size || 0
                        }).catch(() => {});
                    }));
                } catch (_) {}
            })();
        }
    } catch (err) {
        UI.statusText.textContent = `Lỗi: ${err.message}`;
        console.error('[Project] Lỗi loadProjectFromFileList:', err);
    }
}
// 7. Nạp dự án trực tiếp từ payload ổ cứng ~/.stockcut (Zero Extra Network Round-Trips)
async function loadProjectFromDiskPayload(diskPayload, restoreOptions = null) {
    if (!diskPayload || !diskPayload.timeline) return false;
    try {
        resetActiveProjectSession(true);
        const projectName = diskPayload.name || 'Project';
        const rootPath = (diskPayload.rootPath || '').replace(/\\/g, '/');
        const baseUrl = `src/${encodeURIComponent(projectName)}`;
        const cfgObj = diskPayload.config || { aspectRatio: "original" };
        if (cfgObj && cfgObj.lyricSize !== undefined) delete cfgObj.lyricSize;
        const projectData = {
            config: cfgObj,
            controls: Array.isArray(diskPayload.controls) ? diskPayload.controls : [],
            timeline: Array.isArray(diskPayload.timeline) ? diskPayload.timeline : [],
            style: Array.isArray(diskPayload.style) ? diskPayload.style : []
        };
        let rawText = JSON.stringify(projectData, null, " ");
        let parsedForMount = projectData;
        let isJsonDirty = false;
        if (restoreOptions && restoreOptions.isJsonDirty && typeof restoreOptions.projectJson === 'string') {
            rawText = restoreOptions.projectJson;
            parsedForMount = null;
            isJsonDirty = true;
        }
        let lyricsText = typeof diskPayload.lyricsText === 'string' ? diskPayload.lyricsText : '';
        let isLyricsDirty = false;
        if (restoreOptions && restoreOptions.isLyricsDirty && typeof restoreOptions.lyricsTxt === 'string') {
            lyricsText = restoreOptions.lyricsTxt;
            isLyricsDirty = true;
        }
        const arrayBuf = new TextEncoder().encode(rawText).buffer;
        await mountProjectPayload({
            name: projectName,
            sourceType: 'disk',
            baseUrl,
            rootPath,
            dirHandle: null,
            arrayBuf,
            rawText,
            parsedData: parsedForMount,
            lyricsText,
            isJsonDirty,
            isLyricsDirty,
            playheadMs: (restoreOptions && restoreOptions.playheadMs) || 0
        });
        return true;
    } catch (err) {
        console.warn('[Project] Không thể nạp từ diskPayload:', err);
        return false;
    }
}
// 7b. Khôi phục phiên làm việc từ Snapshot nhẹ (Zero-Blob IndexedDB Fallback)
async function loadProjectFromSnapshot(snapshot, pendingDirHandle = null) {
    if (!snapshot || typeof snapshot.projectJson !== 'string') return false;
    let parsedSnapshot = null;
    try {
        parsedSnapshot = JSON.parse(snapshot.projectJson);
        if (!Array.isArray(parsedSnapshot.timeline)) return false;
    } catch (_) {
        return false;
    }
    const snapshotName = snapshot.name || 'Project';
    const sourceType = snapshot.sourceType || 'demo';
    const baseUrl = snapshot.baseUrl || (sourceType === 'demo' ? `src/${encodeURIComponent(snapshotName)}` : '');
    const rootPath = snapshot.rootPath || '';
    try {
        resetActiveProjectSession(true);
        const arrayBuf = new TextEncoder().encode(snapshot.projectJson).buffer;
        await mountProjectPayload({
            name: snapshotName,
            sourceType,
            baseUrl,
            rootPath,
            dirHandle: pendingDirHandle || null,
            arrayBuf,
            rawText: snapshot.projectJson,
            parsedData: parsedSnapshot,
            lyricsText: snapshot.lyricsTxt || '',
            isJsonDirty: !!snapshot.isJsonDirty,
            isLyricsDirty: !!snapshot.isLyricsDirty,
            playheadMs: snapshot.playheadMs || 0
        });
        return true;
    } catch (err) {
        console.warn('[Project] Không thể khôi phục từ snapshot:', err);
        return false;
    }
}
// 8. Nạp dự án từ thư mục src/ hoặc đường dẫn tuyệt đối trong ~/.stockcut/projects.json (100% Parallel, Zero WASM Wait!)
async function loadDemoProject(projectName = 'Hotel Room', restoreOptions = null) {
    const loadEpoch = _projectMountEpoch;
    try {
        // Ưu tiên nạp 1 chạm trực tiếp từ ổ cứng qua StockCutDiskBridge (1 request gộp cả 5 file)
        if (window.StockCutDiskBridge && typeof window.StockCutDiskBridge.loadProject === 'function') {
            const diskProj = await window.StockCutDiskBridge.loadProject(projectName);
            if (_projectMountEpoch !== loadEpoch) return;
            if (diskProj && await loadProjectFromDiskPayload(diskProj, restoreOptions)) {
                return;
            }
        }
        if (_projectMountEpoch !== loadEpoch) return;
        const baseUrl = `src/${encodeURIComponent(projectName)}`;
        const fetchJson = async (fileName) => {
            for (const p of [`${baseUrl}/${fileName}`, `/${baseUrl}/${fileName}`]) {
                try {
                    const res = await fetch(p);
                    if (res && res.ok) return await res.json();
                } catch (_) {}
            }
            return null;
        };
        const fetchLyrics = async () => {
            for (const lPath of [`${baseUrl}/lyrics.txt`, `/${baseUrl}/lyrics.txt`]) {
                try {
                    const lRes = await fetch(lPath);
                    if (lRes && lRes.ok) return await lRes.text();
                } catch (_) {}
            }
            return "";
        };
        const [cfgObj, tmplObj, tlObj, styleObj, fetchedLyrics] = await Promise.all([
            fetchJson('config.json'),
            fetchJson('controls.json'),
            fetchJson('timeline.json'),
            fetchJson('style.json'),
            fetchLyrics()
        ]);
        if (_projectMountEpoch !== loadEpoch) return;
        if (!cfgObj || !tlObj) {
            throw new Error(`Không thể nạp đủ các file cấu trúc cho dự án ${projectName}`);
        }
        if (cfgObj && cfgObj.lyricSize !== undefined) delete cfgObj.lyricSize;
        const projectData = {
            config: cfgObj || { aspectRatio: "original" },
            controls: tmplObj || [],
            timeline: Array.isArray(tlObj) ? tlObj : [],
            style: Array.isArray(styleObj) ? styleObj : []
        };
        let rawText = JSON.stringify(projectData, null, " ");
        let parsedForMount = projectData;
        let isJsonDirty = false;
        if (restoreOptions && restoreOptions.isJsonDirty && typeof restoreOptions.projectJson === 'string') {
            rawText = restoreOptions.projectJson;
            parsedForMount = null;
            isJsonDirty = true;
        }
        const arrayBuf = new TextEncoder().encode(rawText).buffer;
        let lyricsText = fetchedLyrics || "";
        resetActiveProjectSession(true);
        let isLyricsDirty = false;
        if (restoreOptions && restoreOptions.isLyricsDirty && typeof restoreOptions.lyricsTxt === 'string') {
            lyricsText = restoreOptions.lyricsTxt;
            isLyricsDirty = true;
        }
        await mountProjectPayload({
            name: projectName,
            sourceType: 'demo',
            baseUrl,
            rootPath: '',
            dirHandle: null,
            arrayBuf,
            rawText,
            parsedData: parsedForMount,
            lyricsText,
            isJsonDirty,
            isLyricsDirty,
            playheadMs: (restoreOptions && restoreOptions.playheadMs) || 0
        });
    } catch (err) {
        console.warn('[Project] Không thể tự động nạp dự án demo:', err);
    }
}
// 9. Click handler cho nút Open Folder (hỗ trợ showDirectoryPicker & fallback input)
async function handleOpenFolderClick() {
    try {
        if (window.showDirectoryPicker) {
            try {
                const dirHandle = await window.showDirectoryPicker();
                await loadProjectFromHandle(dirHandle);
                return;
            } catch (err) {
                if (err && err.name === 'AbortError') return;
                console.warn('[Project] showDirectoryPicker không thành công, chuyển sang fallback input:', err);
            }
        }
    } catch (e) {
        console.warn('[Project] showDirectoryPicker ngoại lệ:', e);
    }
    const fallbackInput = document.getElementById('fallback-folder-input');
    if (fallbackInput) {
        fallbackInput.value = '';
        fallbackInput.click();
    }
}
function setupDefaultLoadBtn() {
    if (!UI.loadBtn) return;
    UI.loadBtn.textContent = "Open Folder";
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
// 10. Tách biệt 2 pha khởi động:
//   - Pha 1 (Global Web Startup Resources): tải WASM + disk bootstrap + kho hiệu ứng (effects/index.json) ĐÚNG 1 LẦN khi mở web,
//     chạy song song và độc lập hoàn toàn với JSON dự án.
//   - Pha 2 (Project JSON Load): mountProjectPayload chỉ biên dịch JSON & nạp tài nguyên riêng của dự án.
let _globalWebResourcesBooted = false;
function bootstrapGlobalWebResources() {
    if (_globalWebResourcesBooted) return;
    _globalWebResourcesBooted = true;
    // Tiền nạp danh mục hiệu ứng toàn cục (effects/index.json) ngay lúc khởi động web — không chặn luồng mở dự án
    if (window.EffectsCatalog && typeof window.EffectsCatalog.hydrateIndex === 'function') {
        window.EffectsCatalog.hydrateIndex().catch(() => {});
    } else if (window.WasmBridge && window.WasmBridge.fxRegistry && typeof window.WasmBridge.fxRegistry.fetchEffectIndex === 'function') {
        window.WasmBridge.fxRegistry.fetchEffectIndex(false).catch(() => {});
    }
}

async function initProjectSession() {
    const bootEpoch = _projectMountEpoch;
    setupDefaultLoadBtn();
    setupFallbackFolderInput();
    // Pha 1: Khởi chạy nạp tài nguyên toàn cục song song ngay lập tức (tách khỏi load JSON dự án)
    // VÀ KHÔNG CHỜ Main Thread WASM trước khi khôi phục phiên -> Worker C++ nhận JSON ngay khi I/O xong (~2-5ms)!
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
    // Start handle lookup lazily only if needed — NEVER block activeProject boot on IndexedDB handle store!
    const [boot, snapshot] = await Promise.all([bootPromise, snapshotPromise]);
    // Abort auto-boot if a project was already mounted explicitly while awaiting startup I/O
    if (_projectMountEpoch !== bootEpoch) return;
    // Ưu tiên 1: Nạp tức thì từ ~/.stockcut/bootstrap (0 extra HTTP round-trips, đọc thẳng từ ổ cứng)
    if (boot && boot.activeProject) {
        const ws = boot.workspace || {};
        const matchSnap = (snapshot && snapshot.name === boot.activeProject.name) ? snapshot : null;
        const restoreOpts = {
            playheadMs: (matchSnap && matchSnap.playheadMs) || ws.playheadMs || 0,
            isJsonDirty: !!(matchSnap && matchSnap.isJsonDirty),
            projectJson: matchSnap ? matchSnap.projectJson : undefined,
            isLyricsDirty: !!(matchSnap && matchSnap.isLyricsDirty),
            lyricsTxt: matchSnap ? matchSnap.lyricsTxt : undefined
        };
        if (await loadProjectFromDiskPayload(boot.activeProject, restoreOpts)) {
            return;
        }
    }
    // Trường hợp 2: Phiên trước là dự án Demo (ví dụ Hotel Room, Cupid)
    if (snapshot && snapshot.sourceType === 'demo') {
        if (await loadProjectFromSnapshot(snapshot, null)) {
            return;
        }
    }
    // Trường hợp 3: Phiên trước mở từ DirectoryHandle (chỉ tra cứu khi Trường hợp 1 & 2 không khớp)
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
            if (state.ram && state.ram.projectJson) return;
        } else if (snapshot) {
            state.pendingDirHandle = handle;
            if (await loadProjectFromSnapshot(snapshot, null)) {
                return;
            }
        }
    }
    // Trường hợp 4: Phiên trước mở từ FileList hoặc Snapshot độc lập
    if (snapshot && await loadProjectFromSnapshot(snapshot, null)) {
        return;
    }
    setupDefaultLoadBtn();
    if (!state.ram || !state.ram.projectJson) {
        await loadDemoProject('Hotel Room');
    }
}
// Lưu nhanh vị trí playhead khi người dùng reload / đóng tab
window.addEventListener('beforeunload', () => {
    if (state.ram && state.ram.projectJson) {
        persistSessionProject(state.sessionProjectName, state.ram.projectJson, state.ram.lyricsTxt);
    }
});
// Gắn sự kiện đồng bộ ngay lập tức
setupDefaultLoadBtn();
setupFallbackFolderInput();
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initProjectSession);
} else {
    initProjectSession();
}
// Xuất các hàm ra global
window.loadProjectFromHandle = loadProjectFromHandle;
window.loadProjectFromFileList = loadProjectFromFileList;
window.loadProjectFromDiskPayload = loadProjectFromDiskPayload;
window.loadDemoProject = loadDemoProject;
window.loadProjectFromSnapshot = loadProjectFromSnapshot;
window.persistSessionProject = persistSessionProject;
window.setupDefaultLoadBtn = setupDefaultLoadBtn;
window.handleOpenFolderClick = handleOpenFolderClick;
window.registerProjectBaseUrlAssets = registerProjectBaseUrlAssets;
