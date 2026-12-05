// ============================================================================
// SINGLE-SOURCE-OF-TRUTH MASTER CLOCK ADAPTER (C++ SharedState / Clock)
//   - Zero duplicate JS clock: all play/pause/seek/rate/time reads & writes go
//     directly through `WasmBridge.clock` (C++ 64-byte seqlock Clock).
//   - `ensureVirtualClock()` returns a live SSOT accessor proxy (no JS shadow copy).
//   - `WorkerPresenter.syncPlaybackState()` receives play/pause flag only.
// ============================================================================
let _bootPendingTimeMs = 0;
let _bootPendingRate = 1;
let _lastRafTime = 0;
let _hiddenAt = 0;

function hasNativeClock() {
    return Boolean(window.WasmBridge && typeof window.WasmBridge.isReady === 'function' && window.WasmBridge.isReady() && window.WasmBridge.clock);
}

const _ssotClockProxy = {
    get playing() {
        return hasNativeClock() ? (window.WasmBridge.clock.getState() === 1) : false;
    },
    set playing(v) {
        if (!hasNativeClock()) return;
        if (v) window.WasmBridge.clock.play();
        else window.WasmBridge.clock.pause();
    },
    get baseMs() {
        return hasNativeClock() ? window.WasmBridge.clock.getTime() : _bootPendingTimeMs;
    },
    set baseMs(ms) {
        const clamped = Math.max(0, Number(ms) || 0);
        _bootPendingTimeMs = clamped;
        if (hasNativeClock()) window.WasmBridge.clock.seek(clamped);
    },
    get rate() {
        return hasNativeClock() ? window.WasmBridge.clock.getRate() : _bootPendingRate;
    },
    set rate(r) {
        const next = Math.max(0.05, Math.min(16, Number(r) || 1));
        _bootPendingRate = next;
        if (hasNativeClock()) window.WasmBridge.clock.setRate(next);
    }
};

function ensureVirtualClock() {
    return _ssotClockProxy;
}

function notifyWorkerPlaybackState(playing, timeMs, invalidate = false) {
    const wp = window.CanvasCompositor && window.CanvasCompositor.WorkerPresenter;
    if (wp && typeof wp.syncPlaybackState === 'function') {
        wp.syncPlaybackState(!!playing, Number(timeMs) || 0, !!invalidate);
    }
}

function startVirtualClock(fromMs) {
    const startMs = Math.max(0, Number(fromMs) || 0);
    const rate = parseFloat((typeof UI !== 'undefined' && UI.speedSelect) ? UI.speedSelect.value : 1) || 1;
    const durMs = getProjectDurationMs();
    _lastRafTime = performance.now();
    _hiddenAt = 0;
    state.isPlaying = true;
    state.sceneValid = false;

    // C++ SSOT Master Clock is the SOLE time owner
    if (hasNativeClock()) {
        window.WasmBridge.clock.setDuration(durMs);
        window.WasmBridge.clock.setRate(rate);
        window.WasmBridge.clock.seek(startMs);
        window.WasmBridge.clock.play();
    } else {
        _bootPendingTimeMs = startMs;
        _bootPendingRate = rate;
    }

    if (typeof UI !== 'undefined' && UI.mediaPlayer && UI.mediaPlayer.src) {
        UI.mediaPlayer.playbackRate = rate;
        const target = startMs / 1000;
        if (UI.mediaPlayer.readyState >= 1 && Math.abs(UI.mediaPlayer.currentTime - target) > 0.05) {
            UI.mediaPlayer.currentTime = target;
        }
        const playPromise = UI.mediaPlayer.play();
        if (playPromise && typeof playPromise.catch === 'function') {
            playPromise.catch((err) => {
                console.warn('[Clock] mediaPlayer.play rejected:', err && err.message ? err.message : err);
            });
        }
    }
    if (window.TimelineEngine && TimelineEngine.setPlaybackRate) {
        TimelineEngine.setPlaybackRate(rate);
    }
    if (window.TimelineEngine && TimelineEngine.syncMedia) {
        TimelineEngine.syncMedia(startMs, true);
    }
    notifyWorkerPlaybackState(true, startMs, true);
}

function stopVirtualClock() {
    const stoppedMs = getAccurateTimeMs();
    state.isPlaying = false;
    if (state.animationFrameId) {
        cancelAnimationFrame(state.animationFrameId);
        state.animationFrameId = 0;
    }
    if (hasNativeClock()) {
        window.WasmBridge.clock.pause();
    }
    const wp = window.CanvasCompositor && window.CanvasCompositor.WorkerPresenter;
    if (wp && typeof wp.setPlaybackLoopActive === 'function') {
        wp.setPlaybackLoopActive(false);
    }
    notifyWorkerPlaybackState(false, stoppedMs, false);
    if (typeof UI !== 'undefined' && UI.mediaPlayer && !UI.mediaPlayer.paused) {
        UI.mediaPlayer.pause();
    }
    if (window.TimelineEngine && TimelineEngine.pauseMedia) {
        TimelineEngine.pauseMedia();
    }
}

function startPlaybackRafLoop() {
    if (!ensureVirtualClock().playing) return;
    if (state.animationFrameId) {
        cancelAnimationFrame(state.animationFrameId);
        state.animationFrameId = 0;
    }
    _lastRafTime = performance.now();
    const wpInit = window.CanvasCompositor && window.CanvasCompositor.WorkerPresenter;
    if (wpInit && typeof wpInit.setPlaybackLoopActive === 'function') {
        wpInit.setPlaybackLoopActive(true);
    }
    const loop = (rafTime) => {
        if (!ensureVirtualClock().playing) {
            state.animationFrameId = 0;
            const wpStop = window.CanvasCompositor && window.CanvasCompositor.WorkerPresenter;
            if (wpStop && typeof wpStop.setPlaybackLoopActive === 'function') {
                wpStop.setPlaybackLoopActive(false);
            }
            return;
        }
        const curRaf = rafTime || performance.now();
        const deltaMs = Math.max(0, Math.min(100, curRaf - _lastRafTime));
        _lastRafTime = curRaf;
        if (state.isExporting) {
            state.animationFrameId = requestAnimationFrame(loop);
            return;
        }
        const prevMs = getAccurateTimeMs();
        if (hasNativeClock()) {
            window.WasmBridge.clock.tickPreview(deltaMs);
        }
        let timeMs = getAccurateTimeMs();
        const durMs = getProjectDurationMs();
        if (timeMs >= durMs || (prevMs > 0 && timeMs < prevMs)) {
            if (window.TimelineEngine && typeof window.TimelineEngine.resetRenderStats === 'function') {
                window.TimelineEngine.resetRenderStats();
            }
            startVirtualClock(0);
            timeMs = 0;
        }
        const wp = window.CanvasCompositor && window.CanvasCompositor.WorkerPresenter;
        if (!wp || !wp.isActive || !wp.isActive() || !wp.ready) {
            throw new Error('[Clock] WorkerPresenter must be active during playback.');
        }
        wp.presentLatestFrame(curRaf, true);
        updateFrame(timeMs, { uiOnly: true });
        wp.pumpPlaybackFrame(timeMs, ensureVirtualClock().rate, durMs);
        state.animationFrameId = requestAnimationFrame(loop);
    };
    state.animationFrameId = requestAnimationFrame(loop);
}

function toggleVirtualPlay() {
    if (!hasNativeClock()) {
        console.warn('[Clock] WebAssembly Core chưa sẵn sàng, vui lòng đợi giây lát...');
        return;
    }
    const clk = ensureVirtualClock();
    if (clk.playing) {
        stopVirtualClock();
        updateFrame(getAccurateTimeMs());
    } else {
        const dur = getProjectDurationMs();
        const cur = getAccurateTimeMs();
        startVirtualClock(cur >= dur ? 0 : cur);
        startPlaybackRafLoop();
    }
    updateVirtualPlayBtn();
}

function updateVirtualPlayBtn() {
    const playing = ensureVirtualClock().playing;
    if (typeof UI !== 'undefined' && UI.virtualPlayBtn) {
        UI.virtualPlayBtn.classList.toggle('is-playing', playing);
    }
}

function fmtClock(ms) {
    const t = Math.max(0, Math.floor(ms / 1000));
    return Math.floor(t / 60) + ':' + String(t % 60).padStart(2, '0');
}

window.addEventListener('wasm-ready', () => {
    if (hasNativeClock()) {
        window.WasmBridge.clock.setDuration(getProjectDurationMs());
        window.WasmBridge.clock.setRate(_bootPendingRate);
        if (_bootPendingTimeMs > 0) window.WasmBridge.clock.seek(_bootPendingTimeMs);
    }
    if (typeof UI !== 'undefined') {
        if (UI.virtualPlayBtn) UI.virtualPlayBtn.disabled = false;
        if (UI.virtualSeek) UI.virtualSeek.disabled = false;
    }
});

let virtualPlayerReady = false;
function initVirtualPlayerUI() {
    if (typeof UI === 'undefined' || !UI.playerControls) return;
    UI.playerControls.classList.add('is-ready');
    UI.virtualPlayBtn.disabled = false;
    UI.virtualSeek.disabled = false;
    updateVirtualPlayBtn();
    if (virtualPlayerReady) return;
    virtualPlayerReady = true;
    const btn = UI.virtualPlayBtn, time = UI.virtualTime, seek = UI.virtualSeek;
    btn.addEventListener('click', toggleVirtualPlay);
    document.addEventListener('visibilitychange', () => {
        const clk = ensureVirtualClock();
        if (document.visibilityState !== 'visible') {
            if (clk.playing) _hiddenAt = performance.now();
            return;
        }
        if (!clk.playing) {
            _hiddenAt = 0;
            return;
        }
        const now = performance.now();
        const dur = getProjectDurationMs();
        const rate = clk.rate;
        const mediaTime = window.TimelineEngine && TimelineEngine.getPlaybackMediaTimeMs
            ? TimelineEngine.getPlaybackMediaTimeMs()
            : null;
        let targetMs = getAccurateTimeMs();
        if (mediaTime !== null && Number.isFinite(mediaTime) && mediaTime > 0) {
            targetMs = mediaTime;
        } else if (_hiddenAt > 0) {
            targetMs += (now - _hiddenAt) * rate;
        }
        if (dur > 0 && targetMs >= dur) {
            targetMs = targetMs % dur;
        }
        _lastRafTime = now;
        _hiddenAt = 0;
        if (hasNativeClock()) {
            window.WasmBridge.clock.setDuration(dur);
            window.WasmBridge.clock.setRate(rate);
            window.WasmBridge.clock.seek(targetMs);
            window.WasmBridge.clock.play();
        }
        notifyWorkerPlaybackState(true, targetMs, true);
        updateFrame(targetMs, { uiOnly: true });
    });
    let dragging = false;
    let wasPlayingBeforeDrag = false;
    seek.addEventListener('pointerdown', () => {
        dragging = true;
        state.isScrubbing = true;
        wasPlayingBeforeDrag = ensureVirtualClock().playing;
        if (wasPlayingBeforeDrag) stopVirtualClock();
    });
    seek.addEventListener('pointerup', () => {
        if (!dragging) return;
        dragging = false;
        state.isScrubbing = false;
        const targetMs = (seek.value / 1000) * getProjectDurationMs();
        if (wasPlayingBeforeDrag) {
            startVirtualClock(targetMs);
            startPlaybackRafLoop();
        }
    });
    seek.addEventListener('input', () => {
        const targetMs = (seek.value / 1000) * getProjectDurationMs();
        seek.style.setProperty('--seek-pct', (seek.value / 10) + '%');
        if (window.CanvasCompositor && window.CanvasCompositor.invalidateScene) {
            window.CanvasCompositor.invalidateScene('SEEK');
        }
        ensureVirtualClock().baseMs = targetMs;
        updateFrame(targetMs, { interactive: true });
        time.textContent = fmtClock(targetMs) + ' / ' + fmtClock(getProjectDurationMs());
    });
    seek.addEventListener('change', () => {
        if (dragging) return;
        state.isScrubbing = false;
        seek.style.setProperty('--seek-pct', (seek.value / 10) + '%');
        const targetMs = (seek.value / 1000) * getProjectDurationMs();
        if (wasPlayingBeforeDrag) {
            startVirtualClock(targetMs);
            startPlaybackRafLoop();
        }
    });
    if (UI.speedSelect) {
        const onSpeedChange = () => {
            const clk = ensureVirtualClock();
            const newRate = parseFloat(UI.speedSelect.value) || 1;
            const curMs = getAccurateTimeMs();
            clk.rate = newRate;
            if (window.TimelineEngine && TimelineEngine.setPlaybackRate) {
                TimelineEngine.setPlaybackRate(newRate);
            }
            if (clk.playing) {
                notifyWorkerPlaybackState(true, curMs, false);
            }
            updateFrame(curMs, clk.playing ? { uiOnly: true } : null);
        };
        UI.speedSelect.addEventListener('change', onSpeedChange);
        UI.speedSelect.addEventListener('input', onSpeedChange);
    }
    // Phím tắt Spacebar bật/tắt phát/dừng toàn hệ thống
    window.addEventListener('keydown', (e) => {
        const tag = (e.target && e.target.tagName) || '';
        const isTyping = tag === 'TEXTAREA' || tag === 'INPUT' || tag === 'SELECT' || (e.target && e.target.isContentEditable);
        if (isTyping) return;
        if (e.code === 'Space' || e.key === ' ') {
            e.preventDefault();
            toggleVirtualPlay();
        }
    });
    state.virtualUiTimer = setInterval(() => {
        const dur = getProjectDurationMs();
        const cur = Math.min(getAccurateTimeMs(), dur);
        time.textContent = fmtClock(cur) + ' / ' + fmtClock(dur);
        if (!dragging && dur > 0) {
            seek.value = Math.round(cur / dur * 1000);
            seek.style.setProperty('--seek-pct', (cur / dur * 100) + '%');
        }
        updateVirtualPlayBtn();
    }, 100);
}
// Tổng thời lượng dự án (ms): nguồn từ native project compiler hoặc config
function getProjectDurationMs() {
    let d = (window.TimelineEngine && TimelineEngine.getDurationMs()) || 0;
    if (state.config && state.config.durationMs > d) d = state.config.durationMs;
    if (d > 0) return d;
    const abiDef = (window.WasmBridge && window.WasmBridge.abi && window.WasmBridge.abi.limits && window.WasmBridge.abi.limits.defaultDurationMs) || 0;
    return abiDef > 0 ? abiDef : 30000;
}
// 3. Đồng hồ dự án: luôn là đồng hồ C++ Wasm (Zero-Copy từ Shared Memory 0ns)
function getAccurateTimeMs() {
    if (window.WasmBridge && typeof window.WasmBridge.isReady === 'function' && window.WasmBridge.isReady() && window.WasmBridge.clock) {
        return window.WasmBridge.clock.getTime();
    }
    return (window.state && window.state.currentTime) || 0.0;
}
// Mở khoá điều khiển player ngay khi nạp trang
if (typeof document !== 'undefined') {
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', initVirtualPlayerUI);
    } else {
        initVirtualPlayerUI();
    }
}
// User-gesture unlocker cho âm thanh trình duyệt
function unlockAudioEngineGesture() {
    if (window.TimelineEngine && TimelineEngine.unlockAudio) {
        TimelineEngine.unlockAudio();
    }
}
window.addEventListener('click', unlockAudioEngineGesture, { passive: true });
window.addEventListener('keydown', unlockAudioEngineGesture, { passive: true });
window.addEventListener('pointerdown', unlockAudioEngineGesture, { passive: true });
