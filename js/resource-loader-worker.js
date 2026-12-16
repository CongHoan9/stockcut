// ============================================================================
// js/resource-loader-worker.js — Multi-Threaded Async Resource Loader Worker
//   • Runs in a dedicated Web Worker pool (2-4 threads).
//   • Reads directly from disk (File/Blob/FileSystemFileHandle) or fetch(url).
//   • Decodes ImageBitmap off-thread & transfers zero-copy [ImageBitmap] / [ArrayBuffer].
//   • Never throws or logs noisy errors on missing/unlinked files; reports { ok: false }.
// ============================================================================
'use strict';

async function readBlobFromSource(fileOrHandle, url) {
    if (fileOrHandle) {
        try {
            if (fileOrHandle instanceof Blob) return fileOrHandle;
            if (typeof fileOrHandle.getFile === 'function') {
                return await fileOrHandle.getFile();
            }
        } catch (_) {
            // Fall through to URL fetch if handle is temporarily unavailable
        }
    }
    if (!url || typeof fetch !== 'function') return null;
    try {
        const resp = await fetch(url);
        if (!resp || !resp.ok) return null;
        return await resp.blob();
    } catch (_) {
        return null;
    }
}

self.onmessage = async function (e) {
    const msg = e.data;
    if (!msg || msg.id === undefined) return;
    const { id, loadType, url, fileOrHandle, resizeW, resizeH } = msg;

    try {
        const blob = await readBlobFromSource(fileOrHandle || null, url || '');
        if (!blob) {
            self.postMessage({ id, ok: false, reason: 'unavailable' });
            return;
        }

        if (loadType === 'bitmap') {
            if (typeof createImageBitmap !== 'function') {
                self.postMessage({ id, ok: false, reason: 'no_createImageBitmap' });
                return;
            }
            const opts = { premultiplyAlpha: 'premultiply', colorSpaceConversion: 'none' };
            if (resizeW > 0 && resizeH > 0) {
                opts.resizeWidth = resizeW | 0;
                opts.resizeHeight = resizeH | 0;
                opts.resizeQuality = 'high';
            }
            const bmp = await createImageBitmap(blob, opts);
            if (!bmp) {
                self.postMessage({ id, ok: false, reason: 'decode_failed' });
                return;
            }
            self.postMessage({ id, ok: true, bitmap: bmp }, [bmp]);
            return;
        }

        const buf = await blob.arrayBuffer();
        if (!buf || buf.byteLength === 0) {
            self.postMessage({ id, ok: false, reason: 'empty_buffer' });
            return;
        }
        self.postMessage({ id, ok: true, buffer: buf }, [buf]);
    } catch (err) {
        self.postMessage({ id, ok: false, reason: (err && err.message) ? err.message : 'load_error' });
    }
};
