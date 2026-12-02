// ============================================================================
// SELECTION TOOL (CHẾ ĐỘ CON TRỎ CHUỘT / POINTER SELECTION - VIEW ONLY / DEBUG)
//   - Single Unified Contract: Mọi thao tác hit-test, marquee & vẽ viền đều đi
//     qua `window.EngineClient.selection` (0 rẽ nhánh Worker vs Main Thread).
//   - C++ Independent Internal Engine Core (GEMINI.md Rule 9: JS Zero-Business)
//   - Chặn 100% di chuyển và xóa: Không can thiệp sửa đổi timeline, không do_edit.
//   - 100% Direct C++ WebGL Overlay: Toàn bộ đường kẻ viền được vẽ trực tiếp đè lên
//     khung hình hiện tại qua WebGL Shader trong C++ Render.
//   - Triệt tiêu 100% xáo trộn DOM: Không tạo/sửa đổi thẻ DOM hay SVG nào trên stage.
//   - Zero Export Contamination: Khâu xuất video (Export) tuyệt đối không sót line nào.
//   - Tự động xóa mọi line (unfocus) ngay khi thao tác ra ngoài hoặc click vùng trống.
// ============================================================================

(function (window) {
    'use strict';

    const SelectionTool = {
        selectedIndices: new Set(), // Set của top-level item index trong timeline hiện hành
        isMarquee: false,
        marqueeStart: { x: 0, y: 0 },
        marqueeCurrent: { x: 0, y: 0 },
        marqueeClientStart: { x: 0, y: 0 },
        _opSeq: 0,
        _marqueeInFlight: false,
        _pendingMarquee: null,
        _marqueeDragged: false,

        init() {
            this.bindEvents();
        },

        getStageDimensions() {
            const rc = (window.state && window.state.renderConfig) || { baseW: 1920, baseH: 1080 };
            const bw = rc.baseW || 1920;
            const bh = rc.baseH || 1080;
            return { w: bw, h: bh };
        },

        getDisplayScale() {
            const vp = (typeof UI !== 'undefined' && UI.viewport) || document.getElementById('render-viewport');
            if (!vp) return 1.0;
            const rect = vp.getBoundingClientRect();
            const { w } = this.getStageDimensions();
            return (rect && rect.width > 0 && w > 0) ? (rect.width / w) : 1.0;
        },

        getOverlayOpts() {
            const { w, h } = this.getStageDimensions();
            const displayScale = this.getDisplayScale();
            // Constant screen line thickness of 2.0px regardless of zoom, pan, or resize
            const lineThick = (displayScale > 0.001) ? (2.0 / displayScale) : 2.0;
            return { stageW: w, stageH: h, lineThick };
        },

        updateMarqueeBox(clientX0, clientY0, clientX1, clientY1) {
            const box = document.getElementById('selection-marquee-box');
            if (!box) return;
            const stage = (typeof UI !== 'undefined' && UI.fullscreenStage) || document.getElementById('fullscreen-stage') || document.body;
            const stageRect = stage.getBoundingClientRect();
            const left = Math.min(clientX0, clientX1) - stageRect.left;
            const top = Math.min(clientY0, clientY1) - stageRect.top;
            const width = Math.abs(clientX1 - clientX0);
            const height = Math.abs(clientY1 - clientY0);
            box.style.left = left + 'px';
            box.style.top = top + 'px';
            box.style.width = width + 'px';
            box.style.height = height + 'px';
            box.style.display = 'block';
        },

        hideMarqueeBox() {
            const box = document.getElementById('selection-marquee-box');
            if (box) {
                box.style.display = 'none';
                box.style.width = '0px';
                box.style.height = '0px';
            }
        },

        clientToStage(clientX, clientY) {
            const vp = (typeof UI !== 'undefined' && UI.viewport) || document.getElementById('render-viewport');
            if (!vp) return { x: 0, y: 0 };
            const rect = vp.getBoundingClientRect();
            const { w, h } = this.getStageDimensions();
            const x = ((clientX - rect.left) / rect.width) * w;
            const y = ((clientY - rect.top) / rect.height) * h;
            return { x, y };
        },

        hitTest(stageX, stageY, additive = false) {
            const client = window.EngineClient;
            if (!client || !client.selection) return Promise.resolve({ hit: -1, indices: [] });
            const opts = this.getOverlayOpts();
            opts.additive = !!additive;
            return client.selection.hitTest(stageX, stageY, opts);
        },

        marqueeHitTest(x0, y0, x1, y1) {
            const client = window.EngineClient;
            if (!client || !client.selection) return Promise.resolve({ indices: [] });
            return client.selection.marqueeHitTest(x0, y0, x1, y1, this.getOverlayOpts());
        },

        renderOutlines() {
            const client = window.EngineClient;
            if (!client || !client.selection) return;
            const opts = this.getOverlayOpts();
            if (this.selectedIndices.size === 0) {
                client.selection.clear(opts.stageW, opts.stageH);
                return;
            }
            client.selection.set(Array.from(this.selectedIndices), opts);
        },

        _dispatchMarquee(x0, y0, x1, y1, opSeq) {
            const client = window.EngineClient;
            if (!client || !client.selection) return;
            if (this._marqueeInFlight) {
                this._pendingMarquee = { x0, y0, x1, y1, opSeq };
                return;
            }
            this._marqueeInFlight = true;
            client.selection.marqueeHitTest(x0, y0, x1, y1, this.getOverlayOpts()).then((res) => {
                this._marqueeInFlight = false;
                if (res && opSeq === this._opSeq && Array.isArray(res.indices)) {
                    this.selectedIndices = new Set(res.indices);
                }
                if (this._pendingMarquee) {
                    const next = this._pendingMarquee;
                    this._pendingMarquee = null;
                    if (next.opSeq === this._opSeq) {
                        this._dispatchMarquee(next.x0, next.y0, next.x1, next.y1, next.opSeq);
                    }
                }
            });
        },

        clearSelection() {
            this._opSeq++;
            this._pendingMarquee = null;
            this._marqueeDragged = false;
            this.selectedIndices.clear();
            this.isMarquee = false;
            this.hideMarqueeBox();
            const client = window.EngineClient;
            if (client && client.selection) {
                const { w, h } = this.getStageDimensions();
                client.selection.clear(w, h);
            }
        },

        onFrameUpdate() {
            const client = window.EngineClient;
            if (client && client.selection) {
                client.selection.onFrameUpdate();
            }
        },

        syncViewBox() {
            // Khi zoom / pan viewport thay đổi, cập nhật lại viền để độ dày đường kẻ luôn cố định 2.0px trên màn hình
            if (this.selectedIndices.size > 0) {
                this.renderOutlines();
            }
        },

        bindEvents() {
            const getStage = () => (typeof UI !== 'undefined' && UI.fullscreenStage) || document.getElementById('fullscreen-stage') || (typeof UI !== 'undefined' && UI.viewport) || document.getElementById('render-viewport');
            const stage = getStage();

            // 1. Nhận sự kiện mousedown trực tiếp trên stage (#fullscreen-stage hoặc #render-viewport)
            // Tuyệt đối không cho phép thao tác xuyên UI khi bấm vào header, tabs, resizer, hoặc các overlay drawers
            const handleStageMouseDown = (e) => {
                if (window.state && window.state.viewportTool !== 'pointer') return;
                if (window.tempSpaceHand) return;
                if (e.button !== 0) return; // Chỉ nhận chuột trái

                const currentStage = getStage();
                if (!currentStage) return;

                // Chặn thao tác nếu target là các thành phần UI (nút bấm, input, tabs, resizer, drawers)
                if (e.target.closest('button, input, select, textarea, .debug-inspector-panel, .debug-drawer-body, .debug-resizer, .drawer, .modal, .viewport-tool-btn, .tab-btn')) {
                    return;
                }

                // Chặn click xuyên UI nếu tại tọa độ chuột (clientX, clientY) có phần tử overlay nằm trên stage
                const topEl = document.elementFromPoint(e.clientX, e.clientY);
                if (topEl && !currentStage.contains(topEl)) {
                    return;
                }

                const currentVp = (typeof UI !== 'undefined' && UI.viewport) || document.getElementById('render-viewport');
                const vpRect = currentVp ? currentVp.getBoundingClientRect() : null;

                const isInsideViewport = vpRect ? (
                    e.clientX >= vpRect.left &&
                    e.clientX <= vpRect.right &&
                    e.clientY >= vpRect.top &&
                    e.clientY <= vpRect.bottom
                ) : false;

                const stagePos = this.clientToStage(e.clientX, e.clientY);
                const opSeq = ++this._opSeq;
                this._pendingMarquee = null;
                this._marqueeDragged = false;
                const additive = !!(e.shiftKey || e.ctrlKey || e.metaKey);

                if (isInsideViewport) {
                    this.isMarquee = true;
                    this.marqueeStart = { x: stagePos.x, y: stagePos.y };
                    this.marqueeCurrent = { x: stagePos.x, y: stagePos.y };
                    this.marqueeClientStart = { x: e.clientX, y: e.clientY };

                    this.hitTest(stagePos.x, stagePos.y, additive).then((res) => {
                        if (!res || opSeq !== this._opSeq || this._marqueeDragged) return;
                        if (Array.isArray(res.indices)) {
                            this.selectedIndices = new Set(res.indices);
                        }
                        if (res.hit !== -1) {
                            this.isMarquee = false;
                            this.hideMarqueeBox();
                        }
                    });
                } else {
                    // Click vào nền cha letterbox stage (ngoài canvas viewport):
                    // Unfocus xóa mọi line và cho phép vẽ khoảng chọn marquee
                    this.clearSelection();
                    this._opSeq = opSeq;
                    this.isMarquee = true;
                    this.marqueeStart = { x: stagePos.x, y: stagePos.y };
                    this.marqueeCurrent = { x: stagePos.x, y: stagePos.y };
                    this.marqueeClientStart = { x: e.clientX, y: e.clientY };
                    this.updateMarqueeBox(e.clientX, e.clientY, e.clientX, e.clientY);
                }

                e.preventDefault();
            };

            if (stage) {
                stage.addEventListener('mousedown', handleStageMouseDown);
            } else {
                // Fallback nếu stage gắn muộn
                document.addEventListener('DOMContentLoaded', () => {
                    const lateStage = getStage();
                    if (lateStage) lateStage.addEventListener('mousedown', handleStageMouseDown);
                });
            }

            // 2. Unfocus / Click outside: Lắng nghe trên document CHỈ để hủy chọn khi click ra ngoài
            // Tuyệt đối KHÔNG gọi hitTest, KHÔNG vẽ marquee, và KHÔNG preventDefault làm ảnh hưởng UI
            document.addEventListener('mousedown', (e) => {
                if (this.selectedIndices.size === 0) return;
                if (e.button !== 0) return;

                const currentStage = getStage();
                if (currentStage && currentStage.contains(e.target)) return;

                // Không hủy chọn khi click vào thanh debug inspector để user có thể kiểm tra Layers/Telemetry của layer đã chọn
                if (e.target.closest('#debug-inspector-panel, .debug-drawer-body, .debug-resizer')) {
                    return;
                }

                // Click ra bên ngoài stage vào các panel khác -> Hủy chọn gọn gàng
                this.clearSelection();
            });

            window.addEventListener('mousemove', (e) => {
                if (window.state && window.state.viewportTool !== 'pointer') return;
                if (!this.isMarquee) return; // Zero-allocation & 0% CPU khi không kéo marquee

                const movedEnough =
                    Math.abs(e.clientX - this.marqueeClientStart.x) >= 4 ||
                    Math.abs(e.clientY - this.marqueeClientStart.y) >= 4;

                if (!this._marqueeDragged && !movedEnough) {
                    return;
                }
                if (!this._marqueeDragged && movedEnough) {
                    this._marqueeDragged = true;
                    this._opSeq++;
                }

                const stagePos = this.clientToStage(e.clientX, e.clientY);
                this.marqueeCurrent = { x: stagePos.x, y: stagePos.y };
                this.updateMarqueeBox(this.marqueeClientStart.x, this.marqueeClientStart.y, e.clientX, e.clientY);
                this._dispatchMarquee(
                    this.marqueeStart.x, this.marqueeStart.y,
                    this.marqueeCurrent.x, this.marqueeCurrent.y,
                    this._opSeq
                );
            });

            window.addEventListener('mouseup', () => {
                if (this.isMarquee) {
                    const wasDragged = this._marqueeDragged;
                    this.isMarquee = false;
                    this._marqueeDragged = false;
                    this.hideMarqueeBox();
                    if (wasDragged) {
                        this.renderOutlines();
                    }
                }
            });

            // Khi mất focus cửa sổ (blur), tự động xóa sạch line (unfocus)
            window.addEventListener('blur', () => {
                this.clearSelection();
            });

            // Khi thay đổi kích thước cửa sổ, tự động vẽ lại outline với độ dày line cố định 2.0px
            window.addEventListener('resize', () => {
                if (this.selectedIndices.size > 0) {
                    this.renderOutlines();
                }
            });

            // Phím tắt Escape hủy chọn (unfocus)
            window.addEventListener('keydown', (e) => {
                const tag = (e.target && e.target.tagName) || '';
                const isTyping = tag === 'TEXTAREA' || tag === 'INPUT' || tag === 'SELECT' || (e.target && e.target.isContentEditable);
                if (isTyping) return;

                if (e.key === 'Escape') {
                    this.clearSelection();
                }
            });
        }
    };

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', () => SelectionTool.init());
    } else {
        SelectionTool.init();
    }

    window.SelectionTool = SelectionTool;

})(typeof window !== 'undefined' ? window : this);
