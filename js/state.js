// ============================================================================
// STATE — trạng thái dùng chung của ứng dụng (timeline-new.js cũng đọc/ghi object này)
//   Phụ thuộc : (không)
//   Cung cấp  : state
// ============================================================================
// Trạng thái dự án (chỉ còn schema timeline)
let state = {
    config: { aspectRatio: "original" },
    timeline: [],
    virtualClock: null,
    isPlaying: false,
    isExporting: false,          // trước đây là biến toàn cục rời `isExporting` trong main.js
    animationFrameId: null,
    dirHandle: null,
    sessionProjectName: '',
    projectContext: { name: '', sourceType: 'demo', baseUrl: '' },
    configFileHandle: null,
    timelineFileHandle: null,
    styleFileHandle: null,
    jsFileHandle: null,
    shaderFileHandle: null,
    lyricsFileHandle: null,
    renderConfig: null,
    currentScale: 1,
    // In-memory Web-Native project tab buffers (config.html, timeline.html, style.css, main.js, shader.glsl)
    ram: {
        tabs: {
            config: "",
            timeline: "",
            style: "",
            js: "",
            shader: ""
        },
        stkBytes: null,
        lyricsTxt: "",
        isDirty: false,
        isLyricsDirty: false
    }
};
if (typeof window !== 'undefined') {
    window.state = state;
}
