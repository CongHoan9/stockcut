// ============================================================================
// js/wiki-drawer.js — TOP-DOWN OVERLAY JSON WIKI CONTROLLER
// - Drag-to-Resize ONLY from header bottom edge (#wiki-resizer): drag DOWN to
//   expand, drag UP to collapse (mirrors js/debug-inspector.js bottom-up drag).
// - Zero layout disturbance to #fullscreen-stage / #render-viewport.
// - SSOT JSON reference matching native/property/props.h, native/core/parse.h,
//   native/timeline/project/compiler.cpp, and native/text/preset.cpp 1:1.
// ============================================================================
(function () {
    'use strict';

    const HEIGHT_STORE_KEY = 'wikiDrawerHeight';
    const MIN_OPEN_HEIGHT = 220;
    const SNAP_CLOSE_PX = 24;

    // ------------------------------------------------------------------------
    // 1. SSOT DOCUMENTATION DATA (100% VERIFIED AGAINST C++ COMPILER)
    // ------------------------------------------------------------------------
    const WIKI_TYPES = [
        {
            key: 'background',
            purpose: 'Nền phẳng / màu nền toàn khung hình',
            fields: 'start, end, background-color, width: "100vw", height: "100vh", z-index',
            copy: '"type": "background", "start": 0, "end": "100%", "width": "100vw", "height": "100vh", "background-color": "#000000", "z-index": 0'
        },
        {
            key: 'div',
            purpose: 'Container nhóm lớp con & bố cục Flexbox / Grid',
            fields: 'inlines: [...], display, padding, gap, width, height, border-radius, overflow, tracks, curves',
            copy: '"type": "div", "start": 0, "end": "100%", "left": "50%", "top": "50%", "width": "700px", "height": "700px", "inlines": []'
        },
        {
            key: 'image',
            purpose: 'Ảnh tĩnh GPU Texture (PNG / JPG / WebP)',
            fields: 'src, object-fit, object-position, border-radius, mask-image, clip-path, tracks, curves',
            copy: '"type": "image", "src": "Asset/image/HotelRoom.png", "start": 0, "end": 5000, "left": "50%", "top": "50%", "width": "100%", "height": "100%", "object-fit": "cover"'
        },
        {
            key: 'video',
            purpose: 'Video động WebCodecs / HTMLVideo',
            fields: 'src, start, end, trimStart, playbackRate, volume, muted, object-fit, border-radius',
            copy: '"type": "video", "src": "video.mp4", "start": 0, "end": 5000, "trimStart": 0, "playbackRate": 1, "volume": 1, "object-fit": "cover"'
        },
        {
            key: 'text',
            purpose: 'Văn bản FreeType + HarfBuzz (Flat / Spans / Per-Char)',
            fields: 'content, spans: [{content, start}], font-family, font-size, preset, in, loop, out, class',
            copy: '"type": "text", "content": "STOCKCUT", "start": 0, "end": 4000, "left": "50cqw", "top": "50cqh", "font-size": 120, "color": "#ffffff"'
        },
        {
            key: 'path',
            purpose: 'Đồ họa Vector SVG 20 lệnh rasterize native C++',
            fields: 'd, viewBox, fill, fill-rule, stroke, stroke-width, stroke-linecap, stroke-linejoin',
            copy: '"type": "path", "start": 0, "end": 5000, "left": "50%", "top": "50%", "width": "300px", "height": "300px", "viewBox": "0 0 100 100", "d": "M 50 10 L 90 90 L 10 90 Z", "fill": "#ffffff"'
        },
        {
            key: 'audio',
            purpose: 'Âm thanh nhạc nền / SFX & kích hoạt phân tích Bass',
            fields: 'src, start, end, trimStart, volume (0..2), muted, bass',
            copy: '"type": "audio", "src": "audio.mp3", "start": 0, "end": "100%", "trimStart": 0, "volume": 1.0'
        },
        {
            key: 'effect',
            purpose: 'Hiệu ứng Shader GPU / Camera / Post-FX theo thời gian',
            fields: 'effect, start, end, z-index, strength, tham số shader riêng (speed, intensity, blur...)',
            copy: '"type": "effect", "effect": "camera", "start": 0, "end": "100%", "speed": 12, "intensity": 12, "z-index": 1'
        },
        {
            key: 'controls',
            purpose: 'Tab Controls: định nghĩa template / class dùng lại',
            fields: 'type, class (hoặc tên custom control), thuộc tính mặc định, onAdd / preset / in / loop / out',
            copy: '"type": "text", "class": "lyric", "font-family": "Roboto Condensed", "font-size": 140, "left": "30cqw", "width": "700px"'
        },
        {
            key: 'style',
            purpose: 'Tab Style: đổi màu / thuộc tính theo mốc thời gian',
            fields: 'type: "style", start, end, set: [{ type | class, background-color, color, ... }]',
            copy: '"type": "style", "start": 0, "end": 3400, "set": [{ "type": "background", "background-color": "#000" }, { "type": "text", "color": "#fff" }]'
        },
        {
            key: 'config',
            purpose: 'Tab Config: cấu hình tỉ lệ, độ phân giải & viewport',
            fields: 'aspectRatio ("original"|"16:9"|"9:16"|"1:1"), previewResolution ("720"|"1080"|"2160"), viewport',
            copy: '"aspectRatio": "16:9", "previewResolution": "1080", "viewport": { "x": 0, "y": 0, "zoom": 100 }'
        }
    ];

    const WIKI_LAYOUT_GROUPS = [
        {
            title: 'TIMING & IDENTITY',
            sub: 'Mốc thời gian, thứ tự lớp & kế thừa class',
            rows: [
                { key: 'start / end', cat: 'TIME', catCls: 'wiki-cat-cyan', val: 'ms | "100%"', desc: 'Mốc bắt đầu / kết thúc (ms); "100%" = hết dự án', copy: '"start": 0, "end": "100%"' },
                { key: 'duration', cat: 'TIME', catCls: 'wiki-cat-cyan', val: 'ms', desc: 'Thời lượng thay cho end (end = start + duration)', copy: '"duration": 4000' },
                { key: 'z-index', cat: 'ORDER', catCls: 'wiki-cat-cyan', val: 'integer', desc: 'Thứ tự chồng lớp (-1 nền, 0..N trên; effect áp lên lớp <= z)', copy: '"z-index": 1' },
                { key: 'id / class', cat: 'META', catCls: 'wiki-cat-cyan', val: 'string', desc: 'Định danh và tên class kế thừa từ tab Controls / Style', copy: '"class": "lyric"' },
                { key: 'visibility', cat: 'STATE', catCls: 'wiki-cat-cyan', val: 'visible | hidden', desc: 'Ẩn/hiện lớp (có thể keyframe)', copy: '"visibility": "visible"' }
            ]
        },
        {
            title: 'POSITIONING, SIZING, MATH & UNITS',
            sub: '22 đơn vị (px/%/vw/vh/dvw/vmin/rem/em/pt...) + calc()/min()/max()/clamp() + --var/var()',
            rows: [
                { key: 'left / top / inset', cat: 'POS', catCls: 'wiki-cat-accent', val: 'px | % | calc() | inset-inline/block', desc: 'Tọa độ tâm/mép & Logical (inset-inline-start/end, inset-block)', copy: '"left": "calc(50% - 100px)", "top": "50%"' },
                { key: 'width / height / inline-size', cat: 'SIZE', catCls: 'wiki-cat-accent', val: 'px | vw | vh | clamp() | block-size', desc: 'Kích thước hộp + min/max-width/height/inline-size/block-size', copy: '"width": "clamp(320px, 50vw, 900px)", "height": "700px"' },
                { key: '--var / var()', cat: 'VAR', catCls: 'wiki-cat-cyan', val: '"--name": value -> "var(--name, fb)"', desc: 'Biến CSS kế thừa theo Cascade, dùng được trong calc() & mọi thuộc tính', copy: '"--accent": "#43ad6a", "color": "var(--accent, #ffffff)"' },
                { key: 'aspect-ratio', cat: 'SIZE', catCls: 'wiki-cat-accent', val: '16 / 9 | float', desc: 'Khóa tỉ lệ rộng/cao tự động theo 1 chiều', copy: '"aspect-ratio": "16 / 9"' },
                { key: 'position / box-sizing', cat: 'BOX', catCls: 'wiki-cat-accent', val: 'absolute | relative | border-box', desc: 'Chế độ định vị và cách tính kích thước hộp', copy: '"box-sizing": "border-box"' },
                { key: 'padding / margin / -inline / -block', cat: 'SPACE', catCls: 'wiki-cat-accent', val: '1..4 giá trị + Logical shorthands', desc: 'Đệm & lề (hỗ trợ -top/right/bottom/left, -inline, -block)', copy: '"padding-inline": "24px 32px", "margin-block": "1.5rem"' },
                { key: 'overflow / overflow-x / -y', cat: 'CLIP', catCls: 'wiki-cat-accent', val: 'visible | hidden', desc: 'Cắt phần tử con tràn khỏi container div', copy: '"overflow": "hidden"' }
            ]
        },
        {
            title: 'FLEXBOX & GRID LAYOUT',
            sub: 'Dùng trên div container và các phần tử trong inlines[]',
            rows: [
                { key: 'display', cat: 'LAYOUT', catCls: 'wiki-cat-accent', val: 'flex | grid | block | none', desc: 'Kích hoạt bố cục Flexbox, CSS Grid hoặc ẩn khối', copy: '"display": "flex"' },
                { key: 'flex-direction / flex-wrap', cat: 'FLEX', catCls: 'wiki-cat-accent', val: 'row | column | wrap', desc: 'Hướng xếp và xuống dòng của các phần tử con', copy: '"flex-direction": "row", "flex-wrap": "wrap"' },
                { key: 'justify-content / align-items', cat: 'FLEX', catCls: 'wiki-cat-accent', val: 'center | space-between | start | end', desc: 'Căn chỉnh trục chính & trục chéo (hỗ trợ align-self, place-items)', copy: '"justify-content": "center", "align-items": "center"' },
                { key: 'gap / row-gap / column-gap', cat: 'FLEX', catCls: 'wiki-cat-accent', val: 'px', desc: 'Khoảng cách giữa các phần tử trong flex/grid', copy: '"gap": "20px"' },
                { key: 'flex / flex-grow / flex-shrink', cat: 'FLEX', catCls: 'wiki-cat-accent', val: 'number | flex-basis | order', desc: 'Tỉ lệ giãn/co và thứ tự sắp xếp của item con', copy: '"flex-grow": 1, "flex-shrink": 0' },
                { key: 'grid-template-columns / rows', cat: 'GRID', catCls: 'wiki-cat-accent', val: '1fr 1fr | repeat(3, 1fr)', desc: 'Định nghĩa cột/hàng Grid (hỗ trợ grid-column, grid-row, grid-area)', copy: '"grid-template-columns": "1fr 1fr"' }
            ]
        },
        {
            title: 'TYPOGRAPHY (TEXT)',
            sub: 'FreeType + HarfBuzz native atlas, hỗ trợ font cục bộ Asset/font/',
            rows: [
                { key: 'content / spans', cat: 'TEXT', catCls: 'wiki-cat-amber', val: 'string | [{content, start}]', desc: 'Nội dung chữ tĩnh hoặc danh sách từ/âm tiết xuất hiện theo ms', copy: '"content": "Hello", "spans": [{ "content": "Hello", "start": 0 }]' },
                { key: 'font-family / font-size', cat: 'FONT', catCls: 'wiki-cat-amber', val: 'string | px', desc: 'Tên font (Roboto Condensed, Oswald, Antonio...) & cỡ chữ', copy: '"font-family": "Roboto Condensed", "font-size": 120' },
                { key: 'font-weight / font-style', cat: 'FONT', catCls: 'wiki-cat-amber', val: '100..900 | normal | italic', desc: 'Độ đậm nét và kiểu nghiêng của font', copy: '"font-weight": 700, "font-style": "normal"' },
                { key: 'line-height / letter- / word-spacing', cat: 'FONT', catCls: 'wiki-cat-amber', val: 'ratio | px | calc() | text-indent', desc: 'Giãn dòng, giãn ký tự, giãn từ & thụt đầu dòng', copy: '"line-height": 1.25, "letter-spacing": "2px", "word-spacing": "6px"' },
                { key: 'text-align / text-transform', cat: 'FONT', catCls: 'wiki-cat-amber', val: 'left|center|right | uppercase', desc: 'Căn lề, viết hoa/thường, text-decoration, white-space', copy: '"text-align": "center", "text-transform": "uppercase"' },
                { key: 'color / -webkit-text-stroke / text-shadow', cat: 'PAINT', catCls: 'wiki-cat-amber', val: '#hex | "3px #000" | "2px 4px 8px rgba()"', desc: 'Màu chữ, viền chữ shorthand & đổ bóng chữ GPU 2-pass blur', copy: '"color": "#ffffff", "-webkit-text-stroke": "3px #000000", "text-shadow": "0px 4px 12px rgba(0, 0, 0, 0.75)"' }
            ]
        },
        {
            title: 'SURFACE, BORDER, MASK & TRANSFORM',
            sub: 'Áp dụng đồng bộ cho image, video, div, text, path',
            rows: [
                { key: 'background-color / background', cat: 'SURF', catCls: 'wiki-cat-cyan', val: '#hex | rgba() | transparent', desc: 'Màu nền hộp hoặc chữ (hỗ trợ background-size/position)', copy: '"background-color": "rgba(0, 0, 0, 0.5)"' },
                { key: 'border-radius', cat: 'SURF', catCls: 'wiki-cat-cyan', val: 'px | % (1..4 góc)', desc: 'Bo góc SDF sắc nét (hỗ trợ border-top-left-radius... riêng)', copy: '"border-radius": "24px"' },
                { key: 'border / border-top..left / outline', cat: 'SURF', catCls: 'wiki-cat-cyan', val: '2px solid #fff | dashed | dotted', desc: 'Viền hộp 4 cạnh, outline & kiểu nét border-style', copy: '"border": "2px solid #ffffff"' },
                { key: 'box-shadow', cat: 'SURF', catCls: 'wiki-cat-cyan', val: 'offX offY blur spread color', desc: 'Đổ bóng ngoài hoặc inset box-shadow', copy: '"box-shadow": "0px 12px 32px rgba(0, 0, 0, 0.55)"' },
                { key: 'object-fit / object-position', cat: 'MEDIA', catCls: 'wiki-cat-cyan', val: 'cover | contain | fill | none', desc: 'Cách cắt/căn khung cho image & video', copy: '"object-fit": "cover", "object-position": "50% 50%"' },
                { key: 'clip-path', cat: 'MASK', catCls: 'wiki-cat-cyan', val: 'circle() | ellipse() | inset()', desc: 'Cắt hình học chính xác bằng SDF shader', copy: '"clip-path": "circle(45% at 50% 50%)"' },
                { key: 'mask-image / -webkit-mask-image', cat: 'MASK', catCls: 'wiki-cat-cyan', val: 'radial/linear/conic-gradient | url()', desc: 'Mặt nạ alpha/luminance (hỗ trợ mask-mode/size/position/repeat)', copy: '"mask-image": "radial-gradient(circle, transparent 29%, #000 30%)"' },
                { key: 'mix-blend-mode', cat: 'BLEND', catCls: 'wiki-cat-cyan', val: 'normal | screen | multiply | add | overlay', desc: 'Chế độ hòa trộn phần cứng / shader với nền phía sau', copy: '"mix-blend-mode": "screen"' },
                { key: 'transform / rotate / scale / skew', cat: 'XFORM', catCls: 'wiki-cat-accent', val: 'deg | factor | skew(x,y) | opacity', desc: 'Biến đổi 2D (transform-origin, scaleX/Y, translateX/Y, skewX/Y, spinSpeed)', copy: '"transform": "rotate(0deg) scale(1)", "opacity": 1' },
                { key: 'filter / brightness / contrast / saturate', cat: 'FILTER', catCls: 'wiki-cat-accent', val: 'blur() | grayscale | sepia | invert | hue-rotate', desc: 'Chuỗi filter W3C hoặc thuộc tính màu/blur độc lập chạy thẳng GPU', copy: '"brightness": 1.15, "contrast": 1.1, "saturate": 1.25' }
            ]
        },
        {
            title: 'SVG VECTOR PATH (TYPE: "path")',
            sub: 'Rasterize 4x4 SSAA thuần C++ (0 Canvas 2D)',
            rows: [
                { key: 'd / viewBox', cat: 'PATH', catCls: 'wiki-cat-amber', val: 'SVG path commands | "x y w h"', desc: 'Hỗ trợ đủ 20 lệnh M/L/H/V/C/S/Q/T/A/Z và hệ tọa độ viewBox', copy: '"viewBox": "0 0 100 100", "d": "M 10 50 Q 50 10 90 50 T 170 50"' },
                { key: 'fill / fill-rule', cat: 'PATH', catCls: 'wiki-cat-amber', val: '#hex | none | nonzero | evenodd', desc: 'Màu tô và quy tắc winding cho đường kín', copy: '"fill": "#43ad6a", "fill-rule": "nonzero"' },
                { key: 'stroke / stroke-width / linecap', cat: 'PATH', catCls: 'wiki-cat-amber', val: '#hex | px | butt | round | square', desc: 'Viền vector SDF chống răng cưa (hỗ trợ stroke-linejoin)', copy: '"stroke": "#ffffff", "stroke-width": 4, "stroke-linecap": "round"' }
            ]
        }
    ];

    const WIKI_MOTION_GROUPS = [
        {
            title: 'TRACKS & CURVES',
            sub: 'Đồ thị keyframe theo từng thuộc tính và từng đoạn (6 họ đường cong + SIMD128 Poly4)',
            rows: [
                { key: 'tracks', cat: 'ANIM', catCls: 'wiki-cat-accent', val: '{ prop: [{ at, value, curve?, outSlope?, inSlope? }] }', desc: 'Kênh chuyển động độc lập cho từng thuộc tính: at "0%"/"900ms", value, curve', copy: '"tracks": { "opacity": [{ "at": "0%", "value": 0, "curve": "out-cubic" }, { "at": "100%", "value": 1 }], "scale": [{ "at": "0%", "value": 0.9, "curve": "out-back(1.7)" }, { "at": "100%", "value": 1 }] }' },
                { key: 'curves', cat: 'ANIM', catCls: 'wiki-cat-accent', val: '{ name: "spring(...) | fn(...) | cubic-bezier(...)" }', desc: 'Định nghĩa đường cong tái sử dụng theo tên (kế thừa từ root -> item -> span)', copy: '"curves": { "softSpring": "spring(140, 14, 1)", "bassPulse": "fn(u + 0.18 * sin(u * 6.283185) * (1.0 - u) * bass)" }' },
                { key: 'spinSpeed', cat: 'ANIM', catCls: 'wiki-cat-accent', val: 'deg / sec', desc: 'Xoay đều liên tục giải tích O(1) không cần track', copy: '"spinSpeed": 36' }
            ]
        },
        {
            title: '2-AXIS TEXT PRESETS (NATIVE C++ SSOT)',
            sub: 'Ghép đại số độc lập: Visual "preset" + 3 pha "in" / "loop" / "out"',
            rows: [
                { key: 'preset', cat: 'VISUAL', catCls: 'wiki-cat-amber', val: 'perfecto | super | vibes | cinema | glow | golden | neon-ice | cyber-pink | arcade | editorial | lyric-clean | retro-split', desc: '12 mẫu kiểu chữ + shader glow/split có sẵn', copy: '"preset": "neon-ice"' },
                { key: 'in', cat: 'IN', catCls: 'wiki-cat-accent', val: 'fade-in | slide-up | slide-down | slide-left | slide-right | pop-in | zoom-in | elastic-drop | flow-expand | spin-in | typewriter | wave-in', desc: '12 hiệu ứng vào (hỗ trợ inDuration: ms)', copy: '"in": "slide-up", "inDuration": 450' },
                { key: 'loop', cat: 'LOOP', catCls: 'wiki-cat-cyan', val: 'float | pulse | sway | jitter | neon-flicker | bass-bounce | wave', desc: '7 chuyển động lặp liên tục (bass-bounce theo nhịp nhạc)', copy: '"loop": "float"' },
                { key: 'out', cat: 'OUT', catCls: 'wiki-cat-amber', val: 'fade-out | slide-out-down | slide-out-up | zoom-out | pop-out', desc: '5 hiệu ứng ra cuối đoạn (hỗ trợ outDuration: ms)', copy: '"out": "fade-out", "outDuration": 400' }
            ]
        },
        {
            title: 'VM LOGIC & PER-UNIT HOOKS',
            sub: 'Biên dịch sang Register VM / Tier-2 WASM SIMD128 Micro-JIT',
            rows: [
                { key: 'onAdd / logic', cat: 'VM', catCls: 'wiki-cat-cyan', val: '{ flowBefore: 1, logic: "..." }', desc: 'Biểu thức toán học gắn trên Control/Item chạy mỗi khung hình', copy: '"onAdd": { "flowBefore": 1, "logic": "opacity = clamp(tMs / 500, 0, 1); flow = 1;" }' },
                { key: 'onEvalUnit / split / stagger', cat: 'VM', catCls: 'wiki-cat-cyan', val: 'split: "char"|"word", stagger: ms', desc: 'Điều khiển từng ký tự / từ độc lập với biến i, dt, idx, seed', copy: '"split": "char", "stagger": 38, "onEvalUnit": "let p=clamp(dt/0.38,0,1); dy+=(1-easeOutBack(p))*38; alpha*=p;"' },
                { key: 'VM inputs', cat: 'VARS', catCls: 'wiki-cat-cyan', val: 't, tMs, dur, u, now, bass, idx, cnt, dt, remMs, seed', desc: 'Các biến thời gian, tiến độ [0..1] và âm thanh (bass) có sẵn', copy: 'clamp(tMs / 500, 0, 1)' },
                { key: 'VM outputs', cat: 'VARS', catCls: 'wiki-cat-cyan', val: 'dx, dy, sx, sy, rot, alpha, opacity, flow', desc: 'Các kênh dịch chuyển, tỉ lệ, xoay, độ mờ & flow text', copy: 'dy += sin(t * 3.2 + idx * 0.7) * 10;' }
            ]
        },
        {
            title: 'STAGE & LAYER EFFECTS',
            sub: 'Shader bundle (.zip) & thư viện GLSL trong effects/index.json',
            rows: [
                { key: 'type: "effect"', cat: 'STAGE', catCls: 'wiki-cat-accent', val: 'camera | rain_drop_pro | water | glow | soft_glow | heat_wave | projection | intro | outro', desc: 'Áp dụng toàn khung hình lên các lớp có z-index <= effect.z-index', copy: '"type": "effect", "effect": "rain_drop_pro", "start": 0, "end": "100%", "strength": 1.0, "blur": 0.0' },
                { key: 'effects: [...]', cat: 'LAYER', catCls: 'wiki-cat-accent', val: '["glow"] | [{ effect, ...params }]', desc: 'Gắn chuỗi hiệu ứng cục bộ chỉ tác động lên đúng 1 item', copy: '"effects": [{ "effect": "glow", "intensity": 1.2, "scattering": 6.0 }]' },
                { key: 'effect catalog', cat: 'LIVE', catCls: 'wiki-cat-amber', val: '172+ shaders (glitch, bokeh, vhs, rays, ripple, snow, lut...)', desc: 'Xem đầy đủ & thử trực tiếp trong panel Effect bên trái', copy: '"type": "effect", "effect": "water", "amplitude": 0.1, "speed": 1, "frequency": 1.5, "z-index": 0', isLiveFxCount: true }
            ]
        }
    ];

    const WIKI_SNIPPETS = [
        {
            title: 'Div + Inlines + Rotating Masked Image (CD Disc)',
            targetTab: 'timeline',
            obj: {
                type: 'div',
                start: 0,
                end: '100%',
                width: '700px',
                height: '700px',
                left: '70%',
                top: '50%',
                'z-index': 1,
                inlines: [
                    {
                        type: 'image',
                        src: 'Asset/image/HotelRoom.png',
                        'border-radius': '100%',
                        left: '50%',
                        top: '50%',
                        width: '79%',
                        height: '79%',
                        'mask-image': 'radial-gradient(circle, transparent 29%, #000 30%)',
                        tracks: {
                            rotate: [
                                { at: '0%', value: '0deg' },
                                { at: '100%', value: '360deg' }
                            ]
                        }
                    }
                ]
            }
        },
        {
            title: 'Text Lyric + Spans + 2-Axis Motion Preset',
            targetTab: 'timeline',
            obj: {
                type: 'text',
                start: 0,
                end: 4000,
                left: '50cqw',
                top: '50cqh',
                'font-family': 'Roboto Condensed',
                'font-size': 120,
                color: '#ffffff',
                preset: 'neon-ice',
                in: 'slide-up',
                loop: 'float',
                out: 'fade-out',
                'z-index': 10,
                spans: [
                    { content: 'Hello ', start: 0 },
                    { content: 'StockCut', start: 450 }
                ]
            }
        },
        {
            title: 'Image + Tracks (Scale / Opacity / Curves)',
            targetTab: 'timeline',
            obj: {
                type: 'image',
                src: 'Asset/image/HotelRoom.png',
                start: 0,
                end: 5000,
                left: '50%',
                top: '50%',
                width: '100%',
                height: '100%',
                'object-fit': 'cover',
                'z-index': 0,
                tracks: {
                    opacity: [
                        { at: '0%', value: 0, curve: 'out-cubic' },
                        { at: '20%', value: 1 },
                        { at: '100%', value: 1 }
                    ],
                    scale: [
                        { at: '0%', value: 1.08, curve: 'out-cubic' },
                        { at: '20%', value: 1.0 },
                        { at: '100%', value: 1.04 }
                    ]
                }
            }
        },
        {
            title: 'Video Clip (Trim + Object-Fit + Border Radius)',
            targetTab: 'timeline',
            obj: {
                type: 'video',
                src: 'Hotel Room.mp4',
                start: 0,
                end: 6000,
                trimStart: 0,
                playbackRate: 1.0,
                volume: 1.0,
                left: '50%',
                top: '50%',
                width: '1280px',
                height: '720px',
                'object-fit': 'cover',
                'border-radius': '20px',
                'z-index': 1
            }
        },
        {
            title: 'SVG Vector Path (Native C++ 4x4 SSAA Fill + Stroke)',
            targetTab: 'timeline',
            obj: {
                type: 'path',
                start: 0,
                end: 5000,
                left: '50%',
                top: '50%',
                width: '320px',
                height: '320px',
                viewBox: '0 0 100 100',
                d: 'M 50 8 L 92 86 L 8 86 Z',
                fill: '#43ad6a',
                stroke: '#ffffff',
                'stroke-width': 3,
                'stroke-linecap': 'round',
                'z-index': 5
            }
        },
        {
            title: 'Stage Effect (rain_drop_pro / camera / water)',
            targetTab: 'timeline',
            obj: {
                type: 'effect',
                effect: 'rain_drop_pro',
                start: 0,
                end: '100%',
                strength: 1.0,
                blur: 0.0,
                'z-index': 2
            }
        },
        {
            title: 'Audio Track (Music + Volume)',
            targetTab: 'timeline',
            obj: {
                type: 'audio',
                src: 'audio.mp3',
                start: 0,
                end: '100%',
                trimStart: 0,
                volume: 1.0
            }
        },
        {
            title: 'Style Time-Rule (Đổi màu nền & chữ theo mốc thời gian)',
            targetTab: 'style',
            obj: {
                type: 'style',
                start: 0,
                end: 3400,
                set: [
                    { type: 'background', 'background-color': '#000000' },
                    { type: 'text', color: '#ffffff' }
                ]
            }
        }
    ];

    // ------------------------------------------------------------------------
    // 2. DOM STATE & DRAG-TO-RESIZE CONTROLLER (TOP-DOWN MIRROR OF DEBUG)
    // ------------------------------------------------------------------------
    let stageColEl = null;
    let headerEl = null;
    let resizerEl = null;
    let drawerEl = null;
    let searchInputEl = null;
    let matchCountEl = null;
    let tabBtns = [];
    let tabPanes = {};

    let activeTabId = 'types';
    let currentHeight = 0;
    let savedHeight = loadSavedHeight();
    let isDragging = false;
    let dragStartY = 0;
    let dragStartHeight = 0;
    let isBuilt = false;
    let isBound = false;

    function loadSavedHeight() {
        const raw = typeof localStorage !== 'undefined' ? localStorage.getItem(HEIGHT_STORE_KEY) : null;
        const v = raw ? parseFloat(raw) : NaN;
        return (Number.isFinite(v) && v >= MIN_OPEN_HEIGHT) ? v : 320;
    }

    function persistSavedHeight() {
        if (typeof localStorage !== 'undefined' && savedHeight >= MIN_OPEN_HEIGHT) {
            localStorage.setItem(HEIGHT_STORE_KEY, String(Math.round(savedHeight)));
        }
    }

    function getMaxDrawerHeight() {
        const hdr = headerEl || document.getElementById('studio-header');
        const dbgBar = document.getElementById('debug-status-bar');
        if (hdr && dbgBar) {
            const avail = Math.floor(dbgBar.getBoundingClientRect().top - hdr.getBoundingClientRect().bottom);
            if (avail > 0) return avail;
        }
        if (stageColEl && hdr) {
            const avail = Math.floor(stageColEl.getBoundingClientRect().height - hdr.getBoundingClientRect().height - 25);
            if (avail > 0) return avail;
        }
        return 360;
    }

    function setDrawerHeight(px, remember = true) {
        const h = Math.max(0, Math.round(px));
        currentHeight = h;
        if (stageColEl) {
            stageColEl.style.setProperty('--wiki-h', `${h}px`);
            const maxH = getMaxDrawerHeight();
            if (maxH > 0) stageColEl.style.setProperty('--wiki-avail-h', `${maxH}px`);
        }
        if (drawerEl) {
            drawerEl.style.height = `${h}px`;
            drawerEl.classList.toggle('is-open', h > 0);
        }
        if (h > 0) {
            ensureWikiContentBuilt();
            syncLiveEffectCount();
            if (remember && h >= MIN_OPEN_HEIGHT) savedHeight = h;
        }
    }

    function copyTextToClipboard(text, feedbackEl, defaultLabel) {
        const done = () => {
            if (!feedbackEl) return;
            feedbackEl.textContent = 'COPIED';
            feedbackEl.classList.add('is-done');
            clearTimeout(feedbackEl._fbTimer);
            feedbackEl._fbTimer = setTimeout(() => {
                feedbackEl.textContent = defaultLabel;
                feedbackEl.classList.remove('is-done');
            }, 900);
        };
        if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
            navigator.clipboard.writeText(text).then(done).catch((err) => {
                console.warn('[Wiki] Clipboard write failed:', err && err.message ? err.message : err);
            });
        } else {
            const ta = document.createElement('textarea');
            ta.value = text;
            ta.style.position = 'fixed';
            ta.style.opacity = '0';
            document.body.appendChild(ta);
            ta.select();
            document.execCommand('copy');
            ta.remove();
            done();
        }
    }

    function snippetObjToCanonicalHtml(obj, startMsOverride = null, endMsOverride = null) {
        if (!obj || typeof obj !== 'object') return '';
        const escHtml = (s) => String(s || '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
        const escAttr = (s) => escHtml(s).replace(/"/g, '&quot;');
        const toKebab = (k) => k.replace(/([a-z0-9])([A-Z])/g, '$1-$2').toLowerCase();
        const rawType = String(obj.type || 'div').toLowerCase();
        const tag = rawType === 'image' ? 'img' : rawType;
        const attrKeys = new Set(['id', 'class', 'src', 'start', 'end', 'duration', 'preset', 'in', 'loop', 'out', 'd', 'viewBox', 'composite', 'align', 'volume', 'muted']);
        const attrs = [];
        const styles = [];
        if (tag === 'effect' && obj.effect) attrs.push(`use="${escAttr(obj.effect)}"`);
        for (const [k, v] of Object.entries(obj)) {
            if (k === 'type' || k === 'effect' || k === 'content' || k === 'spans' || k === 'inlines' || k === 'effects' || k === 'tracks' || v === undefined || v === null || typeof v === 'object') continue;
            if (k === 'start' && startMsOverride !== null) { attrs.push(`start="${startMsOverride}"`); continue; }
            if (k === 'end' && endMsOverride !== null) { attrs.push(`end="${endMsOverride}"`); continue; }
            if (attrKeys.has(k)) attrs.push(`${k === 'viewBox' ? 'viewBox' : toKebab(k)}="${escAttr(v)}"`);
            else styles.push(`${toKebab(k)}:${escAttr(v)}`);
        }
        if (styles.length > 0) attrs.push(`style="${styles.join('; ')}"`);
        const open = `<${tag}${attrs.length ? ' ' + attrs.join(' ') : ''}`;
        if (tag === 'img' || tag === 'path' || tag === 'transition') return `${open} />`;
        const children = [];
        if (Array.isArray(obj.effects)) {
            for (const fx of obj.effects) {
                if (typeof fx === 'string') children.push(`<effect use="${escAttr(fx)}" />`);
                else if (fx && typeof fx === 'object') children.push(snippetObjToCanonicalHtml(Object.assign({ type: 'effect' }, fx)));
            }
        }
        if (Array.isArray(obj.spans)) {
            for (const sp of obj.spans) {
                const st = sp.start !== undefined ? sp.start : 0;
                const en = sp.end !== undefined ? sp.end : '100%';
                children.push(`<span start="${escAttr(st)}" end="${escAttr(en)}">${escHtml(sp.content || '')}</span>`);
            }
        } else if (typeof obj.content === 'string') {
            children.push(escHtml(obj.content));
        }
        if (Array.isArray(obj.inlines)) {
            for (const ch of obj.inlines) children.push(snippetObjToCanonicalHtml(ch));
        }
        return `${open}>${children.join('')}</${tag}>`;
    }

    function insertSnippetIntoProject(snippet, btnEl) {
        let startMs = null, endMs = null;
        if (snippet.obj && typeof getAccurateTimeMs === 'function' && snippet.obj.start === 0 && typeof snippet.obj.end === 'number') {
            startMs = Math.max(0, Math.round(getAccurateTimeMs()));
            endMs = startMs + (snippet.obj.end - snippet.obj.start);
        }
        const htmlSnippet = snippet.html || snippetObjToCanonicalHtml(snippet.obj, startMs, endMs);
        if (typeof window.appendToTimelineHtml !== 'function') {
            copyTextToClipboard(htmlSnippet, btnEl, 'INSERT');
            return;
        }
        window.appendToTimelineHtml(htmlSnippet, {
            highlightSnippet: htmlSnippet.slice(0, 28),
            focusEditor: false,
            debounceMs: 0
        });
        if (btnEl) {
            btnEl.textContent = 'INSERTED';
            btnEl.classList.add('is-done');
            clearTimeout(btnEl._fbTimer);
            btnEl._fbTimer = setTimeout(() => {
                btnEl.textContent = 'INSERT';
                btnEl.classList.remove('is-done');
            }, 1000);
        }
    }

    // ------------------------------------------------------------------------
    // 3. LAZY ZERO-HTML-INJECTION TABLE & SNIPPET RENDERING
    // ------------------------------------------------------------------------
    function el(tag, className, text) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined && text !== null) node.textContent = text;
        return node;
    }

    function buildTypesPane(container) {
        container.replaceChildren();
        const table = el('div', 'wiki-grid-table');
        const hdr = el('div', 'wiki-grid-row wiki-types-row wiki-grid-header');
        hdr.append(
            el('div', 'wiki-grid-th', 'TYPE'),
            el('div', 'wiki-grid-th', 'PURPOSE'),
            el('div', 'wiki-grid-th', 'KEY FIELDS'),
            el('div', 'wiki-grid-th', 'ACTION')
        );
        table.appendChild(hdr);

        const body = el('div', 'wiki-grid-body');
        WIKI_TYPES.forEach((item) => {
            const row = el('div', 'wiki-grid-row wiki-types-row wiki-grid-data-row');
            row.dataset.search = `${item.key} ${item.purpose} ${item.fields}`.toLowerCase();
            row.title = item.copy;
            const cKey = el('div', 'wiki-cell wiki-key', item.key);
            const cPur = el('div', 'wiki-cell wiki-desc', item.purpose);
            const cFld = el('div', 'wiki-cell wiki-val', item.fields);
            const cAct = el('div', 'wiki-cell wiki-action-lbl', 'COPY');
            row.append(cKey, cPur, cFld, cAct);
            row.addEventListener('click', () => copyTextToClipboard(item.copy, cAct, 'COPY'));
            body.appendChild(row);
        });
        table.appendChild(body);
        container.appendChild(table);
    }

    function buildGroupedTablePane(container, groups, rowClass, headers) {
        container.replaceChildren();
        const table = el('div', 'wiki-grid-table');
        const hdr = el('div', `wiki-grid-row ${rowClass} wiki-grid-header`);
        headers.forEach((h) => hdr.appendChild(el('div', 'wiki-grid-th', h)));
        table.appendChild(hdr);

        const body = el('div', 'wiki-grid-body');
        groups.forEach((grp) => {
            const grpEl = el('div', 'wiki-group-row');
            grpEl.dataset.groupBlock = grp.title;
            grpEl.append(
                el('span', '', grp.title),
                el('span', 'tab-sep', '|'),
                el('span', 'wiki-group-sub', grp.sub)
            );
            body.appendChild(grpEl);

            grp.rows.forEach((r) => {
                const row = el('div', `wiki-grid-row ${rowClass} wiki-grid-data-row`);
                row.dataset.groupOwner = grp.title;
                row.dataset.search = `${grp.title} ${r.key} ${r.cat} ${r.val} ${r.desc}`.toLowerCase();
                row.title = `${r.key}: ${r.val} — ${r.desc}`;
                const cKey = el('div', 'wiki-cell wiki-key', r.key);
                const cCat = el('div', `wiki-cell wiki-cat ${r.catCls || ''}`, r.cat);
                const cVal = el('div', 'wiki-cell wiki-val', r.val);
                if (r.isLiveFxCount) cVal.id = 'wiki-live-fx-count';
                const cDesc = el('div', 'wiki-cell wiki-desc', r.desc);
                const cAct = el('div', 'wiki-cell wiki-action-lbl', 'COPY');
                row.append(cKey, cCat, cVal, cDesc, cAct);
                row.addEventListener('click', () => copyTextToClipboard(r.copy, cAct, 'COPY'));
                body.appendChild(row);
            });
        });
        table.appendChild(body);
        container.appendChild(table);
    }

    function buildSnippetsPane(container) {
        container.replaceChildren();
        const list = el('div', 'wiki-grid-table');
        WIKI_SNIPPETS.forEach((sn) => {
            const jsonText = JSON.stringify(sn.obj, null, 2);
            const block = el('div', 'wiki-snippet-row');
            block.dataset.search = `${sn.title} ${sn.targetTab} ${jsonText}`.toLowerCase();

            const head = el('div', 'wiki-snippet-head');
            const title = el('span', 'wiki-snippet-title', sn.title);
            const sep = el('span', 'tab-sep', '|');
            const tgt = el('span', 'wiki-snippet-target', sn.targetTab);

            const actions = el('div', 'wiki-snippet-actions');
            const copyBtn = el('button', 'wiki-inline-btn', 'COPY');
            copyBtn.type = 'button';
            copyBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                copyTextToClipboard(jsonText, copyBtn, 'COPY');
            });
            const actSep = el('span', 'tab-sep', '|');
            const insBtn = el('button', 'wiki-inline-btn is-accent', 'INSERT');
            insBtn.type = 'button';
            insBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                insertSnippetIntoProject(sn, insBtn);
            });
            actions.append(copyBtn, actSep, insBtn);
            head.append(title, sep, tgt, actions);

            const pre = el('pre', 'wiki-snippet-code', jsonText);
            block.append(head, pre);
            list.appendChild(block);
        });
        container.appendChild(list);
    }

    function ensureWikiContentBuilt() {
        if (isBuilt) return;
        isBuilt = true;
        if (tabPanes.types) buildTypesPane(tabPanes.types);
        if (tabPanes.css) {
            buildGroupedTablePane(tabPanes.css, WIKI_LAYOUT_GROUPS, 'wiki-props-row', [
                'PROPERTY', 'GROUP', 'VALUES / UNITS', 'DESCRIPTION', 'ACTION'
            ]);
        }
        if (tabPanes.motion) {
            buildGroupedTablePane(tabPanes.motion, WIKI_MOTION_GROUPS, 'wiki-motion-row', [
                'KEY / HOOK', 'SCOPE', 'VALUES / ARGS', 'DESCRIPTION', 'ACTION'
            ]);
        }
        if (tabPanes.snippets) buildSnippetsPane(tabPanes.snippets);
        applyFilter();
    }

    function syncLiveEffectCount() {
        const elCount = document.getElementById('wiki-live-fx-count');
        if (!elCount) return;
        const idx = window.WasmBridge && window.WasmBridge.fxRegistry &&
                    typeof window.WasmBridge.fxRegistry.getCachedIndex === 'function'
            ? window.WasmBridge.fxRegistry.getCachedIndex()
            : null;
        if (idx && idx.effects) {
            const n = Object.keys(idx.effects).length;
            if (n > 0) {
                elCount.textContent = `${n} shaders loaded (glitch, bokeh, vhs, rays, ripple, snow, lut...)`;
            }
        }
    }

    function applyFilter() {
        const pane = tabPanes[activeTabId];
        if (!pane) return;
        const q = searchInputEl ? searchInputEl.value.trim().toLowerCase() : '';
        const rows = pane.querySelectorAll('.wiki-grid-data-row, .wiki-snippet-row');
        const visibleByGroup = new Map();
        let shown = 0;
        rows.forEach((row) => {
            const hay = row.dataset.search || '';
            const match = !q || hay.includes(q);
            row.style.display = match ? '' : 'none';
            if (match) {
                shown++;
                const g = row.dataset.groupOwner;
                if (g) visibleByGroup.set(g, (visibleByGroup.get(g) || 0) + 1);
            }
        });
        pane.querySelectorAll('.wiki-group-row').forEach((grp) => {
            const title = grp.dataset.groupBlock;
            grp.style.display = (!q || (visibleByGroup.get(title) || 0) > 0) ? '' : 'none';
        });
        let emptyEl = pane.querySelector('.wiki-empty-state');
        if (shown === 0) {
            if (!emptyEl) {
                emptyEl = el('div', 'wiki-empty-state', 'No matching keys or types');
                pane.appendChild(emptyEl);
            }
            emptyEl.style.display = '';
        } else if (emptyEl) {
            emptyEl.style.display = 'none';
        }
        if (matchCountEl) {
            matchCountEl.textContent = q ? `${shown}/${rows.length}` : `${rows.length}`;
        }
    }

    function switchTab(tabId) {
        activeTabId = tabId;
        tabBtns.forEach((btn) => {
            btn.classList.toggle('active', btn.getAttribute('data-wiki-tab') === tabId);
        });
        for (const [id, pane] of Object.entries(tabPanes)) {
            pane.classList.toggle('active', id === tabId);
        }
        ensureWikiContentBuilt();
        applyFilter();
    }

    function bindInteractions() {
        if (isBound || !resizerEl || !drawerEl) return;
        isBound = true;

        tabBtns.forEach((btn) => {
            const tabId = btn.getAttribute('data-wiki-tab');
            btn.addEventListener('click', (e) => {
                e.stopPropagation();
                switchTab(tabId);
            });
        });

        if (searchInputEl) {
            searchInputEl.addEventListener('input', () => applyFilter());
            searchInputEl.addEventListener('keydown', (e) => {
                if (e.key === 'Escape' && searchInputEl.value) {
                    searchInputEl.value = '';
                    applyFilter();
                }
            });
        }

        // Pure Drag-to-Resize from header bottom edge downward (mouse + touch)
        const startDrag = (clientY) => {
            isDragging = true;
            dragStartY = clientY;
            dragStartHeight = currentHeight;
            resizerEl.classList.add('is-dragging');
            document.body.style.cursor = 'ns-resize';
            document.body.style.userSelect = 'none';
        };

        const moveDrag = (clientY) => {
            if (!isDragging) return;
            // Dragging DOWN increases height; dragging UP collapses
            const deltaY = clientY - dragStartY;
            const maxH = getMaxDrawerHeight();
            let target = dragStartHeight + deltaY;
            if (target < SNAP_CLOSE_PX) target = 0;
            else if (target > maxH) target = maxH;
            setDrawerHeight(target, true);
        };

        const endDrag = () => {
            if (!isDragging) return;
            isDragging = false;
            resizerEl.classList.remove('is-dragging');
            document.body.style.cursor = '';
            document.body.style.userSelect = '';
            persistSavedHeight();
        };

        resizerEl.addEventListener('mousedown', (e) => {
            if (e.button !== 0) return;
            startDrag(e.clientY);
            e.preventDefault();
            e.stopPropagation();
        });
        window.addEventListener('mousemove', (e) => moveDrag(e.clientY), { passive: true });
        window.addEventListener('mouseup', endDrag);

        resizerEl.addEventListener('touchstart', (e) => {
            if (e.touches.length !== 1) return;
            startDrag(e.touches[0].clientY);
            e.preventDefault();
        }, { passive: false });
        window.addEventListener('touchmove', (e) => {
            if (isDragging && e.touches.length === 1) moveDrag(e.touches[0].clientY);
        }, { passive: true });
        window.addEventListener('touchend', endDrag);

        window.addEventListener('resize', () => {
            if (currentHeight <= 0) return;
            const maxH = getMaxDrawerHeight();
            const clamped = Math.min(savedHeight, maxH);
            if (clamped !== currentHeight) setDrawerHeight(clamped, false);
        });
    }

    function initWikiDrawer() {
        stageColEl = document.getElementById('stage-column');
        headerEl = document.getElementById('studio-header');
        resizerEl = document.getElementById('wiki-resizer');
        drawerEl = document.getElementById('wiki-drawer-body');
        searchInputEl = document.getElementById('wiki-search-input');
        matchCountEl = document.getElementById('wiki-match-count');
        tabBtns = Array.from(document.querySelectorAll('.wiki-tab-btn'));
        tabPanes = {
            types: document.getElementById('wiki-pane-types'),
            css: document.getElementById('wiki-pane-css'),
            motion: document.getElementById('wiki-pane-motion'),
            snippets: document.getElementById('wiki-pane-snippets')
        };
        bindInteractions();
    }

    window.WikiDrawer = {
        setHeight: (px) => setDrawerHeight(px, true),
        getHeight: () => currentHeight,
        switchTab,
        open: () => setDrawerHeight(Math.min(savedHeight, getMaxDrawerHeight()), false),
        close: () => setDrawerHeight(0, false)
    };

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', initWikiDrawer);
    } else {
        initWikiDrawer();
    }
})();
