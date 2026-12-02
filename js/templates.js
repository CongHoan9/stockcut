// ============================================================================
// TEMPLATES — Handlebars Template Engine Manager
//   Quản lý, nạp, biên dịch và render các khuôn mẫu giao diện (.hbs)
//   Được lưu tập trung trong thư mục /templates/
// ============================================================================
(function (window) {
    'use strict';
    const _compiled = new Map();
    const _raw = new Map();
    function escapeHtml(v) {
        if (v === null || v === undefined) return '';
        return String(v)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }
    function renderBlockTags(str, data) {
        // Resolve innermost {{#if key}}...{{/if}} and {{#unless key}}...{{/unless}} leaf blocks iteratively
        const leafBlockRe = /\{\{#(if|unless)\s+([a-zA-Z0-9_$.]+)\}\}((?:(?!\{\{#(?:if|unless)\s)[\s\S])*?)\{\{\/\1\}\}/;
        let out = str;
        let guard = 0;
        while (guard++ < 64) {
            const m = leafBlockRe.exec(out);
            if (!m) break;
            const kind = m[1];
            const key = m[2];
            const body = m[3];
            const val = Boolean(data && data[key]);
            const pass = (kind === 'if') ? val : !val;
            const elseIdx = body.indexOf('{{else}}');
            const chosen = elseIdx >= 0
                ? (pass ? body.slice(0, elseIdx) : body.slice(elseIdx + 8))
                : (pass ? body : '');
            out = out.slice(0, m.index) + chosen + out.slice(m.index + m[0].length);
        }
        return out;
    }
    function compileTemplate(source) {
        if (window.Handlebars && typeof window.Handlebars.compile === 'function') {
            return window.Handlebars.compile(source);
        }
        return (data) => {
            const ctx = data || {};
            const withBlocks = renderBlockTags(source, ctx);
            return withBlocks
                .replace(/\{\{\{\s*([a-zA-Z0-9_$.]+)\s*\}\}\}/g, (_, k) => (ctx[k] != null ? String(ctx[k]) : ''))
                .replace(/\{\{\s*([a-zA-Z0-9_$.]+)\s*\}\}/g, (_, k) => escapeHtml(ctx[k]));
        };
    }
    const Templates = {
        // Đăng ký template với tên và mã nguồn
        register(name, source) {
            _raw.set(name, source);
            _compiled.set(name, compileTemplate(source));
        },
        // Render ra chuỗi HTML
        render(name, data) {
            let fn = _compiled.get(name);
            if (!fn) {
                const raw = _raw.get(name);
                if (raw) {
                    fn = compileTemplate(raw);
                    _compiled.set(name, fn);
                } else {
                    console.warn(`[Templates] Chưa đăng ký template: "${name}"`);
                    return '';
                }
            }
            try {
                return fn(data || {});
            } catch (e) {
                console.error(`[Templates] Lỗi khi render template "${name}":`, e);
                return '';
            }
        },
        // Render ra DOM Element trực tiếp
        renderElement(name, data) {
            const html = this.render(name, data).trim();
            const temp = document.createElement('div');
            temp.innerHTML = html;
            return temp.firstElementChild || temp;
        },
        // Nạp file .hbs từ thư mục templates/
        async loadFile(name, filePath) {
            try {
                const res = await fetch(filePath);
                if (res.ok) {
                    const text = await res.text();
                    this.register(name, text);
                    return true;
                }
            } catch (e) {
                // Bỏ qua nếu chạy dưới protocol file://
            }
            return false;
        },
        // Nạp lại tất cả các file .hbs từ thư mục templates/
        async loadAll() {
            const files = [
                ['media-card', 'templates/media-card.hbs'],
                ['media-audio-item', 'templates/media-audio-item.hbs'],
                ['font-item', 'templates/font-item.hbs'],
                ['effect-item', 'templates/effect-item.hbs'],
                ['spec-item', 'templates/spec-item.hbs']
            ];
            await Promise.allSettled(files.map(([name, path]) => this.loadFile(name, path)));
        }
    };
    // Đăng ký trước các template mặc định (để nạp và render ngay lập tức khi mở app / reload, 0ms latency)
    Templates.register('media-card', `<div class="media-card" data-path="{{path}}" title="{{name}}{{#if durationText}} ({{durationText}}){{/if}}&#10;Click để thêm vào Timeline">
    <div class="media-card-thumb-wrap">
        {{#if isVideo}}
        {{#if hasThumb}}<img class="media-card-thumb-img" src="{{thumb}}" alt="" style="display:none" onload="if(this.naturalWidth>0)this.style.display='block'" onerror="this.style.display='none'">{{/if}}
        {{#if durationText}}<span class="media-card-badge">{{durationText}}</span>{{/if}}
        {{else}}
        {{#if src}}<img class="media-card-thumb-img" src="{{src}}" alt="" loading="lazy" style="display:none" onload="if(this.naturalWidth>0)this.style.display='block'" onerror="this.style.display='none'">{{/if}}
        {{/if}}
    </div>
    <div class="media-card-info">
        <div class="media-card-name" title="{{name}}">{{name}}</div>
    </div>
</div>`);
    Templates.register('media-audio-item', `<div class="media-audio-item" data-path="{{path}}" title="Click để thêm &quot;{{displayName}}&quot; vào Timeline">
    <button type="button" class="media-audio-play-btn" title="Nghe thử">▶</button>
    <div class="media-audio-col-name" title="{{displayName}}">{{displayName}}</div>
    <div class="media-audio-col-type" title="Định dạng: {{audioType}}">{{audioType}}</div>
    <div class="media-audio-col-artist" title="Tác giả: {{artist}}">{{artist}}</div>
    <div class="media-audio-col-path" title="Đường dẫn / Link: {{pathDisplay}}">{{pathDisplay}}</div>
    <div class="media-audio-col-duration" title="Thời lượng">{{durationText}}</div>
</div>`);
    Templates.register('font-item', `<div class="media-audio-item media-font-item" data-family="{{family}}" title="Click để áp dụng phông &quot;{{family}}&quot; vào Timeline">
    <div class="media-audio-col-name" style="font-family: '{{family}}', sans-serif;" title="{{family}}">{{family}}</div>
    <div class="media-audio-col-path" title="Đường dẫn: {{filePath}}">{{filePath}}</div>
</div>`);
    Templates.register('effect-item', `<div class="effect-item" data-effect-id="{{id}}" title="{{name}} ({{tag}}) - {{desc}}">
    <div class="effect-item-header">
        <span class="effect-item-title">{{name}}</span>
        <span class="effect-item-tag">{{tag}}</span>
    </div>
    <div class="effect-item-desc">{{desc}}</div>
</div>`);
    Templates.register('spec-item', `<div class="export-spec-item" data-spec="{{key}}">
    <span class="export-spec-label">{{label}}:</span>
    <span class="export-spec-value" id="{{id}}">{{value}}</span>
</div>`);
    // Pre-registered inline templates eliminate boot-time .hbs network fetches (call Templates.loadAll() on demand if overridden).
    window.Templates = Templates;
})(window);
