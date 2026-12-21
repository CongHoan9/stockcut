// ============================================================================
// native/lang/internal.h
// INTERNAL SHARED ARENAS FOR HTML5 / CSS3 / ES2023 JS / GLSL / .STK FRONTEND
// (Pure Anonymous MultiArray Data Structures -> 1 class LangCtx total!)
// ============================================================================
#pragma once

#include "doc.h"

namespace stockcut::lang {

// ── DOM Tree Anonymous Records ───────────────────────────────────────────────
// DomNodeKind: 0=Document, 1=Element, 2=Text, 3=Comment(unused)
constexpr u8 DOM_DOC     = 0u;
constexpr u8 DOM_ELEMENT = 1u;
constexpr u8 DOM_TEXT    = 2u;

// DomNode[0] flags (bits 8..15): bit8 = created/cloned by main.js / inline <script>
constexpr u32 DOM_FLAG_JS_CREATED = 1u << 8;

// Anonymous 40B DomNode:
//   [0]=kind(8) | (flags<<8) | (tagId<<16)
//   [1]=tagOff (Element) or textOff (Text)
//   [2]=tagLen (Element) or textLen (Text)
//   [3]=parent
//   [4]=firstChild
//   [5]=lastChild
//   [6]=nextSibling
//   [7]=prevSibling
//   [8]=firstAttr
//   [9]=lastAttr (or line<<16 | col for Text? Line/col stored in domPos_)
using DomNode = MultiArray<u32, 10>;

// Anonymous 24B DomAttr (attribute OR inline style override):
//   [0]=nameOff, [1]=nameLen, [2]=valOff, [3]=valLen,
//   [4]=nextAttr, [5]=flags (bit0=isInlineStyleProp, bit1=isImportant, bit2=isJsStyle)
using DomAttr = MultiArray<u32, 6>;

// Anonymous 16B DomAnim (keyframe animation attached via JS el.animate() or CSS):
//   [0]=domNodeId, [1]=propOff, [2]=propLen, [3]=firstPt
//   Wait: store JS-created track points in a dedicated flat array!
//   JsTrackRec: [0]=domNodeId, [1]=propOff, [2]=propLen, [3]=atOff, [4]=atLen, [5]=valOff, [6]=valLen, [7]=curveOff, [8]=curveLen
using JsTrackPt = MultiArray<u32, 9>;

// Anonymous 8B DomScriptHook (compiled VM bytecode or onAdd/onEval/onEvalUnit attached by JS):
//   [0]=domNodeId, [1]=hookKind (0=onEval/onFrame, 1=onEvalUnit, 2=onAdd, 3=onInit),
//   [2]=exprOff, [3]=exprLen, [4]=auxFlags(flowBefore bits / etc), [5]=auxVal
using DomHookRec = MultiArray<u32, 6>;

// ── CSS Stylesheet Anonymous Records ─────────────────────────────────────────
// CssDecl: [0]=propOff, [1]=propLen, [2]=valOff, [3]=valLen, [4]=flags(bit0=important, bit1=customVar), [5]=nextDecl
using CssDecl = MultiArray<u32, 6>;

// CssRule: [0]=selOff, [1]=selLen, [2]=firstDecl, [3]=lastDecl, [4]=sourceOrder, [5]=regimeIdx(INVALID_U32=global)
using CssRule = MultiArray<u32, 6>;

// CssKeyframes: [0]=nameOff, [1]=nameLen, [2]=firstStop, [3]=stopCount
using CssKfAnim = MultiArray<u32, 4>;

// CssKfStop: [0]=atOff, [1]=atLen, [2]=firstDecl, [3]=nextStop, [4]=curveOff, [5]=curveLen
using CssKfStop = MultiArray<u32, 6>;

// CssRegime (@at(start..end)): [0]=startOff, [1]=startLen, [2]=endOff, [3]=endLen, [4]=firstRule, [5]=ruleCount
using CssRegime = MultiArray<u32, 6>;

// Inline <style> / <script> / <shader> slice collected from HTML:
//   [0]=kind (0=style, 1=script, 2=shader), [1]=ownerDomNode, [2]=srcOff, [3]=srcLen, [4]=line, [5]=col
using InlineBlock = MultiArray<u32, 6>;

static_assert(sizeof(DomNode) == 40);
static_assert(sizeof(DomAttr) == 24);
static_assert(sizeof(CssDecl) == 24);
static_assert(sizeof(CssRule) == 24);

class LangCtx {
public:
    void reset() noexcept {
        domNodes.clear(); domNodeUsed = 0u;
        domPos.clear();
        domAttrs.clear(); domAttrUsed = 0u;
        jsTrackPts.clear(); jsTrackPtUsed = 0u;
        domHooks.clear(); domHookUsed = 0u;
        cssDecls.clear(); cssDeclUsed = 0u;
        cssRules.clear(); cssRuleUsed = 0u;
        cssKfAnims.clear(); cssKfAnimUsed = 0u;
        cssKfStops.clear(); cssKfStopUsed = 0u;
        cssRegimes.clear(); cssRegimeUsed = 0u;
        inlineBlocks.clear(); inlineBlockUsed = 0u;
        strPool.clear(); strUsed = 0u;
        lyricsSpan = StringSpan{};
        diag = LangDiag{{LANG_OK, 0u, 1u, 1u}};
        diagMsg[0] = '\0';
        // Node 0 = Document root
        (void)alloc_dom_node(DOM_DOC, StringSpan{}, 1u, 1u);
    }

    u32 intern(const char* s, u32 len) noexcept {
        if (strUsed_need(len + 1u)) {
            strPool.ensure_capacity(strUsed + len + 1u);
        }
        const u32 off = strUsed;
        if (s && len > 0u) std::memcpy(strPool.data() + off, s, len);
        strPool[off + len] = '\0';
        strUsed += len + 1u;
        return off;
    }
    u32 intern(StringSpan s) noexcept { return intern(s.data, s.length); }
    u32 intern_lower(StringSpan s) noexcept {
        if (strUsed_need(s.length + 1u)) strPool.ensure_capacity(strUsed + s.length + 1u);
        const u32 off = strUsed;
        for (u32 i = 0u; i < s.length; ++i) {
            char c = s.data[i];
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
            strPool[off + i] = c;
        }
        strPool[off + s.length] = '\0';
        strUsed += s.length + 1u;
        return off;
    }
    u32 intern_kebab(StringSpan s) noexcept {
        // Convert JS camelCase (e.g. fontSize, backgroundColor, zIndex) -> kebab-case (font-size, ...)
        // Keep custom properties (--myVar) verbatim!
        if (s.length >= 2u && s.data[0] == '-' && s.data[1] == '-') return intern(s);
        u32 outLen = 0u;
        for (u32 i = 0u; i < s.length; ++i) {
            const char c = s.data[i];
            if (c >= 'A' && c <= 'Z' && i > 0u) ++outLen;
            ++outLen;
        }
        if (strUsed_need(outLen + 1u)) strPool.ensure_capacity(strUsed + outLen + 1u);
        const u32 off = strUsed;
        u32 w = 0u;
        for (u32 i = 0u; i < s.length; ++i) {
            const char c = s.data[i];
            if (c >= 'A' && c <= 'Z') {
                if (i > 0u) strPool[off + w++] = '-';
                strPool[off + w++] = static_cast<char>(c + 32);
            } else {
                strPool[off + w++] = c;
            }
        }
        strPool[off + w] = '\0';
        strUsed += w + 1u;
        return off;
    }
    [[nodiscard]] inline StringSpan str(u32 off, u32 len) const noexcept {
        if (len == 0u || off + len > strUsed) return StringSpan{};
        return StringSpan{strPool.data() + off, len};
    }

    u32 alloc_dom_node(u8 kind, StringSpan tagOrText, u32 line, u32 col) noexcept {
        if (domNodeUsed >= domNodes.capacity()) domNodes.ensure_zeroed(domNodeUsed + 1u);
        if (domNodeUsed >= domPos.capacity()) domPos.ensure_zeroed(domNodeUsed + 1u);
        const u32 id = domNodeUsed++;
        u32 off = 0u;
        if (tagOrText.length > 0u) {
            off = (kind == DOM_ELEMENT) ? intern_lower(tagOrText) : intern(tagOrText);
        }
        domNodes[id] = DomNode{{
            static_cast<u32>(kind), off, tagOrText.length,
            INVALID_U32, INVALID_U32, INVALID_U32, INVALID_U32, INVALID_U32,
            INVALID_U32, INVALID_U32
        }};
        domPos[id] = ((line & 0xFFFFFu) << 12u) | (col & 0xFFFu);
        return id;
    }

    void dom_append(u32 parent, u32 child) noexcept {
        if (parent >= domNodeUsed || child >= domNodeUsed || parent == child) return;
        dom_detach(child);
        domNodes[child][3] = parent;
        const u32 last = domNodes[parent][5];
        if (last == INVALID_U32) {
            domNodes[parent][4] = child;
            domNodes[parent][5] = child;
        } else {
            domNodes[last][6] = child;
            domNodes[child][7] = last;
            domNodes[parent][5] = child;
        }
    }

    void dom_prepend(u32 parent, u32 child) noexcept {
        if (parent >= domNodeUsed || child >= domNodeUsed || parent == child) return;
        dom_detach(child);
        domNodes[child][3] = parent;
        const u32 first = domNodes[parent][4];
        if (first == INVALID_U32) {
            domNodes[parent][4] = child;
            domNodes[parent][5] = child;
        } else {
            domNodes[child][6] = first;
            domNodes[first][7] = child;
            domNodes[parent][4] = child;
        }
    }

    void dom_insert_before(u32 parent, u32 child, u32 refNode) noexcept {
        if (refNode == INVALID_U32 || refNode >= domNodeUsed || domNodes[refNode][3] != parent) {
            dom_append(parent, child);
            return;
        }
        if (parent >= domNodeUsed || child >= domNodeUsed || parent == child || child == refNode) return;
        dom_detach(child);
        domNodes[child][3] = parent;
        const u32 prev = domNodes[refNode][7];
        domNodes[child][7] = prev;
        domNodes[child][6] = refNode;
        domNodes[refNode][7] = child;
        if (prev == INVALID_U32) domNodes[parent][4] = child;
        else                     domNodes[prev][6] = child;
    }

    void dom_detach(u32 child) noexcept {
        if (child >= domNodeUsed) return;
        const u32 parent = domNodes[child][3];
        if (parent == INVALID_U32 || parent >= domNodeUsed) return;
        const u32 prev = domNodes[child][7];
        const u32 next = domNodes[child][6];
        if (prev == INVALID_U32) domNodes[parent][4] = next;
        else                     domNodes[prev][6] = next;
        if (next == INVALID_U32) domNodes[parent][5] = prev;
        else                     domNodes[next][7] = prev;
        domNodes[child][3] = INVALID_U32;
        domNodes[child][6] = INVALID_U32;
        domNodes[child][7] = INVALID_U32;
    }

    void dom_clear_children(u32 parent) noexcept {
        if (parent >= domNodeUsed) return;
        u32 cur = domNodes[parent][4];
        while (cur != INVALID_U32 && cur < domNodeUsed) {
            const u32 nxt = domNodes[cur][6];
            domNodes[cur][3] = INVALID_U32;
            domNodes[cur][6] = INVALID_U32;
            domNodes[cur][7] = INVALID_U32;
            cur = nxt;
        }
        domNodes[parent][4] = INVALID_U32;
        domNodes[parent][5] = INVALID_U32;
    }

    u32 dom_clone(u32 srcId, bool deep, u32 depth = 0u, bool markJsCreated = false) noexcept {
        if (srcId >= domNodeUsed || depth > 64u) return INVALID_U32;
        const DomNode src = domNodes[srcId];
        const u8 kind = static_cast<u8>(src[0] & 0xFFu);
        const u32 line = (domPos[srcId] >> 12u) & 0xFFFFFu;
        const u32 col  = domPos[srcId] & 0xFFFu;
        const u32 dst = alloc_dom_node(kind, str(src[1], src[2]), line, col);
        if (markJsCreated) domNodes[dst][0] |= DOM_FLAG_JS_CREATED;
        // Copy attributes & JS inline styles
        u32 a = src[8];
        while (a != INVALID_U32 && a < domAttrUsed) {
            const DomAttr da = domAttrs[a];
            dom_set_attr_raw(dst, str(da[0], da[1]), str(da[2], da[3]), da[5]);
            a = da[4];
        }
        if (deep) {
            u32 ch = src[4];
            while (ch != INVALID_U32 && ch < domNodeUsed) {
                const u32 clonedCh = dom_clone(ch, true, depth + 1u, markJsCreated);
                if (clonedCh != INVALID_U32) dom_append(dst, clonedCh);
                ch = domNodes[ch][6];
            }
        }
        return dst;
    }

    // Return existing singleton <timeline> node, or auto-create & append one for pure-JS projects
    u32 ensure_singleton_timeline() noexcept {
        for (u32 n = 1u; n < domNodeUsed; ++n) {
            if ((domNodes[n][0] & 0xFFu) == DOM_ELEMENT &&
                span_iequals(str(domNodes[n][1], domNodes[n][2]), StringSpan{"timeline", 8u})) {
                return n;
            }
        }
        const u32 tl = alloc_dom_node(DOM_ELEMENT, StringSpan{"timeline", 8u}, 1u, 1u);
        domNodes[tl][0] |= DOM_FLAG_JS_CREATED;
        dom_append(0u, tl);
        return tl;
    }

    void dom_set_attr_raw(u32 nodeId, StringSpan name, StringSpan val, u32 flags) noexcept {
        if (nodeId >= domNodeUsed || name.empty()) return;
        const bool isStyle = (flags & 1u) != 0u;
        const u32 nOff = isStyle ? intern_kebab(name) : intern_lower(name);
        const u32 nLen = str_len_at(nOff);
        const u32 vOff = intern(val);
        // Update in-place if attribute with same (name, isStyle) already exists
        u32 cur = domNodes[nodeId][8];
        while (cur != INVALID_U32 && cur < domAttrUsed) {
            const bool curStyle = (domAttrs[cur][5] & 1u) != 0u;
            if (curStyle == isStyle && domAttrs[cur][1] == nLen &&
                std::memcmp(strPool.data() + domAttrs[cur][0], strPool.data() + nOff, nLen) == 0) {
                domAttrs[cur][2] = vOff;
                domAttrs[cur][3] = val.length;
                domAttrs[cur][5] = flags;
                return;
            }
            cur = domAttrs[cur][4];
        }
        if (domAttrUsed >= domAttrs.capacity()) domAttrs.ensure_zeroed(domAttrUsed + 1u);
        const u32 aid = domAttrUsed++;
        domAttrs[aid] = DomAttr{{nOff, nLen, vOff, val.length, INVALID_U32, flags}};
        const u32 last = domNodes[nodeId][9];
        if (last == INVALID_U32) {
            domNodes[nodeId][8] = aid;
            domNodes[nodeId][9] = aid;
        } else {
            domAttrs[last][4] = aid;
            domNodes[nodeId][9] = aid;
        }
    }

    void dom_remove_attr(u32 nodeId, StringSpan name, bool isStyle = false) noexcept {
        if (nodeId >= domNodeUsed || name.empty()) return;
        u32 prev = INVALID_U32;
        u32 cur = domNodes[nodeId][8];
        while (cur != INVALID_U32 && cur < domAttrUsed) {
            const bool curStyle = (domAttrs[cur][5] & 1u) != 0u;
            const StringSpan cn = str(domAttrs[cur][0], domAttrs[cur][1]);
            if (curStyle == isStyle && span_iequals(cn, name)) {
                const u32 nxt = domAttrs[cur][4];
                if (prev == INVALID_U32) domNodes[nodeId][8] = nxt;
                else                     domAttrs[prev][4] = nxt;
                if (domNodes[nodeId][9] == cur) domNodes[nodeId][9] = prev;
                return;
            }
            prev = cur;
            cur = domAttrs[cur][4];
        }
    }

    [[nodiscard]] bool dom_get_attr(u32 nodeId, StringSpan name, StringSpan& outVal, bool isStyle = false) const noexcept {
        if (nodeId >= domNodeUsed || name.empty()) return false;
        u32 cur = domNodes[nodeId][8];
        while (cur != INVALID_U32 && cur < domAttrUsed) {
            const bool curStyle = (domAttrs[cur][5] & 1u) != 0u;
            const StringSpan cn = str(domAttrs[cur][0], domAttrs[cur][1]);
            if (curStyle == isStyle && span_iequals(cn, name)) {
                outVal = str(domAttrs[cur][2], domAttrs[cur][3]);
                return true;
            }
            cur = domAttrs[cur][4];
        }
        return false;
    }

    void add_inline_block(u32 kind, u32 ownerNode, StringSpan src, u32 line, u32 col) noexcept {
        if (inlineBlockUsed >= inlineBlocks.capacity()) inlineBlocks.ensure_zeroed(inlineBlockUsed + 1u);
        const u32 off = intern(src);
        inlineBlocks[inlineBlockUsed++] = InlineBlock{{kind, ownerNode, off, src.length, line, col}};
    }

    void add_js_track_pt(u32 domId, StringSpan prop, StringSpan at, StringSpan val, StringSpan curve) noexcept {
        if (jsTrackPtUsed >= jsTrackPts.capacity()) jsTrackPts.ensure_zeroed(jsTrackPtUsed + 1u);
        const u32 pOff = intern_kebab(prop);
        const u32 pLen = str_len_at(pOff);
        const u32 aOff = intern(at);
        const u32 vOff = intern(val);
        const u32 cOff = curve.empty() ? 0u : intern(curve);
        jsTrackPts[jsTrackPtUsed++] = JsTrackPt{{domId, pOff, pLen, aOff, at.length, vOff, val.length, cOff, curve.length}};
    }

    void add_dom_hook(u32 domId, u32 hookKind, StringSpan expr, u32 auxFlags = 0u, u32 auxVal = 0u) noexcept {
        if (domHookUsed >= domHooks.capacity()) domHooks.ensure_zeroed(domHookUsed + 1u);
        const u32 eOff = intern(expr);
        domHooks[domHookUsed++] = DomHookRec{{domId, hookKind, eOff, expr.length, auxFlags, auxVal}};
    }

    void set_error(u32 errCode, u32 tabId, u32 line, u32 col, StringSpan msg) noexcept {
        if (diag[0] != LANG_OK) return; // Keep first error
        diag = LangDiag{{errCode, tabId, line, col}};
        const u32 n = (msg.length < 255u) ? msg.length : 255u;
        if (n > 0u && msg.data) std::memcpy(diagMsg.data(), msg.data, n);
        diagMsg[n] = '\0';
    }

    static bool span_iequals(StringSpan a, StringSpan b) noexcept {
        if (a.length != b.length) return false;
        for (u32 i = 0u; i < a.length; ++i) {
            char ca = a.data[i]; if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca + 32);
            char cb = b.data[i]; if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb + 32);
            if (ca != cb) return false;
        }
        return true;
    }

    MultiArray<DomNode[], 256>     domNodes{};
    MultiArray<u32[], 256>         domPos{};
    MultiArray<DomAttr[], 512>     domAttrs{};
    MultiArray<JsTrackPt[], 128>   jsTrackPts{};
    MultiArray<DomHookRec[], 64>   domHooks{};
    MultiArray<CssDecl[], 512>     cssDecls{};
    MultiArray<CssRule[], 128>     cssRules{};
    MultiArray<CssKfAnim[], 32>    cssKfAnims{};
    MultiArray<CssKfStop[], 128>   cssKfStops{};
    MultiArray<CssRegime[], 32>    cssRegimes{};
    MultiArray<InlineBlock[], 32>  inlineBlocks{};
    MultiArray<char[], 16384>      strPool{};
    u32 domNodeUsed     = 0u;
    u32 domAttrUsed     = 0u;
    u32 jsTrackPtUsed   = 0u;
    u32 domHookUsed     = 0u;
    u32 cssDeclUsed     = 0u;
    u32 cssRuleUsed     = 0u;
    u32 cssKfAnimUsed   = 0u;
    u32 cssKfStopUsed   = 0u;
    u32 cssRegimeUsed   = 0u;
    u32 inlineBlockUsed = 0u;
    u32 strUsed         = 0u;
    StringSpan lyricsSpan{};
    LangDiag diag{{LANG_OK, 0u, 1u, 1u}};
    MultiArray<char, 256> diagMsg{};

private:
    [[nodiscard]] inline bool strUsed_need(u32 extra) const noexcept {
        return strUsed + extra > strPool.capacity();
    }
    [[nodiscard]] inline u32 str_len_at(u32 off) const noexcept {
        return (strUsed > off) ? (strUsed - off - 1u) : 0u;
    }
};

// Internal cross-TU functions (defined in html.cpp, css.cpp, js_lang.cpp, glsl_lang.cpp)
bool parse_html_into(LangCtx& ctx, u32 parentDomNode, StringSpan src, u32 tabId, bool collectInlineBlocks) noexcept;
bool parse_css_into(LangCtx& ctx, StringSpan src, u32 tabId) noexcept;
void parse_inline_style_decls(LangCtx& ctx, StringSpan styleText, u32& outFirstDecl, u32& outLastDecl) noexcept;
bool css_selector_matches(const LangCtx& ctx, u32 domNode, StringSpan selectorList, u32& outSpecA, u32& outSpecB, u32& outSpecC) noexcept;
bool parse_js_syntax_only(StringSpan src, u32 tabId, LangDiag& outDiag, char* outDiagMsg, u32 diagCap) noexcept;
bool eval_js_on_dom(LangCtx& ctx, StringSpan src, u32 tabId, u32 boundThisDomNode) noexcept;
bool compile_glsl_tab(LangCtx& ctx, StringSpan src, u32 tabId, bool registerInEngine) noexcept;

} // namespace stockcut::lang
