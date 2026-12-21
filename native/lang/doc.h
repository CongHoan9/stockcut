// ============================================================================
// native/lang/doc.h
// UNIFIED BINARY PROJECT DOCUMENT ARENA & WEB-NATIVE FRONTEND ABI
// (HTML5 + CSS3 + ES6+ JS + GLSL @effect/@hook + .stk ZIP -> Binary DocArena)
// ----------------------------------------------------------------------------
// Zero JSON Project Parser:
//   - Rejects raw JSON ('{' / '[') project payloads immediately.
//   - Compiles 5-file bundles / .stk ZIP archives / HTML documents straight
//     into an anonymous MultiArray-backed binary DocArena (O(1) FNV-1a lookup,
//     pre-decoded UTF-8 strings, pre-parsed numbers, zero JSON serialization).
// ============================================================================
#pragma once

#include "../core/types.h"
#include "../core/memory.h"
#include "../core/ds.h"
#include "../core/parse.h"
#include "../core/hash.h"

namespace stockcut::lang {

// Binary document node kinds (stored in DocNode[0] bits [0..7])
constexpr u8 DN_NULL   = 0u;
constexpr u8 DN_OBJECT = 1u;
constexpr u8 DN_ARRAY  = 2u;
constexpr u8 DN_STRING = 3u;
constexpr u8 DN_NUMBER = 4u;
constexpr u8 DN_BOOL   = 5u;

// Tagged object-field key reference bit (distinguishes DocField index from DocNode index)
constexpr u32 DOC_KEY_REF_BIT = 0x80000000u;

// Node flags (stored in DocNode[0] bits [8..15])
constexpr u8 DF_PERCENT   = 1u << 0;
constexpr u8 DF_IMPORTANT = 1u << 1;
constexpr u8 DF_NUMERIC   = 1u << 2;

// Source tab identifiers for line:col diagnostics
constexpr u32 TAB_CONFIG   = 0u;
constexpr u32 TAB_TIMELINE = 1u;
constexpr u32 TAB_STYLE    = 2u;
constexpr u32 TAB_JS       = 3u;
constexpr u32 TAB_SHADER   = 4u;
constexpr u32 TAB_STK      = 5u;

// Diagnostic error codes
constexpr u32 LANG_OK               = 0u;
constexpr u32 LANG_ERR_EMPTY        = 1u;
constexpr u32 LANG_ERR_JSON_REMOVED = 2u;
constexpr u32 LANG_ERR_STK_INVALID  = 3u;
constexpr u32 LANG_ERR_HTML_SYNTAX  = 4u;
constexpr u32 LANG_ERR_CSS_SYNTAX   = 5u;
constexpr u32 LANG_ERR_JS_SYNTAX    = 6u;
constexpr u32 LANG_ERR_JS_RUNTIME   = 7u;
constexpr u32 LANG_ERR_SHADER       = 8u;
constexpr u32 LANG_ERR_NO_TIMELINE  = 9u;

// Syntax validation language selector
constexpr u32 SYNTAX_HTML = 0u;
constexpr u32 SYNTAX_CSS  = 1u;
constexpr u32 SYNTAX_JS   = 2u;
constexpr u32 SYNTAX_GLSL = 3u;

// Anonymous 24B DocNode:
//   [0] = kind(8) | (flags<<8)
//   [1] = strOff (STRING/NUMBER/BOOL) or firstField/firstElem (OBJECT/ARRAY, INVALID_U32=empty)
//   [2] = strLen (STRING/NUMBER/BOOL) or lastField/lastElem  (OBJECT/ARRAY, INVALID_U32=empty)
//   [3] = childCount (OBJECT/ARRAY) or boolVal (BOOL)
//   [4] = numLo (low 32 bits of bit_cast<u64>(double))
//   [5] = numHi (high 32 bits of bit_cast<u64>(double))
using DocNode = MultiArray<u32, 6>;

// Anonymous 20B DocField (Object member linked-list node):
//   [0]=keyOff, [1]=keyLen, [2]=keyHash(FNV-1a exact), [3]=valNodeId, [4]=nextField
using DocField = MultiArray<u32, 5>;

// Anonymous 8B DocElem (Array element linked-list node):
//   [0]=valNodeId, [1]=nextElem
using DocElem = MultiArray<u32, 2>;

// Anonymous 16B Diagnostic header: [0]=errCode, [1]=tabId, [2]=line(1-based), [3]=col(1-based)
using LangDiag = MultiArray<u32, 4>;

// Anonymous 16B Embedded .stk asset slice: [0]=pathOff, [1]=pathLen, [2]=dataOff, [3]=dataLen
using StkAssetSlice = MultiArray<u32, 4>;

static_assert(sizeof(DocNode) == 24);
static_assert(sizeof(DocField) == 20);
static_assert(sizeof(DocElem) == 8);
static_assert(sizeof(LangDiag) == 16);
static_assert(sizeof(StkAssetSlice) == 16);

[[nodiscard]] [[gnu::always_inline]] inline u32 doc_hash_key(const char* s, u32 len) noexcept {
    return (s && len > 0u) ? fnv1a_32_bytes(s, len) : 0u;
}

class DocArena {
public:
    void clear() noexcept;

    // ── Builders ─────────────────────────────────────────────────────────────
    u32 intern_str(const char* s, u32 len) noexcept;
    u32 intern_span(StringSpan s) noexcept { return intern_str(s.data, s.length); }

    u32 make_null() noexcept;
    u32 make_object() noexcept;
    u32 make_array() noexcept;
    u32 make_string(StringSpan s, u8 extraFlags = 0u) noexcept;
    u32 make_number(double v, StringSpan rawText = StringSpan{}) noexcept;
    u32 make_bool(bool b) noexcept;

    void set_field(u32 objId, StringSpan key, u32 valId) noexcept;
    void append_field(u32 objId, StringSpan key, u32 valId) noexcept;
    void set_field_str(u32 objId, StringSpan key, StringSpan val) noexcept {
        set_field(objId, key, make_string(val));
    }
    void set_field_num(u32 objId, StringSpan key, double val) noexcept {
        set_field(objId, key, make_number(val));
    }
    void set_field_bool(u32 objId, StringSpan key, bool val) noexcept {
        set_field(objId, key, make_bool(val));
    }
    void push_elem(u32 arrId, u32 valId) noexcept;
    u32  clone_subtree(const DocArena& src, u32 srcNodeId) noexcept;

    void set_root(u32 rootId) noexcept { rootId_ = rootId; }

    // ── O(1) Binary Readers ──────────────────────────────────────────────────
    [[nodiscard]] inline u32 root() const noexcept { return rootId_; }
    [[nodiscard]] inline u32 node_count() const noexcept { return nodeUsed_; }
    [[nodiscard]] inline u32 size() const noexcept { return nodeUsed_; }
    [[nodiscard]] inline bool valid_node(u32 id) const noexcept { return id < nodeUsed_; }
    [[nodiscard]] static constexpr bool is_key_ref(u32 id) noexcept { return (id & DOC_KEY_REF_BIT) != 0u; }

    [[nodiscard]] inline u8 node_kind(u32 id) const noexcept {
        return (id < nodeUsed_) ? static_cast<u8>(nodes_[id][0] & 0xFFu) : DN_NULL;
    }
    [[nodiscard]] inline u8 node_flags(u32 id) const noexcept {
        return (id < nodeUsed_) ? static_cast<u8>((nodes_[id][0] >> 8u) & 0xFFu) : 0u;
    }
    [[nodiscard]] inline bool isObject(u32 id) const noexcept { return node_kind(id) == DN_OBJECT; }
    [[nodiscard]] inline bool isObject(u32 id, u32) const noexcept { return isObject(id); }
    [[nodiscard]] inline bool isArray(u32 id) const noexcept  { return node_kind(id) == DN_ARRAY; }
    [[nodiscard]] inline bool isArray(u32 id, u32) const noexcept { return isArray(id); }
    [[nodiscard]] inline bool isString(u32 id) const noexcept { return node_kind(id) == DN_STRING; }
    [[nodiscard]] inline bool isNumber(u32 id) const noexcept { return node_kind(id) == DN_NUMBER; }
    [[nodiscard]] inline bool isBool(u32 id) const noexcept   { return node_kind(id) == DN_BOOL; }
    [[nodiscard]] inline bool isImportant(u32 id) const noexcept {
        return id < nodeUsed_ && ((node_flags(id) & DF_IMPORTANT) != 0u);
    }
    [[nodiscard]] inline bool isObjectDocument() const noexcept {
        return rootId_ != INVALID_U32 && isObject(rootId_);
    }

    [[nodiscard]] inline u32 child_count(u32 id) const noexcept {
        return (id < nodeUsed_) ? nodes_[id][3] : 0u;
    }
    [[nodiscard]] inline u32 first_field(u32 objId) const noexcept {
        return isObject(objId) ? nodes_[objId][1] : INVALID_U32;
    }
    [[nodiscard]] inline u32 first_elem(u32 arrId) const noexcept {
        return isArray(arrId) ? nodes_[arrId][1] : INVALID_U32;
    }
    [[nodiscard]] inline u32 first_child(u32 id) const noexcept {
        return isObject(id) ? nodes_[id][1] : (isArray(id) ? nodes_[id][1] : INVALID_U32);
    }

    [[nodiscard]] bool field_span(u32 objId, StringSpan key, u32& outValId) const noexcept;
    template <usize N>
    [[nodiscard]] inline bool field(u32 objId, const char (&lit)[N], u32& outValId) const noexcept {
        return field_span(objId, StringSpan{lit, static_cast<u32>(N - 1u)}, outValId);
    }
    template <usize N>
    [[nodiscard]] inline bool field(u32 objId, const char (&lit)[N], u32& outValId, u32& outValEnd) const noexcept {
        if (!field_span(objId, StringSpan{lit, static_cast<u32>(N - 1u)}, outValId)) { outValEnd = outValId; return false; }
        outValEnd = outValId + 1u;
        return true;
    }
    [[nodiscard]] bool field_cstr(u32 objId, const char* key, u32& outValId) const noexcept;
    [[nodiscard]] inline bool field(u32 objId, const char* key, u32& outValId, u32& outValEnd) const noexcept {
        if (!field_cstr(objId, key, outValId)) { outValEnd = outValId; return false; }
        outValEnd = outValId + 1u;
        return true;
    }

    [[nodiscard]] bool nextObjectField(u32& cursor, StringSpan& outKey, u32& outValId) const noexcept;
    [[nodiscard]] bool nextObjectField(u32& cursor, u32, u32& outKeyRef, u32& outKeyEnd, u32& outValId, u32& outValEnd) const noexcept;
    [[nodiscard]] bool nextArrayValue(u32& cursor, u32& outValId) const noexcept;
    [[nodiscard]] bool nextArrayValue(u32& cursor, u32, u32& outValId, u32& outValEnd) const noexcept;

    [[nodiscard]] StringSpan valueSpan(u32 valId) const noexcept;
    [[nodiscard]] StringSpan keyOrValueSpan(u32 idOrKeyRef) const noexcept;
    [[nodiscard]] bool copySpan(u32 idOrKeyRef, u32, char* out, u32 cap, u32& used) const noexcept;
    [[nodiscard]] bool readStringValue(u32 valId, char* out, u32 cap, u32& outLen) const noexcept;
    [[nodiscard]] bool readStringValue(u32 valId, char* out, u32 cap) const noexcept {
        u32 len = 0u;
        return readStringValue(valId, out, cap, len);
    }
    [[nodiscard]] inline bool readStringValue(u32 valId, u32, char* out, u32 cap, u32& outLen) const noexcept {
        return readStringValue(valId, out, cap, outLen);
    }
    [[nodiscard]] inline bool readStringValue(u32 valId, u32, char* out, u32 cap) const noexcept {
        u32 len = 0u;
        return readStringValue(valId, out, cap, len);
    }
    [[nodiscard]] bool stringValueEquals(u32 valId, StringSpan expected) const noexcept;
    template <usize N>
    [[nodiscard]] inline bool stringValueEquals(u32 valId, const char (&lit)[N]) const noexcept {
        return stringValueEquals(valId, StringSpan{lit, static_cast<u32>(N - 1u)});
    }
    [[nodiscard]] bool stringValueEquals(u32 valId, u32, const char* expected) const noexcept;
    template <usize NK, usize NV>
    [[nodiscard]] inline bool stringFieldEquals(u32 objId, const char (&key)[NK], const char (&expected)[NV]) const noexcept {
        u32 v = INVALID_U32;
        return field(objId, key, v) && stringValueEquals(v, expected);
    }
    [[nodiscard]] bool stringFieldEquals(u32 objId, const char* key, const char* expected) const noexcept;

    [[nodiscard]] u32  hash_canon_value(u32 valId) const noexcept;
    [[nodiscard]] inline u32 hash_canon_value(u32 valId, u32) const noexcept { return hash_canon_value(valId); }
    [[nodiscard]] bool valueNumber(u32 valId, double& outVal) const noexcept;
    [[nodiscard]] inline bool valueNumber(u32 valId, u32, double& outVal) const noexcept { return valueNumber(valId, outVal); }
    [[nodiscard]] bool valueBool(u32 valId, bool& outVal) const noexcept;
    template <usize N>
    [[nodiscard]] inline bool numberField(u32 objId, const char (&lit)[N], double& outVal) const noexcept {
        u32 v = INVALID_U32;
        return field(objId, lit, v) && valueNumber(v, outVal);
    }
    [[nodiscard]] inline bool numberField(u32 objId, const char* key, double& outVal) const noexcept {
        u32 v = INVALID_U32;
        return field_cstr(objId, key, v) && valueNumber(v, outVal);
    }
    [[nodiscard]] bool valueIsPercent(u32 valId) const noexcept;
    [[nodiscard]] inline bool valueIsPercent(u32 valId, u32) const noexcept { return valueIsPercent(valId); }
    [[nodiscard]] bool timeValue(u32 valId, double& outMs) const noexcept;
    [[nodiscard]] inline bool timeValue(u32 valId, u32, double& outMs) const noexcept { return timeValue(valId, outMs); }
    [[nodiscard]] u64  hashSubtree(u32 nodeId, u64 seed = 0xCBF29CE484222325ULL) const noexcept;

    [[nodiscard]] inline const char* str_data() const noexcept { return strPool_.data(); }
    [[nodiscard]] inline u32 str_size() const noexcept { return strUsed_; }

private:
    MultiArray<DocNode[], 256>  nodes_{};
    MultiArray<DocField[], 512> fields_{};
    MultiArray<DocElem[], 512>  elems_{};
    MultiArray<char[], 8192>    strPool_{};
    u32 nodeUsed_  = 0u;
    u32 fieldUsed_ = 0u;
    u32 elemUsed_  = 0u;
    u32 strUsed_   = 0u;
    u32 rootId_    = INVALID_U32;
};

// Shared fixed-capacity project source input buffer (HTML/CSS/JS/GLSL or .stk ZIP)
constexpr u32 PROJECT_SOURCE_CAPACITY = 16u * 1024u * 1024u;
char* projectSourceBuffer() noexcept;
u32   projectSourceCapacity() noexcept;

// Master project frontend entry: .stk ZIP or HTML/CSS/JS/GLSL -> Binary DocArena
// (ZERO JSON parsing — immediately rejects '{' / '[' JSON payloads!)
bool compile_project_source(
    const char* source,
    u32 length,
    DocArena& outDoc,
    LangDiag& outDiag,
    char* outDiagMsg,
    u32 diagCap
) noexcept;

// Standalone resilient syntax parser/validator for HTML5, CSS3, ES2023 JS, and GLSL
bool validate_language_syntax(
    u32 syntaxKind,
    const char* source,
    u32 length,
    LangDiag& outDiag,
    char* outDiagMsg,
    u32 diagCap
) noexcept;

// Last project compile diagnostic (exposed to WASM ABI for editor error gutter)
const LangDiag& last_project_diag() noexcept;
const char*     last_project_diag_msg() noexcept;
void            set_last_project_diag(const LangDiag& d, StringSpan msg) noexcept;

// Embedded .stk ZIP zero-copy STORE asset lookup
u32         stk_asset_count() noexcept;
StringSpan  stk_asset_path(u32 idx) noexcept;
const u8*   stk_asset_bytes(StringSpan path, u32& outLen) noexcept;
const u8*   stk_asset_bytes_at(u32 idx, u32& outLen) noexcept;

// ── Incremental O(Δ) IDE Editor Engine (Compute Once, Line-Delta Check) ──────
// Anonymous 32B delta-check telemetry (u32[8]):
//   [0]=errCount, [1]=firstErrLine(1-based), [2]=firstErrCol(1-based), [3]=firstErrCode,
//   [4]=linesRelexed, [5]=totalLines, [6]=dirtyTabMask, [7]=tabRevision
using DeltaCheckStats = MultiArray<u32, 8>;
// Anonymous 16B per-line syntax token (u32): [0..3]=tokKind | [4..17]=col | [18..31]=len
using IdeToken = u32;
static_assert(sizeof(DeltaCheckStats) == 32);

// Initialize one tab's full text ONCE (builds line index, states, tokens, running balance)
void ide_tab_set_full(u32 tabId, const char* text, u32 len) noexcept;

// Apply O(Δ) incremental byte splice on one tab: replaces [byteStart .. byteStart+delLen)
// with insText[0..insLen). Re-lexes ONLY affected lines until line outState converges!
const DeltaCheckStats& ide_tab_apply_delta(
    u32 tabId, u32 byteStart, u32 delLen, const char* insText, u32 insLen
) noexcept;

// Read current tab buffer, stats, error message, and per-line syntax tokens (zero-copy)
StringSpan             ide_tab_text(u32 tabId) noexcept;
const DeltaCheckStats& ide_tab_stats(u32 tabId) noexcept;
const char*            ide_tab_err_msg(u32 tabId) noexcept;
u32                    ide_tab_line_tokens(u32 tabId, u32 lineIdx0, const IdeToken*& outPtr) noexcept;
u32                    ide_dirty_tab_mask() noexcept;
void                   ide_clear_dirty_tab_mask() noexcept;

// Compile directly from the 5 persistent IDE tab buffers into DocArena
// (tab-isolated fast path: e.g. shader-only edit skips HTML/CSS/JS re-parse!)
bool ide_compile_active_tabs(
    DocArena& outDoc, LangDiag& outDiag, char* outDiagMsg, u32 diagCap, bool forceFull = false
) noexcept;

// Shared small staging buffer for JS -> C++ delta insertion payloads (256 KB)
char* ideDeltaInputBuffer() noexcept;
u32   ideDeltaInputCapacity() noexcept;

} // namespace stockcut::lang
