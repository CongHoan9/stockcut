// ============================================================================
// [ĐÁNH GIÁ ĐIỂM NGHẼN HỆ THỐNG]:
// 1. Duyệt cây phân cấp đệ quy trong Hot Path 60 FPS:
//    - Duyệt qua lại các node timeline làm phát sinh cache miss và chi phí con trỏ.
// 2. Kế thừa template lặp lại ở mỗi khung hình:
//    - Hỏi quan hệ cha-con liên tục làm giảm hiệu suất xử lý khung hình.
//
// [HƯỚNG KHẮC PHỤC TRIỆT ĐỂ — KHÔNG VÁ]:
// 1. Kế thừa 1 lần duy nhất ở Cold Path & Bộ nhớ chia sẻ:
//    - Con trỏ trực tiếp vào bộ nhớ phẳng của cha, đọc O(1) không duyệt cây.
// 2. Bitboard Layer Masking & Ngăn xếp lịch sử StateInfo:
//    - Lọc trạng thái layer bằng bitmask 64-bit và lưu vết vi sai kiểu Stockfish.
// ============================================================================
// Bottleneck: scalar C ABI exports marshal values one call at a time.
// Optimization path: batch project setup into shared-memory records only after the
// existing layout is versioned; keep the per-frame API allocation-free.
#include "position.h"
#include "core/parse.h"
#include "text/fmap.h"
#include "text/font.h"
#include "renderer.h"
#include "config.h"
#include "undo.h"
#include "proj.h"
#include "manager.h"
#include "outline.h"
#include "effect/arena.h"
namespace stockcut {
namespace {
constexpr usize FONT_FAMILY_BUF_CAP    = 64;
constexpr usize CONFIG_SCRATCH_CAP     = 4096;
constexpr i32   INVALID_KF_OFFSET_MS   = -999999;
constexpr u32   INVALID_SLOT_MODE_SENT = 999u;
constexpr u32   INVALID_DEBUG_EVAL     = 9999u;
constexpr u32   MAX_DYNAMIC_SLOT_CAP   = static_cast<u32>(ROOT_SLOT_SENTINEL);
MultiArray<Present[], MAX_TIMELINE_SLOTS> g_itemPresentation{};
}
// Clears the position engine and its rewind-history cursor at project replacement.
WASM_EXPORT(wasm_pos_clear) void wasm_pos_clear() {
    timeline_position_reset();
}
// Copies one already-normalized JS timeline item into its dynamic native slot.
WASM_EXPORT(wasm_pos_put_item) void wasm_pos_put_item(
    u32 slot, u32 uid, u8 type, u8 tier, u8 flags,
    i64 startMs, i64 endMs, float baseW, float baseH,
    float spinSpeed, float reserved0, float volume, i32 zIndex, u32 resourceId,
    float baseX, float baseY, float rotateDeg
) {
    assert(slot < MAX_DYNAMIC_SLOT_CAP);
    TimelineItem item; // KHONG CO {}: all 16 fields (64B, 0 padding) written below
    item.uid = uid;
    item.type = static_cast<MediaType>(type);
    item.tier = tier;
    item.flags = flags;
    item.startMs = startMs;
    item.endMs = endMs;
    item.baseW = baseW;
    item.baseH = baseH;
    item.spinSpeed = spinSpeed;
    item.reserved0 = reserved0;
    item.volume = volume;
    item.zIndex = zIndex;
    item.resourceId = resourceId;
    item.baseX = baseX;
    item.baseY = baseY;
    item.rotateDeg = rotateDeg;
    timeline_position_get_instance()->put_item(slot, item);
}
// Writes one normalized keyframe into the dynamic slot track.
WASM_EXPORT(wasm_pos_set_keyframe) void wasm_pos_set_keyframe(
    u32 slot, u32 keyframeIndex, i32 offsetMs, float opacity,
    float x, float y, float w, float h, float rotateDeg, float scale
) {
    assert(slot < MAX_DYNAMIC_SLOT_CAP && keyframeIndex < MAX_KEYFRAMES_PER_SLOT);
    timeline_position_get_instance()->set_keyframe(
        slot, keyframeIndex, offsetMs, opacity, x, y, w, h, rotateDeg, scale);
}
// Configures keyframe metadata used to specialize a slot's runtime track mode.
WASM_EXPORT(wasm_pos_set_track_info) void wasm_pos_set_track_info(
    u32 slot, u32 count, u32 easing, u32 contentMask, u32 hasSpatial
) {
    assert(slot < MAX_DYNAMIC_SLOT_CAP);
    timeline_position_get_instance()->set_track_info(slot, count, easing, contentMask, hasSpatial);
}
// Removes a slot and its memberships from the native timeline bitboards.
WASM_EXPORT(wasm_pos_remove_item) void wasm_pos_remove_item(u32 slot) {
    Position<>& pos = *timeline_position_get_instance();
    assert(slot < pos.capacity_slots());
    pos.remove_item(slot);
}
// Sets the known project duration used by timeline evaluation.
WASM_EXPORT(wasm_pos_set_duration) void wasm_pos_set_duration(i64 durationMs) {
    timeline_position_get_instance()->set_duration(durationMs);
}
// Advances to a requested timestamp and returns the resulting QuadStream command count.
WASM_EXPORT(wasm_pos_step_to) u32 wasm_pos_step_to(i64 nextTimeMs) {
    Position<>& pos = *timeline_position_get_instance();
    StateInfo<>& st = *timeline_position_advance(nextTimeMs);
    return engineManager().gpuQuadStream().build_from_position(pos, st);
}
// Rewinds one valid history step and regenerates its QuadStream.
WASM_EXPORT(wasm_pos_undo_step) u32 wasm_pos_undo_step() {
    Position<>& position = *timeline_position_get_instance();
    if (!position.undo_step()) return 0;
    return engineManager().gpuQuadStream().build_from_position(position, *position.state());
}
// Sets canonical stage dimensions and rebuilds geometry for existing items.
WASM_EXPORT(wasm_pos_set_stage_dimensions) void wasm_pos_set_stage_dimensions(float w, float h) {
    timeline_position_get_instance()->set_stage_dimensions(w, h);
}
// Returns the current live slot capacity of Position (multiples of 64, grows dynamically).
WASM_EXPORT(wasm_pos_get_slot_capacity) u32 wasm_pos_get_slot_capacity() {
    return timeline_position_get_instance()->capacity_slots();
}
// Returns the number of 64-bit words in DefaultSlotMask inline SBO (e.g. 4 for 256 inline slots).
WASM_EXPORT(wasm_pos_get_mask_blocks) u32 wasm_pos_get_mask_blocks() {
    return static_cast<u32>(DefaultSlotMask::BLOCK_COUNT);
}
// Returns active mask depth (number of 64-bit words) and individual words (full arbitrary-width support).
WASM_EXPORT(wasm_pos_get_active_mask_depth) u32 wasm_pos_get_active_mask_depth() {
    return timeline_position_get_instance()->active_items().depth();
}
WASM_EXPORT(wasm_pos_get_active_media_mask_depth) u32 wasm_pos_get_active_media_mask_depth() {
    return timeline_position_get_instance()->active_media_items().depth();
}
WASM_EXPORT(wasm_pos_get_active_mask_word) u64 wasm_pos_get_active_mask_word(u32 wordIdx) {
    return timeline_position_get_instance()->active_items().word(wordIdx);
}
WASM_EXPORT(wasm_pos_get_active_media_mask_word) u64 wasm_pos_get_active_media_mask_word(u32 wordIdx) {
    return timeline_position_get_instance()->active_media_items().word(wordIdx);
}
// Returns word 0 of the active-slot bitboard for all media types.
WASM_EXPORT(wasm_pos_get_active_mask) u64 wasm_pos_get_active_mask() {
    return timeline_position_get_instance()->active_items().word(0);
}
// Returns word 0 of the active audio/video-slot bitboard for Web Audio scheduling.
WASM_EXPORT(wasm_pos_get_active_audio_mask) u64 wasm_pos_get_active_audio_mask() {
    return timeline_position_get_instance()->active_media_items().word(0);
}
// Returns word 0 of the active video/audio-slot bitboard for media synchronization.
WASM_EXPORT(wasm_pos_get_active_media_mask) u64 wasm_pos_get_active_media_mask() {
    return timeline_position_get_instance()->active_media_items().word(0);
}
// Returns the current timeline time in milliseconds.
WASM_EXPORT(wasm_pos_get_time) i64 wasm_pos_get_time() {
    return timeline_position_get_instance()->time();
}
// Reports whether any valid native timeline item is configured.
WASM_EXPORT(wasm_pos_has_items) u32 wasm_pos_has_items() {
    return timeline_position_get_instance()->has_items() ? 1 : 0;
}
WASM_EXPORT(wasm_pos_get_item_presentation_ptr) u32
wasm_pos_get_item_presentation_ptr(u32 slot) {
    const Position<>& position = *timeline_position_get_instance();
    assert(slot < position.capacity_slots());
    if (slot >= g_itemPresentation.capacity()) [[unlikely]] g_itemPresentation.ensure_zeroed(slot + 1u);
    const TimelineItem& item = position.item(slot);
    const bool isNeutral = item.type == MediaType::Audio;
    constexpr u32 MAX_SAFE_TIER = static_cast<u32>(MediaTier::Continuous);
    const u32 safeTier = item.tier <= MAX_SAFE_TIER ? static_cast<u32>(item.tier) : MAX_SAFE_TIER;
    Present& presentation = g_itemPresentation[slot];
    presentation.renderTier = isNeutral ? 0u :
        safeTier + 1u;
    presentation.flags = item.flags;
    const Surface* sf = position.find_surface(slot);
    presentation.maskHandle = sf ? sf->get_value<u32, surf::reg::MASK_HANDLE>() : 0u;
    presentation.rotateDeg = item.rotateDeg;
    presentation.spinSpeed = item.spinSpeed;
    presentation.volume = item.volume;
    return static_cast<u32>(reinterpret_cast<usize>(&presentation));
}
// SSOT CSS mask-image: url(...) asset discovery exports for Worker/JS loader (0 JS CSS parsing!)
WASM_EXPORT(wasm_pos_get_mask_url_count) u32 wasm_pos_get_mask_url_count() {
    return timeline_position_get_instance()->mask_slab().urlCount;
}
WASM_EXPORT(wasm_pos_get_mask_url_res_id) u32 wasm_pos_get_mask_url_res_id(u32 idx) {
    return timeline_position_get_instance()->mask_slab().url_res_id_at(idx);
}
WASM_EXPORT(wasm_pos_get_mask_url_ptr) u32 wasm_pos_get_mask_url_ptr(u32 idx) {
    const char* p = timeline_position_get_instance()->mask_slab().url_at(idx);
    return p ? static_cast<u32>(reinterpret_cast<usize>(p)) : 0u;
}
// Writes browser-normalized text style data into the native per-slot text arena.
WASM_EXPORT(wasm_pos_set_text_params) void wasm_pos_set_text_params(
    u32 slot,
    float fontSize, float lineHeight, float letterSpacing, float strokeWidth,
    float anchorX, float anchorY, u32 color, u32 strokeColor,
    u32 shadowColor, float shadowBlur, float shadowOffsetX, float shadowOffsetY,
    u32 fontWeight, u32 textAlign, u32 fontCategory,
    float wordGap, u32 flowFlags, u32 textTransform, u32 fontHash,
    u32 lineCount, u32 styleBits
) {
    assert(slot < MAX_DYNAMIC_SLOT_CAP);
    // styleBits: bit 0 = italic, bit 1-3 = TextDecoration, bit 4 = inheritColor
    Position<>& pos = *timeline_position_get_instance();
    pos.ensure_slot_capacity(slot + 1u);
    TextBlock tb = pos.slot_block(slot);
    tb.set_value<text_reg::FONT_SIZE>(fontSize);
    tb.set_value<text_reg::LINE_HEIGHT>(lineHeight);
    tb.set_value<text_reg::LETTER_SPACING>(letterSpacing);
    tb.set_value<text_reg::STROKE_WIDTH>(strokeWidth);
    tb.set_value<text_reg::ANCHOR_X>(anchorX);
    tb.set_value<text_reg::ANCHOR_Y>(anchorY);
    tb.set_value<text_reg::COLOR>(color);
    tb.set_value<text_reg::STROKE_COLOR>(strokeColor);
    tb.set_value<text_reg::SHADOW_COLOR>(shadowColor);
    tb.set_value<text_reg::SHADOW_BLUR>(shadowBlur);
    tb.set_value<text_reg::SHADOW_OFFSET_X>(shadowOffsetX);
    tb.set_value<text_reg::SHADOW_OFFSET_Y>(shadowOffsetY);
    tb.set_value<text_reg::FONT_WEIGHT>(fontWeight);
    tb.set_value<text_bit::TEXT_ALIGN_LO, 2>(static_cast<u8>(textAlign));
    tb.set_value<text_bit::FONT_CATEGORY_LO, 3>(static_cast<u8>(fontCategory));
    tb.set_value<text_reg::WORD_GAP>(wordGap);
    tb.set_value<text_bit::WHITE_SPACE_NOWRAP, 1>((flowFlags & 1u) != 0u);
    tb.set_value<text_bit::TEXT_OVERFLOW_ELLIP, 1>((flowFlags & 2u) != 0u);
    tb.set_value<text_bit::FLOW_EXPLICIT_W, 1>((flowFlags & 8u) != 0u);
    tb.set_value<text_bit::TEXT_TRANSFORM_LO, 2>(static_cast<u8>(textTransform));
    tb.set_value<text_reg::FONT_HASH>(fontHash);
    tb.set_value<text_bit::LINE_COUNT_BASE, 8>(static_cast<u16>(lineCount > 1 ? lineCount : 1));
    const bool isItalic = (styleBits & 1u) != 0;
    tb.set_value<text_bit::IS_ITALIC, 1>(isItalic);
    tb.set_value<text_bit::DECORATION_UNDERLINE, 3>(static_cast<u8>((styleBits >> 1) & TextDecoration::Mask));
    tb.set_value<text_bit::INHERIT_COLOR, 1>(((styleBits >> 4) & 1u) != 0);
    const u16 resolvedFontFileId = isItalic
        ? font::FontMap::instance().resolveFontFileIdByHash<true>(fontHash, static_cast<u16>(fontWeight))
        : font::FontMap::instance().resolveFontFileIdByHash<false>(fontHash, static_cast<u16>(fontWeight));
    tb.set_value<text_reg::RESOLVED_FONT_ID>(static_cast<u32>(resolvedFontFileId));
    pos.set_slot_text_block(slot, tb);
}
// Exposes the slot_blocks_arena for zero-copy JS reads of Text & Media blocks.
WASM_EXPORT(wasm_pos_get_text_params_ptr) u32 wasm_pos_get_text_params_ptr() {
    return static_cast<u32>(reinterpret_cast<usize>(
        timeline_position_get_instance()->text_params_arena()));
}
// Exposes the slot_blocks_arena for zero-copy JS reads of Path & Media blocks.
WASM_EXPORT(wasm_pos_get_path_params_ptr) u32 wasm_pos_get_path_params_ptr() {
    return static_cast<u32>(reinterpret_cast<usize>(
        timeline_position_get_instance()->slot_blocks_arena()));
}
// Exposes the SVG Path d string for a given slot.
WASM_EXPORT(wasm_pos_get_path_string_ptr) u32 wasm_pos_get_path_string_ptr(u32 slot) {
    return static_cast<u32>(reinterpret_cast<usize>(
        path::PathArena::instance().get_path(slot)));
}
// Configures per-slot bass-reactive timing and color count.
WASM_EXPORT(wasm_pos_set_bass_params) void wasm_pos_set_bass_params(
    u32 slot, float hop, u32 colorCount, u32 isBassActive
) {
    assert(slot < MAX_DYNAMIC_SLOT_CAP);
    timeline_position_get_instance()->set_bass_params(slot, hop, colorCount, isBassActive);
}
// Writes one theme color pair into the fixed bass color table.
WASM_EXPORT(wasm_pos_set_bass_color) void wasm_pos_set_bass_color(
    u32 slot, u32 colorIdx, u32 bgRgba, u32 textRgba
) {
    assert(slot < MAX_DYNAMIC_SLOT_CAP && colorIdx < MAX_BASS_COLORS);
    timeline_position_get_instance()->set_bass_color(slot, colorIdx, bgRgba, textRgba);
}
// Copies externally prepared hit indices into the preallocated native hit buffer.
WASM_EXPORT(wasm_pos_set_bass_hits) void wasm_pos_set_bass_hits(
    u32 slot, const u16* hits, u32 count
) {
    assert(slot < MAX_DYNAMIC_SLOT_CAP && hits != nullptr);
    timeline_position_get_instance()->set_bass_hit_data(slot, hits, count);
}
// Resolves bass colors/hit index into optional caller-provided output cells.
WASM_EXPORT(wasm_pos_resolve_bass_colors) void wasm_pos_resolve_bass_colors(
    u32 slot, double nowMs, u32* outBg, u32* outText, u32* outHitIdx
) {
    const Position<>& position = *timeline_position_get_instance();
    assert(slot < position.capacity_slots());
    const TimePoint timeMs = static_cast<TimePoint>(nowMs);
    if (outBg) *outBg = position.resolve_bass_bg_color(slot, timeMs);
    if (outText) *outText = position.resolve_bass_text_color(slot, timeMs);
    if (outHitIdx) *outHitIdx = position.resolve_bass_hit_index(slot, timeMs);
}
// Exposes the 32-byte EvalPlanesAbi descriptor (Pure SoA pointers) for zero-copy JS Debug Inspector reads.
WASM_EXPORT(wasm_pos_get_eval_planes_ptr) u32 wasm_pos_get_eval_planes_ptr() {
    return static_cast<u32>(reinterpret_cast<usize>(
        timeline_position_get_instance()->eval_planes_abi()));
}
WASM_EXPORT(wasm_pos_get_eval_visible_word) u64 wasm_pos_get_eval_visible_word(u32 wordIdx) {
    return timeline_position_get_instance()->eval_visible_bb().word(wordIdx);
}
WASM_EXPORT(wasm_pos_get_eval_dynamic_word) u64 wasm_pos_get_eval_dynamic_word(u32 wordIdx) {
    return timeline_position_get_instance()->eval_dynamic_mode_bb().word(wordIdx);
}
WASM_EXPORT(wasm_pos_update_slot_text_bounds) void wasm_pos_update_slot_text_bounds(u32 slot, float realW, float realH) {
    Position<>& position = *timeline_position_get_instance();
    assert(slot < position.capacity_slots() && realW > 0.0f && realH > 0.0f);
    position.update_slot_text_bounds(slot, realW, realH);
}
WASM_EXPORT(wasm_pos_get_item_start_ms) i64 wasm_pos_get_item_start_ms(u32 slot) {
    const Position<>& position = *timeline_position_get_instance();
    assert(slot < position.capacity_slots());
    return position.item(slot).startMs;
}
WASM_EXPORT(wasm_pos_get_item_end_ms) i64 wasm_pos_get_item_end_ms(u32 slot) {
    const Position<>& position = *timeline_position_get_instance();
    assert(slot < position.capacity_slots());
    return position.item(slot).endMs;
}
// Font Variant Mapping Table (Bản đồ hóa Font Variant) WASM Exports
WASM_EXPORT(wasm_font_map_load_manifest) u32 wasm_font_map_load_manifest(const char* jsonPtr, u32 jsonLen) {
    if (!jsonPtr || jsonLen == 0) return 0;
    return font::FontMap::instance().loadManifestJson(jsonPtr, jsonLen) ? 1 : 0;
}
WASM_EXPORT(wasm_font_map_get_upload_ptr) u32 wasm_font_map_get_upload_ptr() {
    return static_cast<u32>(reinterpret_cast<usize>(
        font::FontMap::instance().getUploadBuffer()));
}
WASM_EXPORT(wasm_font_map_get_upload_capacity) u32 wasm_font_map_get_upload_capacity() {
    return font::FontMap::instance().getUploadCapacity();
}
WASM_EXPORT(wasm_font_map_commit_file) u32 wasm_font_map_commit_file(const char* pathPtr, u32 pathLen, u32 byteCount) {
    if (!pathPtr || pathLen == 0 || byteCount == 0) return 0;
    const u32 fid = font::FontMap::instance().commitUpload(pathPtr, pathLen, byteCount);
    if (fid != 0) Render::invalidate_all_text_caches();
    return fid;
}
WASM_EXPORT(wasm_font_map_resolve_file) u32 wasm_font_map_resolve_file(const char* familyPtr, u32 familyLen, u32 weight, u32 isItalic) {
    MultiArray<char, FONT_FAMILY_BUF_CAP> famBuf;
    famBuf[0] = '\0';
    if (familyPtr && familyLen > 0) {
        const u32 len = min(familyLen, static_cast<u32>(FONT_FAMILY_BUF_CAP - 1u));
        std::memcpy(famBuf.data(), familyPtr, len);
        famBuf[len] = '\0';
    }
    return (isItalic != 0)
        ? font::FontMap::instance().resolveFontFileId<true>(famBuf.data(), static_cast<u16>(weight))
        : font::FontMap::instance().resolveFontFileId<false>(famBuf.data(), static_cast<u16>(weight));
}
WASM_EXPORT(wasm_font_map_get_file_buffer_ptr) u32 wasm_font_map_get_file_buffer_ptr(u32 fileId) {
    const u8* buf = font::FontMap::instance().getFileBuffer(static_cast<u16>(fileId));
    return static_cast<u32>(reinterpret_cast<usize>(buf));
}
WASM_EXPORT(wasm_font_map_get_file_buffer_size) u32 wasm_font_map_get_file_buffer_size(u32 fileId) {
    return font::FontMap::instance().getFileSize(static_cast<u16>(fileId));
}
WASM_EXPORT(wasm_font_map_get_file_key) u32 wasm_font_map_get_file_key(u32 fileId) {
    return font::FontMap::instance().getFileKey(static_cast<u16>(fileId));
}
WASM_EXPORT(wasm_font_map_get_file_path) u32 wasm_font_map_get_file_path(u32 fileId, char* outBuf, u32 maxLen) {
    if (!outBuf || maxLen == 0) return 0;
    const font::FontRec* rec = font::FontMap::instance().getFileRecord(static_cast<u16>(fileId));
    if (!rec) return 0;
    return static_cast<u32>(copy_cstr_bounded(outBuf, maxLen, rec->path));
}
WASM_EXPORT(wasm_font_map_get_family_count) u32 wasm_font_map_get_family_count() {
    return font::FontMap::instance().familyCount();
}
WASM_EXPORT(wasm_font_map_get_file_count) u32 wasm_font_map_get_file_count() {
    return font::FontMap::instance().fileCount();
}
WASM_EXPORT(wasm_font_map_load_manifest_file) u32 wasm_font_map_load_manifest_file(const char* pathPtr) {
    const char* path = (pathPtr && pathPtr[0]) ? pathPtr : DEFAULT_FONT_MANIFEST_PATH;
    return font::FontMap::instance().loadManifestFile(path) ? 1 : 0;
}
WASM_EXPORT(wasm_font_map_load_file_direct) u32 wasm_font_map_load_file_direct(const char* pathPtr) {
    if (!pathPtr || !pathPtr[0]) return 0;
    return font::FontMap::instance().loadFontFileDirect(pathPtr);
}
WASM_EXPORT(wasm_font_map_load_all_fonts) u32 wasm_font_map_load_all_fonts() {
    return font::FontMap::instance().loadAllManifestFonts();
}
WASM_EXPORT(wasm_text_font_load_by_file_id) u32 wasm_text_font_load_by_file_id(u32 fileId) {
    return text_font_load_by_file_id(static_cast<u16>(fileId));
}
WASM_EXPORT(wasm_pos_get_slot_resource_id) u32 wasm_pos_get_slot_resource_id(u32 slot) {
    const Position<>& pos = *timeline_position_get_instance();
    assert(slot < pos.capacity_slots());
    return pos.item(slot).resourceId;
}
WASM_EXPORT(wasm_pos_get_defined_props) u64 wasm_pos_get_defined_props(u32 slot) {
    const Position<>& pos = *timeline_position_get_instance();
    assert(slot < pos.capacity_slots());
    return pos.defined_props(slot);
}
WASM_EXPORT(wasm_pos_get_keyframed_props) u64 wasm_pos_get_keyframed_props(u32 slot) {
    const Position<>& pos = *timeline_position_get_instance();
    assert(slot < pos.capacity_slots());
    return pos.keyframed_props(slot);
}
WASM_EXPORT(wasm_pos_get_static_zobrist_key) Key wasm_pos_get_static_zobrist_key(u32 slot) {
    const Position<>& pos = *timeline_position_get_instance();
    assert(slot < pos.capacity_slots());
    return pos.static_zobrist_key(slot);
}
WASM_EXPORT(wasm_pos_get_defined_props_word) u64 wasm_pos_get_defined_props_word(u32 slot, u32 wordIdx) {
    const Position<>& pos = *timeline_position_get_instance();
    assert(slot < pos.capacity_slots());
    return pos.defined_props_word(slot, wordIdx);
}
WASM_EXPORT(wasm_pos_get_keyframed_props_word) u64 wasm_pos_get_keyframed_props_word(u32 slot, u32 wordIdx) {
    const Position<>& pos = *timeline_position_get_instance();
    assert(slot < pos.capacity_slots());
    return pos.keyframed_props_word(slot, wordIdx);
}
WASM_EXPORT(wasm_pos_get_total_defined_count) u32 wasm_pos_get_total_defined_count() {
    const Position<>& pos = *timeline_position_get_instance();
    u32 total = 0;
    pos.populated_slots().for_each_active([&](u32 s) {
        const auto& m = pos.defined_prop_mask(s);
        total += m.any() ? m.popcount() : BitOps<u64>::popcount64(pos.defined_props(s));
    });
    return total;
}
WASM_EXPORT(wasm_pos_get_total_keyframed_count) u32 wasm_pos_get_total_keyframed_count() {
    const Position<>& pos = *timeline_position_get_instance();
    u32 total = 0;
    pos.populated_slots().for_each_active([&](u32 s) {
        total += pos.keyframed_prop_mask(s).popcount();
    });
    return total;
}
WASM_EXPORT(wasm_pos_get_static_slot_count) u32 wasm_pos_get_static_slot_count() {
    const Position<>& pos = *timeline_position_get_instance();
    u32 count = 0;
    pos.populated_slots().for_each_active([&](u32 s) {
        count += pos.keyframed_prop_mask(s).empty() ? 1u : 0u;
    });
    return count;
}
WASM_EXPORT(wasm_pos_get_slot_media_type) u32 wasm_pos_get_slot_media_type(u32 slot) {
    const Position<>& pos = *timeline_position_get_instance();
    assert(slot < pos.capacity_slots());
    return static_cast<u32>(pos.item(slot).type);
}
WASM_EXPORT(wasm_renderer_invalidate_text_caches) void wasm_renderer_invalidate_text_caches() {
    Render::invalidate_all_text_caches();
}
WASM_EXPORT(wasm_pos_get_track_count) u32 wasm_pos_get_track_count(u32 slot) {
    const Position<>& pos = *timeline_position_get_instance();
    assert(slot < pos.capacity_slots());
    return pos.get_track(slot).count;
}
WASM_EXPORT(wasm_pos_get_track_content_mask) u32 wasm_pos_get_track_content_mask(u32 slot) {
    const Position<>& pos = *timeline_position_get_instance();
    assert(slot < pos.capacity_slots());
    return pos.get_track(slot).contentMask;
}
WASM_EXPORT(wasm_pos_get_track_frame_offset) i32 wasm_pos_get_track_frame_offset(u32 slot, u32 kfIdx) {
    const Position<>& pos = *timeline_position_get_instance();
    assert(slot < pos.capacity_slots() && kfIdx < MAX_KEYFRAMES_PER_SLOT);
    return pos.keyframe_offset_ms(slot, kfIdx);
}
WASM_EXPORT(wasm_pos_get_track_active_steps) u32 wasm_pos_get_track_active_steps(u32 slot, i64 nowMs) {
    const Position<>& pos = *timeline_position_get_instance();
    assert(slot < pos.capacity_slots());
    const i32 relMs = static_cast<i32>(static_cast<TimePoint>(nowMs) - pos.item(slot).startMs);
    const i32 step = txt::StepArena::instance().resolve_active_step(slot, relMs);
    return (step >= 0) ? static_cast<u32>(step + 1) : 0u;
}
WASM_EXPORT(wasm_pos_get_slot_mode) u32 wasm_pos_get_slot_mode(u32 slot) {
    const Position<>& pos = *timeline_position_get_instance();
    assert(slot < pos.capacity_slots());
    return static_cast<u32>(pos.mode_of(slot));
}
WASM_EXPORT(wasm_pos_get_by_mode_bb_word) u64 wasm_pos_get_by_mode_bb_word(u32 mode, u32 wordIdx) {
    assert(mode < TRACK_MODE_NB);
    return timeline_position_get_instance()->by_mode_bb_array()[mode].word(wordIdx);
}
WASM_EXPORT(wasm_pos_get_by_mode_bb) u64 wasm_pos_get_by_mode_bb(u32 mode) {
    assert(mode < TRACK_MODE_NB);
    return timeline_position_get_instance()->by_mode_bb_array()[mode].word(0);
}
WASM_EXPORT(wasm_pos_get_state_dirty_bb_word) u64 wasm_pos_get_state_dirty_bb_word(u32 wordIdx) {
    return timeline_position_get_instance()->state()->dirtyBB.word(wordIdx);
}
WASM_EXPORT(wasm_pos_get_state_dirty_bb) u64 wasm_pos_get_state_dirty_bb() {
    return timeline_position_get_instance()->state()->dirtyBB.word(0);
}

WASM_EXPORT(wasm_pos_get_state_occluded_bb) u64 wasm_pos_get_state_occluded_bb() {
    return static_cast<u64>(timeline_position_get_instance()->state()->occludedBB);
}

WASM_EXPORT(wasm_pos_get_state_occluded_slots_bb) u64 wasm_pos_get_state_occluded_slots_bb() {
    return timeline_position_get_instance()->state()->occludedSlotsBB.word(0);
}

WASM_EXPORT(wasm_pos_get_static_occluded_slots_bb) u64 wasm_pos_get_static_occluded_slots_bb() {
    return timeline_position_get_instance()->static_occluded_slots_bb().word(0);
}

WASM_EXPORT(wasm_pos_is_slot_fully_occluded) u32 wasm_pos_is_slot_fully_occluded(u32 slot) {
    const Position<>& pos = *timeline_position_get_instance();
    assert(slot < pos.capacity_slots());
    return pos.is_slot_fully_occluded(slot) ? 1u : 0u;
}

WASM_EXPORT(wasm_pos_is_slot_partially_occluded) u32 wasm_pos_is_slot_partially_occluded(u32 slot) {
    const Position<>& pos = *timeline_position_get_instance();
    assert(slot < pos.capacity_slots());
    return pos.is_slot_partially_occluded(slot) ? 1u : 0u;
}

WASM_EXPORT(wasm_pos_get_slot_visible_tiles) u64 wasm_pos_get_slot_visible_tiles(u32 slot) {
    const Position<>& pos = *timeline_position_get_instance();
    assert(slot < pos.capacity_slots());
    return pos.slot_visible_tiles(slot).value;
}

WASM_EXPORT(wasm_pos_get_slot_scissor_ptr) u32 wasm_pos_get_slot_scissor_ptr(u32 slot) {
    const Position<>& pos = *timeline_position_get_instance();
    assert(slot < pos.capacity_slots());
    return static_cast<u32>(reinterpret_cast<usize>(&pos.slot_scissor_box(slot)));
}

WASM_EXPORT(wasm_pos_get_slot_scissor_box) void wasm_pos_get_slot_scissor_box(u32 slot, float* outBox) {
    const Position<>& pos = *timeline_position_get_instance();
    assert(outBox != nullptr && slot < pos.capacity_slots());
    const Rect<float>& box = pos.slot_scissor_box(slot);
    outBox[0] = box.x0;
    outBox[1] = box.y0;
    outBox[2] = box.x1;
    outBox[3] = box.y1;
}

WASM_EXPORT(wasm_pos_get_z_shadow_bb) u64 wasm_pos_get_z_shadow_bb(u32 slot) {
    const Position<>& pos = *timeline_position_get_instance();
    assert(slot < pos.capacity_slots());
    return pos.z_shadow_bb(slot).word(0);
}

WASM_EXPORT(wasm_pos_blockers_bb) u64 wasm_pos_blockers_bb() {
    return timeline_position_get_instance()->static_fullscreen_blockers_bb().word(0);
}
WASM_EXPORT(wasm_pos_get_static_fullscreen_blockers_bb) u64 wasm_pos_get_static_fullscreen_blockers_bb() {
    return wasm_pos_blockers_bb();
}
WASM_EXPORT(wasm_pos_debug_eval) u32 wasm_pos_debug_eval(u32 slot, i64 nowMs) {
    const Position<>& pos = *timeline_position_get_instance();
    assert(slot < pos.capacity_slots());
    u16 flags = 0;
    u16 filter = 0;
    pos.evaluate_text_state(slot, static_cast<TimePoint>(nowMs), flags, filter);
    return (static_cast<u32>(flags) << 16) | filter;
}
WASM_EXPORT(wasm_pos_debug_step_info) u32 wasm_pos_debug_step_info(u32 slot) {
    const Position<>& pos = *timeline_position_get_instance();
    assert(slot < pos.capacity_slots());
    const StateInfo<>& st = *pos.state();
    const u32 inActive = st.activeBB.test_bit(slot) ? 1u : 0u;
    const u32 inDirty = st.dirtyBB.test_bit(slot) ? 1u : 0u;
    const u32 mode = static_cast<u32>(pos.mode_of(slot));
    return (inActive << 0) | (inDirty << 1) | (mode << 4);
}
WASM_EXPORT(wasm_pos_debug_slot_filter) u32 wasm_pos_debug_slot_filter(u32 slot) {
    const Position<>& pos = *timeline_position_get_instance();
    assert(slot < pos.capacity_slots());
    return pos.eval_meta(slot).filter;
}
WASM_EXPORT(wasm_pos_debug_slot_flags) u32 wasm_pos_debug_slot_flags(u32 slot) {
    const Position<>& pos = *timeline_position_get_instance();
    assert(slot < pos.capacity_slots());
    return pos.eval_meta(slot).flags;
}
WASM_EXPORT(wasm_pos_debug_check4) u32 wasm_pos_debug_check4(u32 slot) {
    const Position<>& pos = *timeline_position_get_instance();
    assert(slot < pos.capacity_slots());
    const StateInfo<>& st = *pos.state();
    const u32 a = st.dirtyBB.test_bit(slot) ? 1u : 0u;
    const u32 b = st.activeBB.test_bit(slot) ? 1u : 0u;
    const u32 c = pos.by_type_bb<MediaType::Text>().test_bit(slot) ? 1u : 0u;
    const u32 d = pos.by_mode_bb<TrackMode::Procedural>().test_bit(slot) ? 1u : 0u;
    return a | (b << 1) | (c << 2) | (d << 3);
}
WASM_EXPORT(wasm_pos_debug_pointers) u32 wasm_pos_debug_pointers(u32 idx) {
    Position<>* pos = timeline_position_get_instance();
    return (idx == 0u) ? static_cast<u32>(reinterpret_cast<usize>(pos))
                       : ((idx == 1u) ? static_cast<u32>(reinterpret_cast<usize>(pos->state())) : 0u);
}
WASM_EXPORT(wasm_pos_get_by_nature_bb) u64 wasm_pos_get_by_nature_bb(u32 nature) {
    assert(nature < DYNAMIC_NATURE_NB);
    return timeline_position_get_instance()->by_nature_bb_array()[nature].word(0);
}
WASM_EXPORT(wasm_pos_get_by_dynamic_axis_bb) u64 wasm_pos_get_by_dynamic_axis_bb(u32 axis) {
    assert(axis < DYNAMIC_AXIS_NB);
    return timeline_position_get_instance()->by_dynamic_axis_bb_array()[axis].word(0);
}
WASM_EXPORT(wasm_pos_get_varying_props_mask) u32 wasm_pos_get_varying_props_mask(u32 slot) {
    const Position<>& pos = *timeline_position_get_instance();
    assert(slot < pos.capacity_slots());
    return pos.varying_props_mask(slot);
}
WASM_EXPORT(wasm_pos_get_chunk_kf_active_bb) u64 wasm_pos_get_chunk_kf_active_bb() {
    return timeline_position_get_instance()->chunk_kf_active_bb().word(0);
}
WASM_EXPORT(wasm_pos_get_chunk_base_zobrist_lo) u32 wasm_pos_get_chunk_base_zobrist_lo() {
    return static_cast<u32>(timeline_position_get_instance()->chunk_base_zobrist() & INVALID_U32);
}
WASM_EXPORT(wasm_pos_get_chunk_base_zobrist_hi) u32 wasm_pos_get_chunk_base_zobrist_hi() {
    return static_cast<u32>((timeline_position_get_instance()->chunk_base_zobrist() >> 32) & INVALID_U32);
}
WASM_EXPORT(wasm_pos_get_running_dynamic_zobrist_lo) u32 wasm_pos_get_running_dynamic_zobrist_lo() {
    return static_cast<u32>(timeline_position_get_instance()->running_dynamic_zobrist() & INVALID_U32);
}
WASM_EXPORT(wasm_pos_get_running_dynamic_zobrist_hi) u32 wasm_pos_get_running_dynamic_zobrist_hi() {
    return static_cast<u32>((timeline_position_get_instance()->running_dynamic_zobrist() >> 32) & INVALID_U32);
}
WASM_EXPORT(wasm_pos_get_state_zobrist_lo) u32 wasm_pos_get_state_zobrist_lo() {
    return static_cast<u32>(timeline_position_get_instance()->state()->key & INVALID_U32);
}
WASM_EXPORT(wasm_pos_get_state_zobrist_hi) u32 wasm_pos_get_state_zobrist_hi() {
    return static_cast<u32>((timeline_position_get_instance()->state()->key >> 32) & INVALID_U32);
}

// ============================================================================
// Stockfish-Style ConfigOptions & OptionsMap WASM Exports
// ============================================================================
static MultiArray<char, CONFIG_SCRATCH_CAP> g_configScratch{};

WASM_EXPORT(wasm_config_get_scratch_ptr) char* wasm_config_get_scratch_ptr() {
    return g_configScratch.data();
}

WASM_EXPORT(wasm_config_get_scratch_capacity) u32 wasm_config_get_scratch_capacity() {
    return static_cast<u32>(CONFIG_SCRATCH_CAP);
}

WASM_EXPORT(wasm_config_init) void wasm_config_init() {
    engineManager().config_options().init_defaults();
}

WASM_EXPORT(wasm_config_get_json) u32 wasm_config_get_json(char* outBuf, u32 maxLen) {
    if (!outBuf || maxLen == 0) {
        outBuf = g_configScratch.data();
        maxLen = static_cast<u32>(CONFIG_SCRATCH_CAP);
    }
    return engineManager().config_options().to_json(outBuf, maxLen);
}

WASM_EXPORT(wasm_config_set_json) u32 wasm_config_set_json(const char* jsonStr, u32 len) {
    if (!jsonStr || len == 0) return 0;
    const bool ok = cutProject().do_edit<CONFIG>(jsonStr, len);
    return ok ? 1U : 0U;
}

WASM_EXPORT(wasm_config_get_str) u32 wasm_config_get_str(const char* key, char* outBuf, u32 maxLen) {
    if (!key) return 0;
    if (!outBuf || maxLen == 0) {
        outBuf = g_configScratch.data();
        maxLen = static_cast<u32>(CONFIG_SCRATCH_CAP);
    }
    const ConfigOption* opt = engineManager().config_options().find(key);
    if (!opt) return 0;
    return static_cast<u32>(copy_cstr_bounded(outBuf, maxLen, opt->string_val()));
}

WASM_EXPORT(wasm_config_set_str) u32 wasm_config_set_str(const char* key, const char* val) {
    if (!key || !val) return 0;
    return engineManager().config_options().set(key, val) ? 1U : 0U;
}

WASM_EXPORT(wasm_config_get_double) double wasm_config_get_double(const char* key, double defaultVal) {
    if (!key) return defaultVal;
    const ConfigOption* opt = engineManager().config_options().find(key);
    return opt ? opt->double_val() : defaultVal;
}

WASM_EXPORT(wasm_config_set_double) void wasm_config_set_double(const char* key, double val) {
    if (key) engineManager().config_options().set(key, val);
}

// ============================================================================
// Unified do_edit<Action> & Stockfish StateInfo Undo/Redo WASM Exports
// ============================================================================
static HistDirty g_lastEditDirty{};

WASM_EXPORT(wasm_project_do_edit) u32 wasm_project_do_edit(u32 actionType, const char* jsonStr, u32 len) {
    if (!jsonStr || len == 0) return 0;
    const bool ok = dispatch_do_edit(actionType, jsonStr, len, &g_lastEditDirty);
    return ok ? 1U : 0U;
}

WASM_EXPORT(wasm_project_undo) u32 wasm_project_undo() {
    const bool ok = cutProject().step_edit<false>(&g_lastEditDirty);
    return ok ? 1U : 0U;
}

WASM_EXPORT(wasm_project_redo) u32 wasm_project_redo() {
    const bool ok = cutProject().step_edit<true>(&g_lastEditDirty);
    return ok ? 1U : 0U;
}

WASM_EXPORT(wasm_project_can_undo) u32 wasm_project_can_undo() {
    return cutProject().can_undo() ? 1U : 0U;
}

WASM_EXPORT(wasm_project_can_redo) u32 wasm_project_can_redo() {
    return cutProject().can_redo() ? 1U : 0U;
}

WASM_EXPORT(wasm_project_get_last_dirty_bb_word) u64 wasm_project_get_last_dirty_bb_word(u32 wordIdx) {
    return g_lastEditDirty.all_dirty_bb().word(wordIdx);
}

WASM_EXPORT(wasm_project_get_last_dirty_bb) u64 wasm_project_get_last_dirty_bb() {
    return g_lastEditDirty.all_dirty_bb().word(0);
}

WASM_EXPORT(wasm_project_get_step_count) u32 wasm_project_get_step_count() {
    return ProjectHistory::instance().step_count();
}

// ============================================================================
// Selection Outline Engine WASM Exports (GEMINI.md Rule 9: JS Zero-Business)
// ============================================================================
static timeline::OutlineEngine s_selectionEngine;

WASM_EXPORT(wasm_selection_get_input_indices_ptr) u32* wasm_selection_get_input_indices_ptr() {
    return s_selectionEngine.inputIndices.data();
}

WASM_EXPORT(wasm_selection_compute_outlines) u32 wasm_selection_compute_outlines(u32 count) {
    if (count == 0u) {
        s_selectionEngine.segmentCount = 0u;
        return 0u;
    }
    if (count > timeline::OutlineEngine::MAX_SELECTED_INPUT) count = timeline::OutlineEngine::MAX_SELECTED_INPUT;
    const Position<>& pos = *timeline_position_get_instance();
    return s_selectionEngine.compute_outlines(pos, count);
}

WASM_EXPORT(wasm_selection_get_segments_ptr) const timeline::SelSeg* wasm_selection_get_segments_ptr() {
    return s_selectionEngine.segments.data();
}

WASM_EXPORT(wasm_selection_get_segment_count) u32 wasm_selection_get_segment_count() {
    return s_selectionEngine.segmentCount;
}

WASM_EXPORT(wasm_selection_hit_test) i32 wasm_selection_hit_test(float stageX, float stageY) {
    const Position<>& pos = *timeline_position_get_instance();
    return s_selectionEngine.hit_test(pos, stageX, stageY);
}

WASM_EXPORT(wasm_selection_marquee_hit_test) u32 wasm_selection_marquee_hit_test(float x0, float y0, float x1, float y1) {
    const Position<>& pos = *timeline_position_get_instance();
    return s_selectionEngine.marquee_hit_test(pos, x0, y0, x1, y1);
}

WASM_EXPORT(wasm_selection_get_hit_indices_ptr) const u32* wasm_selection_get_hit_indices_ptr() {
    return s_selectionEngine.hitIndices.data();
}

WASM_EXPORT(wasm_pos_get_top_level_count) u32 wasm_pos_get_top_level_count() {
    return timeline_position_get_instance()->get_top_level_count();
}

WASM_EXPORT(wasm_render_selection_overlay) void wasm_render_selection_overlay(
    float stageW, float stageH, float dx, float dy, float lineThick
) {
    Render::render_selection_overlay(
        stageW, stageH,
        s_selectionEngine.segments.data(), s_selectionEngine.segmentCount,
        dx, dy,
        lineThick
    );
}

WASM_EXPORT(wasm_clear_selection_overlay) void wasm_clear_selection_overlay(float stageW, float stageH) {
    s_selectionEngine.segmentCount = 0;
    s_selectionEngine.hitCount = 0;
    Render::render_selection_overlay(
        stageW, stageH,
        nullptr, 0, 0.0f, 0.0f,
        2.0f
    );
}

WASM_EXPORT(wasm_renderer_ensure_slot_text_shaped) void wasm_renderer_ensure_slot_text_shaped(u32 slot, float sx) {
    Render::ensure_slot_text_shaped(slot, sx);
}

WASM_EXPORT(wasm_renderer_get_slot_glyph_cache) u32 wasm_renderer_get_slot_glyph_cache(u32 slot) {
    return Render::get_slot_glyph_cache(slot);
}

WASM_EXPORT(wasm_renderer_get_glyph_cache_count) u32 wasm_renderer_get_glyph_cache_count(u32 cacheSlot) {
    return Render::get_glyph_cache_count(cacheSlot);
}

// ============================================================================
// LOAD-ONCE DISK .shader.glsl REGISTRY & VARIABLE-SLAB EffectArena WASM EXPORTS
// Zero Cloned Headers, Zero Backward Compat, 1 Single EffectItem (32B) Type!
// ============================================================================
WASM_EXPORT(wasm_fx_registry_clear) void wasm_fx_registry_clear() {
    effect_registry::EffectRegistry::instance().clear();
    effect_catalog::global_effect_arena().clear();
}

WASM_EXPORT(wasm_fx_get_shader_scratch_ptr) char* wasm_fx_get_shader_scratch_ptr() {
    return effect_registry::EffectRegistry::instance().shader_upload_scratch();
}

WASM_EXPORT(wasm_fx_get_shader_scratch_cap) u32 wasm_fx_get_shader_scratch_cap() {
    return effect_registry::SHADER_SCRATCH_CAP;
}

WASM_EXPORT(wasm_fx_get_defaults_scratch_ptr) effect_registry::DefaultOverride* wasm_fx_get_defaults_scratch_ptr() {
    return effect_registry::EffectRegistry::instance().defaults_upload_scratch();
}

WASM_EXPORT(wasm_fx_get_defaults_scratch_cap) u32 wasm_fx_get_defaults_scratch_cap() {
    return effect_registry::DEFAULTS_SCRATCH_CAP;
}

WASM_EXPORT(wasm_fx_register_glsl) u32 wasm_fx_register_glsl(
    const char* canonicalName, u32 aliasHash, u32 glslLen, u32 defaultCount
) {
    auto& reg = effect_registry::EffectRegistry::instance();
    const char* glslPtr = reg.shader_upload_scratch();
    const auto* defPtr  = (defaultCount > 0u) ? reg.defaults_upload_scratch() : nullptr;
    return static_cast<u32>(reg.register_glsl(canonicalName, aliasHash, glslPtr, glslLen, defPtr, defaultCount));
}

WASM_EXPORT(wasm_fx_alloc_zip_buf) u8* wasm_fx_alloc_zip_buf(u32 byteLen) {
    return effect_registry::EffectRegistry::instance().zip_upload_scratch(byteLen);
}

WASM_EXPORT(wasm_fx_register_zip) u32 wasm_fx_register_zip(u32 byteLen, u32 aliasHash) {
    auto& reg = effect_registry::EffectRegistry::instance();
    const u8* ptr = (byteLen > 0u && byteLen <= reg.zip_upload_cap()) ? reg.zip_upload_scratch(byteLen) : nullptr;
    const u16 sid = ptr ? reg.register_zip(Span<const u8>(ptr, byteLen), aliasHash) : 0u;
    reg.release_zip_upload_scratch();
    return static_cast<u32>(sid);
}

WASM_EXPORT(wasm_fx_bind_alias) void wasm_fx_bind_alias(u32 schemaId, u32 aliasHash) {
    effect_registry::EffectRegistry::instance().bind_alias(static_cast<u16>(schemaId), aliasHash);
}

WASM_EXPORT(wasm_fx_canon_hash) u32 wasm_fx_canon_hash(const char* name) {
    return effect_catalog::fnv1a_canon(name);
}

WASM_EXPORT(wasm_fx_find_schema) u32 wasm_fx_find_schema(const char* name) {
    return static_cast<u32>(effect_registry::EffectRegistry::instance().find_by_name(name));
}

WASM_EXPORT(wasm_fx_get_missing_count) u32 wasm_fx_get_missing_count() {
    return effect_registry::EffectRegistry::instance().missing_count();
}

WASM_EXPORT(wasm_fx_get_missing_name_ptr) const char* wasm_fx_get_missing_name_ptr(u32 idx) {
    const auto* e = effect_registry::EffectRegistry::instance().missing_entry(idx);
    return e ? e->name.data() : nullptr;
}

WASM_EXPORT(wasm_fx_get_missing_hash) u32 wasm_fx_get_missing_hash(u32 idx) {
    const auto* e = effect_registry::EffectRegistry::instance().missing_entry(idx);
    return e ? e->hash : 0u;
}

WASM_EXPORT(wasm_fx_clear_missing) void wasm_fx_clear_missing() {
    effect_registry::EffectRegistry::instance().clear_missing();
}

WASM_EXPORT(wasm_fx_get_registry_stats) void wasm_fx_get_registry_stats(u32* out4) {
    if (!out4) return;
    const auto& reg   = effect_registry::EffectRegistry::instance();
    const auto& arena = effect_catalog::global_effect_arena();
    out4[0] = reg.schema_count();
    out4[1] = arena.instanceCount;
    out4[2] = arena.regUsed * static_cast<u32>(sizeof(float));
    out4[3] = reg.glsl_bytes_used();
}

WASM_EXPORT(wasm_fx_arena_clear) void wasm_fx_arena_clear() {
    effect_catalog::global_effect_arena().clear();
}

WASM_EXPORT(wasm_fx_instantiate_by_name) u32 wasm_fx_instantiate_by_name(const char* name) {
    return static_cast<u32>(effect_catalog::global_effect_arena().instantiate_by_name(name));
}

WASM_EXPORT(wasm_fx_reset_defaults) u32 wasm_fx_reset_defaults(u32 slot) {
    return effect_catalog::global_effect_arena().reset_instance_defaults(static_cast<u16>(slot)) ? 1u : 0u;
}

WASM_EXPORT(wasm_fx_get_float_ptr) const float* wasm_fx_get_float_ptr(u32 slot) {
    const auto& arena = effect_catalog::global_effect_arena();
    if (slot >= arena.instanceCount) return nullptr;
    return arena.reg_ptr(arena.item(static_cast<u16>(slot)).roff());
}

WASM_EXPORT(wasm_fx_get_items_ptr) const Fx* wasm_fx_get_items_ptr() {
    return effect_catalog::global_effect_arena().items.data();
}

// ============================================================================
// WARM PATH: DIRECT ATOMIC IN-PLACE MUTATION API (< 100ns, Zero JSON)
// ============================================================================
WASM_EXPORT(wasm_pos_mutate_reg_f32) void wasm_pos_mutate_reg_f32(u32 slot, u32 regIdx, float val) {
    Position<>* pos = timeline_position_get_instance();
    if (pos && slot < pos->capacity_slots()) {
        pos->mutate_slot_reg_f32(slot, regIdx, val);
    }
}

WASM_EXPORT(wasm_pos_mutate_reg_u32) void wasm_pos_mutate_reg_u32(u32 slot, u32 regIdx, u32 val) {
    Position<>* pos = timeline_position_get_instance();
    if (pos && slot < pos->capacity_slots()) {
        pos->mutate_slot_reg_u32(slot, regIdx, val);
    }
}

WASM_EXPORT(wasm_pos_mutate_bit) void wasm_pos_mutate_bit(u32 slot, u32 bitIdx, u32 val) {
    Position<>& pos = *timeline_position_get_instance();
    assert(slot < pos.capacity_slots());
    pos.mutate_slot_bit(slot, bitIdx, val);
}

WASM_EXPORT(wasm_pos_get_slot_reg_f32) float wasm_pos_get_slot_reg_f32(u32 slot, u32 regIdx) {
    const Position<>& pos = *timeline_position_get_instance();
    assert(slot < pos.capacity_slots());
    return pos.get_slot_reg_f32(slot, regIdx);
}

WASM_EXPORT(wasm_pos_get_slot_reg_u32) u32 wasm_pos_get_slot_reg_u32(u32 slot, u32 regIdx) {
    const Position<>& pos = *timeline_position_get_instance();
    assert(slot < pos.capacity_slots());
    return pos.get_slot_reg_u32(slot, regIdx);
}

WASM_EXPORT(wasm_pos_get_slot_bit) u32 wasm_pos_get_slot_bit(u32 slot, u32 bitIdx) {
    const Position<>& pos = *timeline_position_get_instance();
    assert(slot < pos.capacity_slots());
    return pos.get_slot_bit(slot, bitIdx) ? 1u : 0u;
}

WASM_EXPORT(wasm_fx_mutate_param_f32) void wasm_fx_mutate_param_f32(u32 instanceSlot, u32 regIdx, float val) {
    auto& arena = effect_catalog::global_effect_arena();
    assert(instanceSlot < arena.instanceCount);
    arena.set_reg_f32(static_cast<u16>(instanceSlot), regIdx, val);
}

WASM_EXPORT(wasm_fx_mutate_bit) void wasm_fx_mutate_bit(u32 instanceSlot, u32 bitIdx, u32 val) {
    auto& arena = effect_catalog::global_effect_arena();
    assert(instanceSlot < arena.instanceCount);
    arena.set_bit(static_cast<u16>(instanceSlot), bitIdx, val != 0u);
}

WASM_EXPORT(wasm_vm_get_last_diag) u32 wasm_vm_get_last_diag() {
    const vm::VmDiag d = vm::VM::get().last_diag();
    return (static_cast<u32>(d.errOffset) << 16u) | static_cast<u32>(d.errCode);
}
} // namespace stockcut
