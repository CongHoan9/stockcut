// ============================================================================
// CoreEngine - FreeType + HarfBuzz + WOFF2 Static Glyph Atlas Engine
// ============================================================================
#include "font.h"
#include "fmap.h"
#include "core/hash.h"
#include "core/memory.h"
#include <ft2build.h>
#include FT_FREETYPE_H
#include <hb-ft.h>
#include <woff2/decode.h>
#include <woff2/output.h>
#include <cstring>

namespace stockcut {
namespace {

constexpr u32   MAX_CACHED_GLYPHS        = 8192u;
constexpr u32   MAX_NATIVE_RENDER_GLYPHS = limits::Text::MAX_RENDER_GLYPHS;
constexpr u32   MAX_NATIVE_RENDER_LINES  = limits::Text::MAX_RENDER_LINES;
constexpr u32   RENDER_GLYPH_FLOATS      = 8u;
constexpr float FT_26_6_INV_SCALE        = 1.0f / 64.0f;
constexpr u32   MAX_PREVIEW_RGBA_DIM     = 256u;

struct CachedGlyph {
    u32 fontKey;
    u32 glyphIndex;
    u32 pixelHeight;
    u32 x;
    u32 y;
    u32 width;
    u32 height;
    i32 bearingX;
    i32 bearingY;
    u32 occupied;
};

struct FontAtlas {
    AlignedPtr<u8[]>           fontInputPtr_{};
    AlignedPtr<u8[]>           activeFontDataPtr_{};
    AlignedPtr<u8[]>           decompressedFontPtr_{};
    AlignedPtr<u8[]>           atlasPtr_{};
    AlignedPtr<CachedGlyph[]>  cachedGlyphsPtr_{};
    AlignedPtr<u8[]>           textInputPtr_{};
    AlignedPtr<Glyph[]>        glyphsPtr_{};
    AlignedPtr<u32[]>          keyframeMapPtr_{};
    u32                        keyframeMapCount_ = 0u;
    AlignedPtr<float[]>        renderGlyphDataPtr_{};
    alignas(16) MultiArray<float, MAX_NATIVE_RENDER_LINES> renderLineWidths_{};
    u32                        renderGlyphCount_ = 0u;
    u32                        renderLineCount_  = 0u;
    MultiArray<u32, 4>         dirtyRect_        = {{INVALID_U32, INVALID_U32, 0u, 0u}};
    AlignedPtr<u8[]>           previewRgbaBuf_{};

    FT_Library   library_     = nullptr;
    FT_Face      face_        = nullptr;
    hb_font_t*   hbFont_      = nullptr;
    hb_buffer_t* hbBuffer_    = nullptr;
    u32          fontKey_     = 0u;
    u32          glyphCount_  = 0u;
    u32          status_      = FONT_STATUS_OK;
    u32          shelfX_      = 1u;
    u32          shelfY_      = 1u;
    u32          shelfHeight_ = 0u;

    ~FontAtlas() noexcept {
        if (hbFont_)   { hb_font_destroy(hbFont_); hbFont_ = nullptr; }
        if (hbBuffer_) { hb_buffer_destroy(hbBuffer_); hbBuffer_ = nullptr; }
        if (face_)     { FT_Done_Face(face_); face_ = nullptr; }
        if (library_)  { FT_Done_FreeType(library_); library_ = nullptr; }
    }

    inline u8* font_input_buf() noexcept {
        if (!fontInputPtr_) fontInputPtr_ = make_unique_aligned_uninit<u8[]>(MAX_NATIVE_FONT_BYTES);
        return fontInputPtr_.get();
    }
    inline u8* active_font_buf() noexcept {
        if (!activeFontDataPtr_) activeFontDataPtr_ = make_unique_aligned_uninit<u8[]>(MAX_NATIVE_FONT_BYTES);
        return activeFontDataPtr_.get();
    }
    inline u8* decomp_font_buf() noexcept {
        if (!decompressedFontPtr_) decompressedFontPtr_ = make_unique_aligned_uninit<u8[]>(MAX_DECOMPRESSED_FONT_BYTES);
        return decompressedFontPtr_.get();
    }
    inline u8* atlas_buf() noexcept {
        if (!atlasPtr_) {
            atlasPtr_ = make_unique_aligned_uninit<u8[]>(static_cast<usize>(NATIVE_GLYPH_ATLAS_SIZE) * NATIVE_GLYPH_ATLAS_SIZE);
            std::memset(atlasPtr_.get(), 0, static_cast<usize>(NATIVE_GLYPH_ATLAS_SIZE) * NATIVE_GLYPH_ATLAS_SIZE);
        }
        return atlasPtr_.get();
    }
    inline CachedGlyph* cached_glyphs_buf() noexcept {
        if (!cachedGlyphsPtr_) {
            cachedGlyphsPtr_ = make_unique_aligned_uninit<CachedGlyph[]>(MAX_CACHED_GLYPHS);
            std::memset(cachedGlyphsPtr_.get(), 0, sizeof(CachedGlyph) * MAX_CACHED_GLYPHS);
        }
        return cachedGlyphsPtr_.get();
    }
    inline u8* text_input_buf() noexcept {
        if (!textInputPtr_) textInputPtr_ = make_unique_aligned_uninit<u8[]>(MAX_NATIVE_TEXT_UTF8_BYTES);
        return textInputPtr_.get();
    }
    inline Glyph* glyphs_buf() noexcept {
        if (!glyphsPtr_) glyphsPtr_ = make_unique_aligned_uninit<Glyph[]>(MAX_NATIVE_TEXT_GLYPHS);
        return glyphsPtr_.get();
    }
    inline u32* keyframe_map_buf() noexcept {
        if (!keyframeMapPtr_) {
            keyframeMapPtr_ = make_unique_aligned_uninit<u32[]>(MAX_NATIVE_TEXT_UTF8_BYTES);
            std::memset(keyframeMapPtr_.get(), 0, sizeof(u32) * MAX_NATIVE_TEXT_UTF8_BYTES);
        }
        return keyframeMapPtr_.get();
    }
    inline float* render_glyph_data_buf() noexcept {
        if (!renderGlyphDataPtr_) {
            renderGlyphDataPtr_ = make_unique_aligned_uninit<float[]>(MAX_NATIVE_RENDER_GLYPHS * RENDER_GLYPH_FLOATS);
        }
        return renderGlyphDataPtr_.get();
    }
    inline u8* preview_rgba_buf() noexcept {
        if (!previewRgbaBuf_) [[unlikely]] {
            previewRgbaBuf_ = make_unique_aligned_uninit<u8[]>(static_cast<usize>(MAX_PREVIEW_RGBA_DIM) * MAX_PREVIEW_RGBA_DIM * 4u);
        }
        return previewRgbaBuf_.get();
    }

    static inline u32 glyph_cache_index(u32 fontKey, u32 glyphIndex, u32 pixelHeight) noexcept {
        u32 hash = (fontKey * MURMUR3_32_C0) ^ (glyphIndex * MURMUR3_32_M1);
        hash ^= hash >> 16;
        return (hash ^ (pixelHeight * MURMUR3_32_M2)) & (MAX_CACHED_GLYPHS - 1u);
    }

    void include_dirty_rect(u32 x, u32 y, u32 width, u32 height) noexcept {
        if (width == 0 || height == 0) return;
        if (dirtyRect_[0] == INVALID_U32) {
            dirtyRect_[0] = x;
            dirtyRect_[1] = y;
            dirtyRect_[2] = x + width;
            dirtyRect_[3] = y + height;
            return;
        }
        if (x < dirtyRect_[0]) dirtyRect_[0] = x;
        if (y < dirtyRect_[1]) dirtyRect_[1] = y;
        if (x + width > dirtyRect_[2]) dirtyRect_[2] = x + width;
        if (y + height > dirtyRect_[3]) dirtyRect_[3] = y + height;
    }

    template <bool ReserveIfEmpty>
    CachedGlyph* probe_glyph_slot(u32 fontKey, u32 glyphIndex, u32 pixelHeight) noexcept {
        CachedGlyph* table = cached_glyphs_buf();
        u32 index = glyph_cache_index(fontKey, glyphIndex, pixelHeight);
        for (u32 probe = 0; probe < MAX_CACHED_GLYPHS; ++probe) {
            CachedGlyph& entry = table[index];
            if (!entry.occupied) {
                if constexpr (ReserveIfEmpty) {
                    entry.fontKey     = fontKey;
                    entry.glyphIndex  = glyphIndex;
                    entry.pixelHeight = pixelHeight;
                    entry.occupied    = 1u;
                    return &entry;
                } else {
                    return nullptr;
                }
            }
            if (entry.fontKey == fontKey && entry.glyphIndex == glyphIndex && entry.pixelHeight == pixelHeight) {
                return &entry;
            }
            index = (index + 1u) & (MAX_CACHED_GLYPHS - 1u);
        }
        return nullptr;
    }

    bool copy_glyph_to_atlas(u32 glyphIndex, CachedGlyph& entry) {
        if (FT_Load_Glyph(face_, glyphIndex, FT_LOAD_DEFAULT) != 0 ||
            FT_Render_Glyph(face_->glyph, FT_RENDER_MODE_NORMAL) != 0)
            return false;
        const FT_Bitmap& bitmap = face_->glyph->bitmap;
        const u32 width  = bitmap.width;
        const u32 height = bitmap.rows;
        entry.bearingX = face_->glyph->bitmap_left;
        entry.bearingY = face_->glyph->bitmap_top;
        entry.width    = width;
        entry.height   = height;
        if (width == 0 || height == 0) {
            entry.x = 0;
            entry.y = 0;
            return true;
        }
        // 2-pixel zero gutter around every glyph guarantees 0 neighbor bleed under 4-tap bicubic super-resolution
        if (width + 4 >= NATIVE_GLYPH_ATLAS_SIZE || height + 4 >= NATIVE_GLYPH_ATLAS_SIZE) {
            return false;
        }
        if (shelfX_ + width + 2 >= NATIVE_GLYPH_ATLAS_SIZE) {
            shelfX_ = 2;
            shelfY_ += shelfHeight_ + 2;
            shelfHeight_ = 0;
        }
        if (shelfY_ + height + 2 >= NATIVE_GLYPH_ATLAS_SIZE) {
            std::memset(atlas_buf(), 0, static_cast<usize>(NATIVE_GLYPH_ATLAS_SIZE) * NATIVE_GLYPH_ATLAS_SIZE);
            std::memset(cached_glyphs_buf(), 0, sizeof(CachedGlyph) * MAX_CACHED_GLYPHS);
            entry.occupied = 1u;
            shelfX_ = 2;
            shelfY_ = 2;
            shelfHeight_ = 0;
            include_dirty_rect(0, 0, NATIVE_GLYPH_ATLAS_SIZE, NATIVE_GLYPH_ATLAS_SIZE);
        }
        const u32 x = shelfX_;
        const u32 y = shelfY_;
        const i32 pitch = bitmap.pitch;
        const usize absPitch = static_cast<usize>(pitch >= 0 ? pitch : -pitch);
        u8* const atlasPtr = atlas_buf();
        for (u32 row = 0; row < height; ++row) {
            const u32 sourceRow = pitch >= 0 ? row : (height - 1u - row);
            const u8* source = bitmap.buffer + static_cast<usize>(sourceRow) * absPitch;
            u8* destination = atlasPtr + static_cast<usize>(y + row) * NATIVE_GLYPH_ATLAS_SIZE + x;
            if (bitmap.pixel_mode == FT_PIXEL_MODE_GRAY) {
                const u32 numGrays = bitmap.num_grays > 1 ? static_cast<u32>(bitmap.num_grays - 1) : 255u;
                for (u32 col = 0; col < width; ++col) {
                    destination[col] = static_cast<u8>((static_cast<u32>(source[col]) * 255u) / numGrays);
                }
            } else if (bitmap.pixel_mode == FT_PIXEL_MODE_MONO) {
                for (u32 col = 0; col < width; ++col) {
                    destination[col] = (source[col >> 3] & (0x80u >> (col & 7u))) ? 255u : 0u;
                }
            } else {
                return false;
            }
        }
        entry.x = x;
        entry.y = y;
        shelfX_ += width + 2;
        if (height > shelfHeight_) shelfHeight_ = height;
        include_dirty_rect(x > 0u ? (x - 1u) : 0u, y > 0u ? (y - 1u) : 0u, width + 2u, height + 2u);
        return true;
    }

    bool ensure_glyph_cached(u32 glyphIndex, u32 pixelHeight, CachedGlyph*& result) {
        result = probe_glyph_slot<false>(fontKey_, glyphIndex, pixelHeight);
        if (result) return true;
        result = probe_glyph_slot<true>(fontKey_, glyphIndex, pixelHeight);
        if (!result) {
            status_ = FONT_STATUS_ATLAS_FULL;
            return false;
        }
        if (!copy_glyph_to_atlas(glyphIndex, *result)) {
            result->occupied = 0;
            status_ = (face_->glyph->bitmap.width >= NATIVE_GLYPH_ATLAS_SIZE ||
                       face_->glyph->bitmap.rows >= NATIVE_GLYPH_ATLAS_SIZE)
                          ? FONT_STATUS_ATLAS_FULL
                          : FONT_STATUS_GLYPH_FAILED;
            return false;
        }
        return true;
    }

    bool init_library() {
        if (library_) return true;
        if (FT_Init_FreeType(&library_) != 0) {
            status_ = FONT_STATUS_LIBRARY_INIT_FAILED;
            return false;
        }
        hbBuffer_ = hb_buffer_create();
        if (!hbBuffer_ || hb_buffer_allocation_successful(hbBuffer_) == 0) {
            status_ = FONT_STATUS_LIBRARY_INIT_FAILED;
            return false;
        }
        return true;
    }

    u32 load_memory(u32 fontKey, const u8* data, u32 byteCount) {
        status_ = FONT_STATUS_OK;
        if (fontKey == 0 || !data || byteCount == 0 || byteCount > MAX_NATIVE_FONT_BYTES) {
            status_ = byteCount > MAX_NATIVE_FONT_BYTES ? FONT_STATUS_FONT_TOO_LARGE : FONT_STATUS_INVALID_INPUT;
            return 0;
        }
        if (!init_library()) return 0;
        if (fontKey_ == fontKey && face_) return 1;
        if (hbFont_) { hb_font_destroy(hbFont_); hbFont_ = nullptr; }
        if (face_)   { FT_Done_Face(face_); face_ = nullptr; }
        fontKey_ = 0;

        const u8* faceData = data;
        u32 faceByteCount  = byteCount;
        if (byteCount >= 4 && data[0] == 'w' && data[1] == 'O' && data[2] == 'F' && data[3] == '2') {
            const usize decompressedSize = woff2::ComputeWOFF2FinalSize(data, static_cast<usize>(byteCount));
            if (decompressedSize == 0) {
                status_ = FONT_STATUS_WOFF2_DECOMPRESSION_FAILED;
                return 0;
            }
            if (decompressedSize > MAX_DECOMPRESSED_FONT_BYTES) {
                status_ = FONT_STATUS_DECOMPRESSED_FONT_TOO_LARGE;
                return 0;
            }
            u8* decompBuf = decomp_font_buf();
            woff2::WOFF2MemoryOut output(decompBuf, MAX_DECOMPRESSED_FONT_BYTES);
            if (!woff2::ConvertWOFF2ToTTF(data, byteCount, &output) || output.Size() == 0) {
                status_ = decompressedSize > MAX_DECOMPRESSED_FONT_BYTES
                    ? FONT_STATUS_DECOMPRESSED_FONT_TOO_LARGE
                    : FONT_STATUS_WOFF2_DECOMPRESSION_FAILED;
                return 0;
            }
            faceData      = decompBuf;
            faceByteCount = static_cast<u32>(output.Size());
        } else {
            u8* activeBuf = active_font_buf();
            if (data != activeBuf) {
                std::memcpy(activeBuf, data, byteCount);
            }
            faceData = activeBuf;
        }

        if (FT_New_Memory_Face(library_, faceData, static_cast<FT_Long>(faceByteCount), 0, &face_) != 0) {
            status_ = FONT_STATUS_INVALID_FONT;
            return 0;
        }
        hbFont_ = hb_ft_font_create_referenced(face_);
        if (!hbFont_) {
            FT_Done_Face(face_);
            face_   = nullptr;
            status_ = FONT_STATUS_LIBRARY_INIT_FAILED;
            return 0;
        }
        fontKey_ = fontKey;
        return 1;
    }

    u32 shape(u32 utf8ByteCount, float pixelSize) {
        status_     = FONT_STATUS_OK;
        glyphCount_ = 0;
        if (!face_ || !hbFont_ || !hbBuffer_ || utf8ByteCount > MAX_NATIVE_TEXT_UTF8_BYTES || !(pixelSize > 0.0f)) {
            status_ = utf8ByteCount > MAX_NATIVE_TEXT_UTF8_BYTES ? FONT_STATUS_TEXT_TOO_LARGE : FONT_STATUS_INVALID_INPUT;
            return 0;
        }
        const u32 pixelHeight = static_cast<u32>(pixelSize + 0.5f);
        if (pixelHeight == 0 || FT_Set_Pixel_Sizes(face_, 0, pixelHeight) != 0) {
            status_ = FONT_STATUS_INVALID_INPUT;
            return 0;
        }
        hb_ft_font_changed(hbFont_);
        hb_buffer_clear_contents(hbBuffer_);
        hb_buffer_add_utf8(hbBuffer_, reinterpret_cast<const char*>(text_input_buf()), static_cast<int>(utf8ByteCount), 0, static_cast<int>(utf8ByteCount));
        hb_buffer_guess_segment_properties(hbBuffer_);
        hb_shape(hbFont_, hbBuffer_, nullptr, 0);
        if (!hb_buffer_allocation_successful(hbBuffer_)) {
            status_ = FONT_STATUS_SHAPING_FAILED;
            return 0;
        }
        unsigned int count = 0;
        const hb_glyph_info_t* infos         = hb_buffer_get_glyph_infos(hbBuffer_, &count);
        const hb_glyph_position_t* positions = hb_buffer_get_glyph_positions(hbBuffer_, &count);
        if (count > MAX_NATIVE_TEXT_GLYPHS || (count && (!infos || !positions))) {
            status_ = FONT_STATUS_TEXT_TOO_LARGE;
            return 0;
        }
        Glyph* glyphs = glyphs_buf();
        const u32* kfMap = (keyframeMapCount_ == utf8ByteCount && keyframeMapPtr_) ? keyframeMapPtr_.get() : nullptr;
        float penX = 0.0f;
        float penY = 0.0f;
        for (u32 i = 0; i < count; ++i) {
            CachedGlyph* cached = nullptr;
            if (!ensure_glyph_cached(infos[i].codepoint, pixelHeight, cached)) return 0;
            const float offsetX = static_cast<float>(positions[i].x_offset) * FT_26_6_INV_SCALE;
            const float offsetY = static_cast<float>(positions[i].y_offset) * FT_26_6_INV_SCALE;
            Glyph& output = glyphs[i];
            output.glyphIndex  = infos[i].codepoint;
            output.cluster     = (kfMap && infos[i].cluster < keyframeMapCount_)
                                     ? kfMap[infos[i].cluster]
                                     : infos[i].cluster;
            output.x           = penX + offsetX + static_cast<float>(cached->bearingX);
            output.y           = -(penY + offsetY) - static_cast<float>(cached->bearingY);
            output.advanceX    = static_cast<float>(positions[i].x_advance) * FT_26_6_INV_SCALE;
            output.advanceY    = -static_cast<float>(positions[i].y_advance) * FT_26_6_INV_SCALE;
            output.atlasX      = cached->x;
            output.atlasY      = cached->y;
            output.atlasWidth  = cached->width;
            output.atlasHeight = cached->height;
            penX += output.advanceX;
            penY += output.advanceY;
        }
        glyphCount_ = count;
        return count;
    }

    u32 render_preview_rgba(
        const char* familyName, u32 fontWeight, u32 isItalic, u32 utf8ByteCount,
        u32 w, u32 h, float pixelSize, u32 textRgba, u32 bgRgba
    ) {
        if (w == 0u || h == 0u || w > MAX_PREVIEW_RGBA_DIM || h > MAX_PREVIEW_RGBA_DIM) return 0u;
        u8* dst = preview_rgba_buf();
        if (!dst) return 0u;
        std::memset(dst, 0, static_cast<usize>(w) * h * 4u);

        const u32 bgA = (bgRgba >> 24) & 0xFFu;
        if (bgA > 0u) {
            const float a = static_cast<float>(bgA) * (1.0f / 255.0f);
            const u8 pr = static_cast<u8>(static_cast<float>((bgRgba) & 0xFFu) * a + 0.5f);
            const u8 pg = static_cast<u8>(static_cast<float>((bgRgba >> 8) & 0xFFu) * a + 0.5f);
            const u8 pb = static_cast<u8>(static_cast<float>((bgRgba >> 16) & 0xFFu) * a + 0.5f);
            const u8 pa = static_cast<u8>(bgA);
            const u32 x0 = (w > 20u) ? 10u : 0u;
            const u32 x1 = (w > 20u) ? (w - 10u) : w;
            const u32 y0 = (h * 28u) / 100u;
            const u32 y1 = std::min(h, y0 + (h * 44u) / 100u);
            for (u32 y = y0; y < y1; ++y) {
                u8* row = dst + static_cast<usize>(y) * w * 4u;
                for (u32 x = x0; x < x1; ++x) {
                    row[x * 4u + 0u] = pr;
                    row[x * 4u + 1u] = pg;
                    row[x * 4u + 2u] = pb;
                    row[x * 4u + 3u] = pa;
                }
            }
        }

        if (utf8ByteCount == 0u || utf8ByteCount > MAX_NATIVE_TEXT_UTF8_BYTES) return 1u;

        if (familyName && familyName[0] != '\0') {
            const auto match = isItalic
                ? font::FontMap::instance().lookup<true>(familyName, static_cast<u16>(fontWeight ? fontWeight : 400u))
                : font::FontMap::instance().lookup<false>(familyName, static_cast<u16>(fontWeight ? fontWeight : 400u));
            if (match.buffer && match.byteCount > 0u) {
                load_memory(match.fontKey, match.buffer, match.byteCount);
            }
        }
        if (!face_ || !hbFont_ || !hbBuffer_) return 0u;

        float px = std::clamp(pixelSize, 10.0f, static_cast<float>(h));
        auto shapePass = [&](float pSz, float& outAdvanceW, float& outAsc, float& outDesc) -> unsigned int {
            const u32 pH = std::max(8u, static_cast<u32>(pSz + 0.5f));
            if (FT_Set_Pixel_Sizes(face_, 0, pH) != 0) return 0u;
            hb_ft_font_changed(hbFont_);
            hb_buffer_clear_contents(hbBuffer_);
            hb_buffer_add_utf8(hbBuffer_, reinterpret_cast<const char*>(text_input_buf()), static_cast<int>(utf8ByteCount), 0, static_cast<int>(utf8ByteCount));
            hb_buffer_guess_segment_properties(hbBuffer_);
            hb_shape(hbFont_, hbBuffer_, nullptr, 0);
            unsigned int cnt = 0;
            const hb_glyph_position_t* pos = hb_buffer_get_glyph_positions(hbBuffer_, &cnt);
            float adv = 0.0f;
            for (unsigned int i = 0; i < cnt; ++i) adv += static_cast<float>(pos[i].x_advance) * FT_26_6_INV_SCALE;
            outAdvanceW = adv;
            outAsc  = static_cast<float>(face_->size->metrics.ascender) * FT_26_6_INV_SCALE;
            outDesc = static_cast<float>(face_->size->metrics.descender) * FT_26_6_INV_SCALE;
            return cnt;
        };

        float totalAdv = 0.0f, asc = 0.0f, desc = 0.0f;
        unsigned int cnt = shapePass(px, totalAdv, asc, desc);
        const float maxW = static_cast<float>(w > 18u ? (w - 18u) : w);
        if (cnt > 0u && totalAdv > maxW && totalAdv > 1.0f) {
            px = std::max(12.0f, std::floor(px * (maxW / totalAdv)));
            cnt = shapePass(px, totalAdv, asc, desc);
        }
        if (cnt == 0u) return 1u;

        const hb_glyph_info_t* infos = hb_buffer_get_glyph_infos(hbBuffer_, &cnt);
        const hb_glyph_position_t* positions = hb_buffer_get_glyph_positions(hbBuffer_, &cnt);

        const float tR = static_cast<float>((textRgba) & 0xFFu) * (1.0f / 255.0f);
        const float tG = static_cast<float>((textRgba >> 8) & 0xFFu) * (1.0f / 255.0f);
        const float tB = static_cast<float>((textRgba >> 16) & 0xFFu) * (1.0f / 255.0f);
        const float tA = static_cast<float>((textRgba >> 24) & 0xFFu) * (1.0f / 255.0f);

        float penX = (static_cast<float>(w) - totalAdv) * 0.5f;
        const float baselineY = static_cast<float>(h) * 0.5f + (asc + desc) * 0.5f;

        for (unsigned int i = 0; i < cnt; ++i) {
            if (FT_Load_Glyph(face_, infos[i].codepoint, FT_LOAD_DEFAULT) == 0 &&
                FT_Render_Glyph(face_->glyph, FT_RENDER_MODE_NORMAL) == 0)
            {
                const FT_Bitmap& bm = face_->glyph->bitmap;
                const i32 gx0 = static_cast<i32>(std::floor(penX + static_cast<float>(positions[i].x_offset) * FT_26_6_INV_SCALE)) + face_->glyph->bitmap_left;
                const i32 gy0 = static_cast<i32>(std::floor(baselineY - static_cast<float>(positions[i].y_offset) * FT_26_6_INV_SCALE)) - face_->glyph->bitmap_top;
                for (u32 by = 0; by < bm.rows; ++by) {
                    const i32 py = gy0 + static_cast<i32>(by);
                    if (py < 0 || py >= static_cast<i32>(h)) continue;
                    const u8* srcRow = bm.buffer + static_cast<usize>(by) * static_cast<usize>(std::abs(bm.pitch));
                    u8* dstRow = dst + static_cast<usize>(py) * w * 4u;
                    for (u32 bx = 0; bx < bm.width; ++bx) {
                        const i32 pxPos = gx0 + static_cast<i32>(bx);
                        if (pxPos < 0 || pxPos >= static_cast<i32>(w)) continue;
                        const float cov = static_cast<float>(srcRow[bx]) * (1.0f / 255.0f) * tA;
                        if (cov <= 0.0f) continue;
                        const float inv = 1.0f - cov;
                        u8* p = dstRow + static_cast<usize>(pxPos) * 4u;
                        const float outR = tR * cov + static_cast<float>(p[0]) * (1.0f / 255.0f) * inv;
                        const float outG = tG * cov + static_cast<float>(p[1]) * (1.0f / 255.0f) * inv;
                        const float outB = tB * cov + static_cast<float>(p[2]) * (1.0f / 255.0f) * inv;
                        const float outA = cov      + static_cast<float>(p[3]) * (1.0f / 255.0f) * inv;
                        p[0] = static_cast<u8>(std::clamp(outR * 255.0f + 0.5f, 0.0f, 255.0f));
                        p[1] = static_cast<u8>(std::clamp(outG * 255.0f + 0.5f, 0.0f, 255.0f));
                        p[2] = static_cast<u8>(std::clamp(outB * 255.0f + 0.5f, 0.0f, 255.0f));
                        p[3] = static_cast<u8>(std::clamp(outA * 255.0f + 0.5f, 0.0f, 255.0f));
                    }
                }
            }
            penX += static_cast<float>(positions[i].x_advance) * FT_26_6_INV_SCALE;
        }
        return 1u;
    }
};

inline FontAtlas& default_font_atlas() noexcept {
    static FontAtlas atlas{};
    return atlas;
}

} // namespace

u8* text_font_get_input_buffer() { return default_font_atlas().font_input_buf(); }
u32 text_font_get_input_capacity() { return MAX_NATIVE_FONT_BYTES; }
u8* text_font_get_utf8_buffer() { return default_font_atlas().text_input_buf(); }
u32 text_font_get_utf8_capacity() { return MAX_NATIVE_TEXT_UTF8_BYTES; }
Glyph* text_font_get_glyph_buffer() { return default_font_atlas().glyphs_buf(); }
u32 text_font_get_glyph_capacity() { return MAX_NATIVE_TEXT_GLYPHS; }
u32* text_font_get_keyframe_map_buffer() { return default_font_atlas().keyframe_map_buf(); }
u32 text_font_get_keyframe_map_capacity() { return MAX_NATIVE_TEXT_UTF8_BYTES; }

void text_font_set_keyframe_map_count(u32 byteCount) {
    default_font_atlas().keyframeMapCount_ = byteCount <= MAX_NATIVE_TEXT_UTF8_BYTES ? byteCount : 0;
}

void text_font_begin_glyph_batch(u32 lineCount) {
    auto& a = default_font_atlas();
    a.renderGlyphCount_ = 0;
    a.renderLineCount_  = min(lineCount, MAX_NATIVE_RENDER_LINES);
    a.renderLineWidths_.clear();
}

u32 text_font_append_shaped_line(u32 lineIndex) {
    auto& a = default_font_atlas();
    if (lineIndex >= a.renderLineCount_) return 0;
    const Glyph* glyphs = a.glyphs_buf();
    float* renderData = a.render_glyph_data_buf();
    const u32 before = a.renderGlyphCount_;
    for (u32 i = 0; i < a.glyphCount_; ++i) {
        const Glyph& glyph = glyphs[i];
        a.renderLineWidths_[lineIndex] += glyph.advanceX;
        if (glyph.atlasWidth == 0 || glyph.atlasHeight == 0) continue;
        if (a.renderGlyphCount_ >= MAX_NATIVE_RENDER_GLYPHS) break;
        const u32 target = a.renderGlyphCount_ * RENDER_GLYPH_FLOATS;
        renderData[target + 0] = glyph.x;
        renderData[target + 1] = glyph.y;
        renderData[target + 2] = static_cast<float>(glyph.cluster);
        renderData[target + 3] = static_cast<float>(lineIndex);
        renderData[target + 4] = static_cast<float>(glyph.atlasX);
        renderData[target + 5] = static_cast<float>(glyph.atlasY);
        renderData[target + 6] = static_cast<float>(glyph.atlasWidth);
        renderData[target + 7] = static_cast<float>(glyph.atlasHeight);
        ++a.renderGlyphCount_;
    }
    return a.renderGlyphCount_ - before;
}

float* text_font_get_render_glyph_data() { return default_font_atlas().render_glyph_data_buf(); }
float* text_font_get_render_line_widths() { return default_font_atlas().renderLineWidths_.data(); }
u32 text_font_get_render_glyph_count() { return default_font_atlas().renderGlyphCount_; }
u8* text_font_get_atlas() { return default_font_atlas().atlas_buf(); }
u32* text_font_get_atlas_dirty_rect() { return default_font_atlas().dirtyRect_.data(); }

void text_font_reset_atlas_dirty_rect() {
    auto& d = default_font_atlas().dirtyRect_;
    d[0] = INVALID_U32;
    d[1] = INVALID_U32;
    d[2] = 0u;
    d[3] = 0u;
}

u32 text_font_load_memory(u32 fontKey, const u8* data, u32 byteCount) {
    return default_font_atlas().load_memory(fontKey, data, byteCount);
}

u32 text_font_load(u32 fontKey, u32 byteCount) {
    auto& a = default_font_atlas();
    return a.load_memory(fontKey, a.font_input_buf(), byteCount);
}

u32 text_font_load_by_file_id(u16 fileId) {
    const auto match = font::FontMap::instance().lookupByFileId(fileId);
    if (!match.buffer || match.byteCount == 0) return 0;
    return default_font_atlas().load_memory(match.fontKey, match.buffer, match.byteCount);
}

u32 text_font_shape(u32 utf8ByteCount, float pixelSize) {
    return default_font_atlas().shape(utf8ByteCount, pixelSize);
}

u32 text_font_get_glyph_count() { return default_font_atlas().glyphCount_; }
u32 text_font_get_status() { return default_font_atlas().status_; }

float text_font_get_baseline_offset() {
    const auto& a = default_font_atlas();
    if (!a.face_ || !a.face_->size) return 0.0f;
    return static_cast<float>(a.face_->size->metrics.ascender) * FT_26_6_INV_SCALE;
}

u8* text_font_get_preview_rgba_buffer() {
    return default_font_atlas().preview_rgba_buf();
}

u32 text_font_render_preview_rgba(
    const char* familyName,
    u32 fontWeight,
    u32 isItalic,
    u32 utf8ByteCount,
    u32 w,
    u32 h,
    float pixelSize,
    u32 textRgba,
    u32 bgRgba)
{
    return default_font_atlas().render_preview_rgba(
        familyName, fontWeight, isItalic, utf8ByteCount, w, h, pixelSize, textRgba, bgRgba);
}

WASM_EXPORT(wasm_text_font_get_preview_rgba_ptr) u8* wasm_text_font_get_preview_rgba_ptr() {
    return text_font_get_preview_rgba_buffer();
}
WASM_EXPORT(wasm_text_font_render_preview_rgba) u32 wasm_text_font_render_preview_rgba(
    const char* familyName, u32 fontWeight, u32 isItalic, u32 utf8ByteCount,
    u32 w, u32 h, float pixelSize, u32 textRgba, u32 bgRgba)
{
    return text_font_render_preview_rgba(familyName, fontWeight, isItalic, utf8ByteCount, w, h, pixelSize, textRgba, bgRgba);
}

WASM_EXPORT(wasm_text_font_get_input_buffer_ptr) u8* wasm_text_font_get_input_buffer_ptr() { return text_font_get_input_buffer(); }
WASM_EXPORT(wasm_text_font_get_input_capacity) u32 wasm_text_font_get_input_capacity() { return text_font_get_input_capacity(); }
WASM_EXPORT(wasm_text_font_get_utf8_buffer_ptr) u8* wasm_text_font_get_utf8_buffer_ptr() { return text_font_get_utf8_buffer(); }
WASM_EXPORT(wasm_text_font_get_utf8_capacity) u32 wasm_text_font_get_utf8_capacity() { return text_font_get_utf8_capacity(); }
WASM_EXPORT(wasm_text_font_get_glyph_buffer_ptr) Glyph* wasm_text_font_get_glyph_buffer_ptr() { return text_font_get_glyph_buffer(); }
WASM_EXPORT(wasm_text_font_get_glyph_capacity) u32 wasm_text_font_get_glyph_capacity() { return text_font_get_glyph_capacity(); }
WASM_EXPORT(wasm_text_font_get_keyframe_map_ptr) u32* wasm_text_font_get_keyframe_map_ptr() { return text_font_get_keyframe_map_buffer(); }
WASM_EXPORT(wasm_text_font_get_keyframe_map_capacity) u32 wasm_text_font_get_keyframe_map_capacity() { return text_font_get_keyframe_map_capacity(); }
WASM_EXPORT(wasm_text_font_set_keyframe_map_count) void wasm_text_font_set_keyframe_map_count(u32 byteCount) { text_font_set_keyframe_map_count(byteCount); }
WASM_EXPORT(wasm_text_font_begin_glyph_batch) void wasm_text_font_begin_glyph_batch(u32 lineCount) { text_font_begin_glyph_batch(lineCount); }
WASM_EXPORT(wasm_text_font_append_shaped_line) u32 wasm_text_font_append_shaped_line(u32 lineIndex) { return text_font_append_shaped_line(lineIndex); }
WASM_EXPORT(wasm_text_font_get_render_glyph_data_ptr) float* wasm_text_font_get_render_glyph_data_ptr() { return text_font_get_render_glyph_data(); }
WASM_EXPORT(wasm_text_font_get_render_line_widths_ptr) float* wasm_text_font_get_render_line_widths_ptr() { return text_font_get_render_line_widths(); }
WASM_EXPORT(wasm_text_font_get_render_glyph_count) u32 wasm_text_font_get_render_glyph_count() { return text_font_get_render_glyph_count(); }
WASM_EXPORT(wasm_text_font_get_atlas_ptr) u8* wasm_text_font_get_atlas_ptr() { return text_font_get_atlas(); }
WASM_EXPORT(wasm_text_font_get_atlas_dirty_rect_ptr) u32* wasm_text_font_get_atlas_dirty_rect_ptr() { return text_font_get_atlas_dirty_rect(); }
WASM_EXPORT(wasm_text_font_reset_atlas_dirty_rect) void wasm_text_font_reset_atlas_dirty_rect() { text_font_reset_atlas_dirty_rect(); }
WASM_EXPORT(wasm_text_font_load) u32 wasm_text_font_load(u32 fontKey, u32 byteCount) { return text_font_load(fontKey, byteCount); }
WASM_EXPORT(wasm_text_font_shape) u32 wasm_text_font_shape(u32 utf8ByteCount, float pixelSize) { return text_font_shape(utf8ByteCount, pixelSize); }
WASM_EXPORT(wasm_text_font_get_glyph_count) u32 wasm_text_font_get_glyph_count() { return text_font_get_glyph_count(); }
WASM_EXPORT(wasm_text_font_get_status) u32 wasm_text_font_get_status() { return text_font_get_status(); }
WASM_EXPORT(wasm_text_font_get_baseline_offset) float wasm_text_font_get_baseline_offset() { return text_font_get_baseline_offset(); }

} // namespace stockcut
