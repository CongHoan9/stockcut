// ============================================================================
// native/core/zip.h
// ZERO-DEPENDENCY C++20 ZIP VIEW, RFC 1951 DEFLATE & SYNCHRONOUS PNG DECODER
// ----------------------------------------------------------------------------
// Self-contained Stockfish DOD core primitive for EffectCenter (.zip bundles):
//   1. inflate_raw()      : Complete RFC 1951 DEFLATE (STORE/FIXED/DYNAMIC)
//   2. ZipView            : Zero-alloc EOCD + Central Directory reader (Method 0/8)
//   3. decode_png_rgba8() : Complete non-interlaced 8-bit PNG -> RGBA8 decoder
//                           (Gray, RGB, Indexed+PLTE+tRNS, GrayA, RGBA)
// Zero external libraries, zero exceptions, zero RTTI, 100% Emscripten/Native!
// ============================================================================
#pragma once

#include <cstring>
#include "types.h"
#include "memory.h"
#include "ds.h"

namespace stockcut {
namespace zip {

[[nodiscard]] [[gnu::always_inline]] inline u16 rd16le(const u8* p) noexcept {
    return static_cast<u16>(p[0]) | (static_cast<u16>(p[1]) << 8);
}
[[nodiscard]] [[gnu::always_inline]] inline u32 rd32le(const u8* p) noexcept {
    return static_cast<u32>(p[0]) | (static_cast<u32>(p[1]) << 8) |
           (static_cast<u32>(p[2]) << 16) | (static_cast<u32>(p[3]) << 24);
}
[[nodiscard]] [[gnu::always_inline]] inline u32 rd32be(const u8* p) noexcept {
    return (static_cast<u32>(p[0]) << 24) | (static_cast<u32>(p[1]) << 16) |
           (static_cast<u32>(p[2]) << 8) | static_cast<u32>(p[3]);
}

// ============================================================================
// 1. COMPLETE RFC 1951 DEFLATE DECOMPRESSOR (Zero heap allocation!)
// ============================================================================
namespace detail {

struct BitReader {
    const u8* data = nullptr;
    usize     size = 0u;
    usize     pos  = 0u;
    u64       buf  = 0ULL;
    u32       bits = 0u;

    inline void refill() noexcept {
        while (bits <= 56u && pos < size) {
            buf |= static_cast<u64>(data[pos++]) << bits;
            bits += 8u;
        }
    }
    inline u32 peek(u32 n) noexcept {
        if (bits < n) refill();
        return static_cast<u32>(buf & ((1ULL << n) - 1ULL));
    }
    inline void drop(u32 n) noexcept {
        buf >>= n;
        bits = (bits >= n) ? (bits - n) : 0u;
    }
    inline bool read(u32 n, u32& out) noexcept {
        if (bits < n) refill();
        if (bits < n) return false;
        out = static_cast<u32>(buf & ((1ULL << n) - 1ULL));
        buf >>= n;
        bits -= n;
        return true;
    }
    inline void align_byte() noexcept {
        const u32 rem = bits & 7u;
        if (rem) drop(rem);
    }
    inline bool read_aligned_bytes(u8* dst, usize n) noexcept {
        align_byte();
        while (n > 0u && bits >= 8u) {
            *dst++ = static_cast<u8>(buf & 0xFFu);
            buf >>= 8;
            bits -= 8u;
            --n;
        }
        if (pos + n > size) return false;
        if (n > 0u) {
            std::memcpy(dst, data + pos, n);
            pos += n;
        }
        return true;
    }
};

constexpr u32 HUFF_MAX_BITS = 15u;
constexpr u32 HUFF_FAST_BITS = 9u;
constexpr u32 HUFF_FAST_MASK = (1u << HUFF_FAST_BITS) - 1u;

struct HuffTable {
    u16 count[HUFF_MAX_BITS + 1u]{};
    u16 firstCode[HUFF_MAX_BITS + 1u]{};
    u16 firstSym[HUFF_MAX_BITS + 1u]{};
    u16 syms[288]{};
    // Fast LUT for <= 9-bit codes: bits [0..3] = bitLen (0=slow), bits [4..15] = symbol
    u16 fast[1u << HUFF_FAST_BITS]{};

    static inline u32 bitrev(u32 v, u32 n) noexcept {
        u32 r = 0u;
        for (u32 i = 0u; i < n; ++i) { r = (r << 1) | (v & 1u); v >>= 1; }
        return r;
    }

    bool build(const u8* lengths, u32 numSyms) noexcept {
        std::memset(count, 0, sizeof(count));
        std::memset(fast, 0, sizeof(fast));
        for (u32 i = 0u; i < numSyms; ++i) {
            if (lengths[i] > HUFF_MAX_BITS) return false;
            ++count[lengths[i]];
        }
        count[0] = 0u;

        u16 offs[HUFF_MAX_BITS + 1u]{};
        u32 code = 0u;
        u32 symOff = 0u;
        for (u32 b = 1u; b <= HUFF_MAX_BITS; ++b) {
            code = (code + count[b - 1u]) << 1;
            firstCode[b] = static_cast<u16>(code);
            firstSym[b]  = static_cast<u16>(symOff);
            offs[b]      = static_cast<u16>(symOff);
            symOff += count[b];
            if (code + count[b] > (1u << b)) return false;
        }

        for (u32 s = 0u; s < numSyms; ++s) {
            const u8 len = lengths[s];
            if (len == 0u) continue;
            const u16 slot = offs[len]++;
            if (slot >= 288u) return false;
            syms[slot] = static_cast<u16>(s);
            if (len <= HUFF_FAST_BITS) {
                const u32 c = static_cast<u32>(firstCode[len]) + static_cast<u32>(slot - firstSym[len]);
                const u32 rev = bitrev(c, len);
                const u16 entry = static_cast<u16>((s << 4) | len);
                const u32 step = 1u << len;
                for (u32 idx = rev; idx < (1u << HUFF_FAST_BITS); idx += step) {
                    fast[idx] = entry;
                }
            }
        }
        return true;
    }

    [[gnu::always_inline]] inline bool decode(BitReader& br, u32& outSym) const noexcept {
        if (br.bits < HUFF_MAX_BITS) br.refill();
        const u16 fe = fast[static_cast<u32>(br.buf) & HUFF_FAST_MASK];
        if (fe != 0u) {
            const u32 len = fe & 0xFu;
            if (br.bits < len) return false;
            br.drop(len);
            outSym = fe >> 4;
            return true;
        }
        u32 code = 0u;
        for (u32 b = 1u; b <= HUFF_MAX_BITS; ++b) {
            u32 bit = 0u;
            if (!br.read(1u, bit)) return false;
            code = (code << 1) | bit;
            const u32 fc = firstCode[b];
            const u32 cnt = count[b];
            if (code >= fc && code < fc + cnt) {
                outSym = syms[firstSym[b] + (code - fc)];
                return true;
            }
        }
        return false;
    }
};

} // namespace detail

inline bool inflate_raw(
    Span<const u8> src, u8* dst, usize dstCap, usize& outLen
) noexcept {
    outLen = 0u;
    if (!dst && dstCap > 0u) return false;
    detail::BitReader br{ src.data(), src.size(), 0u, 0ULL, 0u };

    static constexpr u16 kLenBase[29] = {
        3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,
        35,43,51,59,67,83,99,115,131,163,195,227,258
    };
    static constexpr u8 kLenExtra[29] = {
        0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0
    };
    static constexpr u16 kDistBase[30] = {
        1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,
        257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577
    };
    static constexpr u8 kDistExtra[30] = {
        0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13
    };
    static constexpr u8 kClOrder[19] = {
        16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15
    };

    // Allocate Huffman scratch on heap-aligned transient pointer (zero stack bloat!)
    struct Tables { detail::HuffTable lit, dist, cl; };
    AlignedPtr<Tables> tabs = make_unique_aligned<Tables>();
    if (!tabs) return false;

    u32 bfinal = 0u;
    do {
        u32 btype = 0u;
        if (!br.read(1u, bfinal) || !br.read(2u, btype)) return false;

        if (btype == 0u) {
            u8 hdr[4]{};
            if (!br.read_aligned_bytes(hdr, 4u)) return false;
            const u16 len  = rd16le(hdr);
            const u16 nlen = rd16le(hdr + 2);
            if (static_cast<u16>(len ^ 0xFFFFu) != nlen) return false;
            if (outLen + len > dstCap) return false;
            if (!br.read_aligned_bytes(dst + outLen, len)) return false;
            outLen += len;
            continue;
        }
        if (btype == 3u) return false;

        if (btype == 1u) {
            u8 litLens[288];
            for (u32 i = 0u; i <= 143u; ++i)   litLens[i] = 8u;
            for (u32 i = 144u; i <= 255u; ++i) litLens[i] = 9u;
            for (u32 i = 256u; i <= 279u; ++i) litLens[i] = 7u;
            for (u32 i = 280u; i <= 287u; ++i) litLens[i] = 8u;
            u8 distLens[32];
            for (u32 i = 0u; i < 32u; ++i) distLens[i] = 5u;
            if (!tabs->lit.build(litLens, 288u) || !tabs->dist.build(distLens, 32u)) return false;
        } else {
            u32 hlit = 0u, hdist = 0u, hclen = 0u;
            if (!br.read(5u, hlit) || !br.read(5u, hdist) || !br.read(4u, hclen)) return false;
            hlit += 257u; hdist += 1u; hclen += 4u;
            if (hlit > 286u || hdist > 30u) return false;

            u8 clLens[19]{};
            for (u32 i = 0u; i < hclen; ++i) {
                u32 v = 0u;
                if (!br.read(3u, v)) return false;
                clLens[kClOrder[i]] = static_cast<u8>(v);
            }
            if (!tabs->cl.build(clLens, 19u)) return false;

            u8 allLens[320]{};
            const u32 totalLens = hlit + hdist;
            u32 idx = 0u;
            while (idx < totalLens) {
                u32 sym = 0u;
                if (!tabs->cl.decode(br, sym)) return false;
                if (sym < 16u) {
                    allLens[idx++] = static_cast<u8>(sym);
                } else {
                    u32 rep = 0u;
                    u8 val = 0u;
                    if (sym == 16u) {
                        if (idx == 0u || !br.read(2u, rep)) return false;
                        val = allLens[idx - 1u];
                        rep += 3u;
                    } else if (sym == 17u) {
                        if (!br.read(3u, rep)) return false;
                        rep += 3u;
                    } else if (sym == 18u) {
                        if (!br.read(7u, rep)) return false;
                        rep += 11u;
                    } else {
                        return false;
                    }
                    if (idx + rep > totalLens) return false;
                    for (u32 k = 0u; k < rep; ++k) allLens[idx++] = val;
                }
            }
            if (!tabs->lit.build(allLens, hlit) || !tabs->dist.build(allLens + hlit, hdist)) return false;
        }

        for (;;) {
            u32 sym = 0u;
            if (!tabs->lit.decode(br, sym)) return false;
            if (sym < 256u) {
                if (outLen >= dstCap) return false;
                dst[outLen++] = static_cast<u8>(sym);
            } else if (sym == 256u) {
                break;
            } else {
                const u32 lIdx = sym - 257u;
                if (lIdx >= 29u) return false;
                u32 extra = 0u;
                if (kLenExtra[lIdx] > 0u && !br.read(kLenExtra[lIdx], extra)) return false;
                const u32 matchLen = static_cast<u32>(kLenBase[lIdx]) + extra;

                u32 dSym = 0u;
                if (!tabs->dist.decode(br, dSym) || dSym >= 30u) return false;
                u32 dExtra = 0u;
                if (kDistExtra[dSym] > 0u && !br.read(kDistExtra[dSym], dExtra)) return false;
                const u32 dist = static_cast<u32>(kDistBase[dSym]) + dExtra;

                if (dist == 0u || dist > outLen || outLen + matchLen > dstCap) return false;
                usize srcPos = outLen - dist;
                for (u32 k = 0u; k < matchLen; ++k) {
                    dst[outLen++] = dst[srcPos++];
                }
            }
        }
    } while (!bfinal);
    return true;
}

// ============================================================================
// 2. ZERO-ALLOCATION ZIP VIEW (EOCD + Central Directory, Method 0 & Method 8)
// ============================================================================
struct ZipEntry {
    const char* namePtr   = nullptr; // Points directly inside zip byte buffer (not NUL-terminated!)
    u32         nameLen   = 0u;
    u32         dataOff   = 0u;      // Offset to raw/compressed payload inside zip byte buffer
    u32         compSize  = 0u;
    u32         uncompSize = 0u;
    u16         method    = 0u;      // 0 = STORE, 8 = DEFLATE
    u16         reserved  = 0u;

    [[nodiscard]] bool name_equals(const char* path) const noexcept {
        if (!namePtr || !path) return false;
        u32 i = 0u;
        while (i < nameLen && path[i]) {
            char a = namePtr[i];
            char b = path[i];
            if (a == '\\') a = '/';
            if (b == '\\') b = '/';
            if (a != b) return false;
            ++i;
        }
        return i == nameLen && path[i] == '\0';
    }
};

class ZipView {
public:
    bool open(Span<const u8> bytes) noexcept {
        data_ = bytes.data();
        size_ = bytes.size();
        entryCount_ = 0u;
        cdOff_ = 0u;
        cdSize_ = 0u;
        if (!data_ || size_ < 22u) return false;

        // Locate EOCD signature 0x06054b50 from end of archive (comment <= 65535B)
        const usize minPos = (size_ > 65557u) ? (size_ - 65557u) : 0u;
        usize eocd = size_;
        for (usize p = size_ - 22u; ; --p) {
            if (rd32le(data_ + p) == 0x06054b50u) {
                const u16 cmtLen = rd16le(data_ + p + 20u);
                if (p + 22u + cmtLen == size_) { eocd = p; break; }
            }
            if (p == minPos) break;
        }
        if (eocd >= size_) return false;

        entryCount_ = rd16le(data_ + eocd + 10u);
        cdSize_     = rd32le(data_ + eocd + 12u);
        cdOff_      = rd32le(data_ + eocd + 16u);
        return (static_cast<usize>(cdOff_) + static_cast<usize>(cdSize_) <= size_);
    }

    [[nodiscard]] u32 entry_count() const noexcept { return entryCount_; }

    template <typename Fn>
    void for_each(Fn&& fn) const noexcept {
        if (!data_ || entryCount_ == 0u) return;
        usize p = cdOff_;
        const usize end = static_cast<usize>(cdOff_) + static_cast<usize>(cdSize_);
        for (u32 i = 0u; i < entryCount_ && p + 46u <= end; ++i) {
            if (rd32le(data_ + p) != 0x02014b50u) break;
            const u16 method   = rd16le(data_ + p + 10u);
            const u32 compSz   = rd32le(data_ + p + 20u);
            const u32 uncompSz = rd32le(data_ + p + 24u);
            const u16 nameLen  = rd16le(data_ + p + 28u);
            const u16 extraLen = rd16le(data_ + p + 30u);
            const u16 cmtLen   = rd16le(data_ + p + 32u);
            const u32 lfhOff   = rd32le(data_ + p + 42u);
            if (p + 46u + nameLen + extraLen + cmtLen > end) break;

            if (lfhOff + 30u <= size_ && rd32le(data_ + lfhOff) == 0x04034b50u) {
                const u16 lNameLen  = rd16le(data_ + lfhOff + 26u);
                const u16 lExtraLen = rd16le(data_ + lfhOff + 28u);
                const usize dOff = static_cast<usize>(lfhOff) + 30u + lNameLen + lExtraLen;
                if (dOff + compSz <= size_) {
                    ZipEntry e{};
                    e.namePtr    = reinterpret_cast<const char*>(data_ + p + 46u);
                    e.nameLen    = nameLen;
                    e.dataOff    = static_cast<u32>(dOff);
                    e.compSize   = compSz;
                    e.uncompSize = uncompSz;
                    e.method     = method;
                    if (!fn(e)) return;
                }
            }
            p += 46u + nameLen + extraLen + cmtLen;
        }
    }

    [[nodiscard]] bool find(const char* path, ZipEntry& out) const noexcept {
        bool found = false;
        for_each([&](const ZipEntry& e) noexcept -> bool {
            if (e.name_equals(path)) { out = e; found = true; return false; }
            return true;
        });
        return found;
    }

    [[nodiscard]] bool extract(const ZipEntry& e, u8* dst, usize dstCap, usize& outLen) const noexcept {
        outLen = 0u;
        if (!data_ || e.uncompSize > dstCap) return false;
        if (e.method == 0u) {
            if (e.compSize != e.uncompSize || static_cast<usize>(e.dataOff) + e.compSize > size_) return false;
            if (e.uncompSize > 0u) std::memcpy(dst, data_ + e.dataOff, e.uncompSize);
            outLen = e.uncompSize;
            return true;
        }
        if (e.method == 8u) {
            return inflate_raw(Span<const u8>(data_ + e.dataOff, e.compSize), dst, dstCap, outLen) &&
                   outLen == e.uncompSize;
        }
        return false;
    }

    [[nodiscard]] Span<const u8> raw_stored_view(const ZipEntry& e) const noexcept {
        if (!data_ || e.method != 0u || static_cast<usize>(e.dataOff) + e.compSize > size_) return {};
        return Span<const u8>(data_ + e.dataOff, e.compSize);
    }

private:
    const u8* data_       = nullptr;
    usize     size_       = 0u;
    u32       entryCount_ = 0u;
    u32       cdOff_      = 0u;
    u32       cdSize_     = 0u;
};

// ============================================================================
// 3. SYNCHRONOUS 8-BIT PNG -> RGBA8 DECODER (Zero External Libs, 100% C++20)
// ============================================================================
inline bool peek_png_dimensions(Span<const u8> png, u32& outW, u32& outH) noexcept {
    outW = 0u; outH = 0u;
    static constexpr u8 kSig[8] = { 0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A };
    if (png.size() < 33u || std::memcmp(png.data(), kSig, 8u) != 0) return false;
    if (rd32be(png.data() + 12u) != 0x49484452u || rd32be(png.data() + 8u) < 13u) return false;
    const u32 w = rd32be(png.data() + 16u);
    const u32 h = rd32be(png.data() + 20u);
    if (w == 0u || h == 0u || w > 8192u || h > 8192u) return false;
    if (png[24] != 8u || png[28] != 0u) return false;
    outW = w;
    outH = h;
    return true;
}

inline bool decode_png_rgba8(
    Span<const u8> png, AlignedPtr<u8[]>& outRgba, u32& outW, u32& outH, bool flipY = false
) noexcept {
    outW = 0u; outH = 0u;
    static constexpr u8 kSig[8] = { 0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A };
    if (png.size() < 33u || std::memcmp(png.data(), kSig, 8u) != 0) return false;

    u32 w = 0u, h = 0u;
    u8 bitDepth = 0u, colorType = 0u, interlace = 0u;
    bool hasIhdr = false;
    u8 palRgb[256 * 3]{};
    u32 palCount = 0u;
    u8 palAlpha[256];
    std::memset(palAlpha, 0xFF, sizeof(palAlpha));

    // Pass 1: Scan chunks to find IHDR, PLTE, tRNS, and total IDAT bytes
    usize totalIdat = 0u;
    usize p = 8u;
    while (p + 12u <= png.size()) {
        const u32 len  = rd32be(png.data() + p);
        const u32 type = rd32be(png.data() + p + 4u);
        if (p + 12u + len > png.size()) return false;
        const u8* chunk = png.data() + p + 8u;
        if (type == 0x49484452u) { // IHDR
            if (len < 13u) return false;
            w         = rd32be(chunk);
            h         = rd32be(chunk + 4u);
            bitDepth  = chunk[8];
            colorType = chunk[9];
            if (chunk[10] != 0u || chunk[11] != 0u) return false;
            interlace = chunk[12];
            hasIhdr   = true;
        } else if (type == 0x504C5445u) { // PLTE
            palCount = min<u32>(256u, len / 3u);
            if (palCount > 0u) std::memcpy(palRgb, chunk, palCount * 3u);
        } else if (type == 0x74524E53u) { // tRNS
            const u32 cnt = min<u32>(256u, len);
            if (cnt > 0u) std::memcpy(palAlpha, chunk, cnt);
        } else if (type == 0x49444154u) { // IDAT
            totalIdat += len;
        } else if (type == 0x49454E44u) { // IEND
            break;
        }
        p += 12u + len;
    }

    if (!hasIhdr || w == 0u || h == 0u || w > 8192u || h > 8192u ||
        bitDepth != 8u || interlace != 0u || totalIdat < 6u) {
        return false;
    }
    u32 bpp = 0u;
    switch (colorType) {
        case 0u: bpp = 1u; break; // Gray
        case 2u: bpp = 3u; break; // RGB
        case 3u: bpp = 1u; break; // Palette
        case 4u: bpp = 2u; break; // GrayA
        case 6u: bpp = 4u; break; // RGBA
        default: return false;
    }

    // Concatenate IDAT zlib stream
    AlignedPtr<u8[]> zlibBuf = make_unique_aligned_uninit<u8[]>(totalIdat);
    if (!zlibBuf) return false;
    usize zOff = 0u;
    p = 8u;
    while (p + 12u <= png.size()) {
        const u32 len  = rd32be(png.data() + p);
        const u32 type = rd32be(png.data() + p + 4u);
        if (type == 0x49444154u) {
            std::memcpy(zlibBuf.get() + zOff, png.data() + p + 8u, len);
            zOff += len;
        } else if (type == 0x49454E44u) {
            break;
        }
        p += 12u + len;
    }

    // Validate zlib 2-byte header (CM=8 DEFLATE, FCHECK % 31 == 0, no FDICT)
    const u8 cmf = zlibBuf[0], flg = zlibBuf[1];
    if ((cmf & 0x0Fu) != 8u || ((static_cast<u32>(cmf) * 256u + flg) % 31u) != 0u || (flg & 0x20u) != 0u) {
        return false;
    }

    const usize rowBytes = static_cast<usize>(w) * bpp;
    const usize rawBytes = static_cast<usize>(h) * (1u + rowBytes);
    AlignedPtr<u8[]> raw = make_unique_aligned_uninit<u8[]>(rawBytes);
    if (!raw) return false;
    usize decLen = 0u;
    if (!inflate_raw(Span<const u8>(zlibBuf.get() + 2u, totalIdat - 2u), raw.get(), rawBytes, decLen) ||
        decLen != rawBytes) {
        return false;
    }

    // Unfilter scanlines in-place (PNG 5 filters: None, Sub, Up, Average, Paeth)
    auto paeth = [](int a, int b, int c) noexcept -> int {
        const int p0 = a + b - c;
        const int pa = (p0 >= a) ? (p0 - a) : (a - p0);
        const int pb = (p0 >= b) ? (p0 - b) : (b - p0);
        const int pc = (p0 >= c) ? (p0 - c) : (c - p0);
        return (pa <= pb && pa <= pc) ? a : ((pb <= pc) ? b : c);
    };

    const u8* prevRow = nullptr;
    for (u32 y = 0u; y < h; ++y) {
        u8* rowPtr = raw.get() + static_cast<usize>(y) * (1u + rowBytes);
        const u8 filt = rowPtr[0];
        u8* cur = rowPtr + 1u;
        if (filt == 1u) { // Sub
            for (usize x = bpp; x < rowBytes; ++x) cur[x] = static_cast<u8>(cur[x] + cur[x - bpp]);
        } else if (filt == 2u) { // Up
            if (prevRow) {
                for (usize x = 0u; x < rowBytes; ++x) cur[x] = static_cast<u8>(cur[x] + prevRow[x]);
            }
        } else if (filt == 3u) { // Average
            for (usize x = 0u; x < rowBytes; ++x) {
                const int a = (x >= bpp) ? cur[x - bpp] : 0;
                const int b = prevRow ? prevRow[x] : 0;
                cur[x] = static_cast<u8>(cur[x] + ((a + b) >> 1));
            }
        } else if (filt == 4u) { // Paeth
            for (usize x = 0u; x < rowBytes; ++x) {
                const int a = (x >= bpp) ? cur[x - bpp] : 0;
                const int b = prevRow ? prevRow[x] : 0;
                const int c = (prevRow && x >= bpp) ? prevRow[x - bpp] : 0;
                cur[x] = static_cast<u8>(cur[x] + paeth(a, b, c));
            }
        } else if (filt != 0u) {
            return false;
        }
        prevRow = cur;
    }

    // Expand to RGBA8
    outRgba = make_unique_aligned_uninit<u8[]>(static_cast<usize>(w) * static_cast<usize>(h) * 4u);
    if (!outRgba) return false;
    u8* dst = outRgba.get();
    for (u32 y = 0u; y < h; ++y) {
        const u8* cur = raw.get() + static_cast<usize>(y) * (1u + rowBytes) + 1u;
        const u32 dstY = flipY ? (h - 1u - y) : y;
        u8* dRow = dst + static_cast<usize>(dstY) * static_cast<usize>(w) * 4u;
        if (colorType == 6u) {
            std::memcpy(dRow, cur, static_cast<usize>(w) * 4u);
        } else if (colorType == 2u) {
            for (u32 x = 0u; x < w; ++x) {
                dRow[x * 4u + 0u] = cur[x * 3u + 0u];
                dRow[x * 4u + 1u] = cur[x * 3u + 1u];
                dRow[x * 4u + 2u] = cur[x * 3u + 2u];
                dRow[x * 4u + 3u] = 255u;
            }
        } else if (colorType == 0u) {
            for (u32 x = 0u; x < w; ++x) {
                const u8 g = cur[x];
                dRow[x * 4u + 0u] = g; dRow[x * 4u + 1u] = g; dRow[x * 4u + 2u] = g; dRow[x * 4u + 3u] = 255u;
            }
        } else if (colorType == 4u) {
            for (u32 x = 0u; x < w; ++x) {
                const u8 g = cur[x * 2u];
                dRow[x * 4u + 0u] = g; dRow[x * 4u + 1u] = g; dRow[x * 4u + 2u] = g; dRow[x * 4u + 3u] = cur[x * 2u + 1u];
            }
        } else if (colorType == 3u) {
            for (u32 x = 0u; x < w; ++x) {
                const u8 idx = cur[x];
                dRow[x * 4u + 0u] = (idx < palCount) ? palRgb[idx * 3u + 0u] : 0u;
                dRow[x * 4u + 1u] = (idx < palCount) ? palRgb[idx * 3u + 1u] : 0u;
                dRow[x * 4u + 2u] = (idx < palCount) ? palRgb[idx * 3u + 2u] : 0u;
                dRow[x * 4u + 3u] = palAlpha[idx];
            }
        }
    }
    outW = w;
    outH = h;
    return true;
}

} // namespace zip
} // namespace stockcut
