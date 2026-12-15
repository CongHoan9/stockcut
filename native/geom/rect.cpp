// ============================================================================
// CoreEngine - Dirty Rect Coalescing Engine
// ============================================================================
#include "rect.h"
#include "ds.h"
#include "calc.h"
#include "geom/spatial.h"

namespace stockcut {

// Compile-Time Geometry & Dirty-Rect ABI Freeze Proofs (Convergence 3)
static_assert(sizeof(Rect<double>) == 32 && std::is_standard_layout_v<Rect<double>>,
              "Rect<double> ABI must remain 32 bytes");
static_assert(sizeof(Rect<float>) == 16 && alignof(Rect<float>) == 16 && std::is_standard_layout_v<Rect<float>>,
              "Rect<float> ABI must remain 16-byte SIMD128 aligned");
static_assert(sizeof(RenderScale) == 16 && alignof(RenderScale) == 16,
              "RenderScale ABI must remain 16 bytes");

struct DirtyRectState {
    alignas(32) MultiArray<Rect<double>, MAX_DIRTY_RECTS_CAP> rects{};
    alignas(32) double area = 0.0;
    RenderScale renderScale{1.0f, 1.0f, 1.0f, 1.0f};

    usize coalesce(usize count, double W, double H) noexcept {
        if (count == 0) {
            area = 0.0;
            return 0;
        }
        if (count > MAX_DIRTY_RECTS_CAP) count = MAX_DIRTY_RECTS_CAP;

        Rect<double>* rBuf = rects.data();
        MultiArray<u64, MAX_DIRTY_RECTS_CAP> tileMasks;
        usize n = 0;

        for (Rect<double> *p = rBuf, *const end = rBuf + count; p < end; ++p) {
            p->x0 = stockcut::max(0.0, p->x0);
            p->y0 = stockcut::max(0.0, p->y0);
            p->x1 = stockcut::min(W, p->x1);
            p->y1 = stockcut::min(H, p->y1);
            if (p->isValid()) {
                rBuf[n] = *p;
                tileMasks[n] = Bitboard::FromAABBT<SpatialCoverage::ConservativeOuter>(
                    p->x0, p->y0, p->x1, p->y1, W, H);
                ++n;
            }
        }
        if (n == 0) {
            area = 0.0;
            return 0;
        }

        bool again = true;
        while (again) {
            again = false;
            for (usize i = 0; i < n && !again; ++i) {
                for (usize j = i + 1; j < n; ++j) {
                    if ((tileMasks[i] & tileMasks[j]) == 0ULL) continue;
                    if (rBuf[i].intersects(rBuf[j])) {
                        rBuf[i].uniteWith(rBuf[j]);
                        tileMasks[i] = Bitboard::FromAABBT<SpatialCoverage::ConservativeOuter>(
                            rBuf[i].x0, rBuf[i].y0, rBuf[i].x1, rBuf[i].y1, W, H);
                        --n;
                        rBuf[j] = rBuf[n];
                        tileMasks[j] = tileMasks[n];
                        again = true;
                        break;
                    }
                }
            }
        }

        while (n > MAX_COALESCED_RECTS) {
            usize bi = 0, bj = 1;
            double bestCost = DBL_MAX_VAL;
            for (usize i = 0; i < n; ++i) {
                const double areaA = rBuf[i].area();
                for (usize j = i + 1; j < n; ++j) {
                    const double ux = stockcut::max(rBuf[i].x1, rBuf[j].x1) - stockcut::min(rBuf[i].x0, rBuf[j].x0);
                    const double uy = stockcut::max(rBuf[i].y1, rBuf[j].y1) - stockcut::min(rBuf[i].y0, rBuf[j].y0);
                    const double cost = (ux * uy) - areaA - rBuf[j].area();
                    if (cost < bestCost) {
                        bestCost = cost;
                        bi = i;
                        bj = j;
                    }
                }
            }
            rBuf[bi].uniteWith(rBuf[bj]);
            tileMasks[bi] = Bitboard::FromAABBT<SpatialCoverage::ConservativeOuter>(
                rBuf[bi].x0, rBuf[bi].y0, rBuf[bi].x1, rBuf[bi].y1, W, H);
            --n;
            rBuf[bj] = rBuf[n];
            tileMasks[bj] = tileMasks[n];
            for (usize i = 0; i < n; ++i) {
                if (i == bi) continue;
                if ((tileMasks[bi] & tileMasks[i]) == 0ULL) continue;
                if (rBuf[bi].intersects(rBuf[i])) {
                    rBuf[bi].uniteWith(rBuf[i]);
                    tileMasks[bi] = Bitboard::FromAABBT<SpatialCoverage::ConservativeOuter>(
                        rBuf[bi].x0, rBuf[bi].y0, rBuf[bi].x1, rBuf[bi].y1, W, H);
                    --n;
                    rBuf[i] = rBuf[n];
                    tileMasks[i] = tileMasks[n];
                    if (bi == n) bi = i;
                    i = static_cast<usize>(-1);
                }
            }
        }

        double totalArea = 0.0;
        for (const Rect<double> *p = rBuf, *const end = rBuf + n; p < end; ++p) {
            totalArea += p->area();
        }
        area = totalArea;
        return n;
    }
};

namespace {
inline DirtyRectState& default_dirty_rects() noexcept {
    static DirtyRectState state{};
    return state;
}
} // namespace

Rect<double>* dirty_get_buf() {
    return default_dirty_rects().rects.data();
}

double* dirty_get_area_ptr() {
    return &default_dirty_rects().area;
}

usize dirty_coalesce(usize count, double W, double H) {
    return default_dirty_rects().coalesce(count, W, H);
}

void render_scale_set(float sx, float sy) {
    auto& s = default_dirty_rects().renderScale;
    s.x = clamp(sx, MIN_RENDER_SCALE, MAX_RENDER_SCALE);
    s.y = clamp(sy, MIN_RENDER_SCALE, MAX_RENDER_SCALE);
    s.z = 1.0f / s.x;
    s.w = 1.0f / s.y;
}
void render_scale_set_level(u32 level) { default_dirty_rects().renderScale = render_scale_from_level(level); }
RenderScale render_scale_get()         { return default_dirty_rects().renderScale; }
bool render_scale_is_identity()        { return render_scale_is_id(default_dirty_rects().renderScale); }

} // namespace stockcut
