// ============================================================================
// native/core/mat4.h
// Unified Pure-Math 64B L1-Aligned Matrix4 Monoid (SE(3) / PGL(4,R) + SIMD128)
// ----------------------------------------------------------------------------
// Implements Axioms C1 & C2 (math/03_unified_geometry_monoid.md):
//   - Exactly 64 bytes (1 L1 cacheline, 4 x wasm_v128_t rows)
//   - Row-vector convention: p' = p * M (p' = p.x*M.x + p.y*M.y + p.z*M.z + p.w*M.t)
//   - Monoid interface: Matrix4::identity_mat(), compose(next) [0-transpose SIMD128]
//   - Full 3D & Projective constructors: rotation_x/y/z, from_trs, planar_projection
//   - Arvo Affine-Interval AABB projection (0 if, 0 for, SIMD128)
// ============================================================================
#pragma once

#include "types.h"
#include "calc.h"
#include "ds.h"
#include <cmath>

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace stockcut {

using Vec4 = Vec4f;

struct alignas(64) Matrix4 {
    Vec4 x;
    Vec4 y;
    Vec4 z;
    Vec4 t;

    [[nodiscard]] static constexpr Matrix4 identity_mat() noexcept {
        return Matrix4{
            Vec4{1.0f, 0.0f, 0.0f, 0.0f},
            Vec4{0.0f, 1.0f, 0.0f, 0.0f},
            Vec4{0.0f, 0.0f, 1.0f, 0.0f},
            Vec4{0.0f, 0.0f, 0.0f, 1.0f}
        };
    }

    // Axiom C1: 0-Transpose, 0-if, 0-for SIMD128 Monoid Composition: out = (*this) * next
    // Semantics: transform_point(p) under A.compose(B) == B(A(p)).
    [[nodiscard]] [[gnu::always_inline]] inline Matrix4 compose(const Matrix4& next) const noexcept {
        Matrix4 out;
#if defined(__wasm_simd128__)
        const v128_t nx = wasm_v128_load(next.x.data());
        const v128_t ny = wasm_v128_load(next.y.data());
        const v128_t nz = wasm_v128_load(next.z.data());
        const v128_t nt = wasm_v128_load(next.t.data());

        auto mul_row = [&](const Vec4& r) noexcept -> v128_t {
            const v128_t p0 = wasm_f32x4_mul(wasm_f32x4_splat(r.x), nx);
            const v128_t p1 = wasm_f32x4_mul(wasm_f32x4_splat(r.y), ny);
            const v128_t p2 = wasm_f32x4_mul(wasm_f32x4_splat(r.z), nz);
            const v128_t p3 = wasm_f32x4_mul(wasm_f32x4_splat(r.w), nt);
            return wasm_f32x4_add(wasm_f32x4_add(p0, p1), wasm_f32x4_add(p2, p3));
        };
        wasm_v128_store(out.x.data(), mul_row(x));
        wasm_v128_store(out.y.data(), mul_row(y));
        wasm_v128_store(out.z.data(), mul_row(z));
        wasm_v128_store(out.t.data(), mul_row(t));
#else
        auto mul_row = [&](const Vec4& r) noexcept -> Vec4 {
            return Vec4{
                r.x * next.x.x + r.y * next.y.x + r.z * next.z.x + r.w * next.t.x,
                r.x * next.x.y + r.y * next.y.y + r.z * next.z.y + r.w * next.t.y,
                r.x * next.x.z + r.y * next.y.z + r.z * next.z.z + r.w * next.t.z,
                r.x * next.x.w + r.y * next.y.w + r.z * next.z.w + r.w * next.t.w
            };
        };
        out.x = mul_row(x);
        out.y = mul_row(y);
        out.z = mul_row(z);
        out.t = mul_row(t);
#endif
        return out;
    }

    // Axiom C2: 0-if, 0-for Arvo Affine-Interval 3D/2D AABB Projection (SIMD128!)
    [[gnu::always_inline]] inline void project_aabb_affine(
        float minX, float minY, float minZ,
        float maxX, float maxY, float maxZ,
        float& outMinX, float& outMinY, float& outMinZ,
        float& outMaxX, float& outMaxY, float& outMaxZ
    ) const noexcept {
        const float cx = 0.5f * (minX + maxX);
        const float cy = 0.5f * (minY + maxY);
        const float cz = 0.5f * (minZ + maxZ);
        const float ex = 0.5f * (maxX - minX);
        const float ey = 0.5f * (maxY - minY);
        const float ez = 0.5f * (maxZ - minZ);
#if defined(__wasm_simd128__)
        const v128_t vx = wasm_v128_load(x.data());
        const v128_t vy = wasm_v128_load(y.data());
        const v128_t vz = wasm_v128_load(z.data());
        const v128_t vt = wasm_v128_load(t.data());
        const v128_t vc = wasm_f32x4_add(
            wasm_f32x4_add(wasm_f32x4_mul(wasm_f32x4_splat(cx), vx),
                           wasm_f32x4_mul(wasm_f32x4_splat(cy), vy)),
            wasm_f32x4_add(wasm_f32x4_mul(wasm_f32x4_splat(cz), vz), vt));
        const v128_t ve = wasm_f32x4_add(
            wasm_f32x4_add(wasm_f32x4_mul(wasm_f32x4_splat(ex), wasm_f32x4_abs(vx)),
                           wasm_f32x4_mul(wasm_f32x4_splat(ey), wasm_f32x4_abs(vy))),
            wasm_f32x4_mul(wasm_f32x4_splat(ez), wasm_f32x4_abs(vz)));
        alignas(16) float lo[4], hi[4];
        wasm_v128_store(lo, wasm_f32x4_sub(vc, ve));
        wasm_v128_store(hi, wasm_f32x4_add(vc, ve));
        outMinX = lo[0]; outMinY = lo[1]; outMinZ = lo[2];
        outMaxX = hi[0]; outMaxY = hi[1]; outMaxZ = hi[2];
#else
        const float ocx = cx * x.x + cy * y.x + cz * z.x + t.x;
        const float ocy = cx * x.y + cy * y.y + cz * z.y + t.y;
        const float ocz = cx * x.z + cy * y.z + cz * z.z + t.z;
        const float oex = ex * std::fabs(x.x) + ey * std::fabs(y.x) + ez * std::fabs(z.x);
        const float oey = ex * std::fabs(x.y) + ey * std::fabs(y.y) + ez * std::fabs(z.y);
        const float oez = ex * std::fabs(x.z) + ey * std::fabs(y.z) + ez * std::fabs(z.z);
        outMinX = ocx - oex; outMinY = ocy - oey; outMinZ = ocz - oez;
        outMaxX = ocx + oex; outMaxY = ocy + oey; outMaxZ = ocz + oez;
#endif
    }

    // Axiom C1: Planar Central/Parallel Projection Homography P' = C + k*(P - C) + delta
    [[nodiscard]] static constexpr Matrix4 planar_projection(
        float cx, float cy, float k, float dx, float dy
    ) noexcept {
        return Matrix4{
            Vec4{k, 0.0f, 0.0f, 0.0f},
            Vec4{0.0f, k, 0.0f, 0.0f},
            Vec4{0.0f, 0.0f, 1.0f, 0.0f},
            Vec4{(1.0f - k) * cx + dx, (1.0f - k) * cy + dy, 0.0f, 1.0f}
        };
    }

    void identity();
    void transpose(Matrix4& dst) const;
    void mul(const Matrix4& m2, Matrix4& dst) const;
    void transform_point(float px, float py, float pz, float& ox, float& oy, float& oz) const;
    static void ortho(Matrix4& dst, float left, float right, float bottom, float top, float zNear, float zFar);
    static void perspective(Matrix4& dst, float fovYDeg, float aspect, float zNear, float zFar);
    static void translation(Matrix4& dst, float tx, float ty, float tz);
    static void scale(Matrix4& dst, float sx, float sy, float sz);
    static void rotation_x(Matrix4& dst, float rad);
    static void rotation_y(Matrix4& dst, float rad);
    static void rotation_z(Matrix4& dst, float rad);
    static void from_trs(
        Matrix4& dst,
        float px, float py, float pz,
        float rxRad, float ryRad, float rzRad,
        float sx, float sy, float sz,
        float tx, float ty, float tz);
};
static_assert(sizeof(Matrix4) == 64, "Matrix4 must be exactly 64 bytes (1 Cacheline)");
static_assert(alignof(Matrix4) == 64, "Matrix4 must be 64-byte aligned");

constexpr u32 MATRIX_STACK_DEPTH = 16u;

class MatrixStack {
public:
    MatrixStack();
    void reset();
    void push();
    void pop();
    Matrix4& current();
    const Matrix4& current() const;
    void translate(float tx, float ty, float tz = 0.0f);
    void scale(float sx, float sy, float sz = 1.0f);
    void rotate_x(float rad);
    void rotate_y(float rad);
    void rotate_z(float rad);
    void mul(const Matrix4& m);

private:
    alignas(64) MultiArray<Matrix4, MATRIX_STACK_DEPTH> stack_;
    u32 index_;
};

} // namespace stockcut
