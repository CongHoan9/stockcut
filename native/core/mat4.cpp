// ============================================================================
// CoreEngine - Unified Pure-Math Matrix4 & Vector Graphics Pipeline
// ============================================================================
#include "mat4.h"

namespace stockcut {

void Matrix4::identity() {
    *this = identity_mat();
}

void Matrix4::transpose(Matrix4& dst) const {
    Matrix4 out;
    out.x = Vec4(x.x, y.x, z.x, t.x);
    out.y = Vec4(x.y, y.y, z.y, t.y);
    out.z = Vec4(x.z, y.z, z.z, t.z);
    out.t = Vec4(x.w, y.w, z.w, t.w);
    dst = out;
}

void Matrix4::mul(const Matrix4& m2, Matrix4& dst) const {
    dst = compose(m2);
}

void Matrix4::transform_point(float px, float py, float pz, float& ox, float& oy, float& oz) const {
    ox = px * x.x + py * y.x + pz * z.x + t.x;
    oy = px * x.y + py * y.y + pz * z.y + t.y;
    oz = px * x.z + py * y.z + pz * z.z + t.z;
    const float w = px * x.w + py * y.w + pz * z.w + t.w;
    if (w != 1.0f && w != 0.0f) {
        const float invW = 1.0f / w;
        ox *= invW;
        oy *= invW;
        oz *= invW;
    }
}

void Matrix4::ortho(Matrix4& dst, float left, float right, float bottom, float top, float zNear, float zFar) {
    const float rml = right - left;
    const float tmb = top - bottom;
    const float fmn = zFar - zNear;
    dst.identity();
    if (rml != 0.0f && tmb != 0.0f && fmn != 0.0f) {
        dst.x.x = 2.0f / rml;
        dst.y.y = 2.0f / tmb;
        dst.z.z = -2.0f / fmn;
        dst.t.x = -(right + left) / rml;
        dst.t.y = -(top + bottom) / tmb;
        dst.t.z = -(zFar + zNear) / fmn;
    }
}

void Matrix4::perspective(Matrix4& dst, float fovYDeg, float aspect, float zNear, float zFar) {
    dst.identity();
    const float fovRad     = fovYDeg * DEG_TO_RAD_F32;
    const float tanHalfFov = fast_sin(fovRad * 0.5f) / fast_cos(fovRad * 0.5f);
    const float fmn        = zFar - zNear;
    if (tanHalfFov != 0.0f && aspect != 0.0f && fmn != 0.0f) {
        dst.x.x = 1.0f / (aspect * tanHalfFov);
        dst.y.y = 1.0f / tanHalfFov;
        dst.z.z = -(zFar + zNear) / fmn;
        dst.z.w = -1.0f;
        dst.t.z = -(2.0f * zFar * zNear) / fmn;
        dst.t.w = 0.0f;
    }
}

void Matrix4::translation(Matrix4& dst, float tx, float ty, float tz) {
    dst.identity();
    dst.t.x = tx;
    dst.t.y = ty;
    dst.t.z = tz;
}

void Matrix4::scale(Matrix4& dst, float sx, float sy, float sz) {
    dst.identity();
    dst.x.x = sx;
    dst.y.y = sy;
    dst.z.z = sz;
}

void Matrix4::rotation_x(Matrix4& dst, float rad) {
    dst.identity();
    const float c = std::cos(rad);
    const float s = std::sin(rad);
    dst.y.y =  c;
    dst.y.z =  s;
    dst.z.y = -s;
    dst.z.z =  c;
}

void Matrix4::rotation_y(Matrix4& dst, float rad) {
    dst.identity();
    const float c = std::cos(rad);
    const float s = std::sin(rad);
    dst.x.x =  c;
    dst.x.z = -s;
    dst.z.x =  s;
    dst.z.z =  c;
}

void Matrix4::rotation_z(Matrix4& dst, float rad) {
    dst.identity();
    const float c = std::cos(rad);
    const float s = std::sin(rad);
    dst.x.x =  c;
    dst.x.y =  s;
    dst.y.x = -s;
    dst.y.y =  c;
}

void Matrix4::from_trs(
    Matrix4& dst,
    float px, float py, float pz,
    float rxRad, float ryRad, float rzRad,
    float sx, float sy, float sz,
    float tx, float ty, float tz
) {
    // Row-vector order: T(-pivot) * S * Rx * Ry * Rz * T(pivot + t)
    Matrix4 mNegP, mS, mRx, mRy, mRz, mPos;
    translation(mNegP, -px, -py, -pz);
    scale(mS, sx, sy, sz);
    rotation_x(mRx, rxRad);
    rotation_y(mRy, ryRad);
    rotation_z(mRz, rzRad);
    translation(mPos, px + tx, py + ty, pz + tz);
    dst = mNegP.compose(mS).compose(mRx).compose(mRy).compose(mRz).compose(mPos);
}

MatrixStack::MatrixStack() : index_(0) {
    reset();
}

void MatrixStack::reset() {
    index_ = 0;
    stack_[0].identity();
}

void MatrixStack::push() {
    if (index_ + 1 < MATRIX_STACK_DEPTH) {
        stack_[index_ + 1] = stack_[index_];
        ++index_;
    }
}

void MatrixStack::pop() {
    if (index_ > 0) {
        --index_;
    }
}

Matrix4& MatrixStack::current() {
    return stack_[index_];
}

const Matrix4& MatrixStack::current() const {
    return stack_[index_];
}

void MatrixStack::translate(float tx, float ty, float tz) {
    Matrix4 trans;
    Matrix4::translation(trans, tx, ty, tz);
    mul(trans);
}

void MatrixStack::scale(float sx, float sy, float sz) {
    Matrix4 sc;
    Matrix4::scale(sc, sx, sy, sz);
    mul(sc);
}

void MatrixStack::rotate_x(float rad) {
    Matrix4 rot;
    Matrix4::rotation_x(rot, rad);
    mul(rot);
}

void MatrixStack::rotate_y(float rad) {
    Matrix4 rot;
    Matrix4::rotation_y(rot, rad);
    mul(rot);
}

void MatrixStack::rotate_z(float rad) {
    Matrix4 rot;
    Matrix4::rotation_z(rot, rad);
    mul(rot);
}

void MatrixStack::mul(const Matrix4& m) {
    stack_[index_] = stack_[index_].compose(m);
}

} // namespace stockcut
