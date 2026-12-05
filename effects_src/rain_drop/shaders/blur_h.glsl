#version 300 es
precision highp float;

// Pass H of 2-Pass Separable Full-Resolution Gaussian Blur (11 taps = 21-tap equivalent)
// Replaces the 256-tap Monte Carlo blur loop with noise-free isotropic Gaussian filtering.

in vec2 v_uv;

uniform sampler2D uSourceTex;
uniform vec2 uInvRes;
uniform float uBlurRad;

out vec4 fragColor;

void main() {
    // Aspect-correct horizontal sigma so the blur kernel is circular on any aspect ratio
    float aspectYOverX = uInvRes.x / max(uInvRes.y, 1e-6);
    float stepX = uBlurRad * 0.50 * aspectYOverX;

    const float kOff1 = 0.45;
    const float kOff2 = 0.95;
    const float kOff3 = 1.50;
    const float kOff4 = 2.10;
    const float kOff5 = 2.75;

    vec4 acc = texture(uSourceTex, v_uv) * 0.17871;
    acc += (texture(uSourceTex, vec2(clamp(v_uv.x + stepX * kOff1, 0.0, 1.0), v_uv.y))
          + texture(uSourceTex, vec2(clamp(v_uv.x - stepX * kOff1, 0.0, 1.0), v_uv.y))) * 0.17049;
    acc += (texture(uSourceTex, vec2(clamp(v_uv.x + stepX * kOff2, 0.0, 1.0), v_uv.y))
          + texture(uSourceTex, vec2(clamp(v_uv.x - stepX * kOff2, 0.0, 1.0), v_uv.y))) * 0.13276;
    acc += (texture(uSourceTex, vec2(clamp(v_uv.x + stepX * kOff3, 0.0, 1.0), v_uv.y))
          + texture(uSourceTex, vec2(clamp(v_uv.x - stepX * kOff3, 0.0, 1.0), v_uv.y))) * 0.07415;
    acc += (texture(uSourceTex, vec2(clamp(v_uv.x + stepX * kOff4, 0.0, 1.0), v_uv.y))
          + texture(uSourceTex, vec2(clamp(v_uv.x - stepX * kOff4, 0.0, 1.0), v_uv.y))) * 0.02736;
    acc += (texture(uSourceTex, vec2(clamp(v_uv.x + stepX * kOff5, 0.0, 1.0), v_uv.y))
          + texture(uSourceTex, vec2(clamp(v_uv.x - stepX * kOff5, 0.0, 1.0), v_uv.y))) * 0.00588;

    fragColor = acc;
}
