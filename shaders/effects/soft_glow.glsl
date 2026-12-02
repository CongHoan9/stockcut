//@fx name=soft_glow abi=GEOM dom=D2,D4 multipass=soft_glow
//@param _spread float default=0.2 range=0..1 alias=spread
//@param _brightness float default=1.0 range=0..2 alias=brightness
//@param _color vec4 default=1.0,0.598435,0.570755,1.0 alias=color
//@param _blend float default=0.5 range=0..1 alias=blend
//@param _highlights float default=0.5 range=0..1 alias=highlights
//@param _contrast float default=0.4 range=0..1 alias=contrast
// ============================================================================
// StockCut Exact-Parity GLSL ES 3.00: NodeVideo/AssetStore/soft_glow (_SoftGlow)
// Reference: ExtractedEffects/shaders/NodeVideo/AssetStore/soft_glow.shader.glsl
//            + NodeVideo/Effect/gaussian_blur_auto.shader.glsl
// Zero-Loss Optimizations (0-LSB math parity):
//   1. CPU-hoisted GPU Gems 3 incremental Gaussian seeds (radiusPx, g0, g1, g2)
//      eliminating per-pixel sqrt/exp2/div in H & V blur passes.
//   2. Eliminates full-res _vblur -> _bluredTex copy pass + full-res temp FBO
//      by sampling half-res GL_LINEAR _vblur directly in composite pass.
// ============================================================================

//@pass downsample
#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D _SourceTex;
out vec4 outColor;

void main() {
    outColor = texture(_SourceTex, v_uv);
}

//@pass blur_1d
#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D _InputTex;
uniform vec2 _AxisStep;   // (2.0 / resX, 0.0) for H; (0.0, 2.0 / resY) for V
uniform vec4 _GaussSeeds; // (radiusPx, g0, g1, g2) precomputed once on CPU!
out vec4 outColor;

void main() {
    float radiusPx = _GaussSeeds.x;
    float g0 = _GaussSeeds.y;
    float g1 = _GaussSeeds.z;
    float g2 = _GaussSeeds.w;

    vec4 acc = texture(_InputTex, v_uv) * g0;
    float wSum = g0;
    float cur0 = g0;
    float cur1 = g1;

    for (float i = 1.0; i <= 256.0; i += 2.0) {
        if (i > radiusPx) break;
        float w1 = cur0 * cur1;
        float m1 = cur1 * g2;
        wSum += w1 * 2.0;

        float w2 = w1 * m1;
        cur0 = w2;
        cur1 = m1 * g2;
        wSum += w2 * 2.0;

        float wPair = w1 + w2;
        float offPx = (i * w1 + (i + 1.0) * w2) / max(wPair, 1e-20);
        vec2  delta = _AxisStep * offPx;
        acc += (texture(_InputTex, clamp(v_uv - delta, 0.0, 1.0))
              + texture(_InputTex, clamp(v_uv + delta, 0.0, 1.0))) * wPair;
    }
    outColor = acc / max(wSum, 1e-20);
}

//@pass composite
#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D _SourceTex;
uniform sampler2D _BluredTex;
uniform vec4 _SoftParams; // (_brightness, _blend, _highlights, _contrast)
uniform vec4 _SoftColor;  // (_color.rgb, env)
out vec4 outColor;

void main() {
    vec4 src = texture(_SourceTex, v_uv);
    vec3 blurred = min(texture(_BluredTex, v_uv).rgb * _SoftParams.x, vec3(1.0));
    float lum = min(dot(blurred, vec3(0.212599993, 0.715200007, 0.0722000003)) * _SoftParams.x, 1.0);
    vec3 tinted = mix(blurred, vec3(lum) * _SoftColor.rgb, _SoftParams.y);
    vec3 hi = mix(tinted, vec3(lum), lum * _SoftParams.z);
    vec3 contrastGain = (hi - 1.0) * _SoftParams.w + 1.0;
    vec3 invSrc = 1.0 - (src.rgb / max(src.a, 1e-6));
    vec3 invGlow = 1.0 - hi * contrastGain;
    vec3 screened = 1.0 - invSrc * invGlow;
    vec4 res = clamp(vec4(screened, 1.0) * src.a, 0.0, 1.0);
    outColor = (_SoftColor.a < 0.999) ? mix(src, res, _SoftColor.a) : res;
}
