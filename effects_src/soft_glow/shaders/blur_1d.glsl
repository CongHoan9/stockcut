#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D _InputTex;
uniform vec2 _AxisStep;
uniform vec4 _GaussSeeds;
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
