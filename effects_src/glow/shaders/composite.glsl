#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D _BloomTexH;
uniform sampler2D _SourceTex;
uniform float _StepY;
uniform float _BloomIntensity;
uniform int   _preserve_alpha;
out vec4 outColor;

void main() {
    float s1 = _StepY;
    float s2 = _StepY * 2.0;
    vec4 c0 = texture(_BloomTexH, v_uv);
    vec4 c1 = texture(_BloomTexH, vec2(v_uv.x, v_uv.y - s1))
            + texture(_BloomTexH, vec2(v_uv.x, v_uv.y + s1));
    vec4 c2 = texture(_BloomTexH, vec2(v_uv.x, v_uv.y - s2))
            + texture(_BloomTexH, vec2(v_uv.x, v_uv.y + s2));
    vec4 glow = c0 * 0.4 + c1 * 0.2 + c2 * 0.1;
    vec4 src  = texture(_SourceTex, v_uv);
    vec4 res  = glow * _BloomIntensity + src;
    outColor  = (_preserve_alpha != 0) ? vec4(res.rgb, src.a) : res;
}
