#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D _BloomTex;
uniform float _StepX;
out vec4 outColor;

void main() {
    float s1 = _StepX;
    float s2 = _StepX * 2.0;
    vec4 c0 = texture(_BloomTex, v_uv);
    vec4 c1 = texture(_BloomTex, vec2(v_uv.x - s1, v_uv.y))
            + texture(_BloomTex, vec2(v_uv.x + s1, v_uv.y));
    vec4 c2 = texture(_BloomTex, vec2(v_uv.x - s2, v_uv.y))
            + texture(_BloomTex, vec2(v_uv.x + s2, v_uv.y));
    outColor = c0 * 0.4 + c1 * 0.2 + c2 * 0.1;
}
