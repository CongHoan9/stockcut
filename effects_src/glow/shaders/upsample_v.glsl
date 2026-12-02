#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D _BloomTexH;
uniform float _StepY;
out vec4 outColor;

void main() {
    float s1 = _StepY;
    float s2 = _StepY * 2.0;
    vec4 c0 = texture(_BloomTexH, v_uv);
    vec4 c1 = texture(_BloomTexH, vec2(v_uv.x, v_uv.y - s1))
            + texture(_BloomTexH, vec2(v_uv.x, v_uv.y + s1));
    vec4 c2 = texture(_BloomTexH, vec2(v_uv.x, v_uv.y - s2))
            + texture(_BloomTexH, vec2(v_uv.x, v_uv.y + s2));
    outColor = c0 * 0.4 + c1 * 0.2 + c2 * 0.1;
}
