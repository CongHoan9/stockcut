#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D _texture1;
uniform vec2 uVpRatio;
uniform vec4 uS0[10];
uniform vec4 uS1[10];
out vec4 fragColor;

void main() {
    vec2 acc = vec2(0.0);
    for (int i = 0; i < 10; ++i) {
        vec4 s0 = uS0[i];
        vec4 s1 = uS1[i];
        vec2 p = (v_uv + s0.xy) * uVpRatio - 0.5;
        vec2 rot = vec2(p.x * s0.z - p.y * s0.w, p.x * s0.w + p.y * s0.z) + 0.5;
        vec2 atlasUV = clamp(s1.xy + rot * 0.125, 0.0, 1.0);
        float a = texture(_texture1, atlasUV).a;
        acc.x += a * s1.z;
        acc.y += a;
    }
    float outVal = acc.x * acc.y;
    fragColor = vec4(outVal);
}
