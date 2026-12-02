#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D _input;
uniform vec4 _GlassXParams;
out vec4 fragColor;

void main() {
    int maxR = max(int(_GlassXParams.x), 1);
    float fallback = _GlassXParams.y;
    float invW = _GlassXParams.z;

    float minL = 16383.0;
    for (int dx = -maxR; dx < 0; ++dx) {
        float a = texture(_input, vec2(v_uv.x + float(dx) * invW, v_uv.y)).a;
        minL = min(minL, (a < 0.00300000003) ? abs(float(dx)) : fallback);
    }
    float minR = 16383.0;
    for (int dx = 0; dx < maxR; ++dx) {
        float a = texture(_input, vec2(v_uv.x + float(dx) * invW, v_uv.y)).a;
        minR = min(minR, (a < 0.00300000003) ? float(dx) : fallback);
    }
    vec2 encL = fract(vec2(minL) * vec2(6.10388815e-05, 0.0155649148));
    vec2 encR = fract(vec2(minR) * vec2(6.10388815e-05, 0.0155649148));
    fragColor = vec4(encL.x - encL.y * 0.00392156886, encL.y,
                     encR.x - encR.y * 0.00392156886, encR.y);
}
