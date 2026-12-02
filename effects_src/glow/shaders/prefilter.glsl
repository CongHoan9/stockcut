#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D _SourceTex;
uniform vec2 _SourceTex_TexelSize;
uniform vec2 _BloomThreshold;
uniform vec4 _glow_color;
out vec4 outColor;

vec4 sample25Box(sampler2D tex, vec2 uv, vec2 ts) {
    vec4 sCenter = texture(tex, uv);
    vec4 sAxis = texture(tex, uv + vec2(-0.9,  0.0) * ts)
               + texture(tex, uv + vec2( 0.9,  0.0) * ts)
               + texture(tex, uv + vec2( 0.0, -0.9) * ts)
               + texture(tex, uv + vec2( 0.0,  0.9) * ts);
    vec4 sDiag = texture(tex, uv + vec2(-0.9, -0.9) * ts)
               + texture(tex, uv + vec2( 0.9, -0.9) * ts)
               + texture(tex, uv + vec2(-0.9,  0.9) * ts)
               + texture(tex, uv + vec2( 0.9,  0.9) * ts);
    vec4 sInner = texture(tex, uv + vec2(-0.45, -0.45) * ts)
                + texture(tex, uv + vec2( 0.45, -0.45) * ts)
                + texture(tex, uv + vec2(-0.45,  0.45) * ts)
                + texture(tex, uv + vec2( 0.45,  0.45) * ts);
    vec4 sEdge = texture(tex, uv + vec2(-1.45, -0.45) * ts)
               + texture(tex, uv + vec2(-1.45,  0.45) * ts)
               + texture(tex, uv + vec2( 1.45, -0.45) * ts)
               + texture(tex, uv + vec2( 1.45,  0.45) * ts)
               + texture(tex, uv + vec2(-0.45, -1.45) * ts)
               + texture(tex, uv + vec2( 0.45, -1.45) * ts)
               + texture(tex, uv + vec2(-0.45,  1.45) * ts)
               + texture(tex, uv + vec2( 0.45,  1.45) * ts);
    vec4 sCorner = texture(tex, uv + vec2(-1.45, -1.45) * ts)
                 + texture(tex, uv + vec2( 1.45, -1.45) * ts)
                 + texture(tex, uv + vec2(-1.45,  1.45) * ts)
                 + texture(tex, uv + vec2( 1.45,  1.45) * ts);
    return sCenter * 0.08333320
         + sAxis   * 0.04166660
         + sDiag   * 0.02083330
         + sInner  * 0.12026650
         + sEdge   * 0.01846660
         + sCorner * 0.00923330;
}

void main() {
    vec4 c = sample25Box(_SourceTex, v_uv, _SourceTex_TexelSize);
    vec3 clamped = min(normalize(c.rgb + vec3(1e-20)) * _BloomThreshold.y, max(c.rgb, vec3(0.0)));
    clamped *= 0.908999979;
    float br = max(clamped.r, max(clamped.g, clamped.b));
    float diff = br - _BloomThreshold.x;
    float rq = clamp(diff + 9.99999975e-05, 0.0, 0.000199999995);
    float soft = (rq * rq) * 2000.00012;
    float weight = max(diff, soft) / max(br, 9.99999975e-05);
    vec4 extracted = vec4(max(clamped * weight, vec3(0.0)), c.a);
    outColor = extracted * _glow_color;
}
