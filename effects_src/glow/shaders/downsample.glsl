#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D _BloomTex;
uniform vec2 _BloomTex_TexelSize;
out vec4 outColor;

void main() {
    vec2 ts = _BloomTex_TexelSize;
    vec4 sCenter = texture(_BloomTex, v_uv);
    vec4 sAxis = texture(_BloomTex, v_uv + vec2(-0.9,  0.0) * ts)
               + texture(_BloomTex, v_uv + vec2( 0.9,  0.0) * ts)
               + texture(_BloomTex, v_uv + vec2( 0.0, -0.9) * ts)
               + texture(_BloomTex, v_uv + vec2( 0.0,  0.9) * ts);
    vec4 sDiag = texture(_BloomTex, v_uv + vec2(-0.9, -0.9) * ts)
               + texture(_BloomTex, v_uv + vec2( 0.9, -0.9) * ts)
               + texture(_BloomTex, v_uv + vec2(-0.9,  0.9) * ts)
               + texture(_BloomTex, v_uv + vec2( 0.9,  0.9) * ts);
    vec4 sInner = texture(_BloomTex, v_uv + vec2(-0.45, -0.45) * ts)
                + texture(_BloomTex, v_uv + vec2( 0.45, -0.45) * ts)
                + texture(_BloomTex, v_uv + vec2(-0.45,  0.45) * ts)
                + texture(_BloomTex, v_uv + vec2( 0.45,  0.45) * ts);
    vec4 sEdge = texture(_BloomTex, v_uv + vec2(-1.45, -0.45) * ts)
               + texture(_BloomTex, v_uv + vec2(-1.45,  0.45) * ts)
               + texture(_BloomTex, v_uv + vec2( 1.45, -0.45) * ts)
               + texture(_BloomTex, v_uv + vec2( 1.45,  0.45) * ts)
               + texture(_BloomTex, v_uv + vec2(-0.45, -1.45) * ts)
               + texture(_BloomTex, v_uv + vec2( 0.45, -1.45) * ts)
               + texture(_BloomTex, v_uv + vec2(-0.45,  1.45) * ts)
               + texture(_BloomTex, v_uv + vec2( 0.45,  1.45) * ts);
    vec4 sCorner = texture(_BloomTex, v_uv + vec2(-1.45, -1.45) * ts)
                 + texture(_BloomTex, v_uv + vec2( 1.45, -1.45) * ts)
                 + texture(_BloomTex, v_uv + vec2(-1.45,  1.45) * ts)
                 + texture(_BloomTex, v_uv + vec2( 1.45,  1.45) * ts);
    outColor = sCenter * 0.08333320
             + sAxis   * 0.04166660
             + sDiag   * 0.02083330
             + sInner  * 0.12026650
             + sEdge   * 0.01846660
             + sCorner * 0.00923330;
}
