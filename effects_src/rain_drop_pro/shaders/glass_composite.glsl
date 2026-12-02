#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D _xdist;
uniform sampler2D _input;
uniform sampler2D _comp;
uniform vec4 _GlassP0;
uniform vec4 _GlassP1;
uniform vec4 _GlassP2;
uniform vec4 _DiffLin;
uniform vec4 _SpecLin;
out vec4 fragColor;

void main() {
    vec4 inCol = texture(_input, v_uv);
    vec4 baseCol = texture(_comp, v_uv);
    if (inCol.a <= 0.0001) {
        fragColor = baseCol;
        return;
    }

    float radF = _GlassP0.x;
    int maxR = max(int(radF), 1);
    float invH = _GlassP0.y;

    vec2 minTop = vec2(16383.0);
    for (int dy = -maxR; dy < 0; ++dy) {
        float ady = abs(float(dy));
        vec4 xd = texture(_xdist, vec2(v_uv.x, v_uv.y + float(dy) * invH));
        float dL = dot(xd.xy, vec2(1.0, 0.00392156886)) * 16383.0;
        float dR = dot(xd.zw, vec2(1.0, 0.00392156886)) * 16383.0;
        minTop.x = min(minTop.x, length(vec2(dL, ady)));
        minTop.y = min(minTop.y, length(vec2(dR, ady)));
    }
    vec2 minBot = vec2(16383.0);
    for (int dy = 0; dy < maxR; ++dy) {
        float ady = float(dy);
        vec4 xd = texture(_xdist, vec2(v_uv.x, v_uv.y + ady * invH));
        float dL = dot(xd.xy, vec2(1.0, 0.00392156886)) * 16383.0;
        float dR = dot(xd.zw, vec2(1.0, 0.00392156886)) * 16383.0;
        minBot.x = min(minBot.x, length(vec2(dL, ady)));
        minBot.y = min(minBot.y, length(vec2(dR, ady)));
    }

    vec2 b = clamp(minBot / radF, 0.0, 1.0);
    b = b * b * (3.0 - 2.0 * b);
    vec2 t = clamp(minTop / radF, 0.0, 1.0);
    t = t * t * (3.0 - 2.0 * t);

    vec3 bevel = (vec3( t.y, -t.y, -t.y) - vec3(t.x)
                + vec3(-b.x,  b.x, -b.x)
                + vec3( b.y,  b.y, -b.y)) * 0.25;

    vec4 refrCol = texture(_comp, v_uv + bevel.xy * _GlassP0.w);
    vec3 nrm = normalize(bevel);
    float ndl = dot(nrm, _GlassP1.xyz);
    float specPow = exp2(log2(max(ndl, 1e-6)) * _GlassP1.w);

    vec4 specTerm = vec4(_SpecLin.rgb * specPow, _SpecLin.a * specPow) * _GlassP2.y;
    vec4 diffTerm = vec4(_DiffLin.rgb * ndl, _DiffLin.a * ndl) * _GlassP2.x;

    vec4 fillCol = inCol * _GlassP2.z;
    vec4 g = (inCol.a * refrCol) * (1.0 - inCol.a * _GlassP2.z) + fillCol;
    g = g * (1.0 - diffTerm.a * inCol.a) + (inCol.a * diffTerm);
    g = g * (1.0 - specTerm.a * inCol.a) + (inCol.a * specTerm);

    fragColor = g + baseCol * (1.0 - g.a);
}
