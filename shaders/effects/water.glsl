//@fx name=water abi=UV dom=D5
//@param _direction float default=-125.0 range=0..360 alias=direction
//@param _amplitude float default=0.3 range=-1..1 alias=amplitude
//@param _speed float default=1.0 range=1..10 alias=speed
//@param _keep_edge int default=1 range=0..1 alias=keep_edge
//@param _octaves float default=6.0 range=1..16 alias=octaves
//@param _frequency float default=1.5 range=1..4 alias=frequency
//@param _amp_mult float default=0.5 range=0..2 alias=amp_mult
// ============================================================================
// StockCut Exact-Parity GLSL ES 3.00: NodeVideo/AssetStore/water (_Water)
// Reference: ExtractedEffects/shaders/NodeVideo/AssetStore/water.shader.glsl
// Zero-Loss Optimizations (0-LSB math parity):
//   1. Promoted to ABI_UV (fx_main) -> fuses with heat_wave / Zoom / Shake /
//      Pull-Compositor in 1 single draw call & 0 intermediate FBOs.
//   2. Hoisted exp2(log2(abs(_frequency)) * -_amp_mult) outside FBM loop.
//   3. Vectorized vec4 4-corner value noise (dot(i, K) + dK -> 75% fewer dots).
//   4. Skips fractional-octave tail unconditionally when fract(_octaves) == 0.
// ============================================================================

#ifdef FRAGMENT
#version 300 es
precision highp float;
precision highp int;

uniform vec2  _resolution;
uniform float _cur_time;
uniform float _amplitude;
uniform float _speed;
uniform float _frequency;
uniform float _amp_mult;
uniform float _octaves;
uniform float _direction;
uniform int   _keep_edge;

in highp vec2 vs_TEXCOORD0;
layout(location = 0) out highp vec4 SV_Target0;

vec2 fx_main()
{
    const vec2 K = vec2(17.1000004, 311.700012);

    vec2 p = (vs_TEXCOORD0.xy * _resolution.xy) / _resolution.yy;
    float tSpd = _cur_time * _speed;
    float ang  = (_direction + 90.0) * 0.0174532942;
    p += vec2(tSpd * sin(-ang), tSpd * cos(ang));

    float ampDecay = exp2(log2(abs(_frequency)) * (-_amp_mult));
    float amp   = 1.0;
    float total = 0.0;
    float idx   = 0.0;
    vec2  cur   = p;

    for (int iter = 0; iter < 32; ++iter) {
        if (idx >= _octaves) break;

        // 1. Domain warp X: bit-exact IEEE-754 float32 vectorized 4-corner value noise
        vec2 i0 = floor(cur);
        vec2 f0 = fract(cur);
        vec2 u0 = f0 * f0 * (3.0 - 2.0 * f0);
        vec2 bx0 = vec2(i0.x, i0.x + 1.0) * K.x;
        vec2 by0 = vec2(i0.y, i0.y + 1.0) * K.y;
        vec4 h0 = fract(sin(bx0.xyxy + by0.xxyy) * 4358.54541) * 2.0 - 1.0;
        float wx = mix(mix(h0.x, h0.y, u0.x), mix(h0.z, h0.w, u0.x), u0.y);

        // 2. Domain warp Y: valueNoise(cur + tSpd + 0.33)
        vec2 q1 = cur + vec2(tSpd + 0.330000013);
        vec2 i1 = floor(q1);
        vec2 f1 = fract(q1);
        vec2 u1 = f1 * f1 * (3.0 - 2.0 * f1);
        vec2 bx1 = vec2(i1.x, i1.x + 1.0) * K.x;
        vec2 by1 = vec2(i1.y, i1.y + 1.0) * K.y;
        vec4 h1 = fract(sin(bx1.xyxy + by1.xxyy) * 4358.54541) * 2.0 - 1.0;
        float wy = mix(mix(h1.x, h1.y, u1.x), mix(h1.z, h1.w, u1.x), u1.y);

        // 3. Warped sample: valueNoise(cur + vec2(wx, wy))
        vec2 q2 = cur + vec2(wx, wy);
        vec2 i2 = floor(q2);
        vec2 f2 = fract(q2);
        vec2 u2 = f2 * f2 * (3.0 - 2.0 * f2);
        vec2 bx2 = vec2(i2.x, i2.x + 1.0) * K.x;
        vec2 by2 = vec2(i2.y, i2.y + 1.0) * K.y;
        vec4 h2 = fract(sin(bx2.xyxy + by2.xxyy) * 4358.54541) * 2.0 - 1.0;
        float n  = mix(mix(h2.x, h2.y, u2.x), mix(h2.z, h2.w, u2.x), u2.y);

        total += n * amp;
        cur   *= _frequency;
        amp   *= ampDecay;
        idx   += 1.0;
    }

    float fracOct = fract(_octaves);
    if (fracOct != 0.0) {
        vec2 i3 = floor(cur);
        vec2 f3 = fract(cur);
        vec2 u3 = f3 * f3 * (3.0 - 2.0 * f3);
        vec2 bx3 = vec2(i3.x, i3.x + 1.0) * K.x;
        vec2 by3 = vec2(i3.y, i3.y + 1.0) * K.y;
        vec4 h3 = fract(sin(bx3.xyxy + by3.xxyy) * 4358.54541) * 2.0 - 1.0;
        float nf = mix(mix(h3.x, h3.y, u3.x), mix(h3.z, h3.w, u3.x), u3.y);
        total += (fracOct * nf) * amp;
    }

    vec2 uv = vs_TEXCOORD0.xy + vec2(total * _amplitude * 0.0400000028);
    if (_keep_edge == 1) {
        vec2 z = (uv - 0.5) * 1.00999999 + 0.5;
        z.x = (z.x < 0.0) ? (-z.x) : ((z.x > 1.0) ? (1.0 - fract(z.x)) : z.x);
        z.y = (z.y < 0.0) ? (-z.y) : ((z.y > 1.0) ? (1.0 - fract(z.y)) : z.y);
        uv = (z - 0.5) * 0.990099013 + 0.5;
    }
    SV_TargetUV = uv;
}
#endif
