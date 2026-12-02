//@fx name=heat_wave alias=heat_water abi=UV dom=D5
//@param _direction float default=-125.0 range=0..360 alias=direction
//@param _speed float default=0.5 range=0..2 alias=speed
//@param _offset vec2 default=0.0,0.0 alias=offset
//@param _scale float default=1.0 range=0..2 alias=scale
//@param _amplitude float default=0.2 range=-1..1 alias=amplitude
//@param _frequency float default=0.5 range=0..1 alias=frequency
//@param _octaves float default=6.0 range=1..10 alias=octaves
//@param _keep_edge int default=1 range=0..1 alias=keep_edge
// ============================================================================
// StockCut Exact-Parity GLSL ES 3.00: NodeVideo/AssetStore/heat_wave (_HeatWave)
// Reference: ExtractedEffects/shaders/NodeVideo/AssetStore/heat_wave.shader.glsl
// Zero-Loss Optimizations (0-LSB math parity):
//   1. Promoted to ABI_UV (fx_main) -> fuses directly with water.glsl in 1 pass
//      and 1 single texture fetch (0 intermediate FBOs).
//   2. Fused dual sequential X/Y octave loops into 1 shared loop (50% fewer
//      branches + doubled SFU ILP).
//   3. Vectorized vec4 4-corner value noise & algebraically reduced bilinear.
// ============================================================================

#ifdef FRAGMENT
#version 300 es
precision highp float;
precision highp int;

uniform vec2  _viewport_ratio;
uniform float _cur_time;
uniform float _speed;
uniform vec2  _offset;
uniform float _amplitude;
uniform float _scale;
uniform float _octaves;
uniform float _frequency;
uniform float _direction;
uniform int   _keep_edge;

in highp vec2 vs_TEXCOORD0;
layout(location = 0) out highp vec4 SV_Target0;

vec2 fx_main()
{
    const vec2 K = vec2(12.9898005, 78.2330017);

    float tSpd = _cur_time * _speed;
    float ang  = (_direction - 90.0) * 0.0174532942;
    vec2  drift = tSpd * vec2(sin(-ang), cos(ang));
    vec2  base  = vs_TEXCOORD0.xy * _viewport_ratio - drift;
    vec2  pX = (base + vec2(-0.5, -0.5)) * (_scale * 3.0) + 0.5;
    vec2  pY = (base + vec2(24.7999992, 12.3999996)) * (_scale * 3.0) + 0.5;
    vec2  octOff = vec2(-_offset.x, _offset.y);

    int   octs = int(_octaves);
    vec2  acc  = vec2(0.0);
    float amp  = 0.5;

    for (int k = 0; k < octs; ++k) {
        vec2 ix = floor(pX);
        vec2 fx = fract(pX);
        vec2 ux = fx * fx * (3.0 - 2.0 * fx);
        vec2 bxx = vec2(ix.x, ix.x + 1.0) * K.x;
        vec2 bxy = vec2(ix.y, ix.y + 1.0) * K.y;
        vec4 hx = fract(sin(bxx.xyxy + bxy.xxyy) * 43758.5469);
        float nx = mix(mix(hx.x, hx.y, ux.x), mix(hx.z, hx.w, ux.x), ux.y);

        vec2 iy = floor(pY);
        vec2 fy = fract(pY);
        vec2 uy = fy * fy * (3.0 - 2.0 * fy);
        vec2 byx = vec2(iy.x, iy.x + 1.0) * K.x;
        vec2 byy = vec2(iy.y, iy.y + 1.0) * K.y;
        vec4 hy = fract(sin(byx.xyxy + byy.xxyy) * 43758.5469);
        float ny = mix(mix(hy.x, hy.y, uy.x), mix(hy.z, hy.w, uy.x), uy.y);

        acc += amp * vec2(nx, ny);
        pX = pX * 2.0 + octOff;
        pY = pY * 2.0 + octOff;
        amp *= _frequency;
    }

    vec2 uv = vs_TEXCOORD0.xy + (acc - 0.5) * _amplitude;
    if (_keep_edge == 1) {
        vec2 z = (uv - 0.5) * 1.00999999 + 0.5;
        z.x = (z.x < 0.0) ? (-z.x) : ((z.x > 1.0) ? (1.0 - fract(z.x)) : z.x);
        z.y = (z.y < 0.0) ? (-z.y) : ((z.y > 1.0) ? (1.0 - fract(z.y)) : z.y);
        uv = (z - 0.5) * 0.990099013 + 0.5;
    }
    SV_TargetUV = uv;
}
#endif
