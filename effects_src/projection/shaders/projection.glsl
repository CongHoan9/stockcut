//@fx name=projection abi=COLOR projective alias=central_projection
//@param _center     vec2  default=0.5,0.5         alias=center
//@param _a          float default=500.0           alias=a
//@param _b          float default=250.0           alias=b
//@param _offset     vec2  default=0.0,0.0         alias=offset
//@param _opacity    float default=1.0             alias=opacity
//@param _silhouette float default=0.0             alias=silhouette
//@param _layer_mode float default=0.0             alias=layer_mode
//@param _color      vec4  default=1.0,1.0,1.0,1.0 alias=color
// ============================================================================
// StockCut Unified Surface Projection Effect (Central Projection — Crisp 1:1 Solid)
// Law: P' = C + ((A + B) / A) * (P - C) + offset (invisible math center C;
// solid 1:1 bitmap projection, never blurred like drop-shadow!).
// ============================================================================

#ifdef FRAGMENT
#version 300 es
precision highp float;

uniform vec2  _center;
uniform float _a;
uniform float _b;
uniform vec2  _offset;
uniform float _opacity;
uniform float _silhouette;
uniform float _layer_mode;
uniform vec4  _color;

in highp vec2 vs_TEXCOORD0;
layout(location = 0) out highp vec4 SV_Target0;

void main()
{
    vec4 col  = SV_Target0;
    float op  = clamp(_opacity, 0.0, 1.0) * clamp(_color.a, 0.0, 1.0);
    float sil = clamp(_silhouette, 0.0, 1.0);
    vec3 trueRgb = col.rgb * _color.rgb;
    vec3 silRgb  = _color.rgb * col.a;
    vec3 outRgb  = mix(trueRgb, silRgb, sil) * op;
    SV_Target0 = vec4(outRgb, col.a * op);
}
#endif
