//@fx name=fxaa abi=SAMPLE dom=D0
//@param _strength float default=1.0 range=0..2 alias=strength
//@param _edge_threshold float default=0.0833 range=0.01..0.5 alias=edge_threshold
//@param _subpix float default=0.75 range=0..1 alias=subpix
// ============================================================================
// StockCut Single-Pass GLSL ES 3.00: NVIDIA FXAA 3.11 Edge Anti-Aliasing
// Zero external textures, zero black-screen fallback, preserves alpha & gamut.
// ============================================================================

#ifdef FRAGMENT
#version 300 es
precision highp float;
precision highp int;

uniform sampler2D _SourceTex;
uniform vec2  _resolution;
uniform float _strength;
uniform float _edge_threshold;
uniform float _subpix;

in highp vec2 vs_TEXCOORD0;
layout(location = 0) out highp vec4 SV_Target0;

void main()
{
    vec2 uv = vs_TEXCOORD0.xy;
    vec2 rcpFrame = vec2(1.0) / max(_resolution.xy, vec2(1.0));
    vec4 rgbaM = texture(_SourceTex, uv);

    const vec3 lumaCoeff = vec3(0.299, 0.587, 0.114);
    float lumaM  = dot(rgbaM.rgb, lumaCoeff);
    float lumaN  = dot(texture(_SourceTex, clamp(uv + vec2( 0.0, -rcpFrame.y), 0.0, 1.0)).rgb, lumaCoeff);
    float lumaS  = dot(texture(_SourceTex, clamp(uv + vec2( 0.0,  rcpFrame.y), 0.0, 1.0)).rgb, lumaCoeff);
    float lumaW  = dot(texture(_SourceTex, clamp(uv + vec2(-rcpFrame.x,  0.0), 0.0, 1.0)).rgb, lumaCoeff);
    float lumaE  = dot(texture(_SourceTex, clamp(uv + vec2( rcpFrame.x,  0.0), 0.0, 1.0)).rgb, lumaCoeff);

    float rangeMin = min(lumaM, min(min(lumaN, lumaS), min(lumaW, lumaE)));
    float rangeMax = max(lumaM, max(max(lumaN, lumaS), max(lumaW, lumaE)));
    float range = rangeMax - rangeMin;

    float edgeMin = max(0.0312, rangeMax * max(_edge_threshold, 0.01));
    if (range < edgeMin || _strength <= 0.001) {
        SV_Target0 = rgbaM;
    } else {
        float lumaNW = dot(texture(_SourceTex, clamp(uv + vec2(-rcpFrame.x, -rcpFrame.y), 0.0, 1.0)).rgb, lumaCoeff);
        float lumaNE = dot(texture(_SourceTex, clamp(uv + vec2( rcpFrame.x, -rcpFrame.y), 0.0, 1.0)).rgb, lumaCoeff);
        float lumaSW = dot(texture(_SourceTex, clamp(uv + vec2(-rcpFrame.x,  rcpFrame.y), 0.0, 1.0)).rgb, lumaCoeff);
        float lumaSE = dot(texture(_SourceTex, clamp(uv + vec2( rcpFrame.x,  rcpFrame.y), 0.0, 1.0)).rgb, lumaCoeff);

        // Local edge tangent direction (FXAA 3.11 gradient)
        vec2 dir;
        dir.x = -((lumaNW + lumaNE) - (lumaSW + lumaSE));
        dir.y =  ((lumaNW + lumaSW) - (lumaNE + lumaSE));

        float dirReduce = max((lumaNW + lumaNE + lumaSW + lumaSE) * 0.03125, 0.0078125);
        float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
        dir = clamp(dir * rcpDirMin, vec2(-8.0), vec2(8.0)) * rcpFrame;

        // Dual inner & outer taps along edge tangent
        vec4 rgbA = 0.5 * (
            texture(_SourceTex, clamp(uv + dir * (1.0 / 3.0 - 0.5), 0.0, 1.0)) +
            texture(_SourceTex, clamp(uv + dir * (2.0 / 3.0 - 0.5), 0.0, 1.0))
        );
        vec4 rgbB = rgbA * 0.5 + 0.25 * (
            texture(_SourceTex, clamp(uv + dir * -0.5, 0.0, 1.0)) +
            texture(_SourceTex, clamp(uv + dir *  0.5, 0.0, 1.0))
        );

        float lumaB = dot(rgbB.rgb, lumaCoeff);
        vec4 aaCol = (lumaB < rangeMin || lumaB > rangeMax) ? rgbA : rgbB;

        // Subpixel aliasing blend (controlled by _subpix & _strength)
        float lumaAvg = (2.0 * (lumaN + lumaS + lumaW + lumaE) + (lumaNW + lumaNE + lumaSW + lumaSE)) / 12.0;
        float subpixA = clamp(abs(lumaAvg - lumaM) / max(range, 1e-5), 0.0, 1.0);
        float subpixB = (-2.0 * subpixA + 3.0) * subpixA * subpixA;
        float blendAmt = clamp(max(subpixB * subpixB * _subpix, 0.5) * _strength, 0.0, 1.0);

        SV_Target0 = mix(rgbaM, aaCol, blendAmt);
    }
}
#endif
