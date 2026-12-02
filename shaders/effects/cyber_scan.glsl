//@fx name=cyber_scan alias=cyber-scan abi=SAMPLE dom=D2,D3
//@param _speed float default=1.0 range=0..5 alias=speed
//@param _intensity float default=0.8 range=0..2 alias=intensity
//@param _line_width float default=0.10 range=0.01..0.5 alias=line_width
//@param _color vec4 default=0.1,0.92,1.0,1.0 alias=color
//@param _scanlines float default=0.25 range=0..1 alias=scanlines
// ============================================================================
// StockCut Single-Pass GLSL ES 3.00: Cyber Scan Holographic Wave & Scanline
// Self-contained single-pass effect: sweeping neon scan beam, local horizontal
// holographic wave warp, chromatic RGB edge split, and crisp CRT scanlines.
// ============================================================================

#ifdef FRAGMENT
#version 300 es
precision highp float;
precision highp int;

uniform sampler2D _SourceTex;
uniform vec2  _resolution;
uniform float _cur_time;
uniform float _speed;
uniform float _intensity;
uniform float _line_width;
uniform vec4  _color;
uniform float _scanlines;

in highp vec2 vs_TEXCOORD0;
layout(location = 0) out highp vec4 SV_Target0;

void main()
{
    vec2 uv = vs_TEXCOORD0.xy;
    float inten = max(_intensity, 0.0);
    float bandW = max(_line_width, 0.015);
    float spd = max(_speed, 0.05);

    // Dual periodic sweeping scan beam (wraps smoothly 0 -> 1 with slight overshoot)
    float phase = fract(_cur_time * 0.42 * spd + 0.18);
    float scanY = phase * 1.24 - 0.12;
    float dy = uv.y - scanY;
    float absDy = abs(dy);

    // Core beam envelope + trailing holographic wake
    float beamCore = exp(-(dy * dy) / max(bandW * bandW * 0.18, 1e-5));
    float beamHalo = smoothstep(bandW * 2.2, 0.0, absDy);
    float wake = (dy > 0.0 && dy < bandW * 3.5) ? (1.0 - dy / (bandW * 3.5)) * 0.45 : 0.0;
    float scanMask = clamp(beamCore + beamHalo * 0.55 + wake, 0.0, 1.0);

    // Local holographic ripple & micro-glitch displacement inside the scan band
    float rowHash = fract(sin(floor(uv.y * 140.0 + _cur_time * 9.0 * spd) * 127.1) * 43758.5453);
    float glitchJitter = (rowHash - 0.5) * 0.022 * step(0.72, rowHash) * beamHalo;
    float waveDisp = sin(dy * 55.0 - _cur_time * 14.0 * spd) * 0.012 * beamHalo + glitchJitter;
    vec2 warpUv = clamp(vec2(uv.x + waveDisp * inten, uv.y), vec2(0.0), vec2(1.0));

    // Chromatic RGB split concentrated around the sweeping beam
    float chromaOff = (0.0025 + 0.014 * scanMask) * inten;
    vec4 cR = texture(_SourceTex, clamp(warpUv + vec2( chromaOff, 0.0), vec2(0.0), vec2(1.0)));
    vec4 cG = texture(_SourceTex, warpUv);
    vec4 cB = texture(_SourceTex, clamp(warpUv + vec2(-chromaOff, 0.0), vec2(0.0), vec2(1.0)));
    vec3 col = vec3(cR.r, cG.g, cB.b);

    // Edge-folding shadow + glowing holographic beam accent
    float foldShade = 1.0 - 0.18 * sin(clamp(dy / bandW, -1.0, 1.0) * 3.14159265) * beamHalo * min(inten, 1.5);
    col *= foldShade;

    // Fine CRT horizontal scanlines & vertical cyber grid highlight inside wake
    float scanWave = 0.5 + 0.5 * sin(uv.y * max(_resolution.y, 180.0) * 1.04719755);
    float scanDark = mix(1.0, 1.0 - clamp(_scanlines, 0.0, 0.85) * 0.45 * (1.0 - scanWave), clamp(inten, 0.0, 1.0));
    col *= scanDark;

    float gridX = smoothstep(0.92, 1.0, abs(sin(uv.x * 38.0)));
    float gridY = smoothstep(0.92, 1.0, abs(sin(uv.y * 22.0)));
    float holoGrid = max(gridX, gridY) * beamHalo * 0.35;

    // Crisp leading laser edge + soft neon tint
    float laserEdge = exp(-(dy * dy) / max(bandW * bandW * 0.012, 1e-6));
    vec3 glowTint = _color.rgb * (beamCore * 0.55 + laserEdge * 0.75 + holoGrid) * inten;
    col = clamp(col + glowTint * max(cG.a, 0.25), vec3(0.0), vec3(1.0));

    SV_Target0 = vec4(col, cG.a);
}
#endif
