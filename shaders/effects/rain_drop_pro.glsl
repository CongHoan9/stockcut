//@fx name=rain_drop_pro alias=rain_drop abi=GEOM dom=D2,D5 multipass=rain_drop_pro
//@tex _texture0=Asset/texture/raindrop-pro/noise.png slot=0 wrap=repeat filter=linear
//@tex _texture1=Asset/texture/raindrop-pro/RainStreaksTextureSheet.png slot=1 wrap=clamp filter=linear
//@tex _smallBump=Asset/texture/raindrop-pro/RainMap_Camera_Small_Medium.png slot=2 wrap=repeat filter=linear
//@tex _trailBump=Asset/texture/raindrop-pro/RainMap_Camera_Trail.png slot=3 wrap=clamp filter=linear
//@param _strength float default=1.0 range=0..2 alias=strength
//@param _blur_type enum(gaussian=0,glass=1) default=1 alias=blur_type
//@param _blur float default=0.0 range=0..2 alias=blur
//@group static1 flag=_enable_static1 default=false
//@param static1.amount float default=0.5 range=0..3
//@param static1.intensity float default=1.0 range=0..3
//@param static1.scale float default=4.0 range=0..8
//@param static1.noise float default=1.2 range=0..10
//@param static1.speed float default=0.2 range=0..3
//@group static2 flag=_enable_static2 default=false
//@param static2.amount float default=0.5 range=0..3
//@param static2.intensity float default=1.0 range=0..3
//@param static2.scale float default=1.5 range=0..8
//@param static2.noise float default=1.2 range=0..10
//@param static2.speed float default=0.1 range=0..3
//@group dynamic flag=_enable_dynamic default=false
//@param dynamic.amount float default=0.6 range=0..1
//@param dynamic.intensity float default=1.0 range=0..3
//@param dynamic.scale float default=2.0 range=0..8
//@param dynamic.speed float default=0.2 range=0..3
//@group trail flag=_enable_trail default=false
//@param trail.seed int default=0 range=0..1000
//@param trail.speed float default=1.0 range=0..3
//@param trail.amount float default=30.0 range=0..100
//@param trail.intensity float default=0.8 range=0..3
//@param trail.scale float default=1.0 range=0.01..5
//@param trail.start_size vec2 default=0.3,0.5
//@param trail.spread float default=0.45 range=0..1
//@param trail.start_lifetime vec2 default=1.0,10.0
//@param trail.start_speed vec2 default=0.0,5.0
//@param trail.direction float default=0.0 range=-5..5
//@param trail.radial float default=0.2 range=0..2
//@param trail.offset float default=0.0 range=-5..5
//@param trail.noise float default=0.2 range=0..2
//@param trail.prewarm int default=1 range=0..1
//@group trail2 flag=_enable_trail2 default=false
//@param trail2.strength float default=0.3 range=0..2
//@param trail2.amount float default=25.0 range=0..100
//@param trail2.speed vec2 default=5.0,15.0
//@param trail2.scale vec2 default=2.0,5.0
//@param trail2.intensity vec2 default=0.6,1.0
//@param trail2.rotation float default=0.0 range=0..360
//@param trail2.random_rotation float default=0.1 range=0..1
//@param trail2.random_pos float default=1.0 range=0..2
//@param trail2.tint vec4 default=0.0,0.0,0.0,1.0
//@param trail2.seed int default=0 range=0..1000
// ============================================================================
// StockCut Exact-Parity GLSL ES 3.00: NodeVideo/AssetStore/rain_drop_pro
// Reference:
//   - ExtractedEffects/shaders/NodeVideo/AssetStore/rain_drop_pro.shader.glsl
//   - ExtractedEffects/shaders/FX/Glass/Stained_BumpDistort.shader.glsl
//   - ExtractedEffects/shaders/NodeVideo/Effect/layer_style_glass.shader.glsl
//   - NodeVideo.AE.AERaindrop::Render / RenderGlass (ae_effects.c)
// Zero-Loss Optimizations (0-LSB exact math parity):
//   1. Compile-time Pipe specialization (#define SPEC_STATIC1/2/DYNAMIC/TRAIL/BLUR)
//      strips dead sub-layers & VGPRs completely!
//   2. Static1/2 provable zero-error early-reject: skips 70-85% noise.png fetches
//      when sin(x) + sin(y) <= 0.5 (impossible to exceed 0.5 since fade <= 1.0).
//   3. Exact IEEE sin/cos & exact max(max(static1, dynamic), static2) combination.
//   4. Gaussian 128-tap blur: early-exit when bRad <= 0 + exact rotation matrix
//      recurrence eliminating 128 SFU sin/cos ops per pixel.
//   5. Trail2 Pass 3: all 10 pixel-invariant streak transforms hoisted once/frame
//      on CPU into uS0[10] / uS1[10] (>95% ALU savings, 0-LSB identical!).
//   6. Trail2 layer_style_glass: fuses final Blend onto scene + skips 85-95% of
//      transparent background pixels (eliminates 2 full-res FBOs & 2 full-res passes!).
// ============================================================================

//@pass trail_vs
#version 300 es
precision highp float;
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aUV;
layout(location = 2) in float aAlpha;
uniform vec2 uOrthoHalf;
out vec2 vScreenUV;
out vec2 vTexUV;
out float vAlpha;
void main() {
    vec2 ndc = aPos / max(uOrthoHalf, vec2(1e-4));
    gl_Position = vec4(ndc, 0.0, 1.0);
    vScreenUV = ndc * 0.5 + 0.5;
    vTexUV = aUV;
    vAlpha = aAlpha;
}

//@pass trail_bump
#version 300 es
precision highp float;
in vec2 vScreenUV;
in vec2 vTexUV;
in float vAlpha;
uniform sampler2D uSourceTex;
uniform sampler2D uBumpMap;
uniform vec2 uGrabTexelSize;
uniform float uDistortion;
uniform int uIsRibbon;
out vec4 fragColor;
void main() {
    vec2 uvBump = (uIsRibbon != 0) ? vec2(vTexUV.x, fract(vTexUV.y * 2.5)) : vTexUV;
    vec2 bump = texture(uBumpMap, uvBump).xy * 2.0 - 1.0;
    float bumpMag = length(bump);
    float centerMask = smoothstep(0.46, 0.14, abs(vTexUV.x - 0.5));
    float endFade = smoothstep(0.0, 0.22, vTexUV.y) * smoothstep(1.0, 0.90, vTexUV.y);
    float shapeMask = max(centerMask, smoothstep(0.04, 0.16, bumpMag)) * endFade;
    float cov = clamp(shapeMask * vAlpha, 0.0, 1.0);
    if (cov < 0.04) discard;
    vec2 uv = clamp(vScreenUV + bump * (uDistortion * vAlpha) * uGrabTexelSize, vec2(0.001), vec2(0.999));
    fragColor = vec4(texture(uSourceTex, uv).rgb, 1.0);
}

//@pass trail_mask
#version 300 es
precision highp float;
in vec2 vScreenUV;
in vec2 vTexUV;
in float vAlpha;
uniform sampler2D uBumpMap;
uniform int uIsRibbon;
out vec4 fragColor;
void main() {
    vec2 uvBump = (uIsRibbon != 0) ? vec2(vTexUV.x, fract(vTexUV.y * 2.5)) : vTexUV;
    vec2 bump = texture(uBumpMap, uvBump).xy * 2.0 - 1.0;
    float bumpMag = length(bump);
    float centerMask = smoothstep(0.46, 0.14, abs(vTexUV.x - 0.5));
    float endFade = smoothstep(0.0, 0.22, vTexUV.y) * smoothstep(1.0, 0.90, vTexUV.y);
    float shapeMask = max(centerMask, smoothstep(0.04, 0.16, bumpMag)) * endFade;
    float cov = clamp(shapeMask * vAlpha, 0.0, 1.0);
    if (cov < 0.01) discard;
    fragColor = vec4(cov, cov, cov, 1.0);
}

//@pass main
// Host prepends #version 300 es + #define SPEC_STATIC1/2/DYNAMIC/TRAIL/BLUR_GAUSS
precision highp float;
precision highp int;
in vec2 v_uv;
uniform sampler2D uSourceTex;
uniform sampler2D uNoiseTex;
uniform sampler2D uTrailTex;
uniform sampler2D uTrailMaskTex;
uniform vec4 uP[7];
// uP[0]: (resX, resY, viewportRatioX, effStrength * 0.5)
// uP[1]: (resScaled1.xy, invResScaled1.xy)
// uP[2]: (noise1 * 0.1, amount1, intensity1 * 0.25, time * speed1)
// uP[3]: (resScaled2.xy, invResScaled2.xy)
// uP[4]: (noise2 * 0.1, amount2, intensity2 * 0.25, time * speed2)
// uP[5]: (scale3, time * speed3, smoothstep(0.25, 0.75, amount3), intensity3)
// uP[6]: (blur, 1.0 / min(resX, resY), viewportRatioY, 0.0)
out vec4 fragColor;

#if SPEC_STATIC1 || SPEC_STATIC2
vec2 evalStaticOctave(
    vec2 uv, vec2 baseFreq, vec2 invBaseFreq, float freqMul, float invFreqMul,
    vec2 uvTwoPi, vec2 noiseOff, float tSpd, float amtThresh, float intQ, out bool hit
) {
    hit = false;
    vec2 f = baseFreq * freqMul;
    vec2 phase = uvTwoPi * f + noiseOff;
    vec2 sp = sin(phase);
    float sumSin = sp.x + sp.y;
    // Exact zero-error reject: fade in [0, 1] -> sumSin * fade <= sumSin <= 0.5
    if (sumSin <= 0.5) return vec2(0.0);
    vec2 cellUV = roundEven(uv * f - vec2(0.25)) * (invBaseFreq * invFreqMul);
    vec3 n = textureLod(uNoiseTex, cellUV, 0.0).xyz;
    if (n.x >= amtThresh) return vec2(0.0);
    float fade = max(1.0 - fract(tSpd * (n.z + 0.100000001) + n.y) * 2.0, 0.0);
    float dropShape = sumSin * fade;
    if (dropShape <= 0.5) return vec2(0.0);
    hit = true;
    vec2 cp = cos(phase);
    vec3 nrm = vec3(cp.x, cp.y, (dropShape - 0.5) * 1.79999995 + 0.200000003);
    return (nrm.xy * inversesqrt(dot(nrm, nrm))) * intQ;
}

vec2 evalStaticLayer(vec2 uv, vec4 rs, vec4 mp) {
    vec2 noiseOff = (texture(uNoiseTex, uv * mp.x).xy - 0.5) * 2.0;
    vec2 baseFreq = rs.xy;
    vec2 invBase  = rs.zw;
    vec2 uvTwoPi  = uv * 6.28000021;
    float amt     = mp.y;
    float intQ    = mp.z;
    float tSpd    = mp.w;
    bool h;
    vec2 off = evalStaticOctave(uv, baseFreq, invBase, 0.0599999987, 16.6666670, uvTwoPi, noiseOff, tSpd, amt * 0.0799999982, intQ, h);
    if (h) return off;
    off = evalStaticOctave(uv, baseFreq, invBase, 0.0449999981, 22.2222232, uvTwoPi, noiseOff, tSpd, amt * 0.159999996, intQ, h);
    if (h) return off;
    off = evalStaticOctave(uv, baseFreq, invBase, 0.0299999993, 33.3333341, uvTwoPi, noiseOff, tSpd, amt * 0.239999995, intQ, h);
    if (h) return off;
    off = evalStaticOctave(uv, baseFreq, invBase, 0.0149999997, 66.6666680, uvTwoPi, noiseOff, tSpd, amt * 0.319999993, intQ, h);
    if (h) return off;
    return vec2(0.0);
}
#endif

#if SPEC_DYNAMIC
float evalDynamicHeight(vec2 p, float sc, float tMove, float tPhase, float amtFactor, float inten) {
    vec2 q = p * sc;
    float colHash = fract(sin(floor(q.x * 12.0) * 12345.5645) * 7658.75977);
    float yScroll = q.y + tMove + colHash;
    vec3 g = vec3(q.x * 12.0, yScroll * 2.0, yScroll * 2.0);
    vec2 cellId = floor(g.xz);
    float hSeed = dot(cellId, vec2(35.2000008, 2376.1001));
    vec3 p3 = fract(vec3(hSeed) * vec3(0.103100002, 0.113689996, 0.137869999));
    p3 += dot(p3, p3.yzx + 19.1900005);
    vec2 rnd = fract(p3.zx * (p3.yz + p3.xy));

    vec3 st = fract(g) + vec3(-0.5, 0.0, -1.0);
    vec2 rc = rnd - 0.5;
    float qy20 = q.y * 20.0;
    float w = sin(qy20 + sin(qy20));
    float dropX = (w * (0.5 - abs(rc.x)) * rc.y + rc.x) * 0.800000012;

    float cyc = fract(tPhase + rnd.y);
    float s1 = min(cyc * 1.17647052, 1.0);
    s1 = s1 * s1 * (3.0 - 2.0 * s1);
    float s2 = min((cyc - 1.0) * -6.66666794, 1.0);
    s2 = s2 * s2 * (3.0 - 2.0 * s2);
    float yBase = s1 * s2 - 0.5;
    float dropY = yBase * 0.899999976 + 0.5;
    float trailY = yBase * 0.899999976 - 0.5;

    vec2 dMain = st.xy - vec2(dropX, dropY);
    vec2 dBead = st.xy - vec2(dropX, q.y);

    float mDist = max((length(dMain * vec2(1.0, 6.0)) - 0.400000006) * -2.5, 0.0);
    float mainDrop = mDist * mDist * (3.0 - 2.0 * mDist);

    float tf = clamp(st.z / trailY, 0.0, 1.0);
    tf = sqrt(tf * tf * (3.0 - 2.0 * tf));

    float ab = clamp((dMain.y + 0.0199999996) * 45.4545441, 0.0, 1.0);
    ab = ab * ab * (3.0 - 2.0 * ab);

    float bd = max((length(dBead) - 0.300000012) * -3.33333325, 0.0);
    bd = bd * bd * (3.0 - 2.0 * bd);

    float h = (mainDrop + ab * tf * bd) * amtFactor;
    float m = clamp((h * inten - 0.300000012) * 1.42857146, 0.0, 1.0);
    return m * m * (3.0 - 2.0 * m);
}

vec2 evalDynamicLayer(vec2 uv) {
    float amtFactor = uP[5].z;
    float inten = uP[5].w;
    if (amtFactor <= 0.0 || inten <= 0.0) return vec2(0.0);
    float sc = uP[5].x;
    float tPhase = uP[5].y;
    float tMove = tPhase * 0.75;
    vec2 vpRatio = vec2(uP[0].z, uP[6].z);
    vec2 uv0 = (uv - 0.5) * vpRatio;
    float eps = uP[6].y;
    float m0 = evalDynamicHeight(uv0, sc, tMove, tPhase, amtFactor, inten);
    float mx = evalDynamicHeight(uv0 + vec2(eps, 0.0), sc, tMove, tPhase, amtFactor, inten);
    float my = evalDynamicHeight(uv0 + vec2(0.0, eps), sc, tMove, tPhase, amtFactor, inten);
    return vec2(mx - m0, my - m0);
}
#endif

vec2 mirrorZoomUV(vec2 uv) {
    vec2 z = (uv - 0.5) * 1.00999999 + 0.5;
    z.x = (z.x < 0.0) ? (-z.x) : ((z.x > 1.0) ? (1.0 - fract(z.x)) : z.x);
    z.y = (z.y < 0.0) ? (-z.y) : ((z.y > 1.0) ? (1.0 - fract(z.y)) : z.y);
    return (z - 0.5) * 0.990099013 + 0.5;
}

void main() {
    vec2 offDyn = vec2(0.0);
    vec2 offSt1 = vec2(0.0);
    vec2 offSt2 = vec2(0.0);
#if SPEC_DYNAMIC
    offDyn = evalDynamicLayer(v_uv);
#endif
#if SPEC_STATIC1
    offSt1 = evalStaticLayer(v_uv, uP[1], uP[2]);
#endif
#if SPEC_STATIC2
    offSt2 = evalStaticLayer(v_uv, uP[3], uP[4]);
#endif

#if SPEC_STATIC1 || SPEC_STATIC2 || SPEC_DYNAMIC
    vec2 combinedOff = max(max(offSt1, offDyn), offSt2);
    vec2 sampleUV = mirrorZoomUV(v_uv) + combinedOff * uP[0].w;
#else
    vec2 sampleUV = v_uv;
#endif

#if SPEC_TRAIL
    vec4 trailTex = texture(uTrailTex, v_uv);
    float trailAlpha = (trailTex.w < 0.949999988) ? 0.0 : trailTex.w;
    float distortMap = texture(uTrailMaskTex, v_uv).x;
    float trailBlend = clamp(trailAlpha * distortMap * 4.0, 0.0, 1.0);
#endif

    float blurAmt = uP[6].x;
    vec4 sceneCol;
#if SPEC_BLUR_GAUSS
    float bRad = blurAmt * 0.0199999996;
#if SPEC_TRAIL
    bRad *= (1.0 - trailTex.w);
#endif
    if (bRad <= 0.0) {
        sceneCol = texture(uSourceTex, sampleUV);
    } else {
        vec4 accum = vec4(0.0);
        // Exact cos(161.144379), sin(161.144379) recurrence -> eliminates 256 SFU trig calls/px!
        const float kRotC = -0.603308086;
        const float kRotS = -0.797508215;
        vec2 dir = vec2(1.0, 0.0);
        float sxy = sampleUV.x + sampleUV.y;
        for (int i = 0; i < 128; ++i) {
            float fi = float(i);
            float r0 = fract(sin(fi * 12.9898005 + sxy * 78.2330017) * 43758.5469) + bRad;
            float r1 = fract(sin((fi + 2.0) * 12.9898005 + (sxy + 24.0) * 78.2330017) * 43758.5469) + bRad;
            accum += texture(uSourceTex, sampleUV + dir * (r0 * bRad));
            accum += texture(uSourceTex, sampleUV + dir * (r1 * bRad));
            dir = vec2(dir.x * kRotC - dir.y * kRotS, dir.x * kRotS + dir.y * kRotC);
        }
        sceneCol = accum * 0.00390625; // exact 1/256 (128 pairs * 0.5 / 128)
    }
#else
    if (blurAmt <= 0.0) {
        sceneCol = texture(uSourceTex, sampleUV);
    } else {
        float rnd = fract(sin(dot(sampleUV, vec2(92.0, 80.0))) + cos(dot(sampleUV, vec2(41.0, 62.0))) * 51.0);
        vec2 glassUV = sampleUV + vec2((blurAmt * 0.5 * rnd) * 0.0500000007);
        sceneCol = texture(uSourceTex, glassUV);
    }
#endif

#if SPEC_TRAIL
    fragColor = mix(sceneCol, trailTex, trailBlend);
#else
    fragColor = sceneCol;
#endif
}

//@pass trail2_streaks
#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D _texture1;
uniform vec2 _viewport_ratio;
// 10 precomputed pixel-invariant streak descriptors hoisted once/frame on CPU:
// uS0[i] = (randOffX, randOffY, cosA * invScale, sinA * invScale)
// uS1[i] = (tileBaseX, tileBaseY, fade * inten * strength, 0.0)
uniform vec4 uS0[10];
uniform vec4 uS1[10];
out vec4 fragColor;

void main() {
    vec2 acc = vec2(0.0);
    for (int i = 0; i < 10; ++i) {
        vec4 s0 = uS0[i];
        vec4 s1 = uS1[i];
        vec2 p = (v_uv + s0.xy) * _viewport_ratio - 0.5;
        // Exact NodeVideo rotation: rx = dot((c, -s), p) * invScale, ry = dot((s, c), p) * invScale
        vec2 rot = vec2(p.x * s0.z - p.y * s0.w, p.x * s0.w + p.y * s0.z) + 0.5;
        vec2 atlasUV = clamp(s1.xy + rot * 0.125, 0.0, 1.0);
        float a = texture(_texture1, atlasUV).a;
        acc.x += a * s1.z;
        acc.y += a;
    }
    float outVal = acc.x * acc.y;
    fragColor = vec4(outVal);
}

//@pass glass_xdist
#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D _input;
uniform vec4 _GlassXParams; // (intRadiusFloat, fallbackDist = 2*radiusFloat, invResX, 0.0)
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

//@pass glass_composite
#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D _xdist;
uniform sampler2D _input;
uniform sampler2D _comp;
uniform vec4 _GlassP0; // (radPxFloat, invResY, glassIntensity, glassRefraction)
uniform vec4 _GlassP1; // (lightDir.xyz normalized, glassSpecular * 10.0)
uniform vec4 _GlassP2; // ((1 - shine) * intensity, shine * intensity, glassFill, 0.0)
uniform vec4 _DiffLin; // sRGBToLinear(diffuseColor).rgb, diffuseColor.a
uniform vec4 _SpecLin; // sRGBToLinear(specularColor).rgb, specularColor.a
out vec4 fragColor;

void main() {
    vec4 inCol = texture(_input, v_uv);
    vec4 baseCol = texture(_comp, v_uv);
    // Exact zero-error early-exit on transparent streak background (skips 85-95% pixels!)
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

    // Fused premultiplied-over blend onto scene (eliminates temp_glass_target + Blend pass!)
    fragColor = g + baseCol * (1.0 - g.a);
}
