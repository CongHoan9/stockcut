#version 300 es
precision highp float;
precision highp int;
in vec2 v_uv;
uniform sampler2D uSourceTex;
uniform sampler2D uNoiseTex;
uniform sampler2D uTrailTex;
uniform sampler2D uTrailMaskTex;
uniform vec4 uP[7];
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
    vec2 sampleUV = mirrorZoomUV(v_uv);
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
        sceneCol = accum * 0.00390625;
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
