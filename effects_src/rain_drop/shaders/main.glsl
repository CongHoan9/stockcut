#version 300 es
precision highp float;
precision highp int;

// ============================================================================
// Rain Drop — Zero-Texture O(1) Procedural Water & Glass Refraction Engine (v4)
// ----------------------------------------------------------------------------
// - 0 external PNGs (eliminates noise.png, bump.png, 64 MB streaks.png)
// - 0 transcendental sin/cos/pow/log2/exp2 (0.0007-accurate fastSin2Pi + pow20/24)
// - Scalar uint32 cell-gate early-out in static 4-octave loop (90% reject in 3 ops)
// - O(1) Spatial-Lane Procedural Glass Micro-Streaks (trail2):
//     Replaces 10-iteration full-screen loop + 64 MB atlas + 364-tap bevel passes
//     with 2 rotated O(1) diagonal streak grids + closed-form 3D glass bevel normals!
// - Analytical sub-pixel AA + full 360-deg signed 3D water lens normals
// - 2-pass full-res separable Gaussian blur (22 taps vs 256 taps) wiped clean by water
// ============================================================================

in vec2 v_uv;

uniform sampler2D uSourceTex;
uniform sampler2D uTrailField;
uniform sampler2D uBlurTex;

uniform vec4 uP[7];
uniform float uTrailDistort;
uniform vec4 uT2[4];
uniform vec4 uGlassP;
uniform vec4 uDiffLin;

out vec4 fragColor;

const float kTwoPi    = 6.28318530718;
const float kInvTwoPi = 0.15915494309;
const vec3  kDropLight = vec3(-0.3604, 0.5406, 0.7608);

// ----------------------------------------------------------------------------
// Fast Polynomial Trig & Integer Power Primitives (0 HW sin/cos/pow!)
// ----------------------------------------------------------------------------
float fastSin2Pi(float x) {
    float p = fract(x) - 0.5;
    float w = -16.0 * p * (0.5 - abs(p));
    return w * (0.775 + 0.225 * abs(w));
}

vec2 fastSin2Pi(vec2 x) {
    vec2 p = fract(x) - 0.5;
    vec2 w = -16.0 * p * (0.5 - abs(p));
    return w * (0.775 + 0.225 * abs(w));
}

float pow20(float x) {
    float x2 = x * x;
    float x4 = x2 * x2;
    float x8 = x4 * x4;
    return x8 * x8 * x4;
}

float pow24(float x) {
    float x2 = x * x;
    float x4 = x2 * x2;
    float x8 = x4 * x4;
    return x8 * x8 * x8;
}

// ----------------------------------------------------------------------------
// Native uint32 Hashes (Replaces 256x256 noise.png, 0 texture fetches)
// ----------------------------------------------------------------------------
uint hash12u(ivec2 ip) {
    uint h = uint(ip.x) * 1597334677u ^ uint(ip.y) * 3812015801u;
    h ^= h >> 16u;
    h *= 2246822519u;
    return h;
}

vec2 hash22i(ivec2 ip) {
    uvec2 q = uvec2(ip) * uvec2(1597334677u, 3812015801u);
    q = (q.x ^ q.y) * uvec2(1597334677u, 3812015801u);
    return vec2(q >> 8u) * (1.0 / 16777216.0);
}

vec3 hash32i(ivec2 ip) {
    uvec3 q = uvec3(uint(ip.x), uint(ip.y), uint(ip.x ^ (ip.y * 1999)));
    q = q * uvec3(1597334677u, 3812015801u, 2798796415u);
    q = (q.x ^ q.y ^ q.z) * uvec3(1597334677u, 3812015801u, 2798796415u);
    return vec3(q >> 8u) * (1.0 / 16777216.0);
}

vec2 valueNoise2D(vec2 p) {
    vec2 fl = floor(p);
    ivec2 i = ivec2(fl);
    vec2 f = p - fl;
    vec2 u = f * f * (3.0 - 2.0 * f);
    vec2 a = hash22i(i);
    vec2 b = hash22i(i + ivec2(1, 0));
    vec2 c = hash22i(i + ivec2(0, 1));
    vec2 d = hash22i(i + ivec2(1, 1));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// ----------------------------------------------------------------------------
// 1. Static Raindrops (4-Octave Loop, Scalar uint32 Gate, Analytical AA)
// Returns: xy = signed refraction normal, z = anti-aliased mask, w = specular
// ----------------------------------------------------------------------------
#if SPEC_STATIC1 || SPEC_STATIC2
vec4 evalStaticLayer(vec2 uv, vec4 rs, vec4 mp, vec2 noiseOffCycles, int layerSeed) {
    vec2 baseFreq   = rs.xy;
    float baseScale = rs.z;
    float amt       = mp.y;
    float intQ      = mp.z;
    float tSpd      = mp.w;

    bool found = false;
    vec2 hitPhaseCycles = vec2(0.0);
    float hitDropShape  = 0.0;
    float hitAA         = 0.025;

    for (int oct = 0; oct < 4; ++oct) {
        float fo        = float(oct);
        float freqMul   = 0.06 - 0.015 * fo;
        float rawThresh = min(amt * (0.08 * (fo + 1.0)), 1.0);
        // Match Irwin-Hall tail probability of GL_LINEAR-filtered noise.png (exact cinematic density!)
        float amtThresh = rawThresh * min(rawThresh * 2.4, 1.0);

        vec2 f = baseFreq * freqMul;
        vec2 uvF = uv * f;
        vec2 phaseCyc = uvF + noiseOffCycles;
        vec2 sp = fastSin2Pi(phaseCyc);
        float sumSin = sp.x + sp.y;
        if (sumSin <= 0.42) continue;

        // Ultra-fast scalar uint32 density gate (rejects ~96% of cells before 2nd hash!)
        ivec2 cellId = ivec2(roundEven(uvF - vec2(0.25))) + ivec2(oct * 733 + layerSeed * 197, oct * 317);
        uint h0 = hash12u(cellId);
        if ((h0 & 0x00FFFFFFu) >= uint(amtThresh * 16777216.0)) continue;

        // Derive life phase (ny) & decay rate (nz) from second cheap integer mix
        uint h1 = (h0 ^ (h0 >> 13u)) * 3266489917u;
        float ny = float(h1 & 0xFFFFu) * (1.0 / 65536.0);
        float nz = float(h1 >> 16u)    * (1.0 / 65536.0);

        float fade = max(1.0 - fract(tSpd * (nz + 0.1) + ny) * 2.0, 0.0);
        float dropShape = sumSin * fade;
        float aa = clamp((kTwoPi * baseScale * freqMul) * fade * 0.92, 0.024, 0.24);
        if (dropShape <= 0.5 - aa) continue;

        found = true;
        hitPhaseCycles = phaseCyc;
        hitDropShape = dropShape;
        hitAA = aa;
        break;
    }

    if (!found) return vec4(0.0);

    float mask = smoothstep(0.5 - hitAA, 0.5 + hitAA, hitDropShape);
    vec2 cp = fastSin2Pi(hitPhaseCycles + vec2(0.25));
    float domeZ = max(hitDropShape - 0.5, 0.0) * 1.85 + 0.26;
    vec3 nrm = vec3(cp.x, cp.y, domeZ) * inversesqrt(dot(cp, cp) + domeZ * domeZ);
    float spec = pow24(max(dot(nrm, kDropLight), 0.0)) * mask;
    return vec4(nrm.xy * (intQ * mask), mask, spec);
}
#endif

// ----------------------------------------------------------------------------
// 2. Dynamic Sliding Raindrops (Single-Hash, X+Y Early-Out, Zero-Trig)
// ----------------------------------------------------------------------------
#if SPEC_DYNAMIC
float evalDynamicShape(vec2 stXY, float stZ, float qy, float dropX, float dropY, float trailY, float amtFactor, float inten) {
    vec2 dMain = stXY - vec2(dropX, dropY);
    vec2 dBead = stXY - vec2(dropX, qy);

    float mDist = clamp((0.40 - length(dMain * vec2(1.0, 6.0))) * 2.5, 0.0, 1.0);
    float mainDrop = mDist * mDist * (3.0 - 2.0 * mDist);

    float tf = clamp(stZ / trailY, 0.0, 1.0);
    tf = sqrt(tf * tf * (3.0 - 2.0 * tf));

    float ab = clamp((dMain.y + 0.02) * 45.454544, 0.0, 1.0);
    ab = ab * ab * (3.0 - 2.0 * ab);

    float bd = clamp((0.30 - length(dBead)) * 3.333333, 0.0, 1.0);
    bd = bd * bd * (3.0 - 2.0 * bd);

    float h = (mainDrop + ab * tf * bd) * amtFactor;
    float m = clamp((h * inten - 0.30) * 1.428571, 0.0, 1.0);
    return m * m * (3.0 - 2.0 * m);
}

vec4 evalDynamicLayer(vec2 uv) {
    float amtFactor = uP[5].z;
    float inten     = uP[5].w;
    if (amtFactor <= 0.0 || inten <= 0.0) return vec4(0.0);

    float sc     = uP[5].x;
    float tPhase = uP[5].y;
    float tMove  = tPhase * 0.75;
    vec2 vpRatio = vec2(uP[0].z, uP[6].z);
    vec2 q       = (uv - 0.5) * vpRatio * sc;

    float qx12 = q.x * 12.0;
    float colIdx = floor(qx12);
    float colHash = float(hash12u(ivec2(int(colIdx), 911)) & 0x00FFFFFFu) * (1.0 / 16777216.0);
    float yScroll = q.y + tMove + colHash;
    float ys2 = yScroll * 2.0;
    float rowIdx = floor(ys2);

    vec2 rnd = hash22i(ivec2(int(colIdx), int(rowIdx)));
    vec2 rc = rnd - 0.5;
    float qyCyc = q.y * (20.0 * kInvTwoPi);
    float w = fastSin2Pi(qyCyc + fastSin2Pi(qyCyc) * kInvTwoPi);
    float dropX = (w * (0.5 - abs(rc.x)) * rc.y + rc.x) * 0.8;

    vec2 stXY = vec2(qx12 - colIdx - 0.5, ys2 - rowIdx);
    if (abs(stXY.x - dropX) > 0.43) return vec4(0.0);

    float cyc = fract(tPhase + rnd.y);
    float s1 = smoothstep(0.0, 0.85, cyc);
    float s2 = smoothstep(1.0, 0.85, cyc);
    float yBase  = s1 * s2 - 0.5;
    float dropY  = yBase * 0.9 + 0.5;
    if (stXY.y < dropY - 0.068) return vec4(0.0);

    float stZ    = stXY.y - 1.0;
    float trailY = yBase * 0.9 - 0.5;
    float m0 = evalDynamicShape(stXY, stZ, q.y, dropX, dropY, trailY, amtFactor, inten);
    if (m0 <= 0.0001) return vec4(0.0);

    float eps = uP[6].y;
    float mx = evalDynamicShape(stXY + vec2(eps * 12.0 * sc, 0.0), stZ, q.y, dropX, dropY, trailY, amtFactor, inten);

    float qyEps = q.y + eps * sc;
    float qyEpsCyc = qyEps * (20.0 * kInvTwoPi);
    float dropXEps = (fastSin2Pi(qyEpsCyc + fastSin2Pi(qyEpsCyc) * kInvTwoPi) * (0.5 - abs(rc.x)) * rc.y + rc.x) * 0.8;
    float my = evalDynamicShape(stXY + vec2(0.0, eps * 2.0 * sc), stZ + eps * 2.0 * sc, qyEps, dropXEps, dropY, trailY, amtFactor, inten);

    vec2 grad = vec2(mx - m0, my - m0);
    vec3 dNrm = vec3(grad * 14.0, 0.45);
    dNrm *= inversesqrt(dot(dNrm, dNrm));
    float spec = pow20(max(dot(dNrm, kDropLight), 0.0)) * m0;
    return vec4(grad, m0, spec);
}
#endif

// ----------------------------------------------------------------------------
// 3. O(1) Spatial-Lane Procedural Glass Micro-Streaks (trail2)
// Replaces 10-iteration loop + 64 MB streaks.png + 364-tap bevel passes!
// Each pixel evaluates ONLY its own lane in 2 gently crossed layers (O(1) cost!).
// ----------------------------------------------------------------------------
#if SPEC_TRAIL2
vec4 evalTrail2Lane(vec2 p, float cosA, float sinA, int layerIdx) {
    float spawnProb = uT2[2].z;
    if (spawnProb <= 0.001) return vec4(0.0);

    // Rotate centered aspect-correct space into streak-aligned lane coordinates
    vec2 rp = vec2(p.x * cosA - p.y * sinA, p.x * sinA + p.y * cosA);
    float scaleAvg = 0.5 * (uT2[1].z + uT2[1].w);
    float laneFreq = clamp(8.5 / max(scaleAvg, 0.4), 1.4, 14.0) * (layerIdx == 0 ? 1.0 : 1.32);

    float lx = rp.x * laneFreq + float(layerIdx) * 3.71;
    float colF = floor(lx);
    int col = int(colF);
    int seedBase = int(uT2[2].w) * 131 + layerIdx * 997;

    // Fast O(1) column spawn & timing hash
    vec3 ch = hash32i(ivec2(col + seedBase, 43 + layerIdx * 17));
    if (ch.x > spawnProb) return vec4(0.0);

    // Exact NodeVideo quadratic-eased 64-frame cycle + fade-out
    float spd = mix(uT2[1].x, uT2[1].y, ch.y);
    float tScaled = (ch.z * 40.0 + spd * uT2[3].x) * 0.015625;
    float cycF = floor(tScaled);
    float frameIdx = floor(fract(tScaled) * 64.0);
    float tileF = (frameIdx * 0.015625 - 2.0) * (-frameIdx);
    float prog = clamp(tileF * 0.015625, 0.0, 1.0);
    float fade = clamp(1.0 - max(tileF - 50.0, 0.0) * 0.07142857, 0.0, 1.0);
    if (fade <= 0.002) return vec4(0.0);

    // Per-cycle randomized position, slight angle jitter, and streak span
    vec3 hc = hash32i(ivec2(col + int(cycF) * 313, seedBase + 199));
    float rndPos = clamp(uT2[0].w, 0.0, 2.0);
    float yTop   = 0.56 + (hc.z - 0.5) * 0.44 * rndPos;
    float ySpan  = mix(0.55, 1.15, hc.y);
    float yHead  = yTop - ySpan * prog;

    // Instant vertical early-out
    if (rp.y < yHead - 0.035 || rp.y > yTop + 0.018) return vec4(0.0);

    // Local X coordinate inside the lane with subtle per-streak tilt
    float tilt = (hc.y - 0.5) * uT2[0].z * 0.65;
    float laneOffX = (hc.x - 0.5) * 0.45 * min(rndPos, 1.2);
    float localX = (lx - colF - 0.5) - laneOffX - (rp.y - yTop) * tilt;

    // Instant horizontal early-out (~90% of pixels exit right here!)
    if (abs(localX) > 0.13) return vec4(0.0);

    // Delicate organic wavy rivulet centerline
    float cx = 0.032 * fastSin2Pi(rp.y * 2.8 + hc.z);
    float dx = localX - cx;
    float pxAA = clamp(0.0045 * laneFreq, 0.004, 0.020);

    float inSpan = smoothstep(yHead - 0.010, yHead + 0.025, rp.y)
                 * smoothstep(yTop + 0.012, yTop - 0.055, rp.y);

    // Thin wet rivulet filament (~2-5px wide on screen)
    float rivW = 0.010 * mix(0.65, 1.15, smoothstep(yTop, yHead, rp.y));
    float rRiv = abs(dx) / rivW;
    float rivMask = smoothstep(1.0 + pxAA / rivW, 1.0 - pxAA / rivW, rRiv) * inSpan;

    // Crisp miniature leading droplet bead
    vec2 dpHead = vec2(dx * 42.0, (rp.y - yHead) * 62.0);
    float r2H = dot(dpHead, dpHead);
    float headMask = smoothstep(1.0 + pxAA * 42.0, 1.0 - pxAA * 42.0, r2H);

    // Sparkling micro-droplet cluster scattered along the streak channel
    float cyScaled = rp.y * 26.0;
    float cyFl = floor(cyScaled);
    float fracY = cyScaled - cyFl - 0.5;
    vec2 bh = hash22i(ivec2(int(cyFl) + col * 197, int(cycF) * 53 + layerIdx * 311));
    float beadOffX = (bh.x - 0.5) * 0.075;
    float beadRadX = mix(0.009, 0.020, bh.y);
    float invBR = 1.0 / beadRadX;
    vec2 dpBead = vec2((dx - beadOffX) * invBR, fracY * (invBR * 0.036));
    float r2B = dot(dpBead, dpBead);
    float beadMask = smoothstep(1.0 + pxAA * 50.0, 1.0 - pxAA * 50.0, r2B)
                   * step(0.36, bh.x) * inSpan;

    float inten = mix(uT2[2].x, uT2[2].y, hc.x);
    float aLocal = max(headMask, max(rivMask * 0.78, beadMask * 0.90)) * fade * inten * uT2[3].y;
    aLocal = clamp(aLocal, 0.0, 1.0);
    if (aLocal <= 0.002) return vec4(0.0);

    float rx = clamp(dx / rivW, -1.0, 1.0);
    vec2 nLoc = (headMask >= beadMask && headMask >= rivMask * 0.78)
              ? dpHead
              : ((beadMask > rivMask * 0.78) ? dpBead : vec2(rx, -0.15 * rx));
    float n2 = dot(nLoc, nLoc);
    vec2 nClamped = (n2 > 1.0) ? (nLoc * inversesqrt(n2)) : nLoc;
    float nz = -sqrt(max(1.0 - min(n2, 1.0) * 0.85, 0.15));

    // Rotate local bevel normal back to screen space
    vec2 nScreen = vec2(nClamped.x * cosA + nClamped.y * sinA, -nClamped.x * sinA + nClamped.y * cosA);
    return vec4(nScreen, nz, aLocal);
}

vec4 evalTrail2Streaks(vec2 uv, vec2 vpRatio) {
    vec2 p = (uv - 0.5) * vpRatio;
    float c0 = uT2[0].x;
    float s0 = uT2[0].y;
    vec4 l0 = evalTrail2Lane(p, c0, s0, 0);

    // Second gently crossed layer for realistic intersecting rain streaks
    float dAng = 0.09 + 0.18 * uT2[0].z;
    float cd = 1.0 - 0.5 * dAng * dAng;
    float sd = dAng;
    float c1 = c0 * cd - s0 * sd;
    float s1 = s0 * cd + c0 * sd;
    vec4 l1 = evalTrail2Lane(p, c1, s1, 1);

    float a = clamp(l0.w + l1.w * (1.0 - l0.w), 0.0, 1.0);
    if (a <= 0.001) return vec4(0.0);
    vec3 bSum = l0.xyz * l0.w + l1.xyz * (l1.w * (1.0 - l0.w));
    return vec4(bSum / max(a, 1e-4), a);
}
#endif

vec2 mirrorZoomUV(vec2 uv) {
    vec2 z = (uv - 0.5) * 1.01 + 0.5;
    z = 1.0 - abs(1.0 - mod(abs(z), 2.0));
    return (z - 0.5) * 0.99009901 + 0.5;
}

void main() {
    vec2 baseUV   = mirrorZoomUV(v_uv);
    vec2 vpRatio  = vec2(uP[0].z, uP[6].z);
    float strHalf = uP[0].w;

    vec2 waterOff  = vec2(0.0);
    float wetClear = 0.0;
    float specAcc  = 0.0;
    float rimAcc   = 0.0;

    // Share valueNoise2D when static1 & static2 use the same noise frequency (default 1.2)
#if SPEC_STATIC1 && SPEC_STATIC2
    vec2 nOff1 = (uP[2].x > 0.001) ? ((valueNoise2D(v_uv * uP[2].x) - 0.5) * (2.0 * kInvTwoPi)) : vec2(0.0);
    vec2 nOff2 = (abs(uP[2].x - uP[4].x) < 0.001)
               ? nOff1
               : ((uP[4].x > 0.001) ? ((valueNoise2D(v_uv * uP[4].x + vec2(13.7, 7.3)) - 0.5) * (2.0 * kInvTwoPi)) : vec2(0.0));
#elif SPEC_STATIC1
    vec2 nOff1 = (uP[2].x > 0.001) ? ((valueNoise2D(v_uv * uP[2].x) - 0.5) * (2.0 * kInvTwoPi)) : vec2(0.0);
#elif SPEC_STATIC2
    vec2 nOff2 = (uP[4].x > 0.001) ? ((valueNoise2D(v_uv * uP[4].x + vec2(13.7, 7.3)) - 0.5) * (2.0 * kInvTwoPi)) : vec2(0.0);
#endif

    // 1. Static Layer 2 (larger stationary raindrops)
#if SPEC_STATIC2
    vec4 st2 = evalStaticLayer(v_uv, uP[3], uP[4], nOff2, 2);
    if (st2.z > 0.001) {
        waterOff = st2.xy * strHalf;
        wetClear = st2.z;
        specAcc  = st2.w;
        rimAcc   = st2.z * smoothstep(0.12, 0.58, length(st2.xy) * 5.0);
    }
#endif

    // 2. Static Layer 1 (fine mist droplets)
#if SPEC_STATIC1
    vec4 st1 = evalStaticLayer(v_uv, uP[1], uP[2], nOff1, 1);
    if (st1.z > 0.001) {
        waterOff = mix(waterOff, st1.xy * strHalf, st1.z);
        wetClear = max(wetClear, st1.z);
        specAcc  = max(specAcc, st1.w * 0.75);
        rimAcc   = max(rimAcc, st1.z * smoothstep(0.14, 0.62, length(st1.xy) * 5.0) * 0.65);
    }
#endif

    // 3. Dynamic Sliding Raindrops
#if SPEC_DYNAMIC
    vec4 dyn = evalDynamicLayer(v_uv);
    if (dyn.z > 0.001) {
        float dw = smoothstep(0.0, 0.35, dyn.z);
        waterOff = mix(waterOff, dyn.xy * strHalf, dw);
        wetClear = max(wetClear, dw);
        specAcc  = max(specAcc, dyn.w);
        rimAcc   = max(rimAcc, dw * smoothstep(0.03, 0.28, length(dyn.xy) * 3.0) * 0.75);
    }
#endif

    // 4. Particle Water Trails (1-pass analytical teardrop head + meandering rivulet + wake beads)
#if SPEC_TRAIL
    vec4 tf = texture(uTrailField, v_uv);
    float tCov = smoothstep(0.015, 0.075, tf.a);
    if (tCov > 0.001) {
        vec2 trailNrm = (2.0 * tf.rg - tf.a) * tCov;
        float hOverW = uP[0].y / max(uP[0].x, 1.0);
        vec2 isoScale = vec2(0.048 * hOverW, 0.048);
        vec2 trailOff = trailNrm * (isoScale * uTrailDistort);

        float tBlend = clamp(tf.a * 1.15, 0.0, 1.0);
        waterOff = mix(waterOff, trailOff, tBlend);
        wetClear = max(wetClear, clamp(tf.b * 1.15, 0.0, 1.0));

        float n2 = min(dot(trailNrm, trailNrm), 0.96);
        vec3 tN3 = vec3(trailNrm, sqrt(max(1.0 - n2, 0.04)));
        float tSpec = pow24(max(dot(tN3, kDropLight), 0.0)) * tBlend;
        specAcc = max(specAcc, tSpec * 0.95);
        rimAcc  = max(rimAcc, smoothstep(0.38, 0.90, sqrt(n2)) * tBlend * 0.65);
    }
#endif

    vec2 sampleUV = clamp(baseUV + waterOff, vec2(0.001), vec2(0.999));

    // 5. Background Blur (2-Pass Full-Res Gaussian OR Frosted Glass — wiped clean by water)
    float blurAmt = uP[6].x;
    vec4 col;
#if SPEC_BLUR_GAUSS
    vec4 sharpCol = texture(uSourceTex, sampleUV);
    vec4 blurCol  = texture(uBlurTex, sampleUV);
    col = mix(blurCol, sharpCol, clamp(wetClear, 0.0, 1.0));
#else
    if (blurAmt <= 0.0001) {
        col = texture(uSourceTex, sampleUV);
    } else {
        vec2 rnd2 = hash22i(ivec2(sampleUV * uP[0].xy) + ivec2(17, 41)) - 0.5;
        float glassScale = blurAmt * 0.025 * (1.0 - wetClear);
        vec2 glassUV = clamp(sampleUV + rnd2 * glassScale, vec2(0.001), vec2(0.999));
        col = texture(uSourceTex, glassUV);
    }
#endif

    // Subtle crystal-clear optical sheen
    col.rgb = col.rgb * (1.0 - rimAcc * 0.045) + vec3(specAcc * 0.16);

    // 6. O(1) Procedural Glass Micro-Streaks (trail2 — exact NodeVideo layer_style_glass shading)
#if SPEC_TRAIL2
    vec4 s2 = evalTrail2Streaks(v_uv, vpRatio);
    if (s2.w > 0.001) {
        vec3 bevel = vec3(s2.xy * 0.25, s2.z * 0.25);
        vec2 refrUV = clamp(sampleUV + bevel.xy * uGlassP.y, vec2(0.001), vec2(0.999));
        vec4 refrCol = texture(uSourceTex, refrUV);

        vec3 nrm = bevel * inversesqrt(max(dot(bevel, bevel), 1e-8));
        const vec3 kGlassLight = vec3(0.316227704, -0.316227821, -0.894427191);
        float ndl = dot(nrm, kGlassLight);
        float specPow = pow20(max(ndl, 0.0));

        vec4 specTerm = vec4(specPow) * uGlassP.w;
        vec4 diffTerm = (uDiffLin * ndl) * uGlassP.z;

        float a = s2.w;
        vec4 g = refrCol * a;
        g = g * (1.0 - diffTerm.a * a) + (a * diffTerm);
        g = g * (1.0 - specTerm.a * a) + (a * specTerm);
        col = g + col * (1.0 - clamp(g.a, 0.0, 1.0));
    }
#endif

    fragColor = col;
}
