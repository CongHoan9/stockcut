#version 300 es
precision highp float;

// Procedural 3D Water Droplet Head + Meandering Capillary Rivulet + Wake Micro-Beads
// Replaces bump.png & RainMap_Camera_Small_Medium with exact analytical normals in 1 pass.
//
// Output (premultiplied via GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA):
//   rg : 0.5 + 0.5 * screenNormal.xy  (exact zero-bias recovery: 2.0 * rg - a)
//   b  : wetClearMask (wipes condensation blur clean along the droplet & trail)
//   a  : anti-aliased liquid coverage

in vec2 vTexUV;
in float vAlpha;

out vec4 fragColor;

float hash11u(uint x) {
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    return float(x & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

void main() {
    // Evaluate screen-space basis of the curved ribbon BEFORE any non-uniform discard
    vec2 dUdS = vec2(dFdx(vTexUV.x), dFdy(vTexUV.x));
    vec2 dVdS = vec2(dFdx(vTexUV.y), dFdy(vTexUV.y));
    float lenU = max(length(dUdS), 1e-5);
    float lenV = max(length(dVdS), 1e-5);
    vec2 rightDir = dUdS / lenU;
    vec2 fwdDir   = dVdS / lenV;

    float aspect = clamp(lenU / lenV, 0.45, 36.0);
    float u = vTexUV.x - 0.5;
    float s = (1.0 - vTexUV.y) * aspect;
    float aa = clamp(lenU * 1.35, 0.015, 0.14);

    // 1. Plump Teardrop Leading Head (matches NodeVideo StretchedBillboard + Small_Medium drop)
    float headLen = 0.40;
    float sHead = (s - headLen) / headLen;
    float headHalfW = 0.28 * clamp(1.0 - 0.22 * sHead, 0.72, 1.12);
    vec2 hp = vec2(u / headHalfW, sHead);
    float r2Head = dot(hp, hp);
    float headMask = smoothstep(1.0 + aa * 2.6, 1.0 - aa * 2.6, r2Head);
    float headH = sqrt(max(1.0 - r2Head, 0.0));
    vec2 headN = hp * inversesqrt(max(r2Head + 0.14, 0.14));

    // 2. Continuous Meandering Wet Rivulet Trail behind Head
    float tailFade = smoothstep(0.0, 0.22, vTexUV.y);
    float trailEnter = smoothstep(0.18, 0.46, s);
    float capWave = sin(s * 4.8);
    float trailHalfW = 0.175 * (1.0 + 0.16 * capWave) * mix(0.55, 1.0, smoothstep(0.0, 0.60, vTexUV.y));
    float tx = u / max(trailHalfW, 0.04);
    float r2Trail = tx * tx;
    float trailMask = smoothstep(1.0 + aa * 4.0, 1.0 - aa * 4.0, r2Trail) * trailEnter * tailFade;
    float trailH = sqrt(max(1.0 - r2Trail, 0.0)) * 0.62 * trailEnter * tailFade;
    float trailEdgeFade = smoothstep(1.0, 0.18, r2Trail);
    vec2 trailN = vec2(tx, 0.06 * cos(s * 4.8)) * inversesqrt(max(r2Trail + 0.26, 0.26)) * trailEdgeFade;

    // 3. Plateau-Rayleigh Micro-Beadlets clinging along the Wet Wake
    float beadCoord = s * 0.85;
    uint beadIdx = uint(max(floor(beadCoord), 0.0));
    float beadF = fract(beadCoord) - 0.5;
    float h0 = hash11u(beadIdx * 747796405u + 2891336453u);
    float h1 = hash11u(beadIdx * 277803737u + 1013904223u);
    float beadShow = step(0.30, h0);
    float beadRad = mix(0.12, 0.185, h0);
    vec2 bp = vec2((u - (h1 - 0.5) * 0.09) / beadRad, beadF / (beadRad * 1.35));
    float r2Bead = dot(bp, bp);
    float beadMask = smoothstep(1.0 + aa * 3.5, 1.0 - aa * 3.5, r2Bead)
                   * smoothstep(0.70, 1.05, s) * tailFade * beadShow;
    float beadH = sqrt(max(1.0 - r2Bead, 0.0)) * 0.66 * beadMask;
    vec2 beadN = bp * inversesqrt(max(r2Bead + 0.18, 0.18));

    // Height-weighted smooth normal fusion
    float wHead  = headH  * headH  * 1.45;
    float wTrail = trailH * trailH;
    float wBead  = beadH  * beadH  * 1.15;
    float wSum   = wHead + wTrail + wBead;

    float coverage = max(headMask, max(trailMask * 0.86, beadMask * 0.92)) * vAlpha;
    if (coverage <= 0.004 || wSum <= 1e-5) discard;

    vec2 nLocal = (headN * wHead + trailN * wTrail + beadN * wBead) / wSum;
    vec2 nScreen = clamp(rightDir * nLocal.x - fwdDir * nLocal.y, vec2(-1.0), vec2(1.0));
    float wetClear = clamp(max(headMask, max(trailMask * 0.96, beadMask * 0.90)) * vAlpha, 0.0, 1.0);

    fragColor = vec4(nScreen * 0.5 + 0.5, wetClear, clamp(coverage, 0.0, 1.0));
}
