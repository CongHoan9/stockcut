#version 300 es
precision highp float;
in vec2 vScreenUV;
in vec2 vTexUV;
in float vAlpha;
uniform sampler2D uSourceTex;
uniform sampler2D uBumpMap;
uniform vec2 uGrabTexelSize;
uniform float uDistortion;
out vec4 fragColor;
void main() {
    vec2 bump = texture(uBumpMap, vTexUV).xy * 2.0 - 1.0;
    if (dot(bump, bump) < 0.0016) discard;
    vec2 uv = clamp(vScreenUV + bump * (uDistortion * vAlpha) * uGrabTexelSize, vec2(0.001), vec2(0.999));
    fragColor = vec4(texture(uSourceTex, uv).rgb, 1.0);
}
