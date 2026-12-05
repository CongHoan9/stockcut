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
    vec2 uv = clamp(vScreenUV + bump * (uDistortion * vAlpha) * uGrabTexelSize, vec2(0.0), vec2(1.0));
    fragColor = texture(uSourceTex, uv);
}
