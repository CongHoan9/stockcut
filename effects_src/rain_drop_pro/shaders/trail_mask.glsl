#version 300 es
precision highp float;
in vec2 vScreenUV;
in vec2 vTexUV;
in float vAlpha;
uniform sampler2D uBumpMap;
out vec4 fragColor;
void main() {
    vec2 bump = texture(uBumpMap, vTexUV).xy * 2.0 - 1.0;
    float mag = length(bump) * vAlpha;
    if (mag < 0.01) discard;
    fragColor = vec4(mag, mag, mag, 1.0);
}
