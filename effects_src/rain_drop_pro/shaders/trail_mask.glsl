#version 300 es
precision highp float;
in vec2 vScreenUV;
in vec2 vTexUV;
in float vAlpha;
uniform sampler2D uBumpMap;
out vec4 fragColor;
void main() {
    vec2 bump = texture(uBumpMap, vTexUV).xy * 2.0 - 1.0;
    float mag = sqrt(dot(bump, bump));
    fragColor = vec4(mag);
}
