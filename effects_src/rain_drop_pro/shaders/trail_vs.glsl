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
    vec2 ndc = aPos / max(uOrthoHalf * 0.5, vec2(1e-4));
    gl_Position = vec4(ndc, 0.0, 1.0);
    vScreenUV = ndc * 0.5 + 0.5;
    vTexUV = aUV;
    vAlpha = aAlpha;
}
