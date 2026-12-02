#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D _SourceTex;
out vec4 outColor;

void main() {
    outColor = texture(_SourceTex, v_uv);
}
