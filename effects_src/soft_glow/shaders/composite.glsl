#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D _SourceTex;
uniform sampler2D _BluredTex;
uniform vec4 _SoftParams;
uniform vec4 _SoftColor;
out vec4 outColor;

void main() {
    vec4 src = texture(_SourceTex, v_uv);
    vec3 blurred = min(texture(_BluredTex, v_uv).rgb * _SoftParams.x, vec3(1.0));
    float lum = min(dot(blurred, vec3(0.212599993, 0.715200007, 0.0722000003)) * _SoftParams.x, 1.0);
    vec3 tinted = mix(blurred, vec3(lum) * _SoftColor.rgb, _SoftParams.y);
    vec3 hi = mix(tinted, vec3(lum), lum * _SoftParams.z);
    vec3 contrastGain = (hi - 1.0) * _SoftParams.w + 1.0;
    vec3 invSrc = 1.0 - (src.rgb / max(src.a, 1e-6));
    vec3 invGlow = 1.0 - hi * contrastGain;
    vec3 screened = 1.0 - invSrc * invGlow;
    vec4 res = clamp(vec4(screened, 1.0) * src.a, 0.0, 1.0);
    outColor = (_SoftColor.a < 0.999) ? mix(src, res, _SoftColor.a) : res;
}
