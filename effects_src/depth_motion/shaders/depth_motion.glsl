//@fx name=depth_motion abi=UV dom=D5 alias=parallax_camera,depth_camera
//@param _depth float default=0.35 range=0..1 alias=depth
//@param _motion float default=0.35 range=0..1 alias=motion
//@param _period float default=8.0 range=1..60 alias=period
//@param _orbit float default=0.65 range=0..1 alias=orbit
//@param _keep_edge int default=1 range=0..1 alias=keep_edge
#ifdef FRAGMENT
#version 300 es
precision highp float;
precision highp int;
uniform vec2 _viewport_ratio;
uniform float _cur_time;
uniform float _depth;
uniform float _motion;
uniform float _period;
uniform float _orbit;
uniform int _keep_edge;
in highp vec2 vs_TEXCOORD0;
layout(location=0) out highp vec4 SV_Target0;
vec2 fx_main(){
 float t=6.28318530718*_cur_time/max(_period,0.1);
 float d=clamp(_depth,0.0,1.0), m=clamp(_motion,0.0,1.0), o=clamp(_orbit,0.0,1.0);
 vec2 cam=vec2(0.62*sin(t)+0.23*sin(2.0*t+0.7),0.48*sin(t+1.15)+0.17*sin(2.0*t-0.4));
 float a=0.012*o*m*d*sin(t+0.55), z=0.018*o*m*d*(0.5+0.5*cos(t-0.8));
 vec2 p=(vs_TEXCOORD0.xy-0.5)*_viewport_ratio;
 p=mat2(cos(a),-sin(a),sin(a),cos(a))*p*(1.0+z)-cam*(0.008*m*d)*_viewport_ratio;
 vec2 uv=p/_viewport_ratio+0.5;
 if(_keep_edge==1) uv=1.0-abs(fract(uv*0.5)*2.0-1.0);
 SV_TargetUV=uv;
}
#endif
