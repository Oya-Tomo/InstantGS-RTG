#version 450
layout(push_constant) uniform Frame {
    mat4 view;
    vec4 projection;
    vec2 pixel;
    float pointSize;
} u;
layout(location=0) in vec3 position;
layout(location=1) in vec3 rgb;
layout(location=0) out vec3 color;
void main() {
    vec3 p = (u.view * vec4(position, 1)).xyz;
    vec2 corner = vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1) - 0.5;
    vec2 xy = u.projection.xy * p.xy + corner * u.pointSize * u.pixel * p.z;
    gl_Position = vec4(xy, u.projection.z * p.z + u.projection.w, p.z);
    color = rgb;
}
