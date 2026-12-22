#version 450
layout(push_constant) uniform Frame {
    mat4 view;
    vec4 projection;
    vec2 pixel;
    float pointSize;
    float ellipsoidScale;
    float cameraScale;
} u;
layout(location=0) in vec3 origin;
layout(location=1) in vec3 offset;
layout(location=0) out vec3 color;
void main() {
    vec3 p = (u.view * vec4(origin + u.cameraScale * offset, 1)).xyz;
    gl_Position = vec4(u.projection.xy * p.xy, u.projection.z * p.z + u.projection.w, p.z);
    color = vec3(1.0, 0.58, 0.08);
}
