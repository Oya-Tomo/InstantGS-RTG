#version 450
layout(push_constant) uniform Frame {
    mat4 view;
    vec4 projection;
    vec2 pixel;
    float pointSize;
    float ellipsoidScale;
} u;
layout(location=0) in vec3 position;
layout(location=1) in vec3 rgb;
layout(location=2) in vec3 radius;
layout(location=3) in vec4 rotation;
layout(location=0) flat out vec3 center;
layout(location=1) flat out mat3 inverseAxes;
layout(location=4) flat out vec3 color;
void main() {
    center = (u.view * vec4(position, 1)).xyz;
    vec4 q = rotation;
    float w = q.x, x = q.y, y = q.z, z = q.w;
    mat3 axes = mat3(u.view) * mat3(
        1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y),
        2*(x*y-w*z), 1-2*(x*x+z*z), 2*(y*z+w*x),
        2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y));
    vec3 r = max(radius * u.ellipsoidScale, vec3(1e-10));
    inverseAxes = transpose(mat3(axes[0]/r.x, axes[1]/r.y, axes[2]/r.z));
    color = rgb;

    // Project the camera-space bounding box, clipping its front face to the near plane.
    mat3 rows = transpose(axes);
    vec3 extent = vec3(length(rows[0]*r), length(rows[1]*r), length(rows[2]*r));
    float nearZ = -u.projection.w / u.projection.z;
    float front = max(center.z - extent.z, nearZ);
    float back = center.z + extent.z;
    if (back < front || (u.projection.z - 1.0) * front > -u.projection.w) {
        gl_Position = vec4(2, 2, 2, 1);
        return;
    }
    vec2 lo = (center.xy - extent.xy) * u.projection.xy;
    vec2 hi = (center.xy + extent.xy) * u.projection.xy;
    vec2 corner = vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1);
    vec2 xy = mix(min(lo/front, lo/back), max(hi/front, hi/back), corner);
    gl_Position = vec4(clamp(xy, -1.0, 1.0), 0, 1);
}
