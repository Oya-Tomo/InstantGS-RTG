#version 450
layout(push_constant) uniform Frame {
    mat4 view;
    vec4 projection;
    vec2 pixel;
} u;
layout(location=0) flat in vec3 center;
layout(location=1) flat in mat3 inverseAxes;
layout(location=4) flat in vec3 color;
layout(location=0) out vec4 outColor;
void main() {
    // The ray parameter is camera-space z. Use the closest point in unit-sphere
    // space to avoid subtracting nearly equal squared distances for small splats.
    vec3 ray = vec3((gl_FragCoord.xy * u.pixel - 1.0) / u.projection.xy, 1);
    vec3 d = inverseAxes * ray;
    float invLen2 = 1.0 / dot(d, d);
    float t = dot(d, inverseAxes * center) * invLen2;
    vec3 closest = inverseAxes * fma(ray, vec3(t), -center);
    float h = 1.0 - dot(closest, closest);
    if (h < 0.0) discard;
    float dt = sqrt(h * invLen2);
    float nearZ = -u.projection.w / u.projection.z;
    float z = t - dt;
    if (z < nearZ) z = t + dt;
    float depth = u.projection.z + u.projection.w / z;
    if (!(z >= nearZ && depth >= 0.0 && depth <= 1.0)) discard;
    gl_FragDepth = depth;
    vec3 normal = normalize(transpose(inverseAxes) * (closest + d * (z-t)));
    float light = 0.35 + 0.65 * abs(dot(normal, normalize(ray)));
    outColor = vec4(color * light, 1);
}
