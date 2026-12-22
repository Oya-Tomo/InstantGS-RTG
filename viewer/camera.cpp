#include "camera.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace igs {
namespace {

// utils/camera_utils.py caps the loaded width at 1600 pixels.
constexpr int kMaxWidth = 1600;
constexpr double kMinPoleSine = 0.1;

Mat3 mul(const Mat3& a, const Mat3& b) {
    Mat3 r{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r[i * 3 + j] = a[i * 3 + 0] * b[0 * 3 + j] + a[i * 3 + 1] * b[1 * 3 + j] + a[i * 3 + 2] * b[2 * 3 + j];
    return r;
}

// Rodrigues rotation about a unit axis.
Mat3 axis_rotation(const Vec3& a, double angle) {
    const double c = std::cos(angle), s = std::sin(angle), t = 1 - c;
    return {t * a[0] * a[0] + c,        t * a[0] * a[1] - s * a[2], t * a[0] * a[2] + s * a[1],
            t * a[0] * a[1] + s * a[2], t * a[1] * a[1] + c,        t * a[1] * a[2] - s * a[0],
            t * a[0] * a[2] - s * a[1], t * a[1] * a[2] + s * a[0], t * a[2] * a[2] + c};
}

Vec3 column(const Mat3& m, int j) { return {m[j], m[3 + j], m[6 + j]}; }

double dot(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

void orthonormalize(Mat3& m) {
    Vec3 z = column(m, 2), x = column(m, 0);
    auto norm = [](Vec3& v) {
        const double n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        for (double& c : v) c /= n;
    };
    norm(z);
    const double d = x[0] * z[0] + x[1] * z[1] + x[2] * z[2];
    for (int k = 0; k < 3; ++k) x[k] -= d * z[k];
    norm(x);
    const Vec3 y = {z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]};
    for (int k = 0; k < 3; ++k) { m[k * 3 + 0] = x[k]; m[k * 3 + 1] = y[k]; m[k * 3 + 2] = z[k]; }
}

std::array<double, 4> quat_of(const Mat3& m) {
    std::array<double, 4> q{};   // w, x, y, z
    const double tr = m[0] + m[4] + m[8];
    if (tr > 0) {
        const double s = std::sqrt(tr + 1.0) * 2;
        q = {0.25 * s, (m[7] - m[5]) / s, (m[2] - m[6]) / s, (m[3] - m[1]) / s};
    } else if (m[0] > m[4] && m[0] > m[8]) {
        const double s = std::sqrt(1.0 + m[0] - m[4] - m[8]) * 2;
        q = {(m[7] - m[5]) / s, 0.25 * s, (m[1] + m[3]) / s, (m[2] + m[6]) / s};
    } else if (m[4] > m[8]) {
        const double s = std::sqrt(1.0 + m[4] - m[0] - m[8]) * 2;
        q = {(m[2] - m[6]) / s, (m[1] + m[3]) / s, 0.25 * s, (m[5] + m[7]) / s};
    } else {
        const double s = std::sqrt(1.0 + m[8] - m[0] - m[4]) * 2;
        q = {(m[3] - m[1]) / s, (m[2] + m[6]) / s, (m[5] + m[7]) / s, 0.25 * s};
    }
    return q;
}

Mat3 mat_of(std::array<double, 4> q) {
    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    for (double& c : q) c /= n;
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    return {1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y),
            2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)};
}

std::array<double, 4> slerp(std::array<double, 4> a, std::array<double, 4> b, double t) {
    double d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if (d < 0) { for (double& c : b) c = -c; d = -d; }
    if (d > 0.9995) {
        std::array<double, 4> r{};
        for (int k = 0; k < 4; ++k) r[k] = a[k] + t * (b[k] - a[k]);
        return r;
    }
    const double th = std::acos(d), s = std::sin(th);
    const double wa = std::sin((1 - t) * th) / s, wb = std::sin(t * th) / s;
    return {wa * a[0] + wb * b[0], wa * a[1] + wb * b[1], wa * a[2] + wb * b[2], wa * a[3] + wb * b[3]};
}

// The right axis's angle from horizontal about the view axis; near the pole the right axis itself counts as level.
double roll_of(const Mat3& m, const Vec3& up) {
    const Vec3 x = column(m, 0), y = column(m, 1), f = column(m, 2);
    const Vec3 level = {f[1] * up[2] - f[2] * up[1], f[2] * up[0] - f[0] * up[2], f[0] * up[1] - f[1] * up[0]};
    if (dot(level, level) < kMinPoleSine * kMinPoleSine) return 0;
    return std::atan2(-dot(level, y), dot(level, x));
}

}  // namespace

IgsCamera camera_from_pose(const Mat3& R, const Vec3& pos, double tan_fovx, double tan_fovy, Planes planes) {
    const double kZnear = planes.znear, kZfar = planes.zfar;
    // getWorld2View2: W2C = [R^T | -R^T pos], then float32.
    double w2c[4][4] = {};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) w2c[i][j] = R[j * 3 + i];
        w2c[i][3] = -(R[0 * 3 + i] * pos[0] + R[1 * 3 + i] * pos[1] + R[2 * 3 + i] * pos[2]);
    }
    w2c[3][3] = 1.0;
    IgsCamera cam{};
    // world_view_transform is W2C transposed, stored row-major.
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) cam.view[r * 4 + c] = (float)w2c[c][r];
    // getProjectionMatrix: a float32 tensor filled from Python floats.
    const double top = tan_fovy * kZnear, bottom = -top, right = tan_fovx * kZnear, left = -right;
    float P[4][4] = {};
    P[0][0] = (float)(2.0 * kZnear / (right - left));
    P[1][1] = (float)(2.0 * kZnear / (top - bottom));
    P[0][2] = (float)((right + left) / (right - left));
    P[1][2] = (float)((top + bottom) / (top - bottom));
    P[3][2] = 1.0f;
    P[2][2] = (float)(1.0 * kZfar / (kZfar - kZnear));
    P[2][3] = (float)(-(kZfar * kZnear) / (kZfar - kZnear));
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) cam.projection[r * 4 + c] = P[c][r];
    for (int k = 0; k < 3; ++k) cam.campos[k] = (float)pos[k];
    cam.tan_fovx = (float)tan_fovx;
    cam.tan_fovy = (float)tan_fovy;
    return cam;
}

double entry_tan_fovx(const CameraEntry& e) {
    const double fov = 2 * std::atan(e.width / (2 * e.fx));
    return std::tan(fov / 2.0);
}

double entry_tan_fovy(const CameraEntry& e) {
    const double fov = 2 * std::atan(e.height / (2 * e.fy));
    return std::tan(fov / 2.0);
}

IgsCamera camera_from_entry(const CameraEntry& e, int& width, int& height) {
    width = e.width;
    height = e.height;
    if (e.width > kMaxWidth) {
        const double scale = (double)e.width / kMaxWidth;
        width = (int)(e.width / scale);
        height = (int)(e.height / scale);
    }
    return camera_from_pose(e.rotation, e.position, entry_tan_fovx(e), entry_tan_fovy(e));
}

Pose pose_of_entry(const CameraEntry& e) {
    Pose p;
    p.rotation = e.rotation;
    p.position = e.position;
    p.tan_fovy = entry_tan_fovy(e);
    p.tan_fovx = entry_tan_fovx(e);
    (void)camera_from_entry(e, p.native_w, p.native_h);
    return p;
}

void FreeCamera::reset(const CameraEntry& e, double extent) {
    const Pose p = pose_of_entry(e);
    Mat3 r = p.rotation;
    orthonormalize(r);
    const Vec3 down = column(r, 1);
    up = {-down[0], -down[1], -down[2]};
    pose = p;
    roll = 0;
    speed = 0.25 * extent;
}

void FreeCamera::set_pose(const Pose& p) {
    pose = p;
    orthonormalize(pose.rotation);
    roll = roll_of(pose.rotation, up);
}

void FreeCamera::level_up(const std::vector<CameraEntry>& cameras) {
    // World up as the mean of the training cameras' up axes: hand-held captures average to level.
    Vec3 s{};
    for (const CameraEntry& e : cameras)
        for (int k = 0; k < 3; ++k) s[k] -= e.rotation[k * 3 + 1];
    const double n = std::sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
    if (n > 1e-9) up = {s[0] / n, s[1] / n, s[2] / n};
    roll = roll_of(pose.rotation, up);
}

void FreeCamera::look(double dx, double dy) {
    constexpr double kRadPerPixel = 0.003;
    const Mat3 level = mul(pose.rotation, axis_rotation({0, 0, 1}, -roll));
    const double elevation = std::asin(std::clamp(dot(column(level, 2), up), -1.0, 1.0));
    // A pose that starts beyond the limit may only move back toward level.
    const double limit = std::acos(kMinPoleSine);
    const double pitch = std::clamp(elevation - dy * kRadPerPixel, std::min(-limit, elevation),
                                    std::max(limit, elevation)) - elevation;
    pose.rotation = mul(mul(axis_rotation(up, -dx * kRadPerPixel), level), axis_rotation({1, 0, 0}, pitch));
    pose.rotation = mul(pose.rotation, axis_rotation({0, 0, 1}, roll));
    orthonormalize(pose.rotation);
}

void FreeCamera::roll_by(double radians) {
    // Roll about the view axis, kept as an angle from level so looking does not undo it.
    roll = std::remainder(roll + radians, 2 * M_PI);
    pose.rotation = mul(pose.rotation, axis_rotation({0, 0, 1}, radians));
    orthonormalize(pose.rotation);
}

void FreeCamera::move(double forward, double right, double upward, double seconds, bool fast) {
    const Vec3 f = column(pose.rotation, 2), r = column(pose.rotation, 0);
    Vec3 v;
    for (int k = 0; k < 3; ++k) v[k] = forward * f[k] + right * r[k] + upward * up[k];
    const double step = speed * seconds * (fast ? 4.0 : 1.0) / std::max(1.0, std::sqrt(dot(v, v)));
    for (int k = 0; k < 3; ++k) pose.position[k] += step * v[k];
}

void FreeCamera::scale_speed(double wheel_steps) {
    speed = std::clamp(speed * std::pow(1.2, wheel_steps), 1e-6, 1e6);
}

IgsCamera camera_of(const Pose& p, int width, int height) {
    const bool native = p.tan_fovx > 0 && width == p.native_w && height == p.native_h;
    return camera_from_pose(p.rotation, p.position, native ? p.tan_fovx : p.tan_fovy * width / height, p.tan_fovy);
}

void FollowCamera::build(const std::vector<CameraEntry>& cameras, double extent) {
    if (cameras.size() < 2) throw std::runtime_error("follow mode needs at least two cameras");
    keys_.clear();
    exact_keys_.clear();
    for (const CameraEntry& e : cameras) {
        exact_keys_.push_back(pose_of_entry(e));
        Pose p;
        p.rotation = e.rotation;
        orthonormalize(p.rotation);
        p.position = e.position;
        p.tan_fovy = entry_tan_fovy(e);
        keys_.push_back(p);
    }
    const size_t n = keys_.size();
    cumulative_.assign(1, 0.0);
    sample_u_.assign(1, 0.0);
    Vec3 prev = at(0.0).position;
    for (size_t seg = 0; seg < n; ++seg)
        for (int k = 1; k <= kSamplesPerSegment; ++k) {
            const double u = seg + (double)k / kSamplesPerSegment;
            const Vec3 p = at(u).position;
            const double d = std::sqrt((p[0] - prev[0]) * (p[0] - prev[0]) + (p[1] - prev[1]) * (p[1] - prev[1])
                                       + (p[2] - prev[2]) * (p[2] - prev[2]));
            cumulative_.push_back(cumulative_.back() + d);
            sample_u_.push_back(u);
            prev = p;
        }
    if (!(length() > 0)) throw std::runtime_error("follow mode: the cameras do not move");
    speed = 0.1 * extent;
    distance = 0;
    pinned_ = -1;
}

void FollowCamera::advance(double seconds) {
    if (paused || keys_.empty()) return;
    distance = std::fmod(distance + speed * seconds, length());
    if (distance < 0) distance += length();
}

void FollowCamera::jump_to(size_t i) {
    if (keys_.empty()) return;
    pinned_ = (long)(i % keys_.size());
    distance = cumulative_[(size_t)pinned_ * kSamplesPerSegment];
    paused = true;
}

void FollowCamera::step(int direction) {
    if (keys_.empty()) return;
    const long key = at_key();
    size_t i = key < 0 ? key_before() : (size_t)key;
    if (direction > 0) ++i;
    else if (key >= 0) i = i == 0 ? keys_.size() - 1 : i - 1;
    jump_to(i);
}

void FollowCamera::snap_nearest(const Pose& pose) {
    // Compare position and viewing direction by rank so scene units do not change the tradeoff.
    std::vector<size_t> index(keys_.size()), score(keys_.size());
    std::iota(index.begin(), index.end(), 0);
    for (bool angle : {false, true}) {
        auto distance = [&](size_t i) {
            const Pose& p = keys_[i];
            double sum = 0;
            for (int k = 0; k < 3; ++k) {
                const double d = angle ? p.rotation[3*k+2] - pose.rotation[3*k+2] : p.position[k] - pose.position[k];
                sum += d * d;
            }
            return sum;
        };
        std::stable_sort(index.begin(), index.end(), [&](size_t a, size_t b) { return distance(a) < distance(b); });
        size_t rank = 0;
        for (size_t j = 0; j < index.size(); ++j) {
            if (j && distance(index[j]) != distance(index[j - 1])) rank = j;
            score[index[j]] += rank;
        }
    }
    jump_to(std::min_element(score.begin(), score.end()) - score.begin());
}

long FollowCamera::at_key() const {
    if (pinned_ >= 0 && cumulative_[(size_t)pinned_ * kSamplesPerSegment] == distance) return pinned_;
    for (size_t i = 0; i < keys_.size(); ++i)
        if (cumulative_[i * kSamplesPerSegment] == distance) return (long)i;
    return -1;
}

size_t FollowCamera::key_before() const {
    const auto it = std::upper_bound(cumulative_.begin(), cumulative_.end(), distance);
    const size_t j = it == cumulative_.begin() ? 0 : (size_t)(it - cumulative_.begin()) - 1;
    return std::min(j / kSamplesPerSegment, keys_.size() - 1);
}

Pose FollowCamera::at(double u) const {
    const size_t n = keys_.size();
    const double base = std::floor(u);
    const double t = u - base;
    const size_t i1 = (size_t)((long long)base % (long long)n);
    if (t == 0 && i1 < exact_keys_.size()) return exact_keys_[i1];
    const size_t i0 = (i1 + n - 1) % n, i2 = (i1 + 1) % n, i3 = (i1 + 2) % n;
    Pose out;
    // Uniform Catmull-Rom through the closed loop of camera centres.
    const double t2 = t * t, t3 = t2 * t;
    for (int k = 0; k < 3; ++k) {
        const double p0 = keys_[i0].position[k], p1 = keys_[i1].position[k], p2 = keys_[i2].position[k],
                     p3 = keys_[i3].position[k];
        out.position[k] = 0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                                 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3);
    }
    out.rotation = mat_of(slerp(quat_of(keys_[i1].rotation), quat_of(keys_[i2].rotation), t));
    out.tan_fovy = keys_[i1].tan_fovy + t * (keys_[i2].tan_fovy - keys_[i1].tan_fovy);
    return out;
}

Pose FollowCamera::pose() const {
    if (keys_.empty()) throw std::runtime_error("follow mode has no path");
    if (pinned_ >= 0 && cumulative_[(size_t)pinned_ * kSamplesPerSegment] == distance) return exact_keys_[pinned_];
    const auto it = std::upper_bound(cumulative_.begin(), cumulative_.end(), distance);
    const size_t j = std::min((size_t)(it - cumulative_.begin()), cumulative_.size() - 1);
    const size_t i = j == 0 ? 0 : j - 1;
    const double span = cumulative_[j] - cumulative_[i];
    const double f = span > 0 ? (distance - cumulative_[i]) / span : 0;
    return at(sample_u_[i] + f * (sample_u_[j] - sample_u_[i]));
}

}  // namespace igs
