#pragma once
#include <array>
#include <vector>

#include "model.h"

/* One camera in the torch Camera's memory layout: world_view_transform as a row-major
   [4,4] tensor (the transpose of its matrix), camera_center, tan of the half field of view. */
struct IgsCamera {
    float view[16];
    float campos[3];
    float tan_fovx;
    float tan_fovy;
    float projection[16];   /* the projection alone (getProjectionMatrix, transposed), at the renderer's znear / zfar */
};

namespace igs {

using Mat3 = std::array<double, 9>;   // row-major
using Vec3 = std::array<double, 3>;

// Projection planes; scene/cameras.py's Camera uses znear 0.01, zfar 100.
struct Planes {
    double znear = 0.01, zfar = 100.0;
};

// scene/cameras.py's Camera at the planes, matrices in its float32 memory layout.
IgsCamera camera_from_pose(const Mat3& c2w_rotation, const Vec3& centre, double tan_fovx, double tan_fovy,
                           Planes planes = {});

// A cameras.json entry as Scene loads it: the 1600 px width cap, the entry's own field of view.
IgsCamera camera_from_entry(const CameraEntry& e, int& width, int& height);
double entry_tan_fovx(const CameraEntry& e);
double entry_tan_fovy(const CameraEntry& e);

struct Pose {
    Mat3 rotation{};   // camera-to-world (columns: right, down, forward)
    Vec3 position{};
    double tan_fovy = 0.5;
    // A training camera's own tan_fovx, used at its image size (native_w x native_h); otherwise from the aspect.
    double tan_fovx = 0;
    int native_w = 0, native_h = 0;
};

// A cameras.json entry's pose exactly as camera_from_entry renders it (rotation as stored, its own field of view).
Pose pose_of_entry(const CameraEntry& e);

// Unreal-editor style: look while the right button is held, WASD move, Q / E down / up along world up, U / O roll.
struct FreeCamera {
    Pose pose;
    Vec3 up{};          // world up: the start camera's, or the training cameras' mean after level_up
    double speed = 1.0; // scene units per second
    double roll = 0;    // radians from level: the pose's own, then U / O

    void reset(const CameraEntry& e, double extent);
    void level_up(const std::vector<CameraEntry>& cameras);
    void set_pose(const Pose& p);
    void look(double dx_pixels, double dy_pixels);
    void roll_by(double radians);
    void move(double forward, double right, double upward, double seconds, bool fast);
    void scale_speed(double wheel_steps);
};

// A looping path through the cameras in order: Catmull-Rom positions, slerped rotations, constant speed by arc length.
struct FollowCamera {
    double distance = 0;   // along the path
    double speed = 1.0;    // scene units per second
    bool paused = false;

    void build(const std::vector<CameraEntry>& cameras, double extent);
    void advance(double seconds);
    Pose pose() const;
    double length() const { return cumulative_.empty() ? 0 : cumulative_.back(); }
    // Paused exactly at camera i.
    void jump_to(size_t i);
    // The camera the path is exactly at, or -1 between cameras; the last camera at or before the current point.
    void step(int direction);
    void snap_nearest(const Pose& pose);
    long at_key() const;
    size_t key_before() const;

private:
    std::vector<Pose> keys_;
    std::vector<Pose> exact_keys_;     // the entries' own poses: the path at a camera is that camera exactly
    std::vector<double> cumulative_;   // arc length at each sample
    std::vector<double> sample_u_;     // path parameter (segment index + t) at each sample
    static constexpr int kSamplesPerSegment = 32;
    long pinned_ = -1;   // jump_to's camera while the path stays at its point
    Pose at(double u) const;
};

IgsCamera camera_of(const Pose& p, int width, int height);
}  // namespace igs
