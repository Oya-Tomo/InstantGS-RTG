#pragma once
// A trained instantgs model folder read as render.py reads it, never guessed.
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace igs {

struct CameraEntry {
    int id = 0;
    std::string name;
    int width = 0, height = 0;          // as cameras.json stores them (before the 1600 px cap)
    std::array<double, 3> position{};   // camera centre
    std::array<double, 9> rotation{};   // camera-to-world rotation, row-major
    double fx = 0, fy = 0;
};

struct ModelFolder {
    std::string model_path;
    std::string ply_path;
    double compact_box_mult = 0;
    double cameras_extent = 0;
    std::array<float, 3> background{0.f, 0.f, 0.f};
    bool eval = false;
    // cameras.json: Scene writes the test cameras first, then the training cameras, each in name order.
    std::vector<CameraEntry> test_cameras, train_cameras;
};

struct PlyGaussians {
    int64_t count = 0;
    int sh_degree = 0;
    std::vector<float> xyz, f_dc, f_rest, opacity, scale, rotation;
};

// Throws std::runtime_error naming what is missing or malformed. iteration -1 takes the newest saved one.
ModelFolder load_model_folder(const std::string& model_dir, int iteration = -1);
PlyGaussians load_ply(const std::string& path);

struct Point {
    float xyz[3], rgb[3];
};

// Scene input.ply, with the byte colours converted to [0, 1].
std::vector<Point> load_points(const std::string& path);

// Scene's cameras_extent from the training cameras' centres: 1.1 x the largest distance from their centroid.
double cameras_extent_of(const std::vector<CameraEntry>& train);

}  // namespace igs
