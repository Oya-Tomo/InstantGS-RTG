#include "model.h"

#include <algorithm>
#include <cerrno>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "json_lite.h"

namespace fs = std::filesystem;

namespace igs {
namespace {

// GaussianModel.max_sh_degree: load_ply reads degree 3 only.
constexpr int kShDegree = 3;
// readColmapSceneInfo's llffhold with --eval.
constexpr int kLlffHold = 8;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error(what); }

[[noreturn]] void fail_file(int error, const std::string& path) { fail(std::strerror(error) + (": '" + path + "'")); }

[[noreturn]] void fail_value(const std::string& path, const std::string& what, const std::string& expected,
                             const std::string& actual) {
    fail(path + ": " + what + " must be " + expected + ", got " + actual);
}

std::string read_text(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) fail_file(errno, path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// os.path.abspath: absolute and lexically normalised, no symlink resolution.
std::string abspath(const std::string& p) {
    fs::path a = fs::path(p).is_absolute() ? fs::path(p) : fs::current_path() / p;
    std::string s = a.lexically_normal().string();
    while (s.size() > 1 && s.back() == '/') s.pop_back();
    return s;
}

int max_iteration(const std::string& folder) {
    if (!fs::is_directory(folder)) fail_file(ENOENT, folder);
    int best = -1;
    const std::string prefix = "iteration_";
    for (const auto& e : fs::directory_iterator(folder)) {
        const std::string name = e.path().filename().string();
        if (name.compare(0, prefix.size(), prefix) != 0) continue;
        const std::string tail = name.substr(prefix.size());
        if (tail.empty() || tail.find_first_not_of("0123456789") != std::string::npos) continue;
        if (tail.size() > 1 && tail.front() == '0') continue;
        if (!fs::is_regular_file(e.path() / "point_cloud.ply")) continue;
        best = std::max(best, std::stoi(tail));
    }
    if (best < 0) fail("No saved Gaussian checkpoint: '" + folder + "'");
    return best;
}

std::vector<CameraEntry> read_cameras_json(const std::string& path) {
    const json::Value root = json::parse(read_text(path), path);
    std::vector<CameraEntry> out;
    for (const json::Value& c : root.array()) {
        CameraEntry e;
        e.id = (int)c.at("id").number();
        e.name = c.at("img_name").string();
        e.width = (int)c.at("width").number();
        e.height = (int)c.at("height").number();
        const auto& pos = c.at("position").array();
        const auto& rot = c.at("rotation").array();
        if (pos.size() != 3 || rot.size() != 3)
            fail_value(path, "camera " + e.name + " position and rotation", "3 values and 3 rows",
                       std::to_string(pos.size()) + " and " + std::to_string(rot.size()));
        for (int i = 0; i < 3; ++i) {
            e.position[i] = pos[i].number();
            const auto& row = rot[i].array();
            if (row.size() != 3)
                fail_value(path, "camera " + e.name + " rotation row", "3 values", std::to_string(row.size()));
            for (int j = 0; j < 3; ++j) e.rotation[i * 3 + j] = row[j].number();
        }
        e.fx = c.at("fx").number();
        e.fy = c.at("fy").number();
        if (e.width <= 0 || e.height <= 0 || !(e.fx > 0) || !(e.fy > 0))
            fail_value(path, "camera " + e.name + " width, height, fx and fy", "greater than 0",
                       std::to_string(e.width) + ", " + std::to_string(e.height) + ", " + std::to_string(e.fx) + ", "
                       + std::to_string(e.fy));
        out.push_back(e);
    }
    if (out.empty()) fail_value(path, "camera count", "at least 1", "0");
    return out;
}

struct PlyFile {
    struct Column {
        char type;
        size_t offset;
    };
    std::string path;
    std::ifstream file;
    std::map<std::string, Column> columns;
    size_t stride = 0;
    int64_t count = -1, exponent_count = -1;

    explicit PlyFile(const std::string& name) : path(name), file(name, std::ios::binary) {
        if (!file) fail_file(errno, path);
        std::string line;
        if (!std::getline(file, line) || line != "ply") fail_value(path, "first line", "ply", line);
        if (!std::getline(file, line) || line != "format binary_little_endian 1.0")
            fail_value(path, "second line", "format binary_little_endian 1.0", line);
        int exponent_props = 0;
        while (std::getline(file, line)) {
            std::istringstream ls(line);
            std::string kind, a, b, extra;
            ls >> kind;
            if (kind == "comment" || kind == "obj_info") continue;
            if (kind == "end_header" && !(ls >> extra)) break;
            if (!(ls >> a >> b) || ls >> extra) fail_value(path, "header line", "a keyword and two values", line);
            if (kind == "element") {
                int64_t rows;
                const auto result = std::from_chars(b.data(), b.data() + b.size(), rows);
                if (result.ec != std::errc{} || result.ptr != b.data() + b.size() || rows < 0)
                    fail_value(path, "element count", "a nonnegative integer", b);
                if (a == "vertex" && count < 0) count = rows;
                else if (a == "f_rest_exponent" && count >= 0 && exponent_count < 0) exponent_count = rows;
                else fail_value(path, "elements", "vertex, then optionally f_rest_exponent", a);
                continue;
            }
            if (kind != "property" || count < 0)
                fail_value(path, "header line", "an element, or a property after one", line);
            const char type = a == "float" || a == "float32" ? 'f'
                            : a == "char" || a == "int8" ? 'c'
                            : a == "uchar" || a == "uint8" ? 'u' : 0;
            if (!type) fail_value(path, "property type", "float, char or uchar", a);
            if (exponent_count >= 0) {
                if (type != 'c' || b != "f_rest_" + std::to_string(exponent_props++))
                    fail_value(path, "f_rest_exponent properties", "char f_rest_0..44 in order", a + " " + b);
            } else {
                if (!columns.emplace(b, Column{type, stride}).second)
                    fail_value(path, "property names", "unique", b + " twice");
                stride += type == 'f' ? sizeof(float) : 1;
            }
        }
        if (!file || file.eof()) fail_value(path, "header", "closed by end_header", "the end of the file");
        if (!stride) fail_value(path, "vertex property count", "at least 1", "0");
        if (exponent_count >= 0 && exponent_props != 45)
            fail_value(path, "f_rest_exponent property count", "45", std::to_string(exponent_props));
    }

    Column need(const std::string& name) const {
        auto it = columns.find(name);
        if (it == columns.end()) fail_value(path, "vertex properties", "complete", "no " + name);
        return it->second;
    }

    int sh_degree() const {
        int rest = 0;
        for (const auto& [name, column] : columns) rest += name.rfind("f_rest_", 0) == 0;
        if (rest != 45) fail_value(path, "f_rest property count", "45", std::to_string(rest));
        return kShDegree;
    }

    std::vector<unsigned char> read() {
        const auto start = file.tellg();
        file.seekg(0, std::ios::end);
        const auto remaining = file.tellg() - start;
        if (remaining < 0 || size_t(count) > size_t(remaining) / stride)
            fail_value(path, "vertex data", std::to_string(count) + " rows of " + std::to_string(stride) + " bytes",
                       std::to_string(remaining) + " bytes");
        const size_t bytes = count * stride;
        const size_t blocks = exponent_count < 0 ? 0 : exponent_count;
        if (blocks > (remaining - bytes) / 45)
            fail_value(path, "f_rest_exponent data", std::to_string(blocks) + " rows of 45 bytes",
                       std::to_string(remaining - bytes) + " bytes");
        std::vector<unsigned char> data(bytes + blocks * 45);
        file.seekg(start);
        if (!file.read(reinterpret_cast<char*>(data.data()), data.size())) fail_file(errno, path);
        return data;
    }
};

}  // namespace

std::vector<Point> load_points(const std::string& path) {
    PlyFile h(path);
    if (h.exponent_count >= 0) fail_value(path, "elements", "vertex only", "f_rest_exponent");
    const PlyFile::Column xyz[] = {h.need("x"), h.need("y"), h.need("z")};
    const PlyFile::Column rgb[] = {h.need("red"), h.need("green"), h.need("blue")};
    for (int i = 0; i < 3; ++i)
        if (xyz[i].type != 'f' || rgb[i].type != 'u')
            fail_value(path, "x, y, z and red, green, blue", "float and uchar", "another type");
    const auto data = h.read();
    std::vector<Point> points(h.count);
    for (size_t r = 0; r < points.size(); ++r) {
        const auto* row = data.data() + r * h.stride;
        for (int i = 0; i < 3; ++i) {
            std::memcpy(&points[r].xyz[i], row + xyz[i].offset, sizeof(float));
            points[r].rgb[i] = row[rgb[i].offset] / 255.f;
        }
    }
    return points;
}

PlyGaussians load_ply(const std::string& path) {
    PlyFile h(path);
    PlyGaussians g;
    g.sh_degree = h.sh_degree();
    g.count = h.count;
    const auto data = h.read();
    // SH rest can be stored as char codes with one exponent per coefficient and 32-vertex block.
    auto gather = [&](const std::vector<std::string>& names, std::vector<float>& out, bool allow_codes = false) {
        const char type = h.need(names.front()).type;
        std::vector<size_t> offsets;
        for (const auto& name : names) {
            const auto col = h.need(name);
            if (col.type != type || !(type == 'f' || (allow_codes && type == 'c')))
                fail_value(path, "property " + name, allow_codes ? "float or char like its group" : "float",
                           col.type == 'f' ? "float" : col.type == 'c' ? "char" : "uchar");
            offsets.push_back(col.offset);
        }
        if (type == 'c' && h.exponent_count != (h.count + 31) / 32)
            fail_value(path, "f_rest_exponent count", std::to_string((h.count + 31) / 32),
                       std::to_string(std::max<int64_t>(h.exponent_count, 0)));
        out.resize(h.count * offsets.size());
        for (size_t r = 0; r < size_t(h.count); ++r)
            for (size_t k = 0; k < offsets.size(); ++k) {
                const auto* p = data.data() + r * h.stride + offsets[k];
                float& v = out[r * offsets.size() + k];
                if (type == 'f') {
                    std::memcpy(&v, p, sizeof(float));
                } else {
                    const auto exponent = data[h.count * h.stride + (r / 32) * 45 + k];
                    v = std::ldexp((float)(signed char)*p, (signed char)exponent);
                }
            }
    };
    gather({"x", "y", "z"}, g.xyz);
    gather({"f_dc_0", "f_dc_1", "f_dc_2"}, g.f_dc);
    std::vector<std::string> rest;
    for (int i = 0; i < 45; ++i) rest.push_back("f_rest_" + std::to_string(i));
    gather(rest, g.f_rest, true);
    gather({"opacity"}, g.opacity);
    gather({"scale_0", "scale_1", "scale_2"}, g.scale);
    gather({"rot_0", "rot_1", "rot_2", "rot_3"}, g.rotation);
    for (const auto& [n, column] : h.columns) {
        const bool scale_or_rot = n.rfind("scale_", 0) == 0 || n.rfind("rot", 0) == 0;
        if (scale_or_rot && n != "scale_0" && n != "scale_1" && n != "scale_2" && n != "rot_0" && n != "rot_1"
            && n != "rot_2" && n != "rot_3")
            fail_value(path, "scale and rot properties", "scale_0..2 and rot_0..3", n);
    }
    return g;
}

namespace {

// numpy.linalg.inv of a 4x4 (LU with partial pivoting, then the identity solved), in double.
void inverse4(const double in[16], double out[16]) {
    double a[16];
    std::memcpy(a, in, sizeof a);
    int perm[4] = {0, 1, 2, 3};
    for (int k = 0; k < 4; ++k) {
        int p = k;
        for (int i = k + 1; i < 4; ++i)
            if (std::fabs(a[i * 4 + k]) > std::fabs(a[p * 4 + k])) p = i;
        if (a[p * 4 + k] == 0) fail("a singular camera matrix");
        if (p != k) {
            for (int j = 0; j < 4; ++j) std::swap(a[k * 4 + j], a[p * 4 + j]);
            std::swap(perm[k], perm[p]);
        }
        for (int i = k + 1; i < 4; ++i) {
            a[i * 4 + k] /= a[k * 4 + k];
            for (int j = k + 1; j < 4; ++j) a[i * 4 + j] -= a[i * 4 + k] * a[k * 4 + j];
        }
    }
    for (int col = 0; col < 4; ++col) {
        double y[4];
        for (int i = 0; i < 4; ++i) {
            y[i] = perm[i] == col ? 1.0 : 0.0;
            for (int j = 0; j < i; ++j) y[i] -= a[i * 4 + j] * y[j];
        }
        for (int i = 3; i >= 0; --i) {
            for (int j = i + 1; j < 4; ++j) y[i] -= a[i * 4 + j] * y[j];
            y[i] /= a[i * 4 + i];
        }
        for (int i = 0; i < 4; ++i) out[i * 4 + col] = y[i];
    }
}

// numpy's float32 pairwise summation (add.reduce along a contiguous axis).
float pairwise_sum(const float* a, size_t n) {
    if (n < 8) {
        float r = 0.f;
        for (size_t i = 0; i < n; ++i) r += a[i];
        return r;
    }
    if (n <= 128) {
        float r[8];
        for (int j = 0; j < 8; ++j) r[j] = a[j];
        size_t i = 8;
        for (; i < n - n % 8; i += 8)
            for (int j = 0; j < 8; ++j) r[j] += a[i + j];
        float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += a[i];
        return res;
    }
    size_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
}

}  // namespace

// getNerfppNorm over Scene's training cameras, in its dtypes and order: each centre is
// inv(float32(getWorld2View2(R, T)))[:3, 3] in float32 (getWorld2View2's inner C2W is cameras.json's entry), the
// centroid a float32 mean, the distances float32 norms over axis 0, and the radius float64(max) * 1.1.
double cameras_extent_of(const std::vector<CameraEntry>& train) {
    const size_t n = train.size();
    std::vector<float> c[3];
    for (auto& v : c) v.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const CameraEntry& e = train[i];
        double c2w[16] = {}, w2c[16], w2c32[16], back[16];
        for (int r = 0; r < 3; ++r) {
            for (int k = 0; k < 3; ++k) c2w[r * 4 + k] = e.rotation[r * 3 + k];
            c2w[r * 4 + 3] = e.position[r];
        }
        c2w[15] = 1.0;
        inverse4(c2w, w2c);
        for (int k = 0; k < 16; ++k) w2c32[k] = (double)(float)w2c[k];
        inverse4(w2c32, back);
        for (int r = 0; r < 3; ++r) c[r][i] = (float)back[r * 4 + 3];
    }
    float centre[3];
    for (int r = 0; r < 3; ++r) centre[r] = pairwise_sum(c[r].data(), n) / (float)n;
    float best = 0.f;
    for (size_t i = 0; i < n; ++i) {
        float d[3];
        for (int r = 0; r < 3; ++r) {
            d[r] = c[r][i] - centre[r];
            d[r] = d[r] * d[r];
        }
        const float dist = std::sqrt((d[0] + d[1]) + d[2]);
        if (i == 0 || dist > best) best = dist;
    }
    const double radius = (double)best * 1.1;
    return radius;
}

ModelFolder load_model_folder(const std::string& model_dir, int iteration) {
    ModelFolder m;
    m.model_path = abspath(model_dir);
    const std::string config_path = m.model_path + "/config.json";
    const auto config = json::parse(read_text(config_path), config_path);
    if (config.kind != json::Value::Object) config.fail("an object");
    const auto& cfg = config.obj;
    auto it = cfg.find("compact_box_mult");
    if (it == cfg.end() || it->second.kind == json::Value::Null)
        fail_value(config_path, "compact_box_mult", "a number", "none");
    m.compact_box_mult = it->second.number();
    if (!std::isfinite(m.compact_box_mult) || m.compact_box_mult <= 0)
        fail_value(config_path, "compact_box_mult", "finite and greater than 0", std::to_string(m.compact_box_mult));
    auto ev = cfg.find("eval");
    if (ev == cfg.end()) fail_value(config_path, "eval", "a bool", "none");
    if (ev->second.kind == json::Value::Bool) m.eval = ev->second.b;
    else if (ev->second.kind == json::Value::Number) m.eval = ev->second.num != 0;
    else ev->second.fail("a bool");
    auto white = cfg.find("white_background");
    if (white != cfg.end()) {
        if (white->second.kind != json::Value::Bool) white->second.fail("a bool");
        if (white->second.b) m.background.fill(1.f);
    }

    const int saved = iteration == -1 ? max_iteration(m.model_path + "/point_cloud") : iteration;
    m.ply_path = m.model_path + "/point_cloud/iteration_" + std::to_string(saved) + "/point_cloud.ply";

    const std::string cams_path = m.model_path + "/cameras.json";
    std::vector<CameraEntry> cams = read_cameras_json(cams_path);
    for (size_t i = 0; i < cams.size(); ++i)
        if (cams[i].id != (int)i)
            fail_value(cams_path, "camera ids", "0..N-1 in order",
                       std::to_string(cams[i].id) + " at " + std::to_string(i));
    // Scene: camlist = test + train; with eval every kLlffHold-th camera in name order is a test camera.
    const size_t n = cams.size();
    const size_t n_test = m.eval ? (n + kLlffHold - 1) / kLlffHold : 0;
    m.test_cameras.assign(cams.begin(), cams.begin() + (long)n_test);
    m.train_cameras.assign(cams.begin() + (long)n_test, cams.end());
    std::vector<std::string> merged(n);
    size_t ti = 0, ri = 0;
    for (size_t idx = 0; idx < n; ++idx)
        merged[idx] = (m.eval && idx % kLlffHold == 0) ? m.test_cameras.at(ti++).name : m.train_cameras.at(ri++).name;
    if (ti != m.test_cameras.size() || ri != m.train_cameras.size() || !std::is_sorted(merged.begin(), merged.end()))
        fail_value(cams_path, "camera order", "Scene's test, then train split",
                   std::string("another with eval=") + (m.eval ? "True" : "False"));
    if (m.train_cameras.size() < 2)
        fail_value(cams_path, "training camera count", "at least 2", std::to_string(m.train_cameras.size()));
    m.cameras_extent = cameras_extent_of(m.train_cameras);
    if (!(m.cameras_extent > 0)) fail_value(cams_path, "training camera positions", "different", "one shared position");
    return m;
}

}  // namespace igs
