#include <charconv>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

#include "window.h"
#include "camera.h"
#include "renderer.h"

namespace {
constexpr auto usage = "instantgs-viewer -m MODEL [--iteration N] [--device N]";

[[noreturn]] void option_error(const std::string& what) {
    std::cerr << "instantgs-viewer: error: " << what << "\nusage: " << usage << '\n';
    std::exit(2);
}

int number(const std::string& option, const std::string& text) {
    int value;
    const char* end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || value < 0)
        option_error("argument " + option + ": must be a nonnegative integer, got " + text);
    return value;
}
}

int main(int argc, char** argv) {
    try {
        std::string path;
        int iteration = -1;
        igs::WindowSpec window;
        for (int i = 1; i < argc; ++i) {
            const std::string key = argv[i];
            if (key == "--help" || key == "-h") {
                std::cout << usage << "\nOpen an InstantGS model. Defaults to the latest saved iteration on GPU 0.\n";
                return 0;
            }
            const bool model = key == "-m" || key == "--model_path";
            if (!model && key != "--iteration" && key != "--device")
                option_error("unrecognized arguments: " + key);
            if (++i >= argc) option_error("argument " + key + ": expected one argument");
            if (model) path = argv[i];
            else (key == "--device" ? window.device : iteration) = number(key, argv[i]);
        }
        if (path.empty()) option_error("the following arguments are required: -m/--model_path");
        const auto model = igs::load_model_folder(path, iteration);
        const auto ply = igs::load_ply(model.ply_path);
        igs::camera_from_entry(model.train_cameras.front(), window.width, window.height);
        igs::Renderer renderer(model, ply, window.device);
        window.render = [&](void* rgba, size_t pitch, int w, int h, cudaStream_t stream,
                            const IgsCamera& camera, float scale) {
            renderer.render(rgba, pitch, w, h, stream, camera, scale);
        };
        window.resolve = [&](cudaStream_t) { return renderer.resolve(); };
        igs::run_window(model, ply, window);
    } catch (const std::exception& e) {
        std::cerr << "instantgs-viewer: " << e.what() << '\n';
        return 1;
    }
}
