#include "window.h"

#include <GLFW/glfw3.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <stdexcept>

#include "camera.h"
#include "ui.h"

namespace igs {
namespace {

// Register before ImGui so its backend chains the callbacks. Cache window geometry
// and cursor coordinates here to avoid per-frame window server queries.
struct Input {
    int w = 0, h = 0, fbw = 0, fbh = 0;
    int saved_x = 0, saved_y = 0, saved_w = 0, saved_h = 0;
    double x = 0, y = 0, wheel = 0;
    bool dirty = true, resize = false, looking = false;
    std::vector<int> keys;

    static Input& event(GLFWwindow* window) {
        auto& state = *static_cast<Input*>(glfwGetWindowUserPointer(window));
        state.dirty = true;
        return state;
    }

    void init(GLFWwindow* window) {
        glfwGetWindowSize(window, &w, &h);
        glfwGetFramebufferSize(window, &fbw, &fbh);
        glfwGetCursorPos(window, &x, &y);
        glfwSetWindowUserPointer(window, this);
        glfwSetWindowSizeCallback(window, [](GLFWwindow* win, int w, int h) {
            auto& i = event(win);
            i.w = w;
            i.h = h;
        });
        glfwSetFramebufferSizeCallback(window, [](GLFWwindow* win, int w, int h) {
            auto& i = event(win);
            i.fbw = w;
            i.fbh = h;
            i.resize = true;
        });
        glfwSetCursorPosCallback(window, [](GLFWwindow* win, double x, double y) {
            auto& i = event(win);
            i.x = x;
            i.y = y;
        });
        glfwSetKeyCallback(window, [](GLFWwindow* win, int key, int, int action, int mods) {
            auto& i = event(win);
            const int chord = GLFW_MOD_CONTROL | GLFW_MOD_ALT | GLFW_MOD_SUPER;
            if (action == GLFW_PRESS && !(mods & chord)) i.keys.push_back(key);
        });
        glfwSetScrollCallback(window, [](GLFWwindow* win, double, double dy) { event(win).wheel += dy; });
        glfwSetMouseButtonCallback(window, [](GLFWwindow* win, int, int, int) { event(win); });
        glfwSetWindowFocusCallback(window, [](GLFWwindow* win, int) { event(win); });
        glfwSetCursorEnterCallback(window, [](GLFWwindow* win, int) { event(win); });
    }

    void fullscreen(GLFWwindow* window) {
        if (glfwGetWindowMonitor(window)) {
            glfwSetWindowMonitor(window, nullptr, saved_x, saved_y, saved_w, saved_h, GLFW_DONT_CARE);
            return;
        }
        glfwGetWindowPos(window, &saved_x, &saved_y);
        glfwGetWindowSize(window, &saved_w, &saved_h);
        int count = 0;
        GLFWmonitor** monitors = glfwGetMonitors(&count);
        if (!count) return;
        auto overlap = [&](GLFWmonitor* monitor) {
            int mx, my, mw, mh;
            glfwGetMonitorWorkarea(monitor, &mx, &my, &mw, &mh);
            return std::max(std::min(saved_x + saved_w, mx + mw) - std::max(saved_x, mx), 0) *
                   std::max(std::min(saved_y + saved_h, my + mh) - std::max(saved_y, my), 0);
        };
        GLFWmonitor* monitor = *std::max_element(monitors, monitors + count, [&](GLFWmonitor* a, GLFWmonitor* b) {
            return overlap(a) < overlap(b);
        });
        if (const auto* mode = glfwGetVideoMode(monitor))
            glfwSetWindowMonitor(window, monitor, 0, 0, mode->width, mode->height, mode->refreshRate);
    }

    bool drawable() const { return w > 0 && h > 0 && fbw > 0 && fbh > 0; }
};

struct Navigation {
    FreeCamera free;
    FollowCamera follow;

    void apply(Action action, Panel& panel) {
        const bool following = panel.camera == CameraMode::Follow;
        switch (action) {
            case Action::ToggleCamera:
                if (following) free.set_pose(follow.pose());
                panel.camera = following ? CameraMode::Free : CameraMode::Follow;
                break;
            case Action::TogglePause:
                if (following) follow.paused = !follow.paused;
                break;
            case Action::Previous:
            case Action::Next:
            case Action::Snap:
                if (!following || action == Action::Snap) follow.snap_nearest(following ? follow.pose() : free.pose);
                if (action != Action::Snap) follow.step(action == Action::Next ? 1 : -1);
                panel.camera = CameraMode::Follow;
                break;
            case Action::Jump: follow.jump_to(panel.camera_index); break;
            case Action::None: break;
        }
    }

    void keys(GLFWwindow* window, Input& input, Panel& panel, Overlay& overlay) {
        for (int key : input.keys) {
            switch (key) {
                case GLFW_KEY_ESCAPE: {
                    const bool popup = overlay.close_popup();
                    if (!popup && glfwGetWindowMonitor(window)) input.fullscreen(window);
                    else glfwSetWindowShouldClose(window, !popup);
                    break;
                }
                case GLFW_KEY_F11: input.fullscreen(window); break;
                case GLFW_KEY_H: panel.hidden = !panel.hidden; break;
                case GLFW_KEY_C: panel.cameras = !panel.cameras; break;
                case GLFW_KEY_V: apply(Action::ToggleCamera, panel); break;
                case GLFW_KEY_SPACE: apply(Action::TogglePause, panel); break;
                case GLFW_KEY_P: apply(Action::Snap, panel); break;
                case GLFW_KEY_LEFT: apply(Action::Previous, panel); break;
                case GLFW_KEY_RIGHT: apply(Action::Next, panel); break;
            }
        }
        input.keys.clear();
    }

    void advance(GLFWwindow* window, Input& input, const Panel& panel, bool mouse_taken, double dt,
                 double prev_x, double prev_y) {
        const bool looking = panel.camera == CameraMode::Free && (input.looking || !mouse_taken) &&
                             glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
        if (looking != input.looking) {
            glfwSetInputMode(window, GLFW_CURSOR, looking ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
            glfwGetCursorPos(window, &input.x, &input.y);
            input.looking = looking;
        } else if (looking) {
            free.look(input.x - prev_x, input.y - prev_y);
        }
        if (looking && input.wheel) free.scale_speed(input.wheel);
        input.wheel = 0;
        if (panel.camera == CameraMode::Follow) {
            follow.advance(dt);
            return;
        }
        auto held = [&](int key) { return glfwGetKey(window, key) == GLFW_PRESS; };
        const bool chord = held(GLFW_KEY_LEFT_CONTROL) || held(GLFW_KEY_RIGHT_CONTROL) || held(GLFW_KEY_LEFT_ALT) ||
                           held(GLFW_KEY_RIGHT_ALT) || held(GLFW_KEY_LEFT_SUPER) || held(GLFW_KEY_RIGHT_SUPER);
        auto down = [&](int key) { return !chord && held(key); };
        free.move(down(GLFW_KEY_W) - down(GLFW_KEY_S), down(GLFW_KEY_D) - down(GLFW_KEY_A),
                  down(GLFW_KEY_E) - down(GLFW_KEY_Q), dt, down(GLFW_KEY_LEFT_SHIFT) || down(GLFW_KEY_RIGHT_SHIFT));
        const int roll = down(GLFW_KEY_O) - down(GLFW_KEY_U);
        if (roll) free.roll_by(roll * 0.8 * dt);
    }
};

[[noreturn]] void glfw_fail(const std::string& operation) {
    const char* text = nullptr;
    glfwGetError(&text);
    throw std::runtime_error(operation + ": " + (text ? text : "unknown GLFW error"));
}

struct Window {
    GLFWwindow* handle = nullptr;
    VkCore vk;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    Presenter presenter;
    Graphics graphics;
    Overlay overlay;
    Input input;
    std::vector<Point> points;

    ~Window() {
        if (vk.device) vkDeviceWaitIdle(vk.device);
        overlay.shutdown();
        graphics.destroy();
        presenter.destroy();
        if (surface) vkDestroySurfaceKHR(vk.instance, surface, nullptr);
        vk.destroy();
        if (handle) glfwDestroyWindow(handle);
        glfwTerminate();
    }

    void init(const ModelFolder& model, const PlyGaussians& ply, const WindowSpec& spec) {
        if (!glfwInit()) glfw_fail("glfwInit");
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        handle = glfwCreateWindow(spec.width, spec.height, "instantgs-viewer", nullptr, nullptr);
        if (!handle) glfw_fail("glfwCreateWindow");
        input.init(handle);
        uint32_t count = 0;
        const char** exts = glfwGetRequiredInstanceExtensions(&count);
        if (!exts) glfw_fail("glfwGetRequiredInstanceExtensions");
        vk.create_instance(std::vector<const char*>(exts, exts + count));
        vk_check(glfwCreateWindowSurface(vk.instance, handle, nullptr, &surface), "glfwCreateWindowSurface");
        vk.create_device(spec.device, surface);
        presenter.init_window(vk, surface, input.fbw, input.fbh);
        graphics.init(vk, model, ply, points);
        overlay.init(handle, vk, presenter);
    }
};

struct RenderRate {
    uint64_t first = 0, last = UINT64_MAX;
    double start = 0, ms = 0;
    int count = 0;

    void reset(Panel& panel, uint64_t next_frame) {
        panel.fps = 0;
        *this = {};
        first = next_frame;
        start = glfwGetTime();
    }

    void update(Panel& panel, const FrameTiming& timing, double now) {
        if (timing.frame >= first && timing.frame != last && timing.render_ms > 0 && panel.mode == GraphicsMode::Splats) {
            last = timing.frame;
            ms += timing.render_ms;
            ++count;
        }
        if (now - start >= .1) {
            if (count) panel.fps = 1000.0 * count / ms;
            start = now;
            ms = 0;
            count = 0;
        }
    }
};

}  // namespace

void run_window(const ModelFolder& model, const PlyGaussians& ply, const WindowSpec& spec) {
    Navigation nav;
    nav.follow.build(model.train_cameras, model.cameras_extent);
    nav.free.reset(model.train_cameras.front(), model.cameras_extent);
    nav.free.level_up(model.train_cameras);
    const auto path = model.model_path + "/input.ply";
    Panel panel;
    panel.gaussians = ply.count;
    panel.camera_count = model.train_cameras.size();
    std::error_code ec;
    panel.points_available = std::filesystem::is_regular_file(path, ec);

    Window window;
    window.init(model, ply, spec);
    auto& input = window.input;
    auto& pr = window.presenter;
    auto& overlay = window.overlay;
    GLFWwindow* handle = window.handle;
    RenderRate rate;
    WinFrame current;
    bool open = false, pending_splats = false;
    const ResolveFn no_resolve;
    auto finish = [&] {
        if (!open) return;
        pr.submit(current, pending_splats ? spec.resolve : no_resolve);
        if (!pr.present(current)) input.resize = true;
        open = false;
    };
    GraphicsFrame draw{&window.graphics};
    const RenderFn render = [&](void* rgba, size_t pitch, int w, int h, cudaStream_t stream) {
        spec.render(rgba, pitch, w, h, stream, draw.camera, panel.scale);
    };
    const RenderFn no_render;
    const OverlayFn record = [&](VkCommandBuffer cb) { if (!panel.hidden) overlay.record(cb); };
    double previous = glfwGetTime(), last_ui = previous;
    rate.start = previous;
    while (!glfwWindowShouldClose(handle)) {
        const double x = input.x, y = input.y;
        glfwPollEvents();
        nav.keys(handle, input, panel, overlay);
        if (glfwWindowShouldClose(handle)) break;
        if (!input.drawable()) {
            finish();
            glfwWaitEvents();
            previous = glfwGetTime();
            continue;
        }
        if (input.resize) {
            finish();
            pr.resize(input.fbw, input.fbh);
            rate.reset(panel, current.frame + 1);
            overlay.set_image_count(pr.min_image_count());
            input.resize = false;
            input.dirty = true;
        }
        const double now = glfwGetTime();
        nav.advance(handle, input, panel, !panel.hidden && overlay.wants_mouse(), std::min(now - previous, .1), x, y);
        previous = now;
        if (input.dirty || now - last_ui >= 1.0 / 30) {
            panel.paused = nav.follow.paused;
            const auto key = nav.follow.paused ? nav.follow.at_key() : -1;
            panel.camera_index = key >= 0 ? size_t(key) : nav.follow.key_before();
            const float old_scale = panel.scale;
            const auto old_mode = panel.mode;
            const auto action = overlay.build(panel, input.w, input.h, pr.width(), pr.height(), now - last_ui);
            nav.apply(action, panel);
            input.dirty = action != Action::None;
            last_ui = now;
            // Finish any redraw that still needs the old Gaussian scale.
            if (old_scale != panel.scale || old_mode != panel.mode) {
                finish();
                if (panel.mode == GraphicsMode::Points && window.points.empty()) {
                    try {
                        window.points = load_points(path);
                        if (window.points.empty()) throw std::runtime_error(path + ": vertex count must be at least 1, got 0");
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "Initial Points unavailable: %s\n", e.what());
                        panel.points_available = false;
                        panel.mode = old_mode;
                    }
                }
                rate.reset(panel, current.frame + 1);
                input.dirty = true;
                if (input.resize) continue;
            }
        }

        draw.camera = camera_of(panel.camera == CameraMode::Free ? nav.free.pose : nav.follow.pose(),
                                pr.width(), pr.height());
        draw.mode = panel.mode;
        draw.show_cameras = panel.cameras;
        draw.point_size = 2;
        draw.ellipsoid_scale = panel.scale;
        const bool splats = panel.mode == GraphicsMode::Splats;
        // Queue the next render before waiting for the previous pair count.
        WinFrame next;
        pr.begin(next, splats ? render : no_render);
        finish();
        pr.acquire_record(next, record, draw);
        current = next;
        open = true;
        pending_splats = splats;
        if (current.out_of_date || input.resize) finish();
        rate.update(panel, pr.last_timing(), now);
    }
    finish();
    pr.drain();
}

}  // namespace igs
