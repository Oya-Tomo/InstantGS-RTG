#include "ui.h"

#include <GLFW/glfw3.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>

#include "presenter.h"
#include "vulkan.h"
#include "backends/imgui_impl_glfw.h"
#include "backends/imgui_impl_vulkan.h"
#include "imgui.h"
#include "imgui_internal.h"

namespace igs {

namespace {
constexpr ImU32 white = IM_COL32(248,250,253,255), grey = IM_COL32(185,194,202,255);
constexpr ImU32 mint = IM_COL32(123,233,205,255), line = IM_COL32(255,255,255,36), soft = IM_COL32(255,255,255,19);

OverlayFonts load_overlay_fonts(const std::string& dir) {
    auto load = [&](const char* file, float size) {
        const auto path = dir + "/" + file;
        if (std::filesystem::is_regular_file(path))
            if (auto* font = ImGui::GetIO().Fonts->AddFontFromFileTTF(path.c_str(), size)) return font;
        throw std::runtime_error(std::string(std::strerror(ENOENT)) + ": '" + path + "'");
    };
    return {load("Inter-Regular.ttf", 13), load("Inter-SemiBold.ttf", 24)};
}

static std::string grouped(int64_t value) {
    auto text = std::to_string(value);
    for (size_t i = text.size(); i > 3; i -= 3) text.insert(i - 3, ",");
    return text;
}

static const char* mode_name(GraphicsMode mode) {
    switch (mode) {
        case GraphicsMode::Points: return "Initial Points";
        case GraphicsMode::Ellipsoids: return "Ellipsoids";
        default: return "Splats";
    }
}

Action overlay_layout(const OverlayFonts& fonts, Panel& p, int width, int height) {
    using namespace ImGui;
    const bool follow = p.camera == CameraMode::Follow;
    const float h = !p.expanded ? 107 : p.help ? 435 : follow ? 365 : 306;
    const auto screen = GetIO().DisplaySize;
    const float k = std::min({1.f, screen.x / 246, screen.y / (h + 32)});
    const float x = screen.x - 230 * k, y = 16 * k;
    auto at = [&](float a, float b) { return ImVec2(x + a*k, y + b*k); };
    SetNextWindowPos(at(-6,-6));
    SetNextWindowSize({226*k, (h+14)*k});
    PushStyleVar(ImGuiStyleVar_WindowPadding, {0,0});
    Begin("InstantGS", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
          ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBackground);
    PopStyleVar();
    auto* d = GetWindowDrawList();
    auto button = [&](const char* id, float a, float b, float w, float ht) {
        SetCursorScreenPos(at(a,b));
        return InvisibleButton(id, {w*k, ht*k});
    };
    auto box = [&](float a, float b, float w, float ht, float r, ImU32 c) {
        d->AddRectFilled(at(a,b), at(a+w,b+ht), c, r*k);
    };
    auto text = [&](float a, float b, const std::string& s, float size = 13, ImU32 color = white,
                    int align = 0, bool bold = false) {
        auto* font = bold ? fonts.semibold : fonts.regular;
        const float len = font->CalcTextSizeA(size*k, 999, 0, s.c_str()).x;
        ImVec2 pos = at(a,b-size*.5f);
        pos.x = std::round(pos.x - align*len*.5f);
        pos.y = std::round(pos.y);
        d->AddText(font, size*k, pos, color, s.c_str());
    };
    auto stroke = [&](float a, float b, float c, float e, ImU32 col = grey, float weight = 1.5f) {
        d->AddLine(at(a,b), at(c,e), col, weight*k);
    };
    auto chevron = [&](float a, float b, int dir) {
        stroke(a-4,b-dir*2,a,b+dir*2);
        stroke(a,b+dir*2,a+4,b-dir*2);
    };

    auto track = [&](float b, float value) {
        box(15,b-1,182,3,1.5,line);
        box(15,b-1,182*value,3,1.5,mint);
        d->AddCircleFilled(at(15+182*value,b),5*k,white);
    };
    auto dragged = [&] { return std::clamp((GetIO().MousePos.x - x - 15*k) / (182*k), 0.f, 1.f); };

    Action action = Action::None;
    for (int i = 6; i > 0; --i) box(-i,2-i,214+2*i,h+2*i,13+i,IM_COL32(0,0,0,6));
    box(0,0,214,h,13,IM_COL32(15,19,25,231));
    d->AddRect(at(0,0),at(214,h),line,13*k);
    const bool timed = p.mode == GraphicsMode::Splats && p.fps > 0;
    const auto fps = timed ? grouped(std::llround(p.fps)) : "—";
    text(14,23,fps,fps.size() > 5 ? 19 : 24,white,0,true);
    text(fps.size() > 5 ? 86 : 78,26,"Render FPS",12,grey);
    box(176,10,26,26,7,soft);
    chevron(189,23,p.expanded ? -1 : 1);
    const bool toggle = button("expand",170,5,39,36);
    text(14,48,std::to_string(width) + " × " + std::to_string(height),12,grey);
    text(200,48,grouped(p.gaussians) + " Gaussians",p.gaussians >= 1000000 ? 11 : 12,grey,2);
    box(12,64,190,31,8,soft);
    box(follow ? 107 : 15,67,92,25,6,line);
    text(61,79,"Free",13,follow ? grey : white,1,true);
    text(153,79,"Follow",13,follow ? white : grey,1,true);
    if (button("free",12,64,95,31) && follow) action = Action::ToggleCamera;
    if (button("follow",107,64,95,31) && !follow) action = Action::ToggleCamera;
    if (p.expanded) stroke(14,107,200,107,line,1);
    if (p.expanded && p.help) {
        text(14,130,"Controls",15,white,0,true);
        constexpr const char* rows[][2] = {
            {"Move","W A S D"}, {"Down / up","Q   E"}, {"Look","RMB + drag"}, {"Speed","RMB + wheel"},
            {"Faster","Shift"}, {"Roll","U   O"}, {"Free / Follow","V"}, {"Pause follow","Space"},
            {"Step camera","Left / Right"}, {"Snap nearest","P"}, {"Toggle cameras","C"}, {"Hide UI","H"},
            {"Fullscreen","F11"}, {"Leave fullscreen / quit","Esc"}
        };
        float row = 152;
        for (const auto& pair : rows) {
            text(14,row,pair[0],12,grey);
            text(200,row,pair[1],12,white,2,true);
            row += 18;
        }
        text(14,415,"Back to settings",12,mint);
        if (button("back",10,402,192,26)) p.help = false;
    } else if (p.expanded) {
        text(14,133,"Mode",13,grey);
        box(73,118,128,30,6,soft);
        text(84,133,mode_name(p.mode),13,white,0,true);
        chevron(187,133,1);
        if (button("mode",73,118,128,30)) OpenPopup("modes");
        SetNextWindowPos(at(73,149));
        SetNextWindowSize({128*k,0});
        PushFont(fonts.regular, 13*k);
        PushStyleVar(ImGuiStyleVar_WindowPadding, {8*k,8*k});
        PushStyleVar(ImGuiStyleVar_ItemSpacing, {8*k,4*k});
        if (BeginPopup("modes")) {
            for (auto mode : {GraphicsMode::Splats, GraphicsMode::Points, GraphicsMode::Ellipsoids}) {
                BeginDisabled(mode == GraphicsMode::Points && !p.points_available);
                if (Selectable(mode_name(mode), p.mode == mode)) p.mode = mode;
                EndDisabled();
            }
            EndPopup();
        }
        PopStyleVar(2);
        PopFont();
        if (p.mode == GraphicsMode::Points) {
            text(14,181,"Initial SfM point cloud",13,grey);
        } else {
            button("scale",10,180,194,23);
            if (IsItemActive() && !p.resetting_scale)
                p.scale = std::max(dragged(), .01f);
            if (IsItemHovered() && IsMouseDoubleClicked(0)) {
                p.resetting_scale = true;
                p.scale = 1;
            }
            if (!IsMouseDown(0)) p.resetting_scale = false;
            char value[16];
            std::snprintf(value,sizeof(value),"%.2f",p.scale);
            text(14,169,"Scale",13,grey);
            text(200,169,value,13,white,2,true);
            track(191,p.scale);
        }
        text(14,220,"Training cameras");
        if (button("cameras",12,205,190,30)) p.cameras = !p.cameras;
        box(169,211,31,18,9,p.cameras ? mint : IM_COL32(255,255,255,53));
        d->AddCircleFilled(at(p.cameras ? 191 : 178,220),6*k,p.cameras ? IM_COL32(15,19,25,255) : white);
        box(13,241,102,26,6,soft);
        text(64,254,"Snap nearest",12,white,1,true);
        if (button("snap",13,241,102,26)) action = Action::Snap;
        for (int i : {-1,1}) {
            const float a = 160 + 21*i;
            box(a-18,241,36,26,6,soft);
            stroke(a-2*i,250,a+2*i,254);
            stroke(a+2*i,254,a-2*i,258);
            if (button(i < 0 ? "prev" : "next",a-18,241,36,26))
                action = i < 0 ? Action::Previous : Action::Next;
        }
        if (follow) {
            if (p.paused) {
                box(14,279,3,11,1,mint);
                box(20,279,3,11,1,mint);
            } else {
                d->AddTriangleFilled(at(14,279),at(14,290),at(23,284),mint);
            }
            text(30,284,p.paused ? "Paused" : "Playing",13,mint);
            text(200,284,"Camera  " + std::to_string(p.camera_index+1) + " / " + std::to_string(p.camera_count),13,white,2);
            if (button("pause",10,272,192,22)) action = Action::TogglePause;
            button("camera",10,296,194,23);
            if (IsItemActive()) {
                const size_t index = std::lround(dragged() * (p.camera_count - 1));
                if (!p.paused || index != p.camera_index) action = Action::Jump;
                p.camera_index = index;
            }
            track(307,float(p.camera_index) / (p.camera_count - 1));
        }
        text(14,h-20,"Controls",13,mint);
        text(200,h-20,"?",13,grey,2,true);
        if (button("controls",10,h-33,192,26)) p.help = true;
    }
    if (toggle) {
        p.expanded = !p.expanded;
        p.help = false;
    }
    End();
    return action;
}
}  // namespace

static void imgui_vk_check(VkResult r) {
    vk_check(r, "ImGui Vulkan backend");
}

void Overlay::init(GLFWwindow* window, VkCore& vk, Presenter& presenter) {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::GetIO().IniFilename = nullptr;
    ImGui::StyleColorsDark();
    for (auto [id, color] : {std::pair{ImGuiCol_Text, white}, {ImGuiCol_PopupBg, IM_COL32(15,19,25,250)},
                             {ImGuiCol_Border, line}, {ImGuiCol_Header, soft},
                             {ImGuiCol_HeaderHovered, line}, {ImGuiCol_HeaderActive, line}})
        ImGui::GetStyle().Colors[id] = ImGui::ColorConvertU32ToFloat4(color);
    fonts_ = load_overlay_fonts((std::filesystem::read_symlink("/proc/self/exe").parent_path() / "fonts").string());
    if (!ImGui_ImplGlfw_InitForVulkan(window, true)) throw std::runtime_error("ImGui GLFW backend init failed");
    ImGui_ImplVulkan_InitInfo info{};
    info.ApiVersion = VK_API_VERSION_1_2;
    info.Instance = vk.instance;
    info.PhysicalDevice = vk.phys;
    info.Device = vk.device;
    info.QueueFamily = vk.queue_family;
    info.Queue = vk.queue;
    info.DescriptorPoolSize = IMGUI_IMPL_VULKAN_MINIMUM_IMAGE_SAMPLER_POOL_SIZE;
    info.MinImageCount = presenter.min_image_count() < 2 ? 2 : presenter.min_image_count();
    info.ImageCount = presenter.image_count() < info.MinImageCount ? info.MinImageCount : presenter.image_count();
    // The backend's vertex buffers rotate per recorded frame: one per frame in flight at least.
    if (info.ImageCount < (uint32_t)presenter.frames_in_flight()) info.ImageCount = (uint32_t)presenter.frames_in_flight();
    info.PipelineInfoMain.RenderPass = presenter.render_pass();
    info.PipelineInfoMain.Subpass = 0;
    info.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    info.CheckVkResultFn = imgui_vk_check;
    if (!ImGui_ImplVulkan_Init(&info)) throw std::runtime_error("ImGui Vulkan backend init failed");
    ready_ = true;
}

void Overlay::set_image_count(uint32_t min_images) {
    ImGui_ImplVulkan_SetMinImageCount(min_images < 2 ? 2 : min_images);
}

Action Overlay::build(Panel& panel, int width, int height, int fb_width, int fb_height, double elapsed) {
    ImGui_ImplVulkan_NewFrame();
    // GLFW callbacks supply input and sizes without querying the window server every frame.
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(float(width), float(height));
    io.DisplayFramebufferScale = ImVec2(float(fb_width) / width, float(fb_height) / height);
    io.DeltaTime = float(std::max(elapsed, 1e-5));
    ImGui::NewFrame();
    const Action action = panel.hidden ? Action::None : overlay_layout(fonts_, panel, fb_width, fb_height);
    ImGui::Render();
    return action;
}

void Overlay::record(VkCommandBuffer cb) { ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cb); }

bool Overlay::wants_mouse() const { return ready_ && ImGui::GetIO().WantCaptureMouse; }

bool Overlay::close_popup() {
    const bool open = !ImGui::GetCurrentContext()->OpenPopupStack.empty();
    ImGui::ClosePopupsOverWindow(nullptr, true);
    return open;
}

void Overlay::shutdown() {
    if (!ImGui::GetCurrentContext()) return;
    if (ImGui::GetIO().BackendRendererUserData) ImGui_ImplVulkan_Shutdown();
    if (ImGui::GetIO().BackendPlatformUserData) ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    ready_ = false;
}

}  // namespace igs
