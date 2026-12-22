#pragma once
#include <functional>
#include <vector>

#include "graphics.h"

namespace igs {

struct FrameTiming {
    double render_ms = -1;    // CUDA events around the renderer call (GPU time)
    uint64_t frame = 0;
};

// Renders one frame into (device pointer, pitch, width, height) on the stream.
using RenderFn = std::function<void(void* rgba, size_t pitch, int width, int height, cudaStream_t stream)>;
using OverlayFn = std::function<void(VkCommandBuffer cb)>;
// Called after the render's host work and before the frame is read (deferred pair count: waits, redraws on overflow).
// Returns true when it enqueued more work for the frame (a redraw).
using ResolveFn = std::function<bool(cudaStream_t stream)>;

// A window frame between its split steps (begin, acquire_record, submit, present).
struct WinFrame {
    uint64_t frame = 0;
    int slot = 0;
    uint32_t image = 0;
    bool out_of_date = false;   // acquire reported the swapchain out of date: submit signals the timelines only
    uint64_t ready = 0;         // CUDA timeline value for this render or its redraw
};

class Presenter {
public:
    static constexpr int kFrames = 6;
    int frames_in_flight() const { return kFrames; }

    // The swapchain on surface at (width, height), in FIFO order (vertical sync).
    void init_window(VkCore& vk, VkSurfaceKHR surface, int width, int height);
    void destroy();

    // Begin N+1 before submitting N so its render overlaps the deferred count check.
    // Acquire waits for the old slot fence before recording new commands.
    void begin(WinFrame& f, const RenderFn& render);
    void acquire_record(WinFrame& f, const OverlayFn& overlay, const GraphicsFrame& draw = {});
    void submit(WinFrame& f, const ResolveFn& resolve);      // the renderer's resolve, then the copy's submit
    bool present(WinFrame& f);                               // false: out of date or suboptimal (resize)
    void drain();   // waits for every frame in flight
    void resize(int width, int height);

    const FrameTiming& last_timing() const { return last_; }
    int width() const { return width_; }
    int height() const { return height_; }
    VkRenderPass render_pass() const { return render_pass_; }
    uint32_t image_count() const { return (uint32_t)images_.size(); }
    uint32_t min_image_count() const { return min_images_; }

private:
    VkCore* vk_ = nullptr;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkFormat format_ = VK_FORMAT_UNDEFINED;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    uint32_t min_images_ = 0;
    std::vector<VkImage> images_;
    std::vector<VkImageView> views_;
    std::vector<VkFramebuffer> framebuffers_;
    std::vector<VkSemaphore> render_done_;   // per swapchain image
    VkRenderPass render_pass_ = VK_NULL_HANDLE;

    GraphicsTarget graphics_target_;
    void record_scene(VkCommandBuffer cb, const WinFrame& frame, VkImage target, const GraphicsFrame& draw);

    SharedImage shared_[kFrames];
    // CUDA signals each render and redraw. Vulkan signals frame + 1 after the blit.
    TimelineSync rendered_, copied_;
    uint64_t rendered_count_ = 0;
    cudaStream_t stream_ = nullptr;
    int width_ = 0, height_ = 0;

    struct Slot {
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkSemaphore acquired = VK_NULL_HANDLE;
        bool pending = false;
        bool rendered = false;
        uint64_t frame = 0;
    };
    Slot slots_[kFrames];
    // Begin records new events before acquire retires the previous use of this slot.
    static constexpr int kRing = 2 * kFrames;
    cudaEvent_t ev_start_[kRing] = {}, ev_end_[kRing] = {};
    uint64_t frame_ = 0;
    FrameTiming last_;

    void create_frames();
    void create_swapchain(int width, int height);
    void destroy_swapchain();
    // Waits the slot's fence and harvests its timings.
    void retire(Slot& s);
    uint64_t signal_rendered();
    void record_copy(VkCommandBuffer cb, int slot, VkImage target);
    // Submits cb (or nothing) waiting for rendered >= wait_value and signalling frame's copy.
    void queue_submit(VkCommandBuffer cb, VkFence fence, uint64_t frame, uint64_t wait_value, VkSemaphore wait_binary,
                      VkSemaphore signal_binary);
};

}  // namespace igs
