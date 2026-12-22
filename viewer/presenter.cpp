#include "presenter.h"

#include <algorithm>

namespace igs {
namespace {

void image_barrier(VkCommandBuffer cb, VkImage image, VkImageLayout from, VkImageLayout to, VkAccessFlags src_access,
                   VkAccessFlags dst_access, VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = from;
    b.newLayout = to;
    b.srcAccessMask = src_access;
    b.dstAccessMask = dst_access;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cb, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &b);
}

bool blit_dst_ok(VkPhysicalDevice phys, VkFormat f) {
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(phys, f, &fp);
    return (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) != 0;
}

}  // namespace

void Presenter::create_frames() {
    cuda_check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate");
    rendered_.create(*vk_);
    copied_.create(*vk_);
    for (Slot& s : slots_) {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = vk_->pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        vk_check(vkAllocateCommandBuffers(vk_->device, &ai, &s.cb), "vkAllocateCommandBuffers");
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        vk_check(vkCreateFence(vk_->device, &fi, nullptr, &s.fence), "vkCreateFence");
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        vk_check(vkCreateSemaphore(vk_->device, &si, nullptr, &s.acquired), "vkCreateSemaphore");
    }
    for (int i = 0; i < kRing; ++i) {
        cuda_check(cudaEventCreate(&ev_start_[i]), "cudaEventCreate");
        cuda_check(cudaEventCreate(&ev_end_[i]), "cudaEventCreate");
    }
}

void Presenter::init_window(VkCore& vk, VkSurfaceKHR surface, int width, int height) {
    vk_ = &vk;
    surface_ = surface;
    uint32_t n = 0;
    vk_check(vkGetPhysicalDeviceSurfaceFormatsKHR(vk.phys, surface, &n, nullptr), "surface formats");
    std::vector<VkSurfaceFormatKHR> formats(n);
    vk_check(vkGetPhysicalDeviceSurfaceFormatsKHR(vk.phys, surface, &n, formats.data()), "surface formats");
    // A UNORM target: the renderer's bytes are display values already (an sRGB target would re-encode them).
    for (VkFormat want : {VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM})
        for (const auto& f : formats)
            if (format_ == VK_FORMAT_UNDEFINED && f.format == want && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR
                && blit_dst_ok(vk.phys, want))
                format_ = want;
    if (format_ == VK_FORMAT_UNDEFINED)
        throw std::runtime_error("the surface offers no B8G8R8A8_UNORM / R8G8B8A8_UNORM format a blit can write");

    VkAttachmentDescription att{};
    att.format = format_;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    att.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &ref;
    VkSubpassDependency dep{};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass = 0;
    dep.srcStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT;
    dep.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    VkRenderPassCreateInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rp.attachmentCount = 1;
    rp.pAttachments = &att;
    rp.subpassCount = 1;
    rp.pSubpasses = &sub;
    rp.dependencyCount = 1;
    rp.pDependencies = &dep;
    vk_check(vkCreateRenderPass(vk.device, &rp, nullptr, &render_pass_), "vkCreateRenderPass");

    create_frames();
    create_swapchain(width, height);
}

void Presenter::create_swapchain(int width, int height) {
    VkSurfaceCapabilitiesKHR caps;
    vk_check(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(vk_->phys, surface_, &caps), "surface capabilities");
    if (!(caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT))
        throw std::runtime_error("swapchain images cannot be a transfer destination here");
    VkExtent2D extent = caps.currentExtent;
    if (extent.width == 0xFFFFFFFFu) {
        extent.width = std::clamp((uint32_t)width, caps.minImageExtent.width, caps.maxImageExtent.width);
        extent.height = std::clamp((uint32_t)height, caps.minImageExtent.height, caps.maxImageExtent.height);
    }
    width_ = (int)extent.width;
    height_ = (int)extent.height;
    min_images_ = caps.minImageCount + 3;
    if (caps.maxImageCount > 0) min_images_ = std::min(min_images_, caps.maxImageCount);
    VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    ci.surface = surface_;
    ci.minImageCount = min_images_;
    ci.imageFormat = format_;
    ci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    ci.imageExtent = extent;
    ci.imageArrayLayers = 1;
    ci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.preTransform = caps.currentTransform;
    ci.compositeAlpha = (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR)
                            ? VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
                            : (VkCompositeAlphaFlagBitsKHR)(caps.supportedCompositeAlpha & -caps.supportedCompositeAlpha);
    ci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    ci.clipped = VK_TRUE;
    vk_check(vkCreateSwapchainKHR(vk_->device, &ci, nullptr, &swapchain_), "vkCreateSwapchainKHR");
    uint32_t n = 0;
    vk_check(vkGetSwapchainImagesKHR(vk_->device, swapchain_, &n, nullptr), "swapchain images");
    images_.resize(n);
    vk_check(vkGetSwapchainImagesKHR(vk_->device, swapchain_, &n, images_.data()), "swapchain images");
    for (VkImage img : images_) {
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = img;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = format_;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView view;
        vk_check(vkCreateImageView(vk_->device, &vi, nullptr, &view), "vkCreateImageView");
        views_.push_back(view);
        VkFramebufferCreateInfo fi{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fi.renderPass = render_pass_;
        fi.attachmentCount = 1;
        fi.pAttachments = &view;
        fi.width = extent.width;
        fi.height = extent.height;
        fi.layers = 1;
        VkFramebuffer fb;
        vk_check(vkCreateFramebuffer(vk_->device, &fi, nullptr, &fb), "vkCreateFramebuffer");
        framebuffers_.push_back(fb);
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkSemaphore sem;
        vk_check(vkCreateSemaphore(vk_->device, &si, nullptr, &sem), "vkCreateSemaphore");
        render_done_.push_back(sem);
    }
    for (SharedImage& im : shared_) im.create(*vk_, width_, height_);
}

void Presenter::destroy_swapchain() {
    graphics_target_.destroy(vk_->device);
    for (VkFramebuffer f : framebuffers_) vkDestroyFramebuffer(vk_->device, f, nullptr);
    for (VkImageView v : views_) vkDestroyImageView(vk_->device, v, nullptr);
    for (VkSemaphore s : render_done_) vkDestroySemaphore(vk_->device, s, nullptr);
    framebuffers_.clear();
    views_.clear();
    render_done_.clear();
    images_.clear();
    if (swapchain_) vkDestroySwapchainKHR(vk_->device, swapchain_, nullptr);
    swapchain_ = VK_NULL_HANDLE;
    for (SharedImage& im : shared_) im.destroy(*vk_);
}

void Presenter::resize(int width, int height) {
    vkDeviceWaitIdle(vk_->device);
    cuda_check(cudaStreamSynchronize(stream_), "cudaStreamSynchronize (resize)");
    drain();
    destroy_swapchain();
    create_swapchain(width, height);
}

void Presenter::retire(Slot& s) {
    if (!s.pending) return;
    vk_check(vkWaitForFences(vk_->device, 1, &s.fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    if (s.frame >= last_.frame) {
        last_ = {-1, s.frame};
        if (s.rendered) {
            const int r = s.frame % kRing;
            float ms = 0;
            cuda_check(cudaEventElapsedTime(&ms, ev_start_[r], ev_end_[r]), "cudaEventElapsedTime");
            last_.render_ms = ms;
        }
    }
    s.pending = false;
}

uint64_t Presenter::signal_rendered() {
    rendered_.cuda_signal(++rendered_count_, stream_);
    return rendered_count_;
}

void Presenter::record_copy(VkCommandBuffer cb, int slot, VkImage target) {
    const VkImage src = shared_[slot].image;
    shared_image_barrier(cb, *vk_, src, true);
    image_barrier(cb, target, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                  VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkImageBlit region{};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.srcOffsets[1] = {width_, height_, 1};
    region.dstOffsets[1] = {width_, height_, 1};
    vkCmdBlitImage(cb, src, VK_IMAGE_LAYOUT_GENERAL, target, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region,
                   VK_FILTER_NEAREST);
    shared_image_barrier(cb, *vk_, src, false);
}

void Presenter::queue_submit(VkCommandBuffer cb, VkFence fence, uint64_t frame, uint64_t wait_value,
                             VkSemaphore wait_binary, VkSemaphore signal_binary) {
    const uint64_t value = frame + 1;
    VkSemaphore waits[2], signals[2];
    uint64_t wait_values[2], signal_values[2];
    VkPipelineStageFlags stages[2] = {VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT};
    uint32_t nw = 0, ns = 0;
    if (wait_binary) {
        waits[nw] = wait_binary;
        wait_values[nw++] = 0;
    }
    if (wait_value) {
        waits[nw] = rendered_.semaphore;
        wait_values[nw++] = wait_value;
    }
    if (signal_binary) {
        signals[ns] = signal_binary;
        signal_values[ns++] = 0;
    }
    signals[ns] = copied_.semaphore;
    signal_values[ns++] = value;
    VkTimelineSemaphoreSubmitInfo ti{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    ti.waitSemaphoreValueCount = nw;
    ti.pWaitSemaphoreValues = wait_values;
    ti.signalSemaphoreValueCount = ns;
    ti.pSignalSemaphoreValues = signal_values;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.pNext = &ti;
    si.waitSemaphoreCount = nw;
    si.pWaitSemaphores = waits;
    si.pWaitDstStageMask = stages;
    si.commandBufferCount = cb ? 1 : 0;
    si.pCommandBuffers = cb ? &cb : nullptr;
    si.signalSemaphoreCount = ns;
    si.pSignalSemaphores = signals;
    vk_check(vkResetFences(vk_->device, 1, &fence), "vkResetFences");
    vk_check(vkQueueSubmit(vk_->queue, 1, &si, fence), "vkQueueSubmit");
}

void Presenter::begin(WinFrame& f, const RenderFn& render) {
    f = WinFrame{};
    f.frame = frame_++;
    f.slot = f.frame % kFrames;
    if (!render) return;
    // Wait on the GPU for the last blit from this shared image.
    if (f.frame >= kFrames) copied_.cuda_wait(f.frame - kFrames + 1, stream_);
    const int r = f.frame % kRing;
    SharedImage& im = shared_[f.slot];
    cuda_check(cudaEventRecord(ev_start_[r], stream_), "cudaEventRecord");
    render(im.cuda_ptr, (size_t)im.pitch, width_, height_, stream_);
    cuda_check(cudaEventRecord(ev_end_[r], stream_), "cudaEventRecord");
    f.ready = signal_rendered();
}

void Presenter::record_scene(VkCommandBuffer cb, const WinFrame& f, VkImage target, const GraphicsFrame& draw) {
    if ((draw.mode == GraphicsMode::Splats) != (f.ready != 0))
        throw std::runtime_error("CUDA render callback must match the graphics mode");
    if (f.ready) {
        record_copy(cb, f.slot, target);
        if (!draw.show_cameras) return;
    } else {
        image_barrier(cb, target, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                      VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    }
    if (!draw.graphics) throw std::runtime_error("graphics scene missing");
    const VkExtent2D size{(uint32_t)width_, (uint32_t)height_};
    if (!graphics_target_.pass) graphics_target_.create(*vk_, format_, size, views_);
    draw.graphics->record(cb, draw, graphics_target_, f.image, size);
}

void Presenter::acquire_record(WinFrame& f, const OverlayFn& overlay, const GraphicsFrame& draw) {
    Slot& s = slots_[f.slot];
    retire(s);
    s.frame = f.frame;
    VkResult r = vkAcquireNextImageKHR(vk_->device, swapchain_, UINT64_MAX, s.acquired, VK_NULL_HANDLE, &f.image);
    if (r == VK_ERROR_OUT_OF_DATE_KHR) {
        f.out_of_date = true;
        return;
    }
    if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) vk_check(r, "vkAcquireNextImageKHR");
    vk_check(vkResetCommandBuffer(s.cb, 0), "vkResetCommandBuffer");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(s.cb, &bi), "vkBeginCommandBuffer");
    record_scene(s.cb, f, images_[f.image], draw);
    VkRenderPassBeginInfo rb{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    rb.renderPass = render_pass_;
    rb.framebuffer = framebuffers_[f.image];
    rb.renderArea.extent = {(uint32_t)width_, (uint32_t)height_};
    vkCmdBeginRenderPass(s.cb, &rb, VK_SUBPASS_CONTENTS_INLINE);
    if (overlay) overlay(s.cb);
    vkCmdEndRenderPass(s.cb);
    vk_check(vkEndCommandBuffer(s.cb), "vkEndCommandBuffer");
}

void Presenter::submit(WinFrame& f, const ResolveFn& resolve) {
    Slot& s = slots_[f.slot];
    // Only a redraw moves this frame's wait past the next frame's render.
    s.rendered = f.ready != 0;
    if (s.rendered && resolve && resolve(stream_)) f.ready = signal_rendered();
    // An out-of-date frame still signals its copy value, so the timelines stay in step.
    if (f.out_of_date) queue_submit(VK_NULL_HANDLE, s.fence, f.frame, f.ready, VK_NULL_HANDLE, VK_NULL_HANDLE);
    else queue_submit(s.cb, s.fence, f.frame, f.ready, s.acquired, render_done_[f.image]);
    s.pending = true;
}

bool Presenter::present(WinFrame& f) {
    if (f.out_of_date) return false;
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &render_done_[f.image];
    pi.swapchainCount = 1;
    pi.pSwapchains = &swapchain_;
    pi.pImageIndices = &f.image;
    const VkResult r = vkQueuePresentKHR(vk_->queue, &pi);
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) return false;
    vk_check(r, "vkQueuePresentKHR");
    return true;
}

void Presenter::drain() {
    for (Slot& s : slots_) retire(s);
}

void Presenter::destroy() {
    if (vk_ == nullptr) return;
    vkDeviceWaitIdle(vk_->device);
    if (stream_) cudaStreamSynchronize(stream_);
    destroy_swapchain();
    for (Slot& s : slots_) {
        if (s.fence) vkDestroyFence(vk_->device, s.fence, nullptr);
        if (s.acquired) vkDestroySemaphore(vk_->device, s.acquired, nullptr);
        if (s.cb) vkFreeCommandBuffers(vk_->device, vk_->pool, 1, &s.cb);
        s = Slot{};
    }
    for (int i = 0; i < kRing; ++i) {
        if (ev_start_[i]) cudaEventDestroy(ev_start_[i]);
        if (ev_end_[i]) cudaEventDestroy(ev_end_[i]);
        ev_start_[i] = ev_end_[i] = nullptr;
    }
    if (render_pass_) vkDestroyRenderPass(vk_->device, render_pass_, nullptr);
    rendered_.destroy(*vk_);
    copied_.destroy(*vk_);
    if (stream_) cudaStreamDestroy(stream_);
    render_pass_ = VK_NULL_HANDLE;
    stream_ = nullptr;
    vk_ = nullptr;
    frame_ = rendered_count_ = 0;
    last_ = {};
}

}  // namespace igs
