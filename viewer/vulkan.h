#pragma once
// CUDA writes exportable linear RGBA8 images. Two timeline semaphores order renders and Vulkan blits.
#include <vulkan/vulkan.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace igs {

void vk_check(VkResult r, const char* what);
void cuda_check(cudaError_t e, const char* what);

struct VkCore {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    PFN_vkGetMemoryFdKHR get_memory_fd = nullptr;
    PFN_vkGetSemaphoreFdKHR get_semaphore_fd = nullptr;

    // instance_extensions: e.g. GLFW's surface extensions.
    void create_instance(const std::vector<const char*>& instance_extensions);
    // The physical device whose deviceUUID equals the CUDA device's; surface != null also needs present support.
    void create_device(int cuda_device, VkSurfaceKHR surface);
    uint32_t memory_type(uint32_t bits, VkMemoryPropertyFlags flags) const;
    void destroy();
};

// R8G8B8A8_UNORM, linear tiling, rows `pitch` bytes apart in memory CUDA maps as one buffer.
struct SharedImage {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize pitch = 0;
    cudaExternalMemory_t ext = nullptr;
    void* cuda_base = nullptr;
    void* cuda_ptr = nullptr;   // the first pixel

    void create(VkCore& vk, int w, int h);
    void destroy(VkCore& vk);
};

struct TimelineSync {
    VkSemaphore semaphore = VK_NULL_HANDLE;
    cudaExternalSemaphore_t ext = nullptr;

    void create(VkCore& vk);
    void cuda_wait(uint64_t v, cudaStream_t s) const;
    void cuda_signal(uint64_t v, cudaStream_t s) const;
    void destroy(VkCore& vk);
};

// The shared image's queue-family acquire from CUDA (before the copy) or release back (after it).
void shared_image_barrier(VkCommandBuffer cb, const VkCore& vk, VkImage image, bool acquire);

}  // namespace igs
