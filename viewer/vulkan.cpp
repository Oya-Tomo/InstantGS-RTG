#include "vulkan.h"

#include <unistd.h>
#include <vulkan/vulkan.hpp>

#include <cstring>

namespace igs {

void vk_check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) throw std::runtime_error(std::string(what) + ": " + vk::to_string(static_cast<vk::Result>(r)));
}

void cuda_check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

void VkCore::create_instance(const std::vector<const char*>& instance_extensions) {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "instantgs-viewer";
    app.apiVersion = VK_API_VERSION_1_2;
    std::vector<const char*> ext = instance_extensions;
    ext.push_back(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &app;
    ci.enabledExtensionCount = (uint32_t)ext.size();
    ci.ppEnabledExtensionNames = ext.data();
    vk_check(vkCreateInstance(&ci, nullptr, &instance), "vkCreateInstance");
}

void VkCore::create_device(int cuda_device, VkSurfaceKHR surface) {
    cudaDeviceProp prop{};
    cuda_check(cudaGetDeviceProperties(&prop, cuda_device), "cudaGetDeviceProperties");
    uint32_t n = 0;
    vk_check(vkEnumeratePhysicalDevices(instance, &n, nullptr), "vkEnumeratePhysicalDevices");
    std::vector<VkPhysicalDevice> devs(n);
    vk_check(vkEnumeratePhysicalDevices(instance, &n, devs.data()), "vkEnumeratePhysicalDevices");
    for (VkPhysicalDevice d : devs) {
        VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &id;
        vkGetPhysicalDeviceProperties2(d, &p2);
        if (std::memcmp(id.deviceUUID, prop.uuid.bytes, VK_UUID_SIZE) == 0) {
            phys = d;
            break;
        }
    }
    if (phys == VK_NULL_HANDLE)
        throw std::runtime_error("no Vulkan device has the UUID of CUDA device " + std::to_string(cuda_device));

    uint32_t qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, nullptr);
    std::vector<VkQueueFamilyProperties> qf(qn);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, qf.data());
    bool found = false;
    for (uint32_t i = 0; i < qn && !found; ++i) {
        if (!(qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) continue;
        if (surface != VK_NULL_HANDLE) {
            VkBool32 ok = VK_FALSE;
            vk_check(vkGetPhysicalDeviceSurfaceSupportKHR(phys, i, surface, &ok), "vkGetPhysicalDeviceSurfaceSupportKHR");
            if (!ok) continue;
        }
        queue_family = i;
        found = true;
    }
    if (!found) throw std::runtime_error("no graphics queue family with required surface support");

    std::vector<const char*> ext = {VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME};
    if (surface != VK_NULL_HANDLE) ext.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f12;
    vkGetPhysicalDeviceFeatures2(phys, &f2);
    if (!f12.timelineSemaphore)
        throw std::runtime_error("the Vulkan device lacks timeline semaphores");
    VkPhysicalDeviceVulkan12Features want12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    want12.timelineSemaphore = VK_TRUE;
    const float prio = 1.0f;
    VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    q.queueFamilyIndex = queue_family;
    q.queueCount = 1;
    q.pQueuePriorities = &prio;
    VkDeviceCreateInfo ci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    ci.pNext = &want12;
    ci.queueCreateInfoCount = 1;
    ci.pQueueCreateInfos = &q;
    ci.enabledExtensionCount = (uint32_t)ext.size();
    ci.ppEnabledExtensionNames = ext.data();
    vk_check(vkCreateDevice(phys, &ci, nullptr, &device), "vkCreateDevice");
    vkGetDeviceQueue(device, queue_family, 0, &queue);
    get_memory_fd = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(device, "vkGetMemoryFdKHR");
    get_semaphore_fd = (PFN_vkGetSemaphoreFdKHR)vkGetDeviceProcAddr(device, "vkGetSemaphoreFdKHR");
    if (!get_memory_fd || !get_semaphore_fd) throw std::runtime_error("vkGetMemoryFdKHR / vkGetSemaphoreFdKHR missing");
    VkCommandPoolCreateInfo pc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pc.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pc.queueFamilyIndex = queue_family;
    vk_check(vkCreateCommandPool(device, &pc, nullptr, &pool), "vkCreateCommandPool");
}

uint32_t VkCore::memory_type(uint32_t bits, VkMemoryPropertyFlags flags) const {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & flags) == flags) return i;
    throw std::runtime_error("no Vulkan memory type with the needed properties");
}

void VkCore::destroy() {
    if (device) {
        vkDeviceWaitIdle(device);
        if (pool) vkDestroyCommandPool(device, pool, nullptr);
        vkDestroyDevice(device, nullptr);
    }
    if (instance) vkDestroyInstance(instance, nullptr);
    device = VK_NULL_HANDLE;
    instance = VK_NULL_HANDLE;
}

void SharedImage::create(VkCore& vk, int w, int h) {
    const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(vk.phys, format, &fp);
    if (!(fp.linearTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT))
        throw std::runtime_error("R8G8B8A8_UNORM linear images cannot be a blit source on this device");
    VkExternalMemoryImageCreateInfo ext_info{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
    ext_info.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.pNext = &ext_info;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = format;
    ci.extent = {(uint32_t)w, (uint32_t)h, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_LINEAR;
    ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    vk_check(vkCreateImage(vk.device, &ci, nullptr, &image), "vkCreateImage (shared)");
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(vk.device, image, &req);
    VkExportMemoryAllocateInfo export_info{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
    export_info.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    dedicated.image = image;
    export_info.pNext = &dedicated;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = &export_info;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = vk.memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    vk_check(vkAllocateMemory(vk.device, &ai, nullptr, &memory), "vkAllocateMemory (shared)");
    vk_check(vkBindImageMemory(vk.device, image, memory, 0), "vkBindImageMemory (shared)");
    VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
    VkSubresourceLayout layout;
    vkGetImageSubresourceLayout(vk.device, image, &sub, &layout);
    const VkDeviceSize offset = layout.offset;
    pitch = layout.rowPitch;
    if (pitch % 4 != 0 || offset % 4 != 0 || pitch < 4 * (VkDeviceSize)w)
        throw std::runtime_error("the shared image's row layout is not 4-byte aligned RGBA8 rows");

    VkMemoryGetFdInfoKHR fd_info{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
    fd_info.memory = memory;
    fd_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    int fd = -1;
    vk_check(vk.get_memory_fd(vk.device, &fd_info, &fd), "vkGetMemoryFdKHR");
    cudaExternalMemoryHandleDesc md{};
    md.type = cudaExternalMemoryHandleTypeOpaqueFd;
    md.handle.fd = fd;
    md.size = req.size;
    md.flags = cudaExternalMemoryDedicated;
    const cudaError_t e = cudaImportExternalMemory(&ext, &md);
    if (e != cudaSuccess) {
        close(fd);   // CUDA owns the fd only on success
        cuda_check(e, "cudaImportExternalMemory");
    }
    cudaExternalMemoryBufferDesc bd{};
    bd.offset = 0;
    bd.size = req.size;
    cuda_check(cudaExternalMemoryGetMappedBuffer(&cuda_base, ext, &bd), "cudaExternalMemoryGetMappedBuffer");
    cuda_ptr = static_cast<char*>(cuda_base) + offset;

    // UNDEFINED -> GENERAL once; afterwards the layout stays GENERAL.
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = vk.pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VkCommandBuffer cb;
    vk_check(vkAllocateCommandBuffers(vk.device, &cai, &cb), "vkAllocateCommandBuffers");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    // Released to CUDA (the external queue family), which writes it first.
    b.srcQueueFamilyIndex = vk.queue_family;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
                         1, &b);
    vkEndCommandBuffer(cb);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    vk_check(vkQueueSubmit(vk.queue, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit (layout)");
    vk_check(vkQueueWaitIdle(vk.queue), "vkQueueWaitIdle (layout)");
    vkFreeCommandBuffers(vk.device, vk.pool, 1, &cb);
}

void SharedImage::destroy(VkCore& vk) {
    if (cuda_base) cudaFree(cuda_base);
    if (ext) cudaDestroyExternalMemory(ext);
    if (image) vkDestroyImage(vk.device, image, nullptr);
    if (memory) vkFreeMemory(vk.device, memory, nullptr);
    *this = SharedImage{};
}

void TimelineSync::create(VkCore& vk) {
    VkExportSemaphoreCreateInfo export_info{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
    export_info.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    type.initialValue = 0;
    type.pNext = &export_info;
    VkSemaphoreCreateInfo ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    ci.pNext = &type;
    vk_check(vkCreateSemaphore(vk.device, &ci, nullptr, &semaphore), "vkCreateSemaphore (timeline)");
    VkSemaphoreGetFdInfoKHR fi{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
    fi.semaphore = semaphore;
    fi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    int fd = -1;
    vk_check(vk.get_semaphore_fd(vk.device, &fi, &fd), "vkGetSemaphoreFdKHR");
    cudaExternalSemaphoreHandleDesc d{};
    d.type = cudaExternalSemaphoreHandleTypeTimelineSemaphoreFd;
    d.handle.fd = fd;
    const cudaError_t e = cudaImportExternalSemaphore(&ext, &d);
    if (e != cudaSuccess) {
        close(fd);
        cuda_check(e, "cudaImportExternalSemaphore");
    }
}

void TimelineSync::cuda_wait(uint64_t v, cudaStream_t s) const {
    cudaExternalSemaphoreWaitParams p{};
    p.params.fence.value = v;
    cuda_check(cudaWaitExternalSemaphoresAsync(&ext, &p, 1, s), "cudaWaitExternalSemaphoresAsync");
}

void TimelineSync::cuda_signal(uint64_t v, cudaStream_t s) const {
    cudaExternalSemaphoreSignalParams p{};
    p.params.fence.value = v;
    cuda_check(cudaSignalExternalSemaphoresAsync(&ext, &p, 1, s), "cudaSignalExternalSemaphoresAsync");
}

void TimelineSync::destroy(VkCore& vk) {
    if (ext) cudaDestroyExternalSemaphore(ext);
    if (semaphore) vkDestroySemaphore(vk.device, semaphore, nullptr);
    *this = TimelineSync{};
}

void shared_image_barrier(VkCommandBuffer cb, const VkCore& vk, VkImage image, bool acquire) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = acquire ? VK_QUEUE_FAMILY_EXTERNAL : vk.queue_family;
    b.dstQueueFamilyIndex = acquire ? vk.queue_family : VK_QUEUE_FAMILY_EXTERNAL;
    b.srcAccessMask = acquire ? 0 : VK_ACCESS_TRANSFER_READ_BIT;
    b.dstAccessMask = acquire ? VK_ACCESS_TRANSFER_READ_BIT : 0;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cb, acquire ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_TRANSFER_BIT,
                         acquire ? VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &b);
}

}  // namespace igs
