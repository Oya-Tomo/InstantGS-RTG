#pragma once

#include "camera.h"
#include "model.h"
#include "vulkan.h"

namespace igs {

class Graphics;
enum class GraphicsMode { Splats, Points, Ellipsoids };

struct GraphicsFrame {
    Graphics* graphics = nullptr;
    IgsCamera camera{};
    GraphicsMode mode = GraphicsMode::Splats;
    bool show_cameras = false;
    float point_size = 2.f;
    float ellipsoid_scale = 1.f;
};

// The presenter owns the image views. Recreate only size-dependent resources on resize.
struct GraphicsTarget {
    VkRenderPass pass = VK_NULL_HANDLE;
    VkImage depth = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView depth_view = VK_NULL_HANDLE;
    std::vector<VkFramebuffer> buffers;

    void create(VkCore& vk, VkFormat format, VkExtent2D size, const std::vector<VkImageView>& views);
    void destroy(VkDevice device);
};

class Graphics {
public:
    // Scene arrays remain owned by the caller. Upload each layer on its first use.
    void init(VkCore& vk, const ModelFolder& model, const PlyGaussians& ply, const std::vector<Point>& points);
    void destroy();
    void record(VkCommandBuffer cb, const GraphicsFrame& frame, const GraphicsTarget& target,
                uint32_t image, VkExtent2D size);

private:
    enum Layer { Cloud, Ellipsoids, Cameras };
    struct Batch {
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkBuffer vertices = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint32_t count = 0;
    };
    Batch batches_[3];
    VkCore* vk_ = nullptr;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    const ModelFolder* model_ = nullptr;
    const PlyGaussians* ply_ = nullptr;
    const std::vector<Point>* points_ = nullptr;

    void prepare(Layer layer, VkRenderPass pass);
};

}  // namespace igs
