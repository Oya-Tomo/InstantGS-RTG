#include "graphics.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace igs {
namespace {

struct Uniforms {
    float view[16], projection[4], pixel[2];
    float point_size, ellipsoid_scale, camera_scale;
};

struct Vertex {
    float xyz[3], rgb[3];
};

struct Ellipsoid {
    Vertex vertex;
    float radius[3], rotation[4];
};

struct Shader {
    VkDevice device;
    VkShaderModule module = VK_NULL_HANDLE;

    Shader(VkDevice d, const char* name) : device(d) {
        const auto path = std::filesystem::read_symlink("/proc/self/exe").parent_path() / "shaders" / name;
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        const std::streamoff bytes = file.tellg();
        if (bytes <= 0 || bytes % 4)
            throw std::runtime_error(bytes < 0 ? std::string(std::strerror(errno)) + ": '" + path.string() + "'"
                                               : path.string() + ": size must be a positive multiple of 4, got " +
                                                     std::to_string(bytes));
        std::vector<uint32_t> code(bytes / 4);
        if (!file.seekg(0).read(reinterpret_cast<char*>(code.data()), bytes))
            throw std::runtime_error(std::string(std::strerror(errno)) + ": '" + path.string() + "'");
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        ci.codeSize = bytes;
        ci.pCode = code.data();
        vk_check(vkCreateShaderModule(device, &ci, nullptr, &module), "create shader module");
    }
    ~Shader() { vkDestroyShaderModule(device, module, nullptr); }
};

VkPipeline pipeline(VkDevice device, VkRenderPass pass, VkPipelineLayout layout, bool lines, bool ellipsoids) {
    Shader vs(device, lines ? "camera.vert.spv" : ellipsoids ? "ellipsoid.vert.spv" : "point.vert.spv");
    Shader fs(device, ellipsoids ? "ellipsoid.frag.spv" : "color.frag.spv");
    VkPipelineShaderStageCreateInfo stages[2]{};
    for (auto& stage : stages) {
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.pName = "main";
    }
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs.module;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs.module;
    VkVertexInputBindingDescription binding{};
    binding.stride = ellipsoids ? sizeof(Ellipsoid) : sizeof(Vertex);
    binding.inputRate = lines ? VK_VERTEX_INPUT_RATE_VERTEX : VK_VERTEX_INPUT_RATE_INSTANCE;
    VkVertexInputAttributeDescription attrs[] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, xyz)},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, rgb)},
        {2, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Ellipsoid, radius)},
        {3, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(Ellipsoid, rotation)},
    };
    VkPipelineVertexInputStateCreateInfo vertex{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vertex.vertexBindingDescriptionCount = 1;
    vertex.pVertexBindingDescriptions = &binding;
    vertex.vertexAttributeDescriptionCount = ellipsoids ? 4 : 2;
    vertex.pVertexAttributeDescriptions = attrs;
    VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = lines ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.lineWidth = 1.f;
    VkPipelineMultisampleStateCreateInfo samples{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depth.depthTestEnable = depth.depthWriteEnable = VK_TRUE;
    depth.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    VkPipelineColorBlendAttachmentState color{};
    color.colorWriteMask = 0xf;
    VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    blend.attachmentCount = 1;
    blend.pAttachments = &color;
    VkDynamicState states[]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = states;
    VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    ci.stageCount = 2;
    ci.pStages = stages;
    ci.pVertexInputState = &vertex;
    ci.pInputAssemblyState = &assembly;
    ci.pViewportState = &viewport;
    ci.pRasterizationState = &raster;
    ci.pMultisampleState = &samples;
    ci.pDepthStencilState = &depth;
    ci.pColorBlendState = &blend;
    ci.pDynamicState = &dynamic;
    ci.layout = layout;
    ci.renderPass = pass;
    VkPipeline result;
    vk_check(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &result), "graphics pipeline");
    return result;
}

void frustum(Vertex* out, const CameraEntry& camera) {
    Vertex corners[5]{};
    for (int i = 0; i < 5; ++i) {
        double x = (i == 1 || i == 2 ? 1 : -1) * camera.width / (2 * camera.fx);
        double y = (i >= 2 ? 1 : -1) * camera.height / (2 * camera.fy);
        for (int k = 0; k < 3; ++k) {
            corners[i].xyz[k] = float(camera.position[k]);
            const double* row = camera.rotation.data() + k * 3;
            if (i != 4) corners[i].rgb[k] = float(row[0] * x + row[1] * y + row[2]);
        }
    }
    for (int i = 0; i < 4; ++i) {
        *out++ = corners[4];
        *out++ = corners[i];
        *out++ = corners[i];
        *out++ = corners[(i + 1) % 4];
    }
}

Ellipsoid ellipsoid(const PlyGaussians& ply, size_t i) {
    Ellipsoid e{};
    for (int k = 0; k < 3; ++k) {
        const size_t j = 3 * i + k;
        e.vertex.xyz[k] = ply.xyz[j];
        e.vertex.rgb[k] = std::clamp(0.5f + 0.282094792f * ply.f_dc[j], 0.f, 1.f);
        e.radius[k] = std::exp(ply.scale[j]);
    }
    const float* q = ply.rotation.data() + 4 * i;
    float norm = std::sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
    if (norm > 0)
        for (int k = 0; k < 4; ++k) e.rotation[k] = q[k] / norm;
    else e.rotation[0] = 1;
    return e;
}

}  // namespace

void GraphicsTarget::create(VkCore& vk, VkFormat format, VkExtent2D size, const std::vector<VkImageView>& views) {
    VkImageCreateInfo image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    image.imageType = VK_IMAGE_TYPE_2D;
    image.format = VK_FORMAT_D32_SFLOAT;
    image.extent = {size.width, size.height, 1};
    image.mipLevels = image.arrayLayers = 1;
    image.samples = VK_SAMPLE_COUNT_1_BIT;
    image.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    vk_check(vkCreateImage(vk.device, &image, nullptr, &depth), "depth image");
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(vk.device, depth, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = vk.memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    vk_check(vkAllocateMemory(vk.device, &ai, nullptr, &memory), "depth memory");
    vk_check(vkBindImageMemory(vk.device, depth, memory, 0), "bind depth image");
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = depth;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = image.format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    vk_check(vkCreateImageView(vk.device, &vi, nullptr, &depth_view), "depth view");

    VkAttachmentDescription att[2]{};
    for (auto& a : att) {
        a.samples = VK_SAMPLE_COUNT_1_BIT;
        a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    }
    att[0].format = format;
    att[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[0].initialLayout = att[0].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    att[1].format = image.format;
    att[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkAttachmentReference color{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference z{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &color;
    sub.pDepthStencilAttachment = &z;
    // Serialize depth writes across frames sharing the same depth attachment.
    const auto tests = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    VkSubpassDependency deps[2]{};
    deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    deps[0].srcStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT | tests;
    deps[0].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    deps[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | tests;
    deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    deps[1].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    deps[1].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_TRANSFER_READ_BIT;
    VkRenderPassCreateInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rp.attachmentCount = 2;
    rp.pAttachments = att;
    rp.subpassCount = 1;
    rp.pSubpasses = &sub;
    rp.dependencyCount = 2;
    rp.pDependencies = deps;
    vk_check(vkCreateRenderPass(vk.device, &rp, nullptr, &pass), "geometry pass");
    buffers.resize(views.size());
    for (size_t i = 0; i < views.size(); ++i) {
        VkImageView attachments[] = {views[i], depth_view};
        VkFramebufferCreateInfo fb{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fb.renderPass = pass;
        fb.attachmentCount = 2;
        fb.pAttachments = attachments;
        fb.width = size.width;
        fb.height = size.height;
        fb.layers = 1;
        vk_check(vkCreateFramebuffer(vk.device, &fb, nullptr, &buffers[i]), "geometry framebuffer");
    }
}

void GraphicsTarget::destroy(VkDevice device) {
    for (auto fb : buffers) vkDestroyFramebuffer(device, fb, nullptr);
    vkDestroyRenderPass(device, pass, nullptr);
    vkDestroyImageView(device, depth_view, nullptr);
    vkDestroyImage(device, depth, nullptr);
    vkFreeMemory(device, memory, nullptr);
    *this = {};
}

void Graphics::init(VkCore& vk, const ModelFolder& model, const PlyGaussians& ply, const std::vector<Point>& points) {
    vk_ = &vk;
    model_ = &model;
    ply_ = &ply;
    points_ = &points;
}

void Graphics::destroy() {
    if (!vk_) return;
    for (auto& batch : batches_) {
        vkDestroyPipeline(vk_->device, batch.pipeline, nullptr);
        vkDestroyBuffer(vk_->device, batch.vertices, nullptr);
        vkFreeMemory(vk_->device, batch.memory, nullptr);
    }
    vkDestroyPipelineLayout(vk_->device, layout_, nullptr);
    *this = {};
}

void Graphics::prepare(Layer layer, VkRenderPass pass) {
    Batch& batch = batches_[layer];
    if (batch.pipeline) return;
    const size_t count = layer == Cameras ? 16 * model_->train_cameras.size()
                        : layer == Cloud ? points_->size() : size_t(ply_->count);
    if (!count) return;
    if (count > UINT32_MAX) throw std::runtime_error("too many vertices for one draw");
    batch.count = uint32_t(count);
    batch.pipeline = pipeline(vk_->device, pass, layout_, layer == Cameras, layer == Ellipsoids);

    // Write directly to the mapped vertex buffer. Each ellipsoid uses one instance
    // independent of its screen area, with no auxiliary CPU mesh or index array.
    VkBufferCreateInfo buffer{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    buffer.size = count * (layer == Ellipsoids ? sizeof(Ellipsoid) : sizeof(Vertex));
    buffer.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    vk_check(vkCreateBuffer(vk_->device, &buffer, nullptr, &batch.vertices), "geometry buffer");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(vk_->device, batch.vertices, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = vk_->memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    vk_check(vkAllocateMemory(vk_->device, &ai, nullptr, &batch.memory), "geometry memory");
    vk_check(vkBindBufferMemory(vk_->device, batch.vertices, batch.memory, 0), "bind geometry buffer");
    void* mapped = nullptr;
    vk_check(vkMapMemory(vk_->device, batch.memory, 0, buffer.size, 0, &mapped), "map geometry");
    if (layer == Cloud) {
        static_assert(sizeof(Point) == sizeof(Vertex));
        std::memcpy(mapped, points_->data(), buffer.size);
    } else if (layer == Cameras) {
        for (size_t i = 0; i < model_->train_cameras.size(); ++i)
            frustum(static_cast<Vertex*>(mapped) + 16 * i, model_->train_cameras[i]);
    } else {
        for (size_t i = 0; i < count; ++i)
            static_cast<Ellipsoid*>(mapped)[i] = ellipsoid(*ply_, i);
    }
    vkUnmapMemory(vk_->device, batch.memory);
}

void Graphics::record(VkCommandBuffer cb, const GraphicsFrame& frame, const GraphicsTarget& target,
                      uint32_t image, VkExtent2D size) {
    const VkShaderStageFlags stages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    if (!layout_) {
        VkPushConstantRange range{stages, 0, sizeof(Uniforms)};
        VkPipelineLayoutCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        ci.pushConstantRangeCount = 1;
        ci.pPushConstantRanges = &range;
        vk_check(vkCreatePipelineLayout(vk_->device, &ci, nullptr, &layout_), "geometry pipeline layout");
    }
    VkClearValue clears[2]{};
    clears[1].depthStencil.depth = 1.f;
    VkRenderPassBeginInfo begin{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    begin.renderPass = target.pass;
    begin.framebuffer = target.buffers[image];
    begin.renderArea.extent = size;
    begin.clearValueCount = 2;
    begin.pClearValues = clears;
    vkCmdBeginRenderPass(cb, &begin, VK_SUBPASS_CONTENTS_INLINE);
    if (frame.mode != GraphicsMode::Splats) {
        VkClearAttachment clear{};
        clear.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        std::copy_n(model_->background.data(), 3, clear.clearValue.color.float32);
        clear.clearValue.color.float32[3] = 1.f;
        VkClearRect rect{begin.renderArea, 0, 1};
        vkCmdClearAttachments(cb, 1, &clear, 1, &rect);
    }
    VkViewport viewport{0, 0, float(size.width), float(size.height), 0, 1};
    vkCmdSetViewport(cb, 0, 1, &viewport);
    vkCmdSetScissor(cb, 0, 1, &begin.renderArea);
    const float* p = frame.camera.projection;
    Uniforms u{{}, {p[0], p[5], p[10], p[14]}, {2.f / size.width, 2.f / size.height},
               frame.point_size, frame.ellipsoid_scale, float(0.03 * model_->cameras_extent)};
    std::copy_n(frame.camera.view, 16, u.view);
    vkCmdPushConstants(cb, layout_, stages, 0, sizeof(u), &u);
    auto draw = [&](Layer layer) {
        prepare(layer, target.pass);
        const auto& batch = batches_[layer];
        if (!batch.count) return;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, batch.pipeline);
        VkDeviceSize offset = 0;
        vkCmdBindVertexBuffers(cb, 0, 1, &batch.vertices, &offset);
        if (layer == Cameras) vkCmdDraw(cb, batch.count, 1, 0, 0);
        else vkCmdDraw(cb, 4, batch.count, 0, 0);
    };
    if (frame.mode == GraphicsMode::Points) draw(Cloud);
    if (frame.mode == GraphicsMode::Ellipsoids) draw(Ellipsoids);
    if (frame.show_cameras) draw(Cameras);
    vkCmdEndRenderPass(cb);
}

}  // namespace igs
