// Production CHW RGB8 inference with an opaque RGBA8 viewer target.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <memory>
#include <vector>

#include "renderer.h"
#include "rasterizer/kernels.h"
#include "rasterizer/pairs.h"
#include "sh_rest_codes.h"

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// Grow-only device scratch (the torch entry's resizeFunctional: new storage when too small, contents dead).
struct Scratch {
    char* ptr = nullptr;
    size_t size = 0;
    char* grow(size_t n) {
        if (size < n) {
            char* fresh = nullptr;
            check(cudaMalloc(&fresh, n), "scratch cudaMalloc");
            if (ptr) check(cudaFree(ptr), "scratch cudaFree");
            ptr = fresh;
            size = n;
        }
        return ptr;
    }
    ~Scratch() { if (ptr) cudaFree(ptr); }
};

template <class T>
T* upload(const T* host, size_t count, const char* what) {
    if (!count) return nullptr;
    T* d = nullptr;
    check(cudaMalloc(&d, count * sizeof(T)), what);
    const auto status = cudaMemcpy(d, host, count * sizeof(T), cudaMemcpyHostToDevice);
    if (status != cudaSuccess) {
        cudaFree(d);
        check(status, what);
    }
    return d;
}

}  // namespace

namespace igs {
struct Renderer::State {
    static constexpr int kViewFloats = 16;
    static constexpr int kCamFloats = kViewFloats + 3;
    static constexpr int kCamSlots = 8;

    int device = -1;
    int P = 0;
    int sh_stride = 0;   // DC and SH-rest plane stride: P in whole 32-row exponent blocks
    int degree = 0;
    float mult = 0;
    float depth_scale = 0;
    float* xyz = nullptr;
    float* dc = nullptr;
    signed char* sh = nullptr;
    float* opacity = nullptr;
    float* scale = nullptr;
    float* rot = nullptr;
    float* background = nullptr;
    float* cam_device = nullptr;      // view[16], campos[3]
    float* cam_host = nullptr;        // pinned ring of kCamSlots cameras
    int cam_slot = 0;
    Scratch geom, binning, img, sample;
    Scratch rgb;   // the inference forward's CHW RGB8 image, expanded into the target
    float display_scale = 1;
    Scratch scaled;  // allocated only when inspecting splats at a non-native scale
    // Deferred frames awaiting resolve, oldest first: each slot and what a redraw needs (its camera too: a later
    // render's upload replaces cam_device).
    struct Pending {
        int slot = -1;
        unsigned char* rgba = nullptr;
        size_t pitch = 0;
        int w = 0, h = 0;
        float tan[2] = {0, 0};
        float cam[kCamFloats] = {};
        cudaStream_t stream = nullptr;
    };
    static constexpr int kMaxPending = 2;
    Pending pending[kMaxPending];
    int n_pending = 0;

    ~State() {
        for (void* p : {(void*)xyz, (void*)dc, (void*)sh, (void*)opacity, (void*)scale, (void*)rot, (void*)background,
                        (void*)cam_device})
            if (p) cudaFree(p);
        if (cam_host) cudaFreeHost(cam_host);
    }
};

// The CHW RGB8 image (planes W * H bytes apart) as opaque RGBA8 rows pitch bytes apart.
__global__ void expandRGBA8(const unsigned char* __restrict__ rgb, unsigned char* __restrict__ rgba, size_t pitch,
                            int W, int H) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y;
    if (x >= W) return;
    const size_t plane = (size_t)W * H, pixel = (size_t)y * W + x;
    reinterpret_cast<uchar4*>(rgba + y * pitch)[x] =
        make_uchar4(rgb[pixel], rgb[plane + pixel], rgb[2 * plane + pixel], 255);
}

void expand(const Renderer::State* r, unsigned char* rgba, size_t pitch, int W, int H, cudaStream_t stream) {
    constexpr int kThreads = 256;
    expandRGBA8<<<dim3((W + kThreads - 1) / kThreads, H), kThreads, 0, stream>>>(
        reinterpret_cast<const unsigned char*>(r->rgb.ptr), rgba, pitch, W, H);
    check(cudaGetLastError(), "expandRGBA8");
}

Renderer::~Renderer() = default;

Renderer::Renderer(const ModelFolder& model, const PlyGaussians& g, int device)
    : state(std::make_unique<State>()) {
    auto* r = state.get();
    check(cudaSetDevice(device), "cudaSetDevice");
    r->device = device;
    r->P = (int)g.count;
    r->degree = g.sh_degree;
    r->mult = (float)model.compact_box_mult;
    r->depth_scale = static_cast<float>(model.cameras_extent);
    if (r->P != 0) CudaRasterizer::selectRenderRoute(r->device);
    FORWARD::loadRenderKernels(r->P == 0);
    cudaFuncAttributes expand{};
    check(cudaFuncGetAttributes(&expand, expandRGBA8), "load expandRGBA8");

    const size_t P = (size_t)r->P;
    const size_t N = wholeExponentBlocks(P);
    r->sh_stride = (int)N;
    // FP32 DC planes [3, N] and SH rest as int8 values [47, N], with N padded to whole exponent blocks.
    std::vector<float> dc(3 * N);
    for (size_t p = 0; p < P; ++p)
        for (int c = 0; c < 3; ++c) dc[c * N + p] = g.f_dc[p * 3 + c];
    const std::vector<signed char> sh = quantizeShRestPlanes(g.f_rest.data(), P, N);
    r->xyz = upload(g.xyz.data(), 3 * P, "upload xyz");
    r->opacity = upload(g.opacity.data(), P, "upload opacity");
    r->scale = upload(g.scale.data(), 3 * P, "upload scale");
    r->rot = upload(g.rotation.data(), 4 * P, "upload rotation");
    r->dc = upload(dc.data(), dc.size(), "upload dc");
    r->sh = upload(sh.data(), sh.size(), "upload f_rest values");
    r->background = upload(model.background.data(), 3, "upload background");
    check(cudaMalloc(&r->cam_device, Renderer::State::kCamFloats * sizeof(float)), "camera buffer");
    check(cudaHostAlloc(&r->cam_host, Renderer::State::kCamSlots * Renderer::State::kCamFloats * sizeof(float),
                        cudaHostAllocDefault), "camera staging");
}

// PLY stores logarithmic radii. Always start from the original values so dragging is reversible.
__global__ void adjustScale(const float* source, float* result, int count, float delta) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) result[i] = source[i] + delta;
}

// The camera (view[16], campos[3]) into cam_device on the stream, through the pinned ring.
void upload_camera(Renderer::State* r, const float* cam, cudaStream_t s) {
    float* host = r->cam_host + (size_t)r->cam_slot * Renderer::State::kCamFloats;
    r->cam_slot = (r->cam_slot + 1) % Renderer::State::kCamSlots;
    std::memcpy(host, cam, Renderer::State::kCamFloats * sizeof(float));
    check(cudaMemcpyAsync(r->cam_device, host, Renderer::State::kCamFloats * sizeof(float), cudaMemcpyHostToDevice, s),
          "camera upload");
}

// One draw into rgba from the camera in cam_device; deferred returns the slot resolve settles (-1: final).
int draw(Renderer::State* r, unsigned char* rgba, size_t pitch, int W, int H, float tan_fovx, float tan_fovy,
         cudaStream_t stream, bool deferred) {
    // As the torch entry: an empty binning buffer proves no retained zero counters.
    if (r->binning.size == 0) CudaRasterizer::invalidateBinningCounterReuse();
    using CudaRasterizer::Rasterizer;
    const Rasterizer::ResizeBuffers buffers{
        [r](size_t n) { return r->geom.grow(n); }, [r](size_t n) { return r->binning.grow(n); },
        [r](size_t n) { return r->img.grow(n); }, [r](size_t n) { return r->sample.grow(n); }};
    const Rasterizer::Cameras cams{
        1, r->cam_device, r->cam_device + Renderer::State::kViewFloats, &tan_fovx, &tan_fovy, {}, r->depth_scale};
    const Rasterizer::GaussianInputs scene{
        r->P, r->degree, r->sh_stride, r->xyz, r->dc, r->sh, r->opacity,
        r->display_scale == 1 ? r->scale : reinterpret_cast<float*>(r->scaled.ptr), r->rot, r->mult};
    const Rasterizer::ImageSettings image{W, H, r->background};
    void* const rgb = r->rgb.grow(3 * (size_t)W * H);
    int slot = -1;
    if (deferred)
        slot = Rasterizer::forwardRenderDeferred(buffers, cams, scene, image, rgb, r->device, stream);
    else
        Rasterizer::forwardRender<FORWARD::Variant::kRender>(buffers, cams, scene, image, rgb, r->device, stream);
    expand(r, rgba, pitch, W, H, stream);
    return slot;
}

void Renderer::render(void* out, size_t pitch, int W, int H, cudaStream_t s, const IgsCamera& cam, float scale) {
    auto* r = state.get();
    if (r->n_pending >= State::kMaxPending) throw std::logic_error("unresolved frame");
    if (scale != r->display_scale) {
        if (r->n_pending) throw std::logic_error("resolve pending frames before changing scale");
        if (scale != 1 && r->P) {
            const int n = 3 * r->P;
            auto* dest = reinterpret_cast<float*>(r->scaled.grow(n * sizeof(float)));
            adjustScale<<<(n + 255) / 256, 256, 0, s>>>(r->scale, dest, n, std::log(scale));
            check(cudaGetLastError(), "adjustScale");
        }
        r->display_scale = scale;
    }
    State::Pending p;
    p.rgba = static_cast<unsigned char*>(out);
    p.pitch = pitch;
    p.w = W;
    p.h = H;
    p.tan[0] = cam.tan_fovx;
    p.tan[1] = cam.tan_fovy;
    p.stream = s;
    if (r->P == 0) {
        void* rgb = r->rgb.grow(3 * (size_t)W * H);
        CudaRasterizer::Rasterizer::fillBackground<FORWARD::Variant::kRender>(W, H, r->background, rgb, s);
        check(cudaGetLastError(), "fillBackground");
        expand(r, p.rgba, pitch, W, H, s);
    } else {
        std::memcpy(p.cam, cam.view, sizeof(cam.view));
        std::memcpy(p.cam + State::kViewFloats, cam.campos, sizeof(cam.campos));
        upload_camera(r, p.cam, s);
        p.slot = draw(r, p.rgba, pitch, W, H, p.tan[0], p.tan[1], s, true);
    }
    r->pending[r->n_pending++] = p;
}

bool Renderer::resolve() {
    auto* r = state.get();
    if (!r->n_pending) return false;
    const auto p = r->pending[0];
    if (--r->n_pending) r->pending[0] = r->pending[1];
    if (p.slot < 0 || !CudaRasterizer::Rasterizer::renderOverflowed(p.slot)) return false;
    // The next frame may have replaced the camera. Replay exactly into the original target.
    upload_camera(r, p.cam, p.stream);
    draw(r, p.rgba, p.pitch, p.w, p.h, p.tan[0], p.tan[1], p.stream, false);
    return true;
}
}  // namespace igs
