#pragma once
#include <cuda_runtime_api.h>
#include <memory>

#include "camera.h"
#include "model.h"

namespace igs {
class Renderer {
public:
    struct State;
    Renderer(const ModelFolder& model, const PlyGaussians& gaussians, int device);
    ~Renderer();
    void render(void* rgba, size_t pitch, int width, int height, cudaStream_t stream,
                const IgsCamera& camera, float scale);
    bool resolve();

private:
    std::unique_ptr<State> state;
};
}  // namespace igs
