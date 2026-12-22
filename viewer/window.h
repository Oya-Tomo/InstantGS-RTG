#pragma once

#include "presenter.h"
#include "model.h"
#include "ui.h"

namespace igs {

struct WindowSpec {
    int device = 0, width = 1280, height = 720;
    std::function<void(void* rgba, size_t pitch, int width, int height, cudaStream_t stream,
                       const IgsCamera& camera, float scale)> render;
    ResolveFn resolve;
};

void run_window(const ModelFolder& model, const PlyGaussians& ply, const WindowSpec& spec);

}  // namespace igs
