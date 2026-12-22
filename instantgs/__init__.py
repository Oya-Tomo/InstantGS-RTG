import torch
from _instantgs import (SH_REST_VALUES, ActiveShDegree, Camera, GaussianParameters, RenderState, TrainingState,
                        camera_upload, device, gaussian_model, image_ops)

__all__ = ["C1", "C2", "SH_REST_VALUES", "ActiveShDegree", "Camera", "GaussianParameters", "RenderState",
           "TrainingState", "camera_upload", "device", "gaussian_model", "image_ops", "prepare_training_state",
           "prepare_render_state"]

C1 = 0.01 ** 2
C2 = 0.03 ** 2


def prepare_training_state(scene, opt, schedule):
    gaussians = scene.gaussians
    plan = schedule.compile(opt, scene.cameras_extent)
    camera_batches = scene.train_cameras.sample_camera_batches(schedule, opt.iterations)
    return TrainingState.prepare(gaussians.training_storage, gaussians.active_sh_degree_ref, scene.background,
                                 scene.bg_color, scene.cameras_extent, opt, plan, torch.initial_seed(),
                                 C1, C2, *camera_batches)


def prepare_render_state(scene, compact_box_mult, fp16_image=False):
    gaussians = scene.gaussians
    return RenderState(gaussians.gaussian_parameters, scene.background, compact_box_mult, gaussians.active_sh_degree,
                       scene.cameras_extent, fp16_image=fp16_image)
