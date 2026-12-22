import json
import os
import random
import shutil
import numpy as np
import torch
from scene import dataset_readers
from scene.gaussian_model import GaussianModel
from utils.system_utils import point_cloud_path, search_for_max_iteration


class Scene:
    gaussians : GaussianModel

    def __init__(self, args, gaussians : GaussianModel, load_iteration=None,
                 *, prefetch, cam_extrinsics=None, schedule=None):
        self.model_path = args.model_path
        self.gaussians = gaussians
        training = load_iteration is None
        load_train_cameras = training or args.render_train
        load_test_cameras = (args.metrics_only and args.eval) if training else not args.skip_test
        if not training:
            if load_iteration == -1:
                load_iteration = search_for_max_iteration(self.model_path)
            self.loaded_iter = load_iteration
            print(f"Loading trained model at iteration {load_iteration}")
        scene_info = dataset_readers.read_colmap_scene_info(
            args.source_path, args.images, args.eval, require_point_cloud=training,
            cam_extrinsics=cam_extrinsics)
        train, test = scene_info.train_cameras, scene_info.test_cameras
        self.cameras_extent = scene_info.radius
        input_cameras = None
        self.train_cameras = None
        self.test_cameras = None
        if training:
            if not args.metrics_only:
                input_cameras = test.indices + train.indices
            random.shuffle(train.indices)
            random.shuffle(test.indices)
            gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent, args.pcd_init_opacity)
            gaussians.setup_training(args, schedule, scene_info.point_cloud.points, args.initial_capacity)
            print("Loading Training Cameras")
        else:
            splits = [split for split, load in ((train, load_train_cameras), (test, load_test_cameras)) if load]
            names = [os.path.basename(meta.image_path) for split in splits for meta in split.metadata()]
            prefetch.decode(os.path.join(args.source_path, args.images), names)
            gaussians.load_ply(point_cloud_path(self.model_path, load_iteration))
        if load_train_cameras:
            train.load(prefetch, schedule)
            self.train_cameras = train
        if load_test_cameras:
            if training:
                print("Loading Test Cameras")
            test.load(prefetch)
            self.test_cameras = test
        torch.cuda.current_stream().synchronize()
        prefetch.close()
        if input_cameras is not None:
            input_ply = os.path.join(self.model_path, "input.ply")
            if scene_info.ply_path is not None:
                shutil.copyfile(scene_info.ply_path, input_ply)
            else:
                points, colors = scene_info.point_cloud
                dataset_readers.store_ply(input_ply, points, np.rint(colors * 255.0))
            with open(os.path.join(self.model_path, "cameras.json"), "w") as f:
                json.dump(train.camera_to_json(input_cameras), f)
        self.bg_color = (1, 1, 1) if args.white_background else (0, 0, 0)
        self.background = torch.tensor(self.bg_color, dtype=torch.float32, device=gaussians.get_xyz.device)

    def save(self, iteration):
        self.gaussians.save_ply(point_cloud_path(self.model_path, iteration))

    def get_train_cameras(self):
        return self.train_cameras.cameras if self.train_cameras is not None else []

    def get_test_cameras(self):
        return self.test_cameras.cameras if self.test_cameras is not None else []
