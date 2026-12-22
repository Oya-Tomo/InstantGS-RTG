import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import NamedTuple
import numpy as np
import torch
from PIL import Image
from instantgs import Camera as NativeCamera, camera_upload
from utils.graphics_utils import camera_to_world, fov2focal
from utils.image_prefetch import decode_rgb, target_resolution
from utils.system_utils import worker_count


class CameraMetadata(NamedTuple):
    fov_y: float
    fov_x: float
    image_path: str
    image_name: str
    width: int
    height: int


def decode_images(cam_infos, *, prefetch):
    with ThreadPoolExecutor(max_workers=worker_count(len(cam_infos))) as pool:
        yield from pool.map(partial(load_image_cpu, prefetch=prefetch), cam_infos)


def load_image_cpu(cam_info, *, prefetch):
    array = prefetch.take(cam_info.image_path)
    if array is None:
        with Image.open(cam_info.image_path) as image:
            array = decode_rgb(image, target_resolution(image.size)).copy()
    return torch.from_numpy(array)


class Camera(NativeCamera):
    def __init__(self, uid, image_name, transforms, tanfovx, tanfovy, image_stack, image, image_index):
        view, center, rotation = transforms
        _, height, width = image.shape
        super().__init__(uid, height, width, view, center, rotation, tanfovx, tanfovy, image_stack, image_index, image)
        self.image_name = image_name
        self.resolution_key = (height, width)


def shuffled_stack(rows):
    indices = rows.copy()
    random.shuffle(indices)
    indices.reverse()
    return indices


class CameraSet:
    def __init__(self, rotations, translations, info, indices):
        self.rotations, self.translations = rotations, translations
        self.info, self.indices = info, indices

    def metadata(self):
        return (self.info[i] for i in self.indices)

    def camera_to_json(self, indices):
        poses = camera_to_world(self.rotations[indices], self.translations[indices])
        result = []
        for uid, (i, pose) in enumerate(zip(indices, poses)):
            m = self.info[i]
            result.append({'id': uid, 'img_name': m.image_name, 'width': m.width, 'height': m.height,
                           'position': pose[:3, 3].tolist(), 'rotation': pose[:3, :3].tolist(),
                           'fy': fov2focal(m.fov_y, m.height), 'fx': fov2focal(m.fov_x, m.width)})
        return result

    def load(self, prefetch, schedule=None):
        metadata = list(self.metadata())
        cpu_images = list(decode_images(metadata, prefetch=prefetch))
        rotations, translations = self.rotations[self.indices], self.translations[self.indices]
        image_rows = camera_upload.upload_camera_images(cpu_images)
        self.stacked_transforms, poses = camera_upload.upload_camera_transforms(rotations, translations)
        self.cameras = [Camera(uid, m.image_name, pose, float(np.tan(m.fov_x / 2.0)), float(np.tan(m.fov_y / 2.0)),
                               *image) for uid, (m, image, pose) in enumerate(zip(metadata, image_rows, poses))]
        self.resolution_cameras = [self.cameras]
        if schedule is not None:
            scales = tuple(scale for scale, _ in schedule.resolution_schedule)
            images = camera_upload.downscale_camera_images(
                [(cam.image_stack, cam.image_index) for cam in self.cameras], scales)
            for level in images:
                cameras = []
                for cam, image in zip(self.cameras, level):
                    pose = cam.world_view_transform, cam.camera_center, cam.view_rotation
                    cameras.append(Camera(cam.uid, cam.image_name, pose, cam.tanfovx, cam.tanfovy, *image))
                self.resolution_cameras.append(cameras)

    def sample_camera_batches(self, schedule, iterations):
        resolution_cameras = self.resolution_cameras
        self.resolution_cameras = []
        rows = list(range(len(self.cameras)))
        stack = rows[::-1]
        ids = {}
        shapes = [ids.setdefault(cam.resolution_key, len(ids)) for cam in self.cameras]
        counts = Counter(shapes)
        used = [set() for _ in resolution_cameras]
        batches = []
        iteration_plan = schedule.iteration_plan
        for iteration in range(1, iterations):
            size, resolution_index = iteration_plan[iteration]
            batch = []
            while len(batch) < size:
                if not stack:
                    stack = shuffled_stack(rows)
                if not batch:
                    batch.append(stack.pop())
                    shape = shapes[batch[0]]
                    continue
                if len(batch) == counts[shape]:
                    break
                for j in range(len(stack) - 1, -1, -1):
                    row = stack[j]
                    if shapes[row] == shape and row not in batch:
                        break
                else:
                    stack[:0] = shuffled_stack(rows)
                    continue
                batch.append(row)
                stack[j] = stack[-1]
                stack.pop()
            used[resolution_index].update(batch)
            batches.append((iteration, batch))
        selected, indices = [], []
        for cameras, drawn in zip(resolution_cameras, used):
            index = {}
            for row in sorted(drawn):
                index[row] = len(selected)
                selected.append(cameras[row])
            indices.append(index)
        camera_batches = []
        for iteration, batch in batches:
            index = indices[iteration_plan[iteration][1]]
            camera_batches.append((iteration, [index[row] for row in batch]))
        return camera_batches, selected, self.stacked_transforms
