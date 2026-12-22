import math
from typing import NamedTuple
import numpy as np


class BasicPointCloud(NamedTuple):
    points: np.ndarray
    colors: np.ndarray


def world_to_camera(rotation, translation, *, dtype=np.float64):
    # The world-to-camera matrix [R^T | t] of a COLMAP pose
    world_to_cam = np.empty((*rotation.shape[:-2], 4, 4), dtype=dtype)
    world_to_cam[..., :3, :3] = rotation.swapaxes(-2, -1)
    world_to_cam[..., :3, 3] = translation
    world_to_cam[..., 3, :] = (0, 0, 0, 1)
    return world_to_cam


def camera_to_world(rotation, translation):
    return np.linalg.inv(world_to_camera(rotation, translation))


def fov2focal(fov, pixels):
    return pixels / (2 * math.tan(fov / 2))


def focal2fov(focal, pixels):
    return 2 * math.atan(pixels / (2 * focal))
