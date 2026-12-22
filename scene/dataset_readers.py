import errno
import os
from collections import Counter
from typing import NamedTuple, Optional
import numpy as np
from scene.cameras import CameraMetadata, CameraSet
from utils.colmap import (qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary, read_points3d_binary,
                          sparse_directory, unsupported_camera_model)
from utils.graphics_utils import BasicPointCloud, focal2fov, world_to_camera
from utils.ply_utils import VERTEX_ELEMENT, read_ply, write_ply


class SceneInfo(NamedTuple):
    point_cloud: Optional[BasicPointCloud]
    train_cameras: CameraSet
    test_cameras: CameraSet
    radius: float
    ply_path: Optional[str]


def read_colmap_scene_info(path, images, eval, *, require_point_cloud=True, cam_extrinsics=None):
    sparse = sparse_directory(path)
    cam_extrinsics = (read_extrinsics_binary(os.path.join(sparse, "images.bin")) if cam_extrinsics is None
                      else cam_extrinsics)
    cameras_path = os.path.join(sparse, "cameras.bin")
    cam_intrinsics = read_intrinsics_binary(cameras_path)
    rotations, translations, info = read_colmap_cameras(cam_extrinsics, cam_intrinsics, os.path.join(path, images),
                                                        cameras_path)
    rows = sorted(range(len(info)), key=lambda i: info[i].image_name)
    if eval:
        train_rows, test_rows = [row for i, row in enumerate(rows) if i % 8], rows[::8]
    else:
        train_rows, test_rows = rows, []
    train_cam_infos = CameraSet(rotations, translations, info, train_rows)
    test_cam_infos = CameraSet(rotations, translations, info, test_rows)

    ply_path = os.path.join(sparse, "points3D.ply")
    if require_point_cloud:
        if not os.path.exists(ply_path):
            print("Converting points3D.bin to points3D.ply (first load of this scene)")
            xyz, rgb = read_points3d_binary(os.path.join(sparse, "points3D.bin"))
            try:
                store_ply(ply_path, xyz, rgb, create_only=True)
            except FileExistsError as error:
                # Another loader may have linked its completed cache first.
                if error.filename2 != ply_path or os.path.islink(ply_path) or not os.path.isfile(ply_path):
                    raise
            except OSError as error:
                if error.errno not in (errno.EACCES, errno.EPERM, errno.EROFS, errno.ENOSYS, errno.EOPNOTSUPP):
                    raise
                print(f"Training without the points3D.ply cache: {error}")
                ply_path = None
        pcd = fetch_ply(ply_path) if ply_path else BasicPointCloud(xyz.astype(np.float32), rgb / 255.0)
        radius = get_scene_radius(train_cam_infos, pcd.points)
    else:
        pcd = None
        radius = get_scene_radius(train_cam_infos)
        if not radius > 0:
            raise ValueError(f"{path}: training camera positions must be at least 2, got 1")
    return SceneInfo(point_cloud=pcd, train_cameras=train_cam_infos, test_cameras=test_cam_infos,
                     radius=radius, ply_path=ply_path)


def get_scene_radius(cam_info, points=None):
    transforms = world_to_camera(cam_info.rotations[cam_info.indices], cam_info.translations[cam_info.indices],
                                 dtype=np.float32)
    centers = np.ascontiguousarray(np.linalg.inv(transforms)[:, :3, 3].T)
    mean_center = centers.mean(axis=1, keepdims=True)
    radius = np.linalg.norm(centers - mean_center, axis=0).max() * 1.1
    if not radius > 0 and points is not None and len(points):
        radius = np.linalg.norm(points - mean_center.T, axis=1).max() * 1.1
    return radius


def read_colmap_cameras(cam_extrinsics, cam_intrinsics, images_folder, cameras_path):
    count = len(cam_extrinsics)
    rotations, translations = np.empty((count, 3, 3)), np.empty((count, 3))
    info = []
    for row, extr in enumerate(cam_extrinsics.values()):
        intr = cam_intrinsics[extr.camera_id]
        if intr.model == "SIMPLE_PINHOLE":
            focal_x = focal_y = intr.params[0]
        elif intr.model == "PINHOLE":
            focal_x, focal_y = intr.params[0], intr.params[1]
        else:
            raise unsupported_camera_model(cameras_path, intr.model)
        rotations[row] = qvec2rotmat(np.asarray(extr.qvec)).T
        translations[row] = extr.tvec
        info.append(CameraMetadata(focal2fov(focal_y, intr.height), focal2fov(focal_x, intr.width),
                                   os.path.join(images_folder, extr.name), os.path.splitext(extr.name)[0],
                                   intr.width, intr.height))
    for stem, count in Counter(m.image_name for m in info).items():
        if count > 1:
            raise ValueError(f"{images_folder}: image name stems must be unique, got {count} images named {stem!r}")
    return rotations, translations, info


def fetch_ply(path):
    vertex = read_ply(path)[VERTEX_ELEMENT]

    def columns(*names):
        return np.stack([vertex[name] for name in names], axis=1)

    points = columns("x", "y", "z")
    colors = columns("red", "green", "blue") / 255.0
    return BasicPointCloud(points, colors)


def store_ply(path, xyz, rgb, *, create_only=False):
    vertices = np.zeros(len(xyz), dtype=[(name, "f4") for name in ("x", "y", "z", "nx", "ny", "nz")]
                        + [(name, "u1") for name in ("red", "green", "blue")])
    vertices["x"], vertices["y"], vertices["z"] = xyz.T
    vertices["red"], vertices["green"], vertices["blue"] = rgb.T
    write_ply(path, [(VERTEX_ELEMENT, vertices)], create_only=create_only)
