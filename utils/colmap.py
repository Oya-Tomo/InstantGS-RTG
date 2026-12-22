import os
import struct
from typing import NamedTuple
import numpy as np


class ImageRecord(NamedTuple):
    qvec: tuple
    tvec: tuple
    camera_id: int
    name: str


class Camera(NamedTuple):
    model: str
    width: int
    height: int
    params: np.ndarray


CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4), 3: ("RADIAL", 5), 4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8), 6: ("FULL_OPENCV", 12), 7: ("FOV", 5), 8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5), 10: ("THIN_PRISM_FISHEYE", 12)}


def sparse_directory(path):
    if os.path.exists(os.path.join(path, "sparse", "0", "images.bin")):
        return os.path.join(path, "sparse", "0")
    return os.path.join(path, "sparse")


def check_flat_image_name(name, path):
    if "/" in name or "\\" in name:
        raise ValueError(f"{path}: image name must be a file name without folders, got {name!r}")
    return name


def unsupported_camera_model(path, model):
    return ValueError(f"{path}: camera model must be PINHOLE or SIMPLE_PINHOLE, got {model}")


def qvec2rotmat(qvec):
    w, x, y, z = qvec
    return np.array([[1 - 2 * y**2 - 2 * z**2, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x**2 - 2 * z**2, 2 * y * z - 2 * w * x],
        [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x**2 - 2 * y**2]])


UINT64 = struct.Struct("<Q")
POINT3D_HEAD = np.dtype([("id", "<u8"), ("xyz", "<f8", 3), ("rgb", "u1", 3), ("error", "<f8"), ("track_length", "<u8")])
COLMAP_CAMERA = struct.Struct("<iiQQ")


def read_extrinsics_binary(path_to_model_file):
    images = {}
    pose = struct.Struct("<idddddddi")
    with open(path_to_model_file, "rb") as f:
        (count,) = UINT64.unpack(f.read(UINT64.size))
        for _ in range(count):
            image_id, qw, qx, qy, qz, tx, ty, tz, camera_id = pose.unpack(f.read(pose.size))
            name = b""
            while (char := f.read(1)) not in (b"\0", b""):
                name += char
            (num_points2d,) = UINT64.unpack(f.read(UINT64.size))
            f.seek(struct.calcsize("<ddq") * num_points2d, 1)
            images[image_id] = ImageRecord((qw, qx, qy, qz), (tx, ty, tz), camera_id,
                                           check_flat_image_name(name.decode("utf-8"), path_to_model_file))
    return images


def read_counted_buffer(path):
    with open(path, "rb") as file:
        data = file.read()
    (count,) = UINT64.unpack_from(data)
    return data, count


def read_points3d_binary(path_to_model_file):
    data, count = read_counted_buffer(path_to_model_file)
    heads = bytearray()
    offset = UINT64.size
    for _ in range(count):
        head_end = offset + POINT3D_HEAD.itemsize
        heads.extend(data[offset:head_end])
        offset = head_end + struct.calcsize("<ii") * UINT64.unpack_from(data, head_end - UINT64.size)[0]
    heads = np.frombuffer(heads, POINT3D_HEAD)
    return heads["xyz"].astype(np.float64), heads["rgb"].astype(np.float64)


def read_intrinsics_binary(path_to_model_file):
    data, count = read_counted_buffer(path_to_model_file)
    cameras = {}
    offset = UINT64.size
    for _ in range(count):
        camera_id, model_id, width, height = COLMAP_CAMERA.unpack_from(data, offset)
        if model_id not in CAMERA_MODELS:
            raise unsupported_camera_model(path_to_model_file, f"model id {model_id}")
        model, num_params = CAMERA_MODELS[model_id]
        params = struct.unpack_from(f"<{num_params}d", data, offset + COLMAP_CAMERA.size)
        offset += COLMAP_CAMERA.size + 8 * num_params
        cameras[camera_id] = Camera(model, width, height, np.array(params))
    return cameras
