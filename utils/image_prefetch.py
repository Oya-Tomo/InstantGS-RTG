import ctypes
import errno
import math
import mmap
import multiprocessing
import os
import shutil
import signal
import tempfile
from concurrent.futures import ProcessPoolExecutor, wait
from functools import lru_cache
from multiprocessing import get_context
import numpy as np
from PIL import Image
from utils.colmap import read_extrinsics_binary, sparse_directory


def decode_pool():
    pool = ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)), mp_context=get_context("fork"),
                               initializer=decode_worker_init)
    pool.submit(int)
    return pool


def decode_worker_init():
    ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0)
    if os.getppid() != multiprocessing.parent_process().pid:
        os._exit(0)


def target_resolution(size):
    width, height = size
    scale = width / 1600 if width > 1600 else 1
    return int(width / scale), max(1, int(height / scale))


def decode_rgb(image, resolution):
    if image.mode != "RGB":
        image = image.convert("RGB")
    if image.size != resolution:
        image = image.resize(resolution)
    return np.array(image).transpose(2, 0, 1)


@lru_cache(maxsize=1)
def shared_block(descriptor_path, inode):
    descriptor = os.open(descriptor_path, os.O_RDWR)
    block = mmap.mmap(descriptor, 0)
    os.close(descriptor)
    return block


def decode_worker(block, index, path, size):
    with Image.open(path) as image:
        if image.size != size:
            return False
        _, height, width = shape = image_shape(size)
        view = np.ndarray(shape, np.uint8, buffer=shared_block(*block), offset=index * math.prod(shape))
        view[:] = decode_rgb(image, (width, height))
    return True


def image_shape(size):
    width, height = target_resolution(size)
    return 3, height, width


class ImagePrefetch:
    def __init__(self, pool):
        self.pool = pool
        self.pending = {}

    def start(self, source, images):
        cam_extrinsics = read_extrinsics_binary(os.path.join(sparse_directory(source), "images.bin"))
        self.decode(os.path.join(source, images), [extr.name for extr in cam_extrinsics.values()])
        return cam_extrinsics

    def decode(self, folder, names):
        paths = sorted({os.path.join(folder, name) for name in names})
        if not paths:
            return
        with Image.open(paths[0]) as image:
            size = image.size
        self.shape = image_shape(size)
        folder = "/dev/shm"
        needed, free = len(paths) * math.prod(self.shape), shutil.disk_usage(folder).free
        if needed > free:
            raise OSError(errno.ENOSPC, f"Free space must be at least {needed} bytes, got {free}", folder)
        self.file = tempfile.TemporaryFile(dir=folder)
        self.file.truncate(needed)
        self.block = mmap.mmap(self.file.fileno(), 0)
        block = f"/proc/{os.getpid()}/fd/{self.file.fileno()}", os.fstat(self.file.fileno()).st_ino
        for index, path in enumerate(paths):
            self.pending[path] = index, self.pool.submit(decode_worker, block, index, path, size)

    def take(self, path):
        index, future = self.pending[path]
        if not future.result():
            return None
        return np.ndarray(self.shape, np.uint8, buffer=self.block, offset=index * math.prod(self.shape))

    def close(self):
        if self.pending:
            wait([future for _, future in self.pending.values()])
            self.block.close()
            self.file.close()
