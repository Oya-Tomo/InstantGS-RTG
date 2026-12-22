from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
from PIL import Image
from instantgs import image_ops
from utils.system_utils import worker_count


def frame_filename(index):
    return f"{index:05d}.png"


def remove_frames(directory):
    for filename in os.listdir(directory):
        stem, extension = os.path.splitext(filename)
        if extension == ".png" and stem.isdecimal():
            os.unlink(os.path.join(directory, filename))


class ImageWriter:
    folders = ("renders", "gt")

    def __init__(self, set_dir, frame_count):
        for folder in self.folders:
            directory = os.path.join(set_dir, folder)
            os.makedirs(directory, exist_ok=True)
            remove_frames(directory)
        workers = worker_count(len(self.folders) * frame_count)
        self.executor = ThreadPoolExecutor(max_workers=workers)
        self.set_dir = set_dir
        self.futures = deque()
        self.max_pending = 4 * workers

    def __enter__(self):
        return self

    def __exit__(self, exception_type, *_):
        self.executor.shutdown()
        if exception_type is not None:
            for folder in self.folders:
                remove_frames(os.path.join(self.set_dir, folder))

    def save(self, image, path):
        self.futures.append(self.executor.submit(self.write_png, image, path))
        if len(self.futures) >= self.max_pending:
            self.futures.popleft().result()

    def save_frames(self, filenames, renderings, views):
        rendered_folder, target_folder = self.folders
        for filename, rendering, view in zip(filenames, renderings, views):
            self.save(rendering, os.path.join(self.set_dir, rendered_folder, filename))
            self.save(view.original_image, os.path.join(self.set_dir, target_folder, filename))

    def wait(self):
        while self.futures:
            self.futures.popleft().result()

    def write_png(self, image, path):
        Image.fromarray(image_ops.png_pixels(image).numpy()).save(path)
