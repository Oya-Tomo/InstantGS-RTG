import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from utils.image_prefetch import ImagePrefetch, decode_pool


class SceneManager:
    def __init__(self, jobs, training):
        self.jobs = jobs
        self.training = training
        self.pool = decode_pool()
        self.prefetched = {0: self.start_prefetch(jobs[0])}

    def start_prefetch(self, job):
        prefetch = ImagePrefetch(self.pool)
        cam_extrinsics = prefetch.start(os.path.abspath(job.source_path), job.images) if self.training else None
        return prefetch, cam_extrinsics

    def __iter__(self):
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        with ThreadPoolExecutor(max_workers=1) as pool:
            ready = pool.submit(retain_cuda_context)
            import torch
            ready.result()
        from utils.general_utils import safe_state

        for index, job in enumerate(self.jobs):
            if index:
                from instantgs import device

                torch.cuda.synchronize()
                device.reset_rasterizer_state()
            self.index = index
            self.prefetch, self.cam_extrinsics = self.prefetched.pop(index, None) or self.start_prefetch(job)
            safe_state(job.quiet)
            yield job

    def prefetch_next(self):
        if self.index + 1 < len(self.jobs):
            with suppress(Exception):
                self.prefetched[self.index + 1] = self.start_prefetch(self.jobs[self.index + 1])


def retain_cuda_context():
    import instantgs_cuda_context

    instantgs_cuda_context.retain_cuda_context(0)
