from functools import cache
import torch
from utils.general_utils import ProgressBar
from concurrent.futures import ThreadPoolExecutor
from instantgs import device, image_ops
from lpipsPyTorch import LPIPS
from utils.loss_utils import ssim
from utils.result_utils import IMAGE_METRIC_KEYS, REQUIRED_IMAGE_METRIC_KEYS


def view_batches(views, *, quiet):
    chunk_size = 8
    starts = range(0, len(views), chunk_size)
    progress_bar = ProgressBar(len(starts), "Rendering progress", quiet=quiet)
    for start in starts:
        yield start, views[start:start + chunk_size]
        progress_bar.update(1)
    progress_bar.close()


lpips_loader = ThreadPoolExecutor(max_workers=1)


@cache
def preload_lpips():
    return lpips_loader.submit(LPIPS)


@cache
def load_lpips():
    with ThreadPoolExecutor(max_workers=1) as pool:
        cudnn_prewarm = pool.submit(device.prewarm_cudnn)
        lpips = preload_lpips().result().cuda()
        cudnn_prewarm.result()
    return lpips


def psnr(img1, img2):
    # Per leading index (channel of a [C, H, W] image, image of a batch), peak value 1
    mse = (img1 - img2).square().flatten(1).mean(1, keepdim=True)
    return 20 * torch.log10(1.0 / mse.sqrt())


class ImageMetrics:
    def __init__(self, lpips):
        self.lpips = lpips
        active_metrics = REQUIRED_IMAGE_METRIC_KEYS if lpips is None else IMAGE_METRIC_KEYS
        self.scores = {metric: [] for metric in active_metrics}

    @torch.no_grad()
    def add(self, images):
        for prediction, target in images:
            image, gt_image = image_ops.metric_image_pair(prediction, target)
            self.scores["SSIM"].append(ssim(image, gt_image))
            self.scores["PSNR"].append(psnr(image, gt_image))
            if self.lpips is not None:
                self.scores["LPIPS"].append(self.lpips(image, gt_image))

    def per_view_scores(self):
        vectors = [torch.stack(values).reshape(-1) for values in self.scores.values()]
        lengths = [vector.numel() for vector in vectors]
        return dict(zip(self.scores, torch.cat(vectors).cpu().split(lengths)))
