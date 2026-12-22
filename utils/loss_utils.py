import math
from functools import cache
import torch
import torch.nn.functional as F
from instantgs import C1, C2


@cache
def gaussian_window(size, sigma, channels, device, dtype):
    taps = torch.tensor([math.exp(-(x - size // 2) ** 2 / (2 * sigma ** 2)) for x in range(size)])
    taps = taps / taps.sum()
    return (taps[:, None] * taps[None, :]).expand(channels, 1, size, size).contiguous().to(device, dtype)


def ssim(img1, img2):
    # Mean SSIM of CHW or NCHW inputs with a per-channel Gaussian window and zero-padded borders.
    size = 11
    channels = img1.shape[-3]
    window = gaussian_window(size, 1.5, channels, img1.device, img1.dtype)

    def local_mean(x):
        return F.conv2d(x, window, padding=size // 2, groups=channels)

    mu1, mu2 = local_mean(img1), local_mean(img2)
    mu1_sq, mu2_sq, mu1_mu2 = mu1.square(), mu2.square(), mu1 * mu2
    sigma1_sq = local_mean(img1 * img1) - mu1_sq
    sigma2_sq = local_mean(img2 * img2) - mu2_sq
    sigma12 = local_mean(img1 * img2) - mu1_mu2
    numerator = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
    denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    return (numerator / denominator).mean()
