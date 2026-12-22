<h1 align="center">InstantGS</h1>

<p align="center"><strong>Redesigning 3D Gaussian Splatting for Subsecond Training</strong></p>

<p align="center">
  <a href="https://jonggul2.github.io/">Jongyoon Kim</a> · <a href="https://sites.google.com/view/jungdam">Jungdam Won</a><br>
  Seoul National University
</p>

<p align="center">
  <a href="https://jonggul2.github.io/instantgs/"><img src="https://img.shields.io/badge/Project-Page-blue" alt="Project page"></a>
  <a href="https://arxiv.org/abs/2612.29510"><img src="https://img.shields.io/badge/arXiv-2612.29510-b31b1b" alt="arXiv: 2612.29510"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-green" alt="License: Apache 2.0"></a>
</p>

<p align="center"><strong>InstantGS trains a scene in under 1 second.</strong></p>

<p align="center">
  <img src="assets/teaser.avif" width="100%" alt="Twelve scenes training in real time on one RTX 5090, with the training-time bar">
</p>

<p align="center"><sub>12 scenes from Mip-NeRF360, Tanks&amp;Temples, and Deep Blending, trained on one RTX 5090.</sub></p>

This repository contains the official implementation of InstantGS, which redesigns both the 3DGS training
algorithm and its GPU execution.

## Installation

Requires Linux, an NVIDIA GPU of compute capability 8.0 (Ampere) or newer and driver 575 or newer. The conda
environment brings CUDA 12.9, PyTorch 2.8 and the compiler, so no system CUDA toolkit is needed; creating it
compiles the CUDA extensions and the viewer for your GPU.

```bash
git clone https://github.com/jonggul2/InstantGS.git
cd InstantGS
conda env create --file environment.yml
conda activate instantgs
```

## Datasets

Download the three benchmark archives and unzip them into `data/`:

```bash
mkdir -p data/mipnerf360
wget https://storage.googleapis.com/gresearch/refraw360/360_v2.zip
wget https://storage.googleapis.com/gresearch/refraw360/360_extra_scenes.zip
wget https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip
unzip 360_v2.zip -d data/mipnerf360
unzip 360_extra_scenes.zip -d data/mipnerf360
unzip tandt_db.zip -d data
```

This gives the 13 scenes of the paper:

```
data/
├── mipnerf360/   bicycle bonsai counter flowers garden kitchen room stump treehill
├── tandt/        train truck
└── db/           drjohnson playroom
```

## Training and Evaluation

### All scenes

```bash
python full_eval.py                    # InstantGS
python full_eval.py --preset quality   # InstantGS (Quality)
python full_eval.py --metrics_only --output_path output/metrics  # scores only, no models or renders
```

Per-scene results are saved to `eval/<scene>/results.json` (`eval_quality/<scene>/results.json` for Quality).

### Single scene

```bash
python train.py -s data/mipnerf360/bicycle -m output/bicycle --eval -i images_4 --compact_box_mult 0.25 --lambda_dssim 0.65
python render.py -m output/bicycle
```

The benchmark settings per dataset:

| Scenes | Flags |
|---|---|
| Mip-NeRF360 outdoor: bicycle, flowers, garden, stump, treehill | `-i images_4 --compact_box_mult 0.25 --lambda_dssim 0.65` |
| Mip-NeRF360 indoor: room, counter, kitchen, bonsai | `-i images_2 --compact_box_mult 0.25 --lambda_dssim 0.65` |
| Tanks&Temples: truck, train | `--compact_box_mult 0.7 --lambda_dssim 1` |
| Deep Blending: drjohnson, playroom | `--compact_box_mult 0.25 --lambda_dssim 0.65` |

## Viewer

An interactive Vulkan viewer for exploring trained scenes in real time.

```bash
instantgs-viewer -m output/bicycle
```

Move with `W` `A` `S` `D` `Q` `E` and look around with the right mouse button. See `Controls` in the viewer for the rest.

<p align="center">
  <img src="assets/viewer.webp" width="100%" alt="The viewer showing the bicycle scene">
</p>

## Results

Averages per benchmark on one RTX 5090. Time is the training time and N is the number of Gaussians.

| Method | Dataset | Time (s) | PSNR | SSIM | LPIPS | FPS | N |
|---|---|---|---|---|---|---|---|
| InstantGS | Mip-NeRF360 | 0.60 | 27.32 | 0.822 | 0.217 | 6765 | 1.5M |
| | Tanks&Temples | 0.53 | 23.58 | 0.857 | 0.172 | 6810 | 0.8M |
| | Deep Blending | 0.31 | 30.22 | 0.910 | 0.252 | 11214 | 0.8M |
| InstantGS (Quality) | Mip-NeRF360 | 2.41 | 28.17 | 0.834 | 0.195 | 3683 | 3.3M |
| | Tanks&Temples | 1.91 | 24.66 | 0.874 | 0.146 | 3671 | 1.8M |
| | Deep Blending | 1.07 | 30.45 | 0.914 | 0.233 | 7567 | 1.6M |

## Citation

```bibtex
@misc{kim2026instantgs,
  title  = {{InstantGS}: Redesigning {3D} Gaussian Splatting for Subsecond Training},
  author = {Kim, Jongyoon and Won, Jungdam},
  year   = {2026},
  eprint = {2612.29510},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.29510}
}
```

## Acknowledgements

We thank the authors of [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) and [SAD-GS](https://github.com/LinjieLyu/SADGS) for their great work.

## License

Code is licensed under [Apache-2.0](LICENSE).
