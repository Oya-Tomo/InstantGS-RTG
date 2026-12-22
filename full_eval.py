import json
import os
import subprocess
import sys
from argparse import ArgumentParser
from pathlib import Path

mipnerf360_outdoor_scenes = ["bicycle", "flowers", "garden", "stump", "treehill"]
mipnerf360_indoor_scenes = ["room", "counter", "kitchen", "bonsai"]
tanks_and_temples_scenes = ["truck", "train"]
deep_blending_scenes = ["drjohnson", "playroom"]

mipnerf360_outdoor_args = ["-i", "images_4", "--compact_box_mult", "0.25", "--lambda_dssim", "0.65"]
mipnerf360_indoor_args = ["-i", "images_2", "--compact_box_mult", "0.25", "--lambda_dssim", "0.65"]
tanks_and_temples_args = ["-i", "images", "--compact_box_mult", "0.7", "--lambda_dssim", "1"]
deep_blending_args = ["-i", "images", "--compact_box_mult", "0.25", "--lambda_dssim", "0.65"]

quality_args = ["--batch_sizes", "8", "2", "--batch_size_until_iter", "900",
                "--res_downscales", "8", "4", "2", "--res_downscale_until_iter", "400", "500", "750",
                "--sh_degree_iterations", "50", "150", "300",
                "--structure_densification_interval", "100", "--densify_until_iter", "900",
                "--prune_iterations", "400", "450", "500", "550", "600", "650", "700", "750",
                "800", "850", "900", "950", "1000", "--prune_min_opacity", "0.01",
                "--optimizer_prune_fraction", "0.1", "--lambda_opacity_entropy", "0.001",
                "--densify_grad_consistency_threshold_mult", "1.15",
                "--structure_child_scale_power", "0.5", "--densify_child_shrink", "0.2",
                "--densify_child_opacity_scale", "0.5", "--position_lr_final", "0.000001",
                "--scaling_lr_init", "0.02", "--scaling_lr_final", "0.005"]


def training_settings(preset, mipnerf360, tanksandtemples, deepblending):
    groups = (("mipnerf360_outdoor", mipnerf360, mipnerf360_outdoor_scenes, mipnerf360_outdoor_args, 50),
        ("mipnerf360_indoor", mipnerf360, mipnerf360_indoor_scenes, mipnerf360_indoor_args, 50),
        ("tanks_and_temples", tanksandtemples, tanks_and_temples_scenes, tanks_and_temples_args, 15),
        ("deep_blending", deepblending, deep_blending_scenes, deep_blending_args, 15))
    quality = preset == "quality"
    iterations = 1600 if quality else 1000
    settings = {group: (dataset_path, scenes,
        quality_args + flags + ["--lambda_l2", str(lambda_l2)] if quality else flags)
        for group, dataset_path, scenes, flags, lambda_l2 in groups}
    return iterations, settings


def print_metrics_table(output_path, all_scenes, iteration):
    method = f"ours_{iteration}"
    print(f"{'scene':<12}{'PSNR':>9}{'SSIM':>9}{'LPIPS':>9}")
    for scene in all_scenes:
        with open(Path(output_path) / scene / "results.json") as stream:
            metrics = json.load(stream)[method]
        print(f"{scene:<12}{float(metrics['PSNR']):>9.3f}{metrics['SSIM']:>9.4f}{metrics['LPIPS']:>9.4f}")


def evaluation_arguments():
    parser = ArgumentParser(description="Full evaluation script parameters", allow_abbrev=False)
    parser.add_argument("--skip_training", action="store_true", help="do not train")
    parser.add_argument("--skip_evaluation", action="store_true", help="skip test PNG export and scoring")
    parser.add_argument("--skip_metrics", action="store_true")
    parser.add_argument("--preset", choices=["default", "quality"], default="default",
                        help="training settings: default, or quality (longer schedule, larger batches)")
    parser.add_argument("--output_path", default=None,
                        help="output directory; default ./eval, or ./eval_quality for the quality preset")
    parser.add_argument("--metrics_only", action="store_true",
                        help="score test views during training; save no models or images and skip render.py")
    parser.add_argument('--mipnerf360', "-m360", default="data/mipnerf360", help="Mip-NeRF 360 dataset directory")
    parser.add_argument("--tanksandtemples", "-tat", default="data/tandt", help="Tanks and Temples dataset directory")
    parser.add_argument("--deepblending", "-db", default="data/db", help="Deep Blending dataset directory")
    return parser.parse_args()


def evaluate(args):
    output = Path(args.output_path or ("./eval_quality" if args.preset == "quality" else "./eval"))
    iterations, groups = training_settings(args.preset, args.mipnerf360, args.tanksandtemples, args.deepblending)
    train = [sys.executable, "-u", "train.py"]
    render = [sys.executable, "-u", "render.py"]
    scenes = []
    for dataset, names, settings in groups.values():
        for name in names:
            scenes.append(name)
            model = str(output / name)
            train.extend(["--scene", "-s", os.path.join(dataset, name), "-m", model, "--eval",
                          "--iterations", str(iterations), *settings])
            render.extend(["--scene", "-m", model, "--iteration", str(iterations)])
            if args.metrics_only:
                train.append("--metrics_only")
            if args.skip_metrics:
                render.append("--skip_metrics")
    if not args.skip_training:
        subprocess.run(train, check=True)
    if not args.metrics_only and not args.skip_evaluation:
        subprocess.run(render, check=True)
    if not args.skip_metrics and not args.skip_evaluation:
        print_metrics_table(output, scenes, iterations)


if __name__ == "__main__":
    try:
        evaluate(evaluation_arguments())
    except subprocess.CalledProcessError as error:
        if error.returncode != 2:
            raise
        sys.exit(2)
