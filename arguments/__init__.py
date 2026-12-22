from argparse import ArgumentParser
import json
import math
from ctypes import c_float
import os
from arguments.schedule import densification_range
from utils.system_utils import CFG_ARGS_FILENAME, POINT_CLOUD_DIR


MAX_BATCH_SIZE = 8


def add_scene_arguments(parser, *, training):
    group = parser.add_argument_group("Loading Parameters")
    group.add_argument("--source_path", "-s", type=str, default="" if training else None)
    group.add_argument("--model_path", "-m", type=str, default="" if training else None)
    group.add_argument("--images", "-i", type=str, default="images" if training else None)
    group.add_argument("--white_background", "-w", action="store_true", default=False if training else None)
    group.add_argument("--eval", action="store_true", default=False if training else None)
    if training:
        group.add_argument("--pcd_init_opacity", type=float, default=0.2)
        group.add_argument("--initial_capacity", type=int, default=2_000_000)
        group.add_argument("--metrics_only", action="store_true", default=False)
        group.add_argument("--skip_lpips", action="store_true", default=False)


def add_training_arguments(parser):
    group = parser.add_argument_group("Optimization Parameters")
    # Schedule
    group.add_argument("--iterations", type=int, default=1000)
    group.add_argument("--sh_degree_iterations", type=int, nargs="*", default=[150, 350, 550])
    group.add_argument("--res_downscales", type=float, nargs="*", default=[4.0, 2.0])
    group.add_argument("--res_downscale_until_iter", type=int, nargs="*", default=[400, 600])
    group.add_argument("--batch_sizes", type=int, nargs="*", default=[4, 2])
    group.add_argument("--batch_size_until_iter", type=int, nargs="*", default=[800])

    # Learning rates
    group.add_argument("--position_lr_init", type=float, default=0.00016)
    group.add_argument("--position_lr_final", type=float, default=5e-06)
    group.add_argument("--feature_lr", type=float, default=0.0025)
    group.add_argument("--feature_rest_lr", type=float, default=0.00065)
    group.add_argument("--opacity_lr", type=float, default=0.05)
    group.add_argument("--scaling_lr_init", type=float, default=0.04)
    group.add_argument("--scaling_lr_final", type=float, default=0.01)
    group.add_argument("--rotation_lr_init", type=float, default=0.004)
    group.add_argument("--rotation_lr_final", type=float, default=0.002)

    # Adam
    group.add_argument("--adam_beta1", type=float, default=0.6)
    group.add_argument("--adam_beta2", type=float, default=0.9985)
    group.add_argument("--adam_eps", type=float, default=1e-8)
    group.add_argument("--sparse_adam_from_iter", type=int, default=0)
    group.add_argument("--ema_decay", type=float, default=0.98)

    # Loss
    group.add_argument("--lambda_dssim", type=float, default=0.2)
    group.add_argument("--lambda_l2", type=float, default=6.0)
    group.add_argument("--lambda_opacity_entropy", type=float, default=0.03)
    group.add_argument("--opacity_entropy_window", type=int, default=100)
    group.add_argument("--opacity_entropy_stride", type=int, default=2)
    group.add_argument("--lambda_scale_reg", type=float, default=1e-07)

    # Densification
    group.add_argument("--densification_interval", type=int, default=40)
    group.add_argument("--densify_from_iter", type=int, default=60)
    group.add_argument("--densify_until_iter", type=int, default=700)
    group.add_argument("--densify_grad_abs_threshold", type=float, default=0.0005)
    group.add_argument("--densify_grad_consistency_threshold_mult", type=float, default=1.5)
    group.add_argument("--densify_prune_min_opacity", type=float, default=0.005)
    group.add_argument("--densify_child_shrink", type=float, default=0.45)
    group.add_argument("--densify_child_offset", type=float, default=1.0)
    group.add_argument("--densify_child_opacity_scale", type=float, default=0.8)

    # Structure densification
    group.add_argument("--structure_densification_interval", type=int, default=200)
    group.add_argument("--opacity_reset_after_structure_densify", type=int, default=50)
    group.add_argument("--opacity_reset_decay", type=float, default=0.9)
    group.add_argument("--structure_grad_threshold", type=float, default=0.0002)
    group.add_argument("--structure_grad_abs_threshold", type=float, default=0.0002)
    group.add_argument("--percent_dense", type=float, default=0.001)
    group.add_argument("--importance_score_threshold", type=float, default=0.5)
    group.add_argument("--split_ratio_threshold", type=float, default=0.8)
    group.add_argument("--split_ratio_grad_threshold", type=float, default=1e-05)
    group.add_argument("--structure_child_scale_power", type=float, default=1.0)
    group.add_argument("--structure_child_opacity_scale", type=float, default=1.0)

    # Pruning
    group.add_argument("--prune_ratio_threshold", type=float, default=0.8)
    group.add_argument("--prune_min_opacity", type=float, default=0.05)
    group.add_argument("--prune_max_scale", type=float, default=0.0)
    group.add_argument("--prune_iterations", type=int, nargs="*", default=[500, 750])
    group.add_argument("--optimizer_prune_fraction", type=float, default=0.25)

    # Probe
    group.add_argument("--probe_radius", type=float, default=1.0)
    group.add_argument("--probe_split_ratio_threshold", type=float, default=0.6)
    group.add_argument("--probe_loss_ratio_threshold", type=float, default=0.7)

    # Frequency statistics
    group.add_argument("--freq_stats_interval", type=int, default=20)
    group.add_argument("--freq_opacity_threshold", type=float, default=0.4)
    group.add_argument("--freq_transmittance_threshold", type=float, default=0.9)
    group.add_argument("--eta_high_threshold", type=float, default=0.75)
    group.add_argument("--eta_low_threshold", type=float, default=0.1)

    # Scene bounds
    group.add_argument("--no_sample_bbox_faces", action="store_true", default=False)
    group.add_argument("--compact_box_mult", type=float, default=1.0)


def parse_scene_jobs(parser, argv, *, parse, check):
    groups = [[]]
    for token in argv[1:] if argv[:1] == ["--scene"] else argv:
        if token == "--scene":
            groups.append([])
        else:
            groups[-1].append(token)
    jobs = [parse(parser, group) for group in groups]
    try:
        check(jobs)
    except ValueError as error:
        parser.error(error)
    return jobs


def get_combined_args(parser : ArgumentParser, argv):
    args = parser.parse_args(argv)
    cfgfilepath = os.path.join(args.model_path or "", CFG_ARGS_FILENAME)
    with open(cfgfilepath) as cfg_file:
        saved = json.load(cfg_file)
    overrides = {name: value for name, value in vars(args).items() if value is not None}
    vars(args).update(saved, **overrides)
    return args


def strictly_increasing(values):
    return all(left < right for left, right in zip(values, values[1:]))


def check_option(valid, name, expected, value):
    if not valid:
        raise ValueError(f"argument {name}: must be {expected}, got {value}")


def check_arguments(jobs):
    outputs = [os.path.realpath(job.model_path) for job in jobs if job.model_path]
    check_option(len(set(outputs)) == len(outputs), "--model_path/-m", "a different folder for every --scene", outputs)
    for opt in jobs:
        if not opt.source_path or not opt.images:
            raise ValueError("the following arguments are required: --source_path/-s, --images/-i")
        check_option(not (opt.model_path and os.path.lexists(os.path.join(opt.model_path, POINT_CLOUD_DIR))),
                     "--model_path/-m", f"a folder without {POINT_CLOUD_DIR}", repr(opt.model_path))
        check_option(0 < opt.pcd_init_opacity < 1, "--pcd_init_opacity", "in (0, 1)", opt.pcd_init_opacity)
        check_option(0 <= opt.prune_max_scale < math.inf, "--prune_max_scale", "finite and at least 0",
                     opt.prune_max_scale)
        for name, value in (("--lambda_dssim", opt.lambda_dssim),
                            ("--probe_split_ratio_threshold", opt.probe_split_ratio_threshold)):
            check_option(0 <= value <= 1, name, "in [0, 1]", value)
        for name, value in (("--adam_beta1", opt.adam_beta1), ("--ema_decay", opt.ema_decay)):
            check_option(0 <= c_float(value).value < 1, name, "in [0, 1) as float32", value)
        check_option(0 < c_float(opt.adam_beta2).value < 1, "--adam_beta2", "in (0, 1) as float32", opt.adam_beta2)
        check_option(c_float(opt.adam_eps).value > 0, "--adam_eps", "above 0 as float32", opt.adam_eps)
        for name, start, end in (("position", opt.position_lr_init, opt.position_lr_final),
                                 ("scaling", opt.scaling_lr_init, opt.scaling_lr_final),
                                 ("rotation", opt.rotation_lr_init, opt.rotation_lr_final)):
            check_option(start == end == 0 or 0 < start < math.inf and 0 < end < math.inf, f"--{name}_lr_init",
                         f"finite and above 0 like --{name}_lr_final, or both 0", f"{start} and {end}")
        for name, value in (("--iterations", opt.iterations), ("--freq_stats_interval", opt.freq_stats_interval),
                            ("--densification_interval", opt.densification_interval),
                            ("--structure_densification_interval", opt.structure_densification_interval),
                            ("--opacity_entropy_stride", opt.opacity_entropy_stride)):
            check_option(value >= 1, name, "at least 1", value)
        check_option(len(opt.sh_degree_iterations) == 3, "--sh_degree_iterations", "3 iterations",
                     opt.sh_degree_iterations)
        check_option(len(opt.batch_sizes) == 1 + len(opt.batch_size_until_iter), "--batch_size_until_iter",
                     "one iteration per --batch_sizes value but the last", opt.batch_size_until_iter)
        check_option(all(1 <= size <= MAX_BATCH_SIZE for size in opt.batch_sizes), "--batch_sizes",
                     f"in [1, {MAX_BATCH_SIZE}]", opt.batch_sizes)
        scales, scale_ends = opt.res_downscales, opt.res_downscale_until_iter
        check_option(len(scales) == len(scale_ends), "--res_downscale_until_iter",
                     "one iteration per --res_downscales value", scale_ends)
        check_option(all(1 <= scale < math.inf for scale in scales), "--res_downscales", "finite and at least 1",
                     scales)
        if len(scales) > 1:
            check_option(scales[-1] > 1 and strictly_increasing(scales[::-1]), "--res_downscales",
                         "strictly decreasing and above 1", scales)
            check_option(scale_ends[-1] <= opt.iterations, "--res_downscale_until_iter",
                         f"at most --iterations {opt.iterations}", scale_ends)
        check_option(all(i < opt.iterations for i in opt.prune_iterations), "--prune_iterations",
                     f"below --iterations {opt.iterations}", opt.prune_iterations)
        for name, steps in (("--sh_degree_iterations", opt.sh_degree_iterations),
                            ("--batch_size_until_iter", opt.batch_size_until_iter),
                            ("--res_downscale_until_iter", scale_ends), ("--prune_iterations", opt.prune_iterations)):
            check_option(not steps or steps[0] >= 1 and strictly_increasing(steps), name,
                         "at least 1 and strictly increasing", steps)
        structure = densification_range(opt, opt.structure_densification_interval)
        check_option(not (opt.optimizer_prune_fraction and structure and structure[-1] > 32767),
                     "--optimizer_prune_fraction", "0 with structure densification after iteration 32767",
                     opt.optimizer_prune_fraction)
