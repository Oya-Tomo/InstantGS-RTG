import json
import os
import sys
import uuid
from argparse import ArgumentParser
from concurrent.futures import wait
from time import perf_counter
from arguments import add_scene_arguments, add_training_arguments, check_arguments, parse_scene_jobs
from arguments.schedule import training_schedule
from utils.result_utils import IMAGE_METRIC_KEYS, update_results_json
from utils.scene_manager import SceneManager
from utils.system_utils import CFG_ARGS_FILENAME, exit_process


def train(args, scene_manager):
    import torch
    from scene import GaussianModel, Scene
    from utils.general_utils import ProgressBar
    from utils.image_utils import preload_lpips
    from instantgs import prepare_training_state

    lpips = [preload_lpips()] if args.metrics_only and args.eval and not args.skip_lpips else []
    torch.cuda.reset_peak_memory_stats()
    resident_bytes = torch.cuda.memory_allocated()
    gaussians = GaussianModel()
    schedule = training_schedule(args)
    prepare_output_and_config(args)
    density_iterations = schedule.density_iterations
    scene = Scene(args, gaussians, schedule=schedule, prefetch=scene_manager.prefetch,
                  cam_extrinsics=scene_manager.cam_extrinsics)
    training_state = prepare_training_state(scene, args, schedule)
    print(f'Structure tensor time: {training_state.structure_tensor_time_sec:.4f}s')
    wait(lpips)

    progress_bar = ProgressBar(args.iterations - 1, "Training progress", quiet=args.quiet)
    train_wall_start = perf_counter()
    for iteration in range(1, args.iterations):
        training_state.train_step(iteration)
        if iteration in density_iterations:
            training_state.densify_and_prune(iteration)
        if iteration % 100 == 0:
            progress_bar.update(100)
    progress_bar.close()
    training_state.finalize_training()
    train_time = perf_counter() - train_wall_start

    peak_memory_bytes = torch.cuda.max_memory_allocated() - resident_bytes + training_state.state_buffer_bytes
    report_training_stats(args.model_path, args.iterations, gaussians.get_xyz.shape[0], train_time, peak_memory_bytes,
                          training_state.structure_tensor_time_sec)
    scene_manager.prefetch_next()
    training_state.release_buffers()
    gaussians.release_training_storage()
    del training_state
    if not args.metrics_only:
        print(f'\n[ITER {args.iterations}] Saving Gaussians')
        scene.save(args.iterations)
        return
    scene.train_cameras = None
    evaluate_test_views(args, scene)


def prepare_output_and_config(args):
    args.source_path = os.path.abspath(args.source_path)
    if not args.model_path:
        args.model_path = os.path.join("./output", str(uuid.uuid4())[:10])
    print('Output folder: {}'.format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, CFG_ARGS_FILENAME), 'w') as config:
        json.dump(vars(args), config, indent=2)


def report_training_stats(model_path, iteration, gaussian_number, train_time, peak_memory_bytes,
                          structure_tensor_time_sec):
    print(f'Gaussian number: {gaussian_number}')
    print(f'Training time: {train_time}')
    update_results_json(model_path, f"ours_{iteration}", {
        'train_time_sec': train_time, 'gaussian_number': gaussian_number,
        'peak_memory_bytes': peak_memory_bytes,
        'structure_tensor_time_sec': structure_tensor_time_sec}, replace=True)


def evaluate(scene, compact_box_mult, skip_lpips, *, quiet=False):
    import torch
    from instantgs import prepare_render_state
    from utils.image_utils import ImageMetrics, load_lpips, view_batches
    from utils.result_utils import mean_image_metrics

    views = sorted(scene.get_test_cameras(), key=lambda view: view.image_name)
    if not views:
        print("[test] No views to evaluate")
        return {}
    with torch.no_grad():
        render_state = prepare_render_state(scene, compact_box_mult)
        torch.cuda.empty_cache()
        metrics = ImageMetrics(None if skip_lpips else load_lpips())
        for _, chunk in view_batches(views, quiet=quiet):
            metrics.add(zip(render_state.render_byte_images(chunk), (view.original_image for view in chunk)))
        print(f"[test] Rendered {len(views)} frames for metrics")
        return mean_image_metrics(metrics.per_view_scores())


def evaluate_test_views(args, scene):
    metrics = evaluate(scene, args.compact_box_mult, args.skip_lpips, quiet=args.quiet)
    update_results_json(args.model_path, f"ours_{args.iterations}", metrics, clear_keys=IMAGE_METRIC_KEYS)
    if not metrics:
        return
    lpips_text = f"{metrics['LPIPS']:.7f}" if 'LPIPS' in metrics else 'skipped'
    print(f"[ITER {args.iterations}] Evaluating test: SSIM {metrics['SSIM']:.7f}  "
          f"PSNR {metrics['PSNR']:.7f}  LPIPS {lpips_text}")


if __name__ == "__main__":
    parser = ArgumentParser(description="Training script parameters", allow_abbrev=False,
        epilog="Repeat --scene before each complete set of training arguments, including the first.")
    add_scene_arguments(parser, training=True)
    add_training_arguments(parser)
    parser.add_argument("--quiet", action="store_true", help="suppress stdout and progress bars")
    jobs = parse_scene_jobs(parser, sys.argv[1:], parse=ArgumentParser.parse_args, check=check_arguments)
    scene_manager = SceneManager(jobs, training=True)
    for args in scene_manager:
        train(args, scene_manager)
        print("\nTraining complete.")
    exit_process()
