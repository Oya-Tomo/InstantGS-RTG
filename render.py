import os
import sys
from argparse import ArgumentParser
from concurrent.futures import wait
from arguments import add_scene_arguments, check_option, get_combined_args, parse_scene_jobs
from utils.result_utils import report_test_scores, update_results_json
from utils.scene_manager import SceneManager
from utils.system_utils import exit_process


def render_set(views, render_state, set_dir, quiet, metrics=None):
    from utils.image_utils import view_batches
    from utils.image_writer import ImageWriter

    render_times = []
    names = []
    with ImageWriter(set_dir, len(views)) as writer:
        for start, chunk in view_batches(views, quiet=quiet):
            names += render_batch(chunk, render_state, start, render_times, writer, metrics)
    return names, render_times


def render_batch(views, render_state, offset, render_times, writer, metrics):
    from time import perf_counter
    import torch
    from utils.image_writer import frame_filename

    dtype = render_state.image_dtype
    filenames, renderings = [], []
    for index, view in enumerate(views, offset):
        filenames.append(frame_filename(index))
        renderings.append(torch.empty_like(view.original_image, dtype=dtype, device=view.world_view_transform.device,
                                           memory_format=torch.contiguous_format))
    torch.cuda.synchronize()
    for camera, rendering in zip(views, renderings):
        start_time = perf_counter()
        render_state.render(camera, out=rendering)
        torch.cuda.synchronize()
        render_times.append(perf_counter() - start_time)
    writer.save_frames(filenames, renderings, views)
    if metrics is not None:
        metrics.add((rendering, view.original_image) for rendering, view in zip(renderings, views))
    writer.wait()
    return filenames


def render_sets(args, scene_manager):
    import torch
    from scene import GaussianModel, Scene
    from instantgs import prepare_render_state
    from utils.image_utils import ImageMetrics, load_lpips, preload_lpips

    print("Rendering " + args.model_path)
    lpips = [] if args.skip_test or args.skip_metrics else [preload_lpips()]
    with torch.no_grad():
        scene = Scene(args, GaussianModel(), load_iteration=args.iteration, prefetch=scene_manager.prefetch)
        render_state = prepare_render_state(scene, args.compact_box_mult, args.fp16_image)
        wait(lpips)
        method = f"ours_{scene.loaded_iter}"
        if args.render_train:
            _, render_times = render_set(scene.get_train_cameras(), render_state,
                                         os.path.join(scene.model_path, "train", method), args.quiet)
            report_fps(scene.model_path, method, "train", render_times)
        if not args.skip_test:
            views = scene.get_test_cameras()
            metrics = None if args.skip_metrics or not views else ImageMetrics(load_lpips())
            names, render_times = render_set(views, render_state, os.path.join(scene.model_path, "test", method),
                                             args.quiet, metrics)
            report_fps(scene.model_path, method, "test", render_times)
            report_test_scores(scene.model_path, method, names, metrics.per_view_scores() if metrics is not None else None)


def report_fps(model_path, method, name, render_times):
    frame_count = len(render_times)
    fps_skip_first = 5
    timed_render_times = render_times[fps_skip_first:]
    fps_key = name + "_fps"
    result = {}
    if timed_render_times:
        result[fps_key] = len(timed_render_times) / sum(timed_render_times)
    update_results_json(model_path, method, result, clear_keys=(fps_key,))
    if not frame_count:
        print(f"[{name}] Rendered 0 frames. No FPS: no views selected.")
    elif not timed_render_times:
        print(f"[{name}] Rendered {frame_count} frames. No FPS: it needs more than {fps_skip_first} views")
    else:
        print(f"[{name}] Rendered {frame_count} frames. Average FPS: {result[fps_key]:.2f}")


def check_render_arguments(jobs):
    for args in jobs:
        check_option(args.iteration >= -1, "--iteration", "at least -1", args.iteration)
        check_option(args.render_train or not args.skip_test, "--skip_test", "used with --render_train",
                     "no --render_train")


if __name__ == "__main__":
    parser = ArgumentParser(description="Render the views of a trained model", allow_abbrev=False,
        epilog="Repeat --scene before each complete set of render arguments, including the first.")
    add_scene_arguments(parser, training=False)
    parser.add_argument("--iteration", default=-1, type=int, help="iteration of the PLY to load; -1 = the latest")
    parser.add_argument("--render_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--skip_metrics", action="store_true")
    parser.add_argument("--fp16_image", action="store_true", help="score FP16 images before PNG rounding")
    parser.add_argument("--quiet", action="store_true", help="suppress stdout and progress bars")
    jobs = parse_scene_jobs(parser, sys.argv[1:], parse=get_combined_args, check=check_render_arguments)
    scene_manager = SceneManager(jobs, training=False)
    for args in scene_manager:
        render_sets(args, scene_manager)
    exit_process()
