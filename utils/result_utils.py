import json
import os
import tempfile
from math import inf
from pathlib import Path


REQUIRED_IMAGE_METRIC_KEYS = ("SSIM", "PSNR")
IMAGE_METRIC_KEYS = (*REQUIRED_IMAGE_METRIC_KEYS, "LPIPS")


def json_value(value):
    return "Infinity" if value == inf else value


def replace_json(path, data):
    directory, name = os.path.split(path)
    prefix = f".{name.removesuffix('.json')}-"
    staged = tempfile.NamedTemporaryFile(mode="w", dir=directory, prefix=prefix, delete=False)
    try:
        with staged:
            json.dump(data, staged, indent=True, allow_nan=False)
        os.replace(staged.name, path)
    finally:
        Path(staged.name).unlink(missing_ok=True)


def update_results_json(model_path, method, metrics, *, clear_keys=(), replace=False):
    path = os.path.join(model_path, "results.json")
    results = {}
    if os.path.isfile(path):
        with open(path) as current:
            results = json.load(current, parse_constant=str)
    if not metrics and method not in results:
        return
    if replace:
        results[method] = {}
    result = results.setdefault(method, {})
    for key in clear_keys:
        result.pop(key, None)
    result.update((key, json_value(value)) for key, value in metrics.items())
    replace_json(path, results)


def mean_image_metrics(scores):
    return {metric: values.mean().item() for metric, values in scores.items()}


def report_image_scores(model_path, method, scores):
    print("Method:", method)
    means = mean_image_metrics(scores)
    for metric, value in means.items():
        print(f"  {metric:<5}: {value:>12.7f}")
    print("")
    update_results_json(model_path, method, means, clear_keys=IMAGE_METRIC_KEYS)


def image_scores_by_name(image_names, scores):
    result = {}
    for metric, vector in scores.items():
        result[metric] = dict(zip(image_names, map(json_value, vector.tolist())))
    return result


def report_test_scores(model_path, method, names, scores):
    per_view_path = os.path.join(model_path, "per_view.json")
    per_view = {}
    if os.path.isfile(per_view_path):
        with open(per_view_path) as stream:
            per_view = json.load(stream, parse_constant=str)
    if scores is not None:
        report_image_scores(model_path, method, scores)
        per_view[method] = image_scores_by_name(names, scores)
    else:
        update_results_json(model_path, method, {}, clear_keys=IMAGE_METRIC_KEYS)
        per_view.pop(method, None)
    replace_json(per_view_path, per_view)
