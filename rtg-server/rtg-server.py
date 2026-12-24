"""Web server that builds a 3D Gaussian Splatting model of a scene while its photos are being taken.

Each round poses all photos with COLMAP, trains InstantGS on them and replaces the model shown in the browser.
"""
import io
import json
import logging
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent
INSTANTGS = Path("/opt/instantgs")
DATA = Path("/data")
MIN_IMAGES, MAX_IMAGES = 8, 2000
MAX_IMAGE_SIDE = 1600
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
log = logging.getLogger("uvicorn.error")


# --- Scenes on disk -------------------------------------------------------------------------------------------------

class Scene:
    """The photos of one capture and the latest model. All photos share one size: they are solved as one camera."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.images, self.workspace = directory / "images", directory / "workspace"
        self.record = json.loads((directory / "scene.json").read_text())
        self.image_count = len(list(self.images.iterdir()))
        self.attempted = self.model["image_count"] if self.model else 0  # Photo count of the last round.
        self.phase = "ready" if self.model else "collecting"
        self.lock = threading.Lock()

    @classmethod
    def create(cls, name: str):
        directory = DATA / "scenes" / uuid4().hex[:12]
        for folder in ("images", "workspace"):
            (directory / folder).mkdir(parents=True)
        write_json(directory / "scene.json", {"name": name, "size": None, "model": None})
        return cls(directory)

    @property
    def model(self):
        return self.record["model"]

    @property
    def pending(self):
        return self.image_count >= MIN_IMAGES and self.image_count > self.attempted

    def model_path(self, revision):
        return self.directory / f"model-{revision}.splat"

    def describe(self):
        return {"id": self.directory.name, "name": self.record["name"], "phase": self.phase, "model": self.model,
                "image_count": self.image_count, "min_images": MIN_IMAGES}

    def add_image(self, data: bytes):
        """Raises ValueError with a message for the person taking the photos."""
        size = list(jpeg_size(data))
        with self.lock:
            if self.image_count >= MAX_IMAGES:
                raise ValueError(f"1シーンの写真は{MAX_IMAGES}枚までです")
            if self.record["size"] is None:
                self.update(size=size)
            elif size != self.record["size"]:
                raise ValueError("写真の大きさが途中で変わりました。端末の向きを撮影開始時に戻してください")
            staged = self.directory / "upload.tmp"
            staged.write_bytes(data)
            staged.rename(self.images / f"{self.image_count:05d}.jpg")
            self.image_count += 1

    def publish(self, splat: Path, **details):
        with self.lock:
            previous = self.model["revision"] if self.model else 0
            splat.rename(self.model_path(previous + 1))
            self.update(model={"revision": previous + 1, **details})
        self.model_path(previous).unlink(missing_ok=True)

    def update(self, **changes):
        self.record = {**self.record, **changes}
        write_json(self.directory / "scene.json", self.record)


def write_json(path: Path, value):
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(value, ensure_ascii=False))
    staged.rename(path)


def jpeg_size(data: bytes):
    try:
        # The format is fixed so that uploads only ever reach the JPEG decoder.
        with Image.open(io.BytesIO(data), formats=("JPEG",)) as image:
            if max(image.size) <= MAX_IMAGE_SIDE and image.mode == "RGB":
                image.load()
                return image.size
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
        raise ValueError("JPEG画像として読み込めません") from error
    raise ValueError(f"長辺{MAX_IMAGE_SIDE}px以下のカラーJPEGにしてください")


# --- Reconstruction -------------------------------------------------------------------------------------------------

def solve_poses(images: Path, workspace: Path, dataset: Path, image_count: int):
    """Write those of the first photos that could be posed as an undistorted COLMAP dataset.

    Features, matches and the solved model stay in the workspace, so a round mostly pays for its new photos.
    """
    import pycolmap

    database, model = workspace / "database.db", workspace / "model"
    names = sorted(path.name for path in images.iterdir())[:image_count]
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.sift.max_num_features = 4096
    pycolmap.extract_features(database, images, names, pycolmap.CameraMode.SINGLE,
                              pycolmap.ImageReaderOptions(camera_model="SIMPLE_RADIAL"), extraction)
    if len(names) <= 60:
        pycolmap.match_exhaustive(database)
    else:  # Neighbours, plus earlier photos at growing distances.
        pycolmap.match_sequential(
            database, pairing_options=pycolmap.SequentialPairingOptions(overlap=12, quadratic_overlap=True))

    def map_images(start=""):
        output = workspace / "mapping"
        shutil.rmtree(output, ignore_errors=True)
        output.mkdir()
        # A fresh start tries several first pairs: handheld photos often split, and the first group may be tiny.
        options = pycolmap.IncrementalPipelineOptions(multiple_models=not start, min_model_size=3)
        options.mapper.init_min_tri_angle = 8
        options.mapper.abs_pose_min_num_inliers = 20
        options.mapper.abs_pose_min_inlier_ratio = 0.15
        return list(pycolmap.incremental_mapping(database, images, output, options, start).values())

    candidates = map_images(model) if model.exists() else []
    if not any(2 * candidate.num_reg_images() >= len(names) for candidate in candidates):
        candidates += map_images()  # The kept model may have started from a poor pair.
    if not candidates:
        sys.exit("no photo could be posed")
    model.mkdir(exist_ok=True)
    max(candidates, key=lambda candidate: candidate.num_reg_images()).write(model)
    shutil.rmtree(dataset, ignore_errors=True)
    pycolmap.undistort_images(dataset, model, images)


def export_splat(ply: Path, splat: Path):
    """Convert a trained PLY, whose packed SH only InstantGS reads, to .splat. Returns the Gaussian count."""
    from utils.ply_utils import read_ply

    vertex = read_ply(ply)["vertex"]

    def columns(names):
        return np.stack([vertex[name] for name in names.split()], axis=1)

    def to_byte(values):
        return np.rint(np.clip(values, 0, 1) * 255)

    records = np.empty(len(vertex), [("position", "<f4", 3), ("scale", "<f4", 3), ("color", "u1", 4),
                                     ("rotation", "u1", 4)])
    records["position"] = columns("x y z")
    records["scale"] = np.exp(columns("scale_0 scale_1 scale_2"))
    records["color"][:, :3] = to_byte(0.5 + 0.28209479177387814 * columns("f_dc_0 f_dc_1 f_dc_2"))
    records["color"][:, 3] = to_byte(1 / (1 + np.exp(-vertex["opacity"])))
    rotation = columns("rot_0 rot_1 rot_2 rot_3")
    rotation = rotation / np.linalg.norm(rotation, axis=1, keepdims=True)
    records["rotation"] = np.clip(np.rint(rotation * 128 + 128), 0, 255)
    records.tofile(splat)
    return len(records)


def newest_view(cameras):
    """The pose of the newest photo, with the up direction averaged over all photos."""
    newest = max(cameras, key=lambda camera: camera["img_name"])
    up = -np.mean([camera["rotation"] for camera in cameras], axis=0)[:, 1]
    return {"position": newest["position"], "forward": [row[2] for row in newest["rotation"]],
            "up": (up / np.linalg.norm(up)).tolist()}


def reconstruct(scene: Scene):
    """One round. The heavy steps are separate processes, so a crash in COLMAP or CUDA only fails the round."""
    image_count, started = scene.image_count, time.perf_counter()
    dataset, output = scene.workspace / "dataset", scene.workspace / "training"
    scene.attempted = image_count
    try:
        scene.phase = "posing"
        subprocess.run([sys.executable, __file__, "solve", scene.images, scene.workspace, dataset,
                        str(image_count)], check=True)
        posed = time.perf_counter()
        scene.phase = "training"
        shutil.rmtree(output, ignore_errors=True)
        subprocess.run([sys.executable, "train.py", "-s", dataset, "-m", output, "--quiet"], cwd=INSTANTGS, check=True)
        splat = scene.workspace / "model.splat"
        gaussian_count = export_splat(next(output.glob("point_cloud/*/point_cloud.ply")), splat)
        cameras = json.loads((output / "cameras.json").read_text())
        scene.publish(splat, image_count=image_count, registered_count=len(cameras), gaussian_count=gaussian_count,
                      view=newest_view(cameras))
        scene.phase = "ready"
        log.info("scene %s: %d/%d photos, %d Gaussians, poses %.1fs, training %.1fs", scene.directory.name,
                 len(cameras), image_count, gaussian_count, posed - started, time.perf_counter() - posed)
    except Exception:
        scene.phase = "failed"
        log.exception("scene %s: round with %d photos failed", scene.directory.name, image_count)


def reconstruct_forever():
    """One scene at a time, because there is one GPU."""
    while True:
        for scene in [scene for scene in scenes.values() if scene.pending]:
            reconstruct(scene)
        photo_arrived.wait()
        photo_arrived.clear()


# --- HTTP -----------------------------------------------------------------------------------------------------------

app = FastAPI(title="rtg-server")
scenes: dict[str, Scene] = {}
photo_arrived = threading.Event()


class NewScene(BaseModel):
    name: str = Field(min_length=1, max_length=80)


def find(scene_id):
    if scene_id not in scenes:
        raise HTTPException(404, "シーンがありません")
    return scenes[scene_id]


@app.get("/")
def page():
    return FileResponse(HERE / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/scenes")
def list_scenes():
    return [scene.describe() for scene in list(scenes.values())]


@app.post("/api/scenes", status_code=201)
def create_scene(new: NewScene):
    scene = Scene.create(new.name)
    scenes[scene.directory.name] = scene
    return scene.describe()


@app.get("/api/scenes/{scene_id}")
def get_scene(scene_id: str):
    return find(scene_id).describe()


@app.post("/api/scenes/{scene_id}/images", status_code=201)
async def add_image(scene_id: str, request: Request):
    """The body is one JPEG."""
    scene, data = find(scene_id), bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "写真のファイルが大きすぎます")
    try:
        await run_in_threadpool(scene.add_image, bytes(data))
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    photo_arrived.set()
    return scene.describe()


@app.get("/api/scenes/{scene_id}/model.splat")
def get_model(scene_id: str):
    scene = find(scene_id)
    if not scene.model:
        raise HTTPException(404, "モデルはまだありません")
    return FileResponse(scene.model_path(scene.model["revision"]), media_type="application/octet-stream",
                        headers={"Cache-Control": "no-store"})


def certificate():
    """Browsers only open the camera on HTTPS pages, so a self-signed certificate is made on the first start."""
    key, cert = DATA / "tls/key.pem", DATA / "tls/cert.pem"
    if not cert.exists():
        key.parent.mkdir(exist_ok=True)
        subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
                        "-nodes", "-days", "800", "-subj", "/CN=rtg-server", "-addext", "subjectAltName=DNS:localhost",
                        "-keyout", key, "-out", cert], check=True, stderr=subprocess.DEVNULL)
    return {"ssl_keyfile": key, "ssl_certfile": cert}


def serve():
    scenes.update((path.parent.name, Scene(path.parent)) for path in sorted(DATA.glob("scenes/*/scene.json")))
    app.mount("/vendor", StaticFiles(directory=HERE / "vendor"))
    threading.Thread(target=reconstruct_forever, daemon=True).start()
    uvicorn.run(app, host="0.0.0.0", port=8443, **certificate())


if __name__ == "__main__":
    if sys.argv[1:2] == ["solve"]:
        solve_poses(*map(Path, sys.argv[2:5]), int(sys.argv[5]))
    else:
        serve()
