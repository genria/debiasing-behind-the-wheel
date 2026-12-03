"""Run the ported detectors on the test images and write their detections in the authors' file format.

Usage:
    python -m dbtw.detection [--detector NAME ...] [--images-root PATH] [--weights-dir PATH] [--out-dir PATH]
                             [--run-manifest PATH]

Steps, for each detector in turn:

1. Build the port and load its converted state dict (`make convert`) from `$DATA_DIR/converted/<detector>.pt`.
2. For each dataset and each image, in sorted order: read the image, run the detector, keep the person detections
   with a score above `DETECTION_FILE_THRESHOLD`.
3. Write one file per image that has any, `$DATA_DIR/detections/<detector>/<dataset>/<image>.txt`, one line per
   detection, best first: `score x1 y1 x2 y2`, with the coordinates truncated to integers for the MMDetection and
   Pedestron detectors and kept as float32 for ALFNet and PRNet, as in the authors' files. An image with none gets
   no file, as in the authors' folders. Each dataset's folder is emptied first.

Inference is deterministic: deterministic kernels, no cuDNN autotuning, and no TF32, which the authors' GPU did not
have. RoIAlign's forward kernel, deterministic itself, runs with the deterministic flag off (Deviation D1).
Detections stay under `DATA_DIR` and never enter git. Each run appends an entry to the run manifest, with the
hashes of the converted checkpoints it loaded and the detection folders it wrote (`dbtw.run_manifest`).
"""

import argparse
import logging
import os
import random
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from .data.images import image_paths, read_bgr
from .detectors import (
    alfnet,
    cascade_rcnn,
    csp,
    faster_rcnn,
    keras_parts,
    mgan,
    mmdet_parts,
    pedestron_parts,
    prnet,
    retinanet,
    yolox,
)
from .evaluation.tables import DATASETS, DETECTORS
from .run_manifest import RUN_MANIFEST, RunManifestError, data_manifest_hashes, finish_run, refuse, start_run

logger = logging.getLogger(__name__)

PORTED = DETECTORS  # every detector has a port
KERAS_DETECTORS = ("alfnet", "prnet")  # their files hold float coordinates; the others' hold integers
DETECTION_FILE_THRESHOLD = 0.5  # authors' README, "DT": only predictions with a confidence higher than 50 % are kept
SEED = 0  # inference draws no random numbers; seeded so that any code that does is repeatable

Detector = Callable[[np.ndarray], tuple[torch.Tensor, torch.Tensor]]


def make_deterministic(seed: int) -> None:
    """Seed Python, NumPy and torch, and choose deterministic, full-precision kernels."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed by deterministic cuBLAS
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]  # its Generator return type is partly unknown
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def load_detector(name: str, weights: Path, device: torch.device) -> Detector:
    """Build a port, load its converted weights, and return a function from a BGR image to (boxes, scores).

    Raises:
        ValueError: The detector has no port.
        RuntimeError: The state dict does not fit the port.
    """
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if name == "yolox":
        for key in ("model", "state_dict"):
            if key in state:
                state = state[key]
                break

        num_classes = state["bbox_head.multi_level_conv_cls.0.weight"].shape[0]

        yolox_model = yolox.build(num_classes=num_classes)
        yolox_model.load_state_dict(state, strict=True)
        yolox_model.to(device).eval()

        return lambda image: yolox.detect(
            yolox_model, yolox.prepare(image, device)
        )
    if name == "retinanet":
        retinanet_model = retinanet.build()
        retinanet_model.load_state_dict(state)
        retinanet_model.to(device)
        return lambda image: retinanet.detect(retinanet_model, mmdet_parts.prepare(image, retinanet.TEST_SCALE, device))
    if name == "faster_rcnn":
        faster_model = faster_rcnn.build()
        faster_model.load_state_dict(state)
        faster_model.to(device)
        return lambda image: faster_rcnn.detect(
            faster_model, mmdet_parts.prepare(image, faster_rcnn.TEST_SCALE, device)
        )
    if name == "cascade_rcnn":
        cascade_model = cascade_rcnn.build()
        cascade_model.load_state_dict(state)
        cascade_model.to(device)
        return lambda image: cascade_rcnn.detect(
            cascade_model, mmdet_parts.prepare(image, cascade_rcnn.TEST_SCALE, device)
        )
    if name == "alfnet":
        alfnet_model = alfnet.build()
        alfnet_model.load_state_dict(state)
        alfnet_model.to(device)
        return lambda image: alfnet.detect(alfnet_model, keras_parts.prepare(image, device))
    if name == "csp":
        csp_model = csp.build()
        csp_model.load_state_dict(state)
        csp_model.to(device)
        return lambda image: csp.detect(
            csp_model, pedestron_parts.prepare(image, csp.TEST_SCALE, csp.SIZE_DIVISOR, device)
        )
    if name == "mgan":
        mgan_model = mgan.build()
        mgan_model.load_state_dict(state)
        mgan_model.to(device)
        return lambda image: mgan.detect(
            mgan_model, pedestron_parts.prepare(image, mgan.TEST_SCALE, mgan.SIZE_DIVISOR, device)
        )
    if name == "prnet":
        prnet_model = prnet.build()
        prnet_model.load_state_dict(state)
        prnet_model.to(device)
        return lambda image: prnet.detect(prnet_model, keras_parts.prepare(image, device))
    raise ValueError(f"No port for detector {name}")


def detection_lines(boxes: torch.Tensor, scores: torch.Tensor, integer_coordinates: bool) -> list[str]:
    """Format detections as the authors' files: the score, then the box.

    Only scores above `DETECTION_FILE_THRESHOLD` are kept. Each float is written as the shortest decimal that reads
    back as the same float32. The authors' files for the MMDetection and Pedestron detectors hold coordinates truncated
    to integers, and those for ALFNet and PRNet hold floats (parity layer 2); `integer_coordinates` chooses.
    """
    lines: list[str] = []
    box_rows: list[list[float]] = boxes.numpy().tolist()
    score_values: list[float] = scores.numpy().tolist()
    for box, score in zip(box_rows, score_values, strict=True):
        if score > DETECTION_FILE_THRESHOLD:
            coordinates = [str(int(v)) if integer_coordinates else str(np.float32(v)) for v in box]
            lines.append(" ".join([str(np.float32(score)), *coordinates]))
    return lines


def detect_folder(detector: Detector, images: Path, out_dir: Path, integer_coordinates: bool) -> int:
    """Run a detector on every image in a folder and write the detection files; return the number of files.

    `out_dir` is emptied first, so no file from an earlier run remains.
    """
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    written = 0
    for path in image_paths(images):
        boxes, scores = detector(read_bgr(path))
        lines = detection_lines(boxes.cpu(), scores.cpu(), integer_coordinates)
        if lines:
            (out_dir / f"{path.stem}.txt").write_text("\n".join(lines) + "\n")
            written += 1
    return written


def main(argv: list[str]) -> int:
    """Run the chosen detectors on every dataset; return 0 on success."""
    parser = argparse.ArgumentParser(prog="python -m dbtw.detection", description="Run the ported detectors.")
    parser.add_argument("--detector", action="append", choices=PORTED, help="repeatable; default: every port")
    parser.add_argument("--images-root", type=Path, default=None, help="default: $DATA_DIR/overall/overall")
    parser.add_argument("--weights-dir", type=Path, default=None, help="default: $DATA_DIR/converted")
    parser.add_argument("--out-dir", type=Path, default=None, help="default: $DATA_DIR/detections")
    parser.add_argument("--run-manifest", type=Path, default=RUN_MANIFEST, help="the run manifest to append to")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    data_dir = Path(os.environ["DATA_DIR"]) if os.environ.get("DATA_DIR") else None
    images_root: Path | None = args.images_root or (data_dir / "overall" / "overall" if data_dir else None)
    weights_dir: Path | None = args.weights_dir or (data_dir / "converted" if data_dir else None)
    out_root: Path | None = args.out_dir or (data_dir / "detections" if data_dir else None)
    if images_root is None or weights_dir is None or out_root is None:
        print("Set DATA_DIR or pass --images-root, --weights-dir and --out-dir", file=sys.stderr)
        return 1
    try:
        run = start_run("make detect", ["python -m dbtw.detection", *argv], SEED, args.run_manifest)
    except RunManifestError as e:
        return refuse(e)

    make_deterministic(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detectors: list[str] = args.detector or list(PORTED)
    status = 0
    processed: list[str] = []
    for name in detectors:
        try:
            detector = load_detector(name, weights_dir / f"{name}.pt", device)
            for dataset in DATASETS:
                folder = out_root / name / dataset
                written = detect_folder(detector, images_root / dataset, folder, name not in KERAS_DETECTORS)
                logger.info("%s %s: %d detection files", name, dataset, written)
                print(f"{name} {dataset}: {written} images with detections")
        except (OSError, ValueError, RuntimeError) as e:
            print(f"Detection failed for {name}: {e}", file=sys.stderr)
            status = 1
            break
        processed.append(name)
    # Only the detectors this run finished: another detector's folder may come from an older run.
    derived = {f"converted/{name}.pt": weights_dir / f"{name}.pt" for name in processed}
    derived |= {f"detections/{name}": out_root / name for name in processed}
    finish_run(run, status, data_manifest_hashes("make detect"), derived, args.run_manifest)
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
