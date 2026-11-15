"""Each port loads a synthetic checkpoint, in its original format, through its conversion script, and detects.

The synthetic checkpoints hold seeded random tensors under the port's own key names and shapes, written as the
original framework stores them: a PyTorch file with a `state_dict` (and, for Cascade R-CNN, the mask heads the
conversion drops), or a Keras HDF5 weight file. The real checkpoints' keys are checked by `make detect`, which loads
the converted state dicts strictly.
"""

import importlib
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import h5py  # pyright: ignore[reportMissingTypeStubs]  # h5py ships no type stubs
import numpy as np
import pytest
import torch
from torch import nn

from dbtw.detectors import (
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
from dbtw.detectors.mmdet_parts import Prepared

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
CPU = torch.device("cpu")


def synthetic_state(model: nn.Module, seed: int = 0) -> dict[str, torch.Tensor]:
    """Seeded random weights with the model's keys and shapes; batch-norm variances 1 and means 0."""
    generator = torch.Generator().manual_seed(seed)
    state: dict[str, torch.Tensor] = {}
    for key, value in model.state_dict().items():
        if key.endswith("running_var"):
            state[key] = torch.ones_like(value)
        elif key.endswith(("running_mean", "num_batches_tracked")):
            state[key] = torch.zeros_like(value)
        else:
            state[key] = torch.randn(value.shape, generator=generator) * 0.05
    return state


def converter(detector: str) -> Callable[[Path], dict[str, torch.Tensor]]:
    """The `convert` function of `scripts/convert_<detector>.py`."""
    module = importlib.import_module(f"convert_{detector}")
    convert: Callable[[Path], dict[str, torch.Tensor]] = module.convert
    return convert


def write_torch_checkpoint(path: Path, state: dict[str, torch.Tensor]) -> None:
    """A checkpoint as MMDetection and Pedestron save one: metadata and a `state_dict`."""
    torch.save({"meta": {"CLASSES": ("person",)}, "state_dict": state}, path)


def write_keras_weights(path: Path, state: dict[str, torch.Tensor]) -> None:
    """A Keras 2 weight file: one group per layer, its weights named `<layer>/kernel:0` and so on."""
    layers: dict[str, dict[str, np.ndarray]] = {}
    for key, value in state.items():
        _, layer, name = key.split(".")
        if name == "num_batches_tracked":
            continue
        array = value.numpy()
        if name == "weight" and array.ndim == 4:
            layers.setdefault(layer, {})["kernel:0"] = array.transpose(2, 3, 1, 0)
        elif name == "weight":
            layers.setdefault(layer, {})[f"{layer}_gamma:0"] = array
        elif name == "bias" and f"layers.{layer}.running_var" in state:
            layers.setdefault(layer, {})[f"{layer}_beta:0"] = array
        elif name == "bias":
            layers.setdefault(layer, {})["bias:0"] = array
        elif name == "running_mean":
            layers.setdefault(layer, {})[f"{layer}_running_mean:0"] = array
        elif name == "running_var":
            layers.setdefault(layer, {})[f"{layer}_running_std:0"] = array
    write_h5(path, layers)


def write_h5(path: Path, layers: dict[str, dict[str, np.ndarray]]) -> None:
    """Write Keras's layout: `layer_names` at the root, and per layer a group with `weight_names` and datasets."""
    f: Any  # h5py ships no type stubs
    with h5py.File(path, "w") as f:
        f.attrs["layer_names"] = [name.encode() for name in layers]
        for layer, weights in layers.items():
            group: Any = f.create_group(layer)
            group.attrs["weight_names"] = [f"{layer}/{name}".encode() for name in weights]
            for name, array in weights.items():
                group.create_dataset(f"{layer}/{name}", data=array)


def small_mmdet(image: np.ndarray) -> Prepared:
    """MMDetection's preprocessing at a small test scale, so the test runs quickly on the CPU."""
    return mmdet_parts.prepare(image, (96, 64), CPU)


def small_yolox(image: np.ndarray) -> Prepared:
    """YOLOX's preprocessing, without the resize to 640, on an image that is already 64 x 64."""
    tensor = torch.as_tensor(image).permute(2, 0, 1).float().unsqueeze(0)
    return Prepared(tensor, image.shape[0], image.shape[1], 1.0, 1.0)


def small_pedestron(image: np.ndarray) -> Prepared:
    """Pedestron's preprocessing at a small test scale."""
    return pedestron_parts.prepare(image, (96, 64), 32, CPU)


Detections = tuple[torch.Tensor, torch.Tensor]


def run_yolox(model: nn.Module, image: np.ndarray) -> Detections:
    """YOLOX on a small image."""
    assert isinstance(model, yolox.YOLOX)
    return yolox.detect(model, small_yolox(image))


def run_retinanet(model: nn.Module, image: np.ndarray) -> Detections:
    """RetinaNet on a small image."""
    assert isinstance(model, retinanet.RetinaNet)
    return retinanet.detect(model, small_mmdet(image))


def run_faster_rcnn(model: nn.Module, image: np.ndarray) -> Detections:
    """Faster R-CNN on a small image."""
    assert isinstance(model, faster_rcnn.FasterRCNN)
    return faster_rcnn.detect(model, small_mmdet(image))


def run_cascade_rcnn(model: nn.Module, image: np.ndarray) -> Detections:
    """Cascade R-CNN on a small image."""
    assert isinstance(model, cascade_rcnn.CascadeRCNN)
    return cascade_rcnn.detect(model, small_mmdet(image))


def run_alfnet(model: nn.Module, image: np.ndarray) -> Detections:
    """ALFNet on a small image."""
    assert isinstance(model, alfnet.ALFNet)
    return alfnet.detect(model, keras_parts.prepare(image, CPU))


def run_csp(model: nn.Module, image: np.ndarray) -> Detections:
    """CSP on a small image."""
    assert isinstance(model, csp.CSP)
    return csp.detect(model, small_pedestron(image))


def run_mgan(model: nn.Module, image: np.ndarray) -> Detections:
    """MGAN on a small image."""
    assert isinstance(model, mgan.MGAN)
    return mgan.detect(model, small_pedestron(image))


def run_prnet(model: nn.Module, image: np.ndarray) -> Detections:
    """PRNet on a small image."""
    assert isinstance(model, prnet.PRNet)
    return prnet.detect(model, keras_parts.prepare(image, CPU))


PORTS: list[tuple[str, Callable[[], nn.Module], Callable[[nn.Module, np.ndarray], Detections]]] = [
    ("yolox", yolox.build, run_yolox),
    ("retinanet", retinanet.build, run_retinanet),
    ("faster_rcnn", faster_rcnn.build, run_faster_rcnn),
    ("cascade_rcnn", cascade_rcnn.build, run_cascade_rcnn),
    ("alfnet", alfnet.build, run_alfnet),
    ("csp", csp.build, run_csp),
    ("mgan", mgan.build, run_mgan),
    ("prnet", prnet.build, run_prnet),
]


@pytest.mark.parametrize(("detector", "build", "detect"), PORTS, ids=[p[0] for p in PORTS])
def test_port_loads_its_converted_checkpoint_and_detects(
    tmp_path: Path,
    detector: str,
    build: Callable[[], nn.Module],
    detect: Callable[[nn.Module, np.ndarray], Detections],
) -> None:
    """Write a synthetic checkpoint, convert it with the detector's script, load it strictly, detect on a 64 x 64 image.

    The detections are boxes (N, 4) and scores (N,) in [0, 1], best first. Box corners are not checked: with random
    weights, the legacy decoders (Pedestron, Keras) can return boxes narrower than a pixel, inverted, as theirs do.
    """
    model = build()
    state = synthetic_state(model)
    original = dict(state)
    if detector == "cascade_rcnn":  # the original holds a mask head, which the conversion drops
        original["roi_head.mask_head.0.conv_logits.weight"] = torch.zeros(80, 256, 1, 1)
    checkpoint = tmp_path / "checkpoint"
    if detector in ("alfnet", "prnet"):
        write_keras_weights(checkpoint, original)
    else:
        write_torch_checkpoint(checkpoint, original)

    converted = converter(detector)(checkpoint)
    model.load_state_dict(converted, strict=True)
    image = np.random.default_rng(0).integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    boxes, scores = detect(model, image)

    assert boxes.ndim == 2 and boxes.shape[1] == 4 and scores.shape == (boxes.shape[0],)
    assert bool(((scores >= 0) & (scores <= 1)).all())
    assert bool((scores[:-1] >= scores[1:]).all())


def test_a_port_gives_bitwise_identical_detections_twice() -> None:
    """Determinism: the same image through the same weights gives the same boxes and scores, bit for bit."""
    model = mgan.build()
    model.load_state_dict(synthetic_state(model))
    image = np.random.default_rng(1).integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    first = mgan.detect(model, small_pedestron(image))
    second = mgan.detect(model, small_pedestron(image))
    assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])


def test_keras_conversion_transposes_kernels_and_renames_batch_norm(tmp_path: Path) -> None:
    """A (H, W, in, out) kernel becomes (out, in, H, W); `running_std` (the variance) becomes `running_var`."""
    kernel = np.arange(2 * 3 * 4 * 5, dtype=np.float32).reshape(2, 3, 4, 5)
    conv = {"kernel:0": kernel, "bias:0": np.ones(5, dtype=np.float32)}
    write_h5(tmp_path / "w.hdf5", {"conv": conv, "bn": {"bn_running_std:0": np.full(5, 4.0, dtype=np.float32)}})
    state = importlib.import_module("checkpoint_io").keras_state_dict(tmp_path / "w.hdf5")
    assert state["layers.conv.weight"].shape == (5, 4, 2, 3)
    assert state["layers.conv.weight"][1, 2, 0, 1].item() == kernel[0, 1, 2, 1]
    assert state["layers.bn.running_var"].tolist() == [4.0] * 5
    assert state["layers.bn.num_batches_tracked"].item() == 0


def test_torch_conversion_refuses_a_file_without_a_state_dict(tmp_path: Path) -> None:
    """A PyTorch file that is not an MMDetection or Pedestron checkpoint stops the conversion with its name."""
    torch.save({"weights": torch.zeros(1)}, tmp_path / "x.pth")
    with pytest.raises(ValueError, match=r"x\.pth has no state_dict"):
        importlib.import_module("checkpoint_io").torch_state_dict(tmp_path / "x.pth")
