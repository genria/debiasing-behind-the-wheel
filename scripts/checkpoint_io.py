# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch>=2.15.0", "h5py>=3", "numpy>=2.5.4"]
# ///
"""Read the original checkpoints and write converted state dicts: the boundary module for checkpoints.

Each `scripts/convert_<detector>.py` names its checkpoint and how to convert it, and calls `main` here. The
original checkpoints come in two formats, and neither needs its framework to be read:

- MMDetection and Pedestron checkpoints are PyTorch files with a `state_dict`, read with
  `torch.load(..., weights_only=True)`.
- ALFNet and PRNet ship Keras 2.0.6 weight files: HDF5 files with one group per named layer, read with h5py. A
  convolution's `kernel:0` is (H, W, in, out) and becomes the port's (out, in, H, W) `weight`; `bias:0` becomes
  `bias`. A `FixedBatchNormalization` layer's `gamma`, `beta`, `running_mean` and `running_std` become `weight`, `bias`,
  `running_mean` and `running_var`: its `running_std` holds the variance, which Keras's `batch_normalization` takes.

The converted state dict is written to `$DATA_DIR/converted/<detector>.pt`, where `make detect` loads it strictly:
any missing, extra or misshapen key stops it. Each conversion appends an entry to the run manifest, with the converted
file's SHA-256 (`dbtw.run_manifest`), so the scripts run in the project's environment, where `dbtw` is installed.
"""

import argparse
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import h5py  # pyright: ignore[reportMissingTypeStubs]  # h5py ships no type stubs
import numpy as np
import torch

from dbtw.run_manifest import RUN_MANIFEST, RunManifestError, data_manifest_hashes, finish_run, refuse, start_run

KERAS_BN_NAMES = {"gamma": "weight", "beta": "bias", "running_mean": "running_mean", "running_std": "running_var"}


def torch_state_dict(checkpoint: Path) -> dict[str, torch.Tensor]:
    """The tensors of an MMDetection or Pedestron checkpoint's `state_dict`, by key.

    Raises:
        ValueError: The checkpoint has no `state_dict`, or a value is not a tensor.
    """
    loaded = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(loaded, dict) or "state_dict" not in loaded:
        raise ValueError(f"{checkpoint.name} has no state_dict")
    state: dict[str, torch.Tensor] = {}
    original = cast(dict[object, object], loaded["state_dict"])
    for key, value in original.items():
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"{checkpoint.name}: {key} is not a tensor")
        state[str(key)] = value
    return state


def keras_state_dict(checkpoint: Path, prefix: str = "layers.") -> dict[str, torch.Tensor]:
    """A Keras weight file as a state dict: each layer under `<prefix><Keras layer name>.<PyTorch name>`.

    Raises:
        ValueError: A weight has a name this module does not know.
    """
    state: dict[str, torch.Tensor] = {}
    with h5py.File(checkpoint, "r") as f:
        root: Any = f["model_weights"] if "model_weights" in f else f  # h5py groups are untyped
        for layer in sorted(_names(root.attrs["layer_names"])):
            group: Any = root[layer]
            for weight in _names(group.attrs["weight_names"]):
                array = np.asarray(group[weight], dtype=np.float32)
                kind = weight.split("/")[-1].removesuffix(":0").removeprefix(f"{layer}_")
                if kind == "kernel":
                    state[f"{prefix}{layer}.weight"] = torch.as_tensor(array.transpose(3, 2, 0, 1).copy())
                elif kind == "bias":
                    state[f"{prefix}{layer}.bias"] = torch.as_tensor(array)
                elif kind in KERAS_BN_NAMES:
                    state[f"{prefix}{layer}.{KERAS_BN_NAMES[kind]}"] = torch.as_tensor(array)
                    state[f"{prefix}{layer}.num_batches_tracked"] = torch.tensor(0)
                else:
                    raise ValueError(f"{checkpoint.name}: unknown weight {weight}")
    return state


def _names(values: object) -> list[str]:
    """HDF5 attribute strings, stored as bytes by Keras, as a list of str."""
    return [v.decode() if isinstance(v, bytes) else str(v) for v in np.asarray(values).tolist()]


def main(argv: list[str], detector: str, checkpoint: Path, convert: Callable[[Path], dict[str, torch.Tensor]]) -> int:
    """Convert one detector's checkpoint and write it; return 0 on success.

    Args:
        argv: Command-line arguments: `--checkpoint PATH`, `--out PATH` and `--run-manifest PATH`, all optional.
        detector: The detector's name, which names the output file.
        checkpoint: The checkpoint's path under `$DATA_DIR`.
        convert: Reads the checkpoint and returns the port's state dict.
    """
    parser = argparse.ArgumentParser(
        prog=f"python scripts/convert_{detector}.py", description=f"Convert the {detector} checkpoint."
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help=f"default: $DATA_DIR/{checkpoint}")
    parser.add_argument("--out", type=Path, default=None, help=f"default: $DATA_DIR/converted/{detector}.pt")
    parser.add_argument("--run-manifest", type=Path, default=RUN_MANIFEST, help="the run manifest to append to")
    args = parser.parse_args(argv)
    data_dir = Path(os.environ["DATA_DIR"]) if os.environ.get("DATA_DIR") else None
    source: Path | None = args.checkpoint or (data_dir / checkpoint if data_dir else None)
    out: Path | None = args.out or (data_dir / "converted" / f"{detector}.pt" if data_dir else None)
    if source is None or out is None:
        print("Set DATA_DIR or pass --checkpoint and --out", file=sys.stderr)
        return 1
    try:
        run = start_run("make convert", [f"python scripts/convert_{detector}.py", *argv], None, args.run_manifest)
    except RunManifestError as e:
        return refuse(e)
    status = 0
    try:
        state = convert(source)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, out)
        print(f"{detector}: {len(state)} tensors written to {out}")
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        print(f"Cannot convert {source}: {e}", file=sys.stderr)
        status = 1
    finish_run(run, status, data_manifest_hashes("make convert"), {f"converted/{detector}.pt": out}, args.run_manifest)
    return status
