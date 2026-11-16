# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch>=2.15.0", "h5py>=3", "numpy>=2.5.4"]
# ///
"""Convert the PRNet checkpoint to the port's state dict (`dbtw.detectors.prnet`).

Usage:
    python scripts/convert_prnet.py [--checkpoint PATH] [--out PATH] [--run-manifest PATH]

Reads `CHECKPOINT` under `$DATA_DIR`, PRNet's Keras weight file. Each Keras layer goes under `layers.<its Keras name>`.
Writes `$DATA_DIR/converted/prnet.pt`.
"""

import sys
from pathlib import Path

import torch
from checkpoint_io import keras_state_dict, main

CHECKPOINT = Path("models/Pedestrian Detection Models/PRNet/PRNet_city.hdf5")


def convert(checkpoint: Path) -> dict[str, torch.Tensor]:
    """The checkpoint's state dict, unchanged."""
    return keras_state_dict(checkpoint)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], "prnet", CHECKPOINT, convert))
