# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch>=2.15.0", "h5py>=3", "numpy>=2.5.4"]
# ///
"""Convert the MGAN checkpoint to the port's state dict (`dbtw.detectors.mgan`).

Usage:
    python scripts/convert_mgan.py [--checkpoint PATH] [--out PATH] [--run-manifest PATH]

Reads `CHECKPOINT` under `$DATA_DIR`, Pedestron's MGAN checkpoint. The port keeps Pedestron's layer names, so no key is
renamed. Writes `$DATA_DIR/converted/mgan.pt`.
"""

import sys
from pathlib import Path

import torch
from checkpoint_io import main, torch_state_dict

CHECKPOINT = Path("models/Pedestrian Detection Models/MGAN/MGAN.pth")


def convert(checkpoint: Path) -> dict[str, torch.Tensor]:
    """The checkpoint's state dict, unchanged."""
    return torch_state_dict(checkpoint)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], "mgan", CHECKPOINT, convert))
