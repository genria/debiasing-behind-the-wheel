# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch>=2.15.0", "h5py>=3", "numpy>=2.5.4"]
# ///
"""Convert the YOLOX checkpoint to the port's state dict (`dbtw.detectors.yolox`).

Usage:
    python scripts/convert_yolox.py [--checkpoint PATH] [--out PATH] [--run-manifest PATH]

Reads `CHECKPOINT` under `$DATA_DIR`, the model zoo's YOLOX-X checkpoint. The port keeps MMDetection's layer names, so
no key is renamed. Writes `$DATA_DIR/converted/yolox.pt`.
"""

import sys
from pathlib import Path

import torch
from checkpoint_io import main, torch_state_dict

CHECKPOINT = Path("models/Pedestrian Detection Models/YOLOX/" "yolox_s_8x8_300e_coco_20211121_095711-4592a793.pth")


def convert(checkpoint: Path) -> dict[str, torch.Tensor]:
    """The checkpoint's state dict, unchanged."""
    return torch_state_dict(checkpoint)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], "yolox_s", CHECKPOINT, convert))
