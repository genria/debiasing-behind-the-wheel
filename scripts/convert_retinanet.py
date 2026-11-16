# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch>=2.15.0", "h5py>=3", "numpy>=2.5.4"]
# ///
"""Convert the RetinaNet checkpoint to the port's state dict (`dbtw.detectors.retinanet`).

Usage:
    python scripts/convert_retinanet.py [--checkpoint PATH] [--out PATH] [--run-manifest PATH]

Reads `CHECKPOINT` under `$DATA_DIR`, the model zoo's RetinaNet checkpoint. The port keeps MMDetection's layer names, so
no key is renamed. Writes `$DATA_DIR/converted/retinanet.pt`.
"""

import sys
from pathlib import Path

import torch
from checkpoint_io import main, torch_state_dict

CHECKPOINT = Path(
    "models/Pedestrian Detection Models/RetinaNet/retinanet_x101_64x4d_fpn_mstrain_3x_coco_20210719_051838-022c2187.pth"
)


def convert(checkpoint: Path) -> dict[str, torch.Tensor]:
    """The checkpoint's state dict, unchanged."""
    return torch_state_dict(checkpoint)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], "retinanet", CHECKPOINT, convert))
