# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch>=2.15.0", "h5py>=3", "numpy>=2.5.4"]
# ///
"""Convert the Faster R-CNN checkpoint to the port's state dict (`dbtw.detectors.faster_rcnn`).

Usage:
    python scripts/convert_faster_rcnn.py [--checkpoint PATH] [--out PATH] [--run-manifest PATH]

Reads `CHECKPOINT` under `$DATA_DIR`, the model zoo's complete Faster R-CNN checkpoint, its own manifest row (Deviation
D5): the authors' copy in `models.zip` is a partial download. The port keeps MMDetection's layer names, so no key is
renamed. Writes `$DATA_DIR/converted/faster_rcnn.pt`.
"""

import sys
from pathlib import Path

import torch
from checkpoint_io import main, torch_state_dict

CHECKPOINT = Path("faster_rcnn_x101_64x4d_fpn_mstrain_3x_coco_20210524_124528-26c63de6.pth")


def convert(checkpoint: Path) -> dict[str, torch.Tensor]:
    """The checkpoint's state dict, unchanged."""
    return torch_state_dict(checkpoint)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], "faster_rcnn", CHECKPOINT, convert))
