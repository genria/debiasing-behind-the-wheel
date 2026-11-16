# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch>=2.15.0", "h5py>=3", "numpy>=2.5.4"]
# ///
"""Convert the Cascade R-CNN checkpoint to the port's state dict (`dbtw.detectors.cascade_rcnn`).

Usage:
    python scripts/convert_cascade_rcnn.py [--checkpoint PATH] [--out PATH] [--run-manifest PATH]

Reads `CHECKPOINT` under `$DATA_DIR`, the model zoo's Cascade Mask R-CNN checkpoint. The mask heads
(`roi_head.mask_head.*`) are dropped: they do not change the boxes, which are all the protocol reads. The port keeps
MMDetection's layer names for the rest, so no key is renamed. Writes `$DATA_DIR/converted/cascade_rcnn.pt`.
"""

import sys
from pathlib import Path

import torch
from checkpoint_io import main, torch_state_dict

CHECKPOINT = Path(
    "models/Pedestrian Detection Models/Cascade RCNN",
    "cascade_mask_rcnn_x101_64x4d_fpn_mstrain_3x_coco_20210719_210311-d3e64ba0.pth",
)
DROPPED_PREFIX = "roi_head.mask_head."  # the mask branch; the port keeps the box branch only


def convert(checkpoint: Path) -> dict[str, torch.Tensor]:
    """The checkpoint's state dict without the mask heads."""
    return {key: value for key, value in torch_state_dict(checkpoint).items() if not key.startswith(DROPPED_PREFIX)}


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], "cascade_rcnn", CHECKPOINT, convert))
