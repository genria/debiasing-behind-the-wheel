"""ALFNet (Asymptotic Localization Fitting) with a ResNet-50 backbone, 2 steps, ported from Keras.

The checkpoint is the authors' `city_res50_2step.hdf5`, the ALFNet repository's 2-step CityPersons model; the code
followed is that repository's `keras_alfnet` (`model_2step.py`, `model_alf.py`, `bbox_process.py`). The conversion
script keeps the Keras layer names (see `keras_parts`).

- Backbone: the Caffe-style ResNet-50 of `keras_parts`, giving stages 3, 4 and 5.
- Feature maps: P3 a 3x3 convolution with ReLU on stage 3 (512 channels); P4 and P5 stages 4 and 5 themselves; P6 a
  stride-2 3x3 convolution with ReLU on stage 5 (256 channels).
- Two prediction steps, each with one head per map: a 3x3 convolution to 256 channels with ReLU, then per location
  2 anchors x 1 sigmoid score and 2 x 4 deltas.
- Test, as `model_2step.demo` and `bbox_process`: no resize; step 1's deltas turn the anchors into proposals,
  clipped, which carry step 1's score; step 2's deltas refine the proposals, and a box's score is step 1's times
  step 2's; then `keras_parts.final_detections` with scores above 0.1.

The released model is built for one input size (`config.random_crop`); the image's own size is used here, for the
input, the anchors and the clipping (Deviation D6). That reproduces the authors' detections on CityPersons and
EuroCity Persons, but not on BDD100K.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .keras_parts import anchors, clip, conv, decode, final_detections, resnet50_layers, resnet50_stages, tf_same_pad

SCORE_THR = 0.1  # ALFNet config.py, scorethre
NUM_ANCHORS = 2  # one ratio x two sizes per level, config.py anchor_box_scales and anchor_ratios
STEPS = 2  # the 2-step model, city_res50_2step.hdf5


def head_layers(step: int) -> dict[str, nn.Module]:
    """One step's heads, `pred<level>_<step>_*`, on maps of 512, 1024, 2048 and 256 channels."""
    layers: dict[str, nn.Module] = {}
    for level, channels in enumerate((512, 1024, 2048, 256)):
        name = f"pred{level}_{step}"
        layers[f"{name}_conv"] = conv(channels, 256, 3)
        layers[f"{name}_rpn_class"] = nn.Conv2d(256, NUM_ANCHORS, 1)
        layers[f"{name}_rpn_regress"] = nn.Conv2d(256, NUM_ANCHORS * 4, 1)
    return layers


def predict(layers: nn.ModuleDict, name: str, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One head's scores (N, 1) and deltas (N, 4), in Keras's order: row, column, anchor."""
    x = F.relu(layers[f"{name}_conv"](x))
    scores = layers[f"{name}_rpn_class"](x).sigmoid().permute(0, 2, 3, 1).reshape(-1, 1)
    deltas = layers[f"{name}_rpn_regress"](x).permute(0, 2, 3, 1).reshape(-1, 4)
    return scores, deltas


class ALFNet(nn.Module):
    """The whole detector: every Keras layer in `layers`, under its Keras name."""

    def __init__(self):
        """Build the backbone, P3, P6 and the two steps' heads; weights come from `load_state_dict`."""
        super().__init__()
        layers = resnet50_layers()
        layers["P3"] = conv(512, 512, 3)
        layers["P6"] = nn.Conv2d(2048, 256, 3, stride=2)
        for step in range(1, STEPS + 1):
            layers.update(head_layers(step))
        self.layers = nn.ModuleDict(layers)

    def forward(self, x: torch.Tensor) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[tuple[int, int]]]:
        """Each step's (scores, deltas) over all levels, and the (rows, columns) of the four maps."""
        stage3, stage4, stage5 = resnet50_stages(self.layers, x)
        p3 = F.relu(self.layers["P3"](stage3))
        p6 = F.relu(self.layers["P6"](tf_same_pad(stage5, 3, 2)))
        maps = (p3, stage4, stage5, p6)
        outputs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for step in range(1, STEPS + 1):
            parts = [predict(self.layers, f"pred{level}_{step}", m) for level, m in enumerate(maps)]
            outputs.append((torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])))
        return outputs, [(m.shape[2], m.shape[3]) for m in maps]


def build() -> ALFNet:
    """The ALFNet, in eval mode, without weights."""
    return ALFNet().eval()


@torch.no_grad()
def detect(model: ALFNet, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Person detections for one image prepared by `keras_parts.prepare`.

    Returns:
        Boxes (N, 4) float32, x1 y1 x2 y2 in image pixels, and their scores (N,), best first.
    """
    height, width = image.shape[2:]
    (step_1, step_2), level_sizes = model(image)
    priors = anchors(level_sizes, height, width).to(image.device, torch.float32)
    proposals = clip(decode(priors, step_1[1]), height, width)
    scores = step_1[0][:, 0] * step_2[0][:, 0]
    return final_detections(proposals, scores, step_2[1], SCORE_THR, height, width)
