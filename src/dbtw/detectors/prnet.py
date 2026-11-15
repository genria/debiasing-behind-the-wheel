"""PRNet (Progressive Refinement Network) with a ResNet-50 backbone, ported from Keras.

The checkpoint is the authors' `PRNet_city.hdf5`, the PRNet repository's CityPersons model; the code followed is that
repository's `keras_prnet` (`model_prnet.py`, `prnetmodel_create.py`, `bbox_process.py`, `bbox_transform.py`), which
shares ALFNet's backbone, anchors and box functions (`keras_parts`). The conversion script keeps the Keras layer
names.

- Backbone and maps: as ALFNet's (P3 on stage 3, stages 4 and 5, P6 a stride-2 convolution on stage 5).
- Visible-part estimation (step 1, `pred<level>_1_*`): ALFNet's heads.
- Full-body refinement (step 2, `pred<level>_2_*`): for P3-P5, the head's 3x3 convolution output plus the next
  coarser map upsampled 2x (nearest) through a 3x3 convolution with ReLU (`P<n>_upsampled_conv`); P6's head is plain.
- Test, as `model_prnet.test_model` and `bbox_process`: step 1's deltas turn the anchors into proposals with the
  aspect-constrained decoder (`bbox_transform_inv_AC`: a box narrower than 0.41 of its height is widened about its
  centre, a wider one is extended downwards, to width over height 0.41), clipped, carrying step 1's score; step 2's
  deltas refine them with the plain decoder, and a box's score is step 1's times step 2's; then
  `keras_parts.final_detections` with scores above 0.05.

The released model takes 1024 x 2048 inputs only (`base_model.create_base_model`, inference phase); the anchors and
clipping follow the input's size. Here the input is the image at its own size, padded at the bottom and right to a
multiple of `PAD_MULTIPLE` with the mean colour (zero after the mean is subtracted), and the final boxes are clipped to
the image. Step 2 adds each map to the next coarser one upsampled 2x, so every map's size must be twice the next one's,
which needs a multiple of 64. CityPersons (2048 x 1024) and EuroCity Persons (1920 x 1024) need no padding; BDD100K
(1280 x 720) is padded to 1280 x 768 (Deviation D6).
"""

import torch
from torch import nn
from torch.nn import functional as F

from .alfnet import head_layers, predict
from .keras_parts import anchors, clip, conv, decode, final_detections, resnet50_layers, resnet50_stages, tf_same_pad

SCORE_THR = 0.05  # PRNet config.py, scorethre
PAD_MULTIPLE = 64  # Deviation D6: the smallest padding at which the upsampled maps align
ASPECT_RATIO = 0.41  # bbox_transform_inv_AC: width over height of a full-body box


class PRNet(nn.Module):
    """The whole detector: every Keras layer in `layers`, under its Keras name."""

    def __init__(self):
        """Build the backbone, P3, P6, both steps' heads and the three upsampling convolutions."""
        super().__init__()
        layers = resnet50_layers()
        layers["P3"] = conv(512, 512, 3)
        layers["P6"] = nn.Conv2d(2048, 256, 3, stride=2)
        layers.update(head_layers(1))
        layers.update(head_layers(2))
        layers["P4_upsampled_conv"] = conv(1024, 256, 3)
        layers["P5_upsampled_conv"] = conv(2048, 256, 3)
        layers["P6_upsampled_conv"] = conv(256, 256, 3)
        self.layers = nn.ModuleDict(layers)

    def refine(self, level: int, x: torch.Tensor, coarser: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """Step 2's head for one level: `PredHead_RFB` when a coarser map is added, `PredHead` for P6."""
        name = f"pred{level}_2"
        if coarser is None:
            return predict(self.layers, name, x)
        x = F.relu(self.layers[f"{name}_conv"](x))
        upsampled = F.interpolate(coarser, scale_factor=2.0, mode="nearest")
        x = x + F.relu(self.layers[f"P{level + 4}_upsampled_conv"](upsampled))
        scores = self.layers[f"{name}_rpn_class"](x).sigmoid().permute(0, 2, 3, 1).reshape(-1, 1)
        deltas = self.layers[f"{name}_rpn_regress"](x).permute(0, 2, 3, 1).reshape(-1, 4)
        return scores, deltas

    def forward(self, x: torch.Tensor) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[tuple[int, int]]]:
        """Each step's (scores, deltas) over all levels, and the (rows, columns) of the four maps."""
        stage3, stage4, stage5 = resnet50_stages(self.layers, x)
        p3 = F.relu(self.layers["P3"](stage3))
        p6 = F.relu(self.layers["P6"](tf_same_pad(stage5, 3, 2)))
        maps = (p3, stage4, stage5, p6)
        visible = [predict(self.layers, f"pred{level}_1", m) for level, m in enumerate(maps)]
        full = [self.refine(level, m, maps[level + 1] if level < 3 else None) for level, m in enumerate(maps)]
        outputs = [(torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])) for parts in (visible, full)]
        return outputs, [(m.shape[2], m.shape[3]) for m in maps]


def build() -> PRNet:
    """The PRNet, in eval mode, without weights."""
    return PRNet().eval()


def decode_aspect_constrained(boxes: torch.Tensor, deltas: torch.Tensor) -> torch.Tensor:
    """PRNet's `bbox_transform_inv_AC`: decode, then force width over height to `ASPECT_RATIO`."""
    decoded = decode(boxes, deltas)
    widths = decoded[:, 2] - decoded[:, 0]
    heights = decoded[:, 3] - decoded[:, 1]
    narrow = widths / heights <= ASPECT_RATIO
    widen = torch.where(narrow, ASPECT_RATIO * heights - widths, torch.zeros_like(widths))
    lengthen = torch.where(narrow, torch.zeros_like(heights), widths / ASPECT_RATIO - heights)
    return torch.stack(
        [decoded[:, 0] - 0.5 * widen, decoded[:, 1], decoded[:, 2] + 0.5 * widen, decoded[:, 3] + lengthen], dim=1
    )


@torch.no_grad()
def detect(model: PRNet, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Person detections for one image prepared by `keras_parts.prepare`.

    Returns:
        Boxes (N, 4) float32, x1 y1 x2 y2 in image pixels, and their scores (N,), best first.
    """
    image_height, image_width = image.shape[2:]
    image = F.pad(image, (0, -image_width % PAD_MULTIPLE, 0, -image_height % PAD_MULTIPLE))  # Deviation D6
    height, width = image.shape[2:]
    (visible, full), level_sizes = model(image)
    priors = anchors(level_sizes, height, width).to(image.device, torch.float32)
    proposals = clip(decode_aspect_constrained(priors, visible[1]), height, width)
    scores = visible[0][:, 0] * full[0][:, 0]
    boxes, scores = final_detections(proposals, scores, full[1], SCORE_THR, height, width)
    return clip(boxes, image_height, image_width), scores
