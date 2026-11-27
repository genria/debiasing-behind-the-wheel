"""Regression tests for the YOLOX-S fine-tuning code, on synthetic tensors and stand-in datasets.

Each test pins a bug that was fixed once and must not return (fixes 14-20 of the training log): the batched loss
weights, the head's weighted loss on (B, N, 6) targets, the per-image child sampler, and the `--age-debias` wiring.
"""

# dbtw.training, dbtw.data.dataset_loader and the head's loss are untyped; strict mode would report every value they
# return as partly unknown.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from dbtw import training
from dbtw.data.dataset_loader import make_weighted_sampler
from dbtw.detectors import yolox


def batch_targets() -> torch.Tensor:
    """Two images: one child and two adults, then one adult and two padding rows. Columns: class cx cy w h is_child."""
    targets = torch.zeros(2, 3, 6)
    targets[0, 0] = torch.tensor([0, 20, 20, 10, 30, 1])
    targets[0, 1] = torch.tensor([0, 40, 20, 10, 30, 0])
    targets[0, 2] = torch.tensor([0, 50, 30, 12, 24, 0])
    targets[1, 0] = torch.tensor([0, 30, 30, 16, 32, 0])
    return targets


def test_loss_weights_use_the_child_column_of_every_image_and_average_one() -> None:
    """Ratio 3, three adults and one child: raw 3, 1, 1, 1 over mean 1.5. Padding rows get 0."""
    weighted = training.with_loss_weights(batch_targets(), 3.0)
    assert weighted[0, :, 5].tolist() == pytest.approx([2.0, 2 / 3, 2 / 3])
    assert weighted[1, :, 5].tolist() == pytest.approx([2 / 3, 0.0, 0.0])
    assert torch.equal(weighted[..., :5], batch_targets()[..., :5])  # only the weight column changes


@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "child-weighted"])
def test_head_loss_takes_batched_six_column_targets_and_an_image_without_boxes(weighted: bool) -> None:
    """A batch of three 64 px images, the last without boxes, gives a finite loss that backpropagates."""
    torch.manual_seed(0)  # pyright: ignore[reportUnknownMemberType]  # its Generator return type is partly unknown
    model = yolox.build(weight_alpha=1.0 if weighted else 0.0).train()
    targets = torch.zeros(3, 3, 6)
    targets[:2] = batch_targets()
    if weighted:
        targets[:2] = training.with_loss_weights(targets[:2], 2.0)
    outputs: dict[str, Any] = model(torch.rand(3, 3, 64, 64) * 255, targets)
    loss: torch.Tensor = outputs["total_loss"]
    assert torch.isfinite(loss)
    loss.backward()  # pyright: ignore[reportUnknownMemberType]  # torch's backward is partly untyped


def test_unit_weights_leave_the_loss_unchanged() -> None:
    """All-ones weights in column 5 give the same loss as no weight column (weight_alpha 1)."""
    torch.manual_seed(0)  # pyright: ignore[reportUnknownMemberType]
    model = yolox.build(weight_alpha=1.0).train()
    images = torch.rand(2, 3, 64, 64) * 255
    plain = batch_targets()[..., :5]
    ones = batch_targets()
    ones[..., 5] = (ones[..., 3] > 0).float()
    assert model(images, ones)["total_loss"].item() == pytest.approx(model(images, plain)["total_loss"].item())


class StandInDataset:
    """The attributes `make_weighted_sampler` reads from a `NuImagesDataset`."""

    child_classes = ["human.pedestrian.child", "human.pedestrian.stroller"]

    def __init__(self) -> None:
        """Three images: adults only, a child and an adult, a stroller."""
        categories = ["human.pedestrian.adult", "human.pedestrian.child", "human.pedestrian.stroller"]
        self.nuim = type("NuIm", (), {"category": [{"token": f"t{k}", "name": n} for k, n in enumerate(categories)]})
        self.samples = [{"token": "a"}, {"token": "b"}, {"token": "c"}]
        self.anns_per_img = {
            "a": [{"category_token": "t0"}, {"category_token": "t0"}],
            "b": [{"category_token": "t1"}, {"category_token": "t0"}],
            "c": [{"category_token": "t2"}],
        }

    def __len__(self) -> int:
        """Images."""
        return len(self.samples)


def test_sampler_has_one_weight_per_image_boosting_images_with_children() -> None:
    """Weights 1, 4, 4 for boost 4, and as many draws as images."""
    sampler = make_weighted_sampler(StandInDataset(), 4.0, seed=0)  # pyright: ignore[reportArgumentType]  # stand-in
    assert sampler.weights.tolist() == [1.0, 4.0, 4.0]
    assert sampler.num_samples == 3


def test_age_debias_builds_alpha_one_and_trains_on_person_labels(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`--age-debias --age-loss-ratio 3`: head alpha 1 (the ratio is applied once), person labels in both datasets."""
    built: dict[str, Any] = {}

    class Stop(Exception):
        """Ends the run once the validation dataset is built."""

    def fake_dataset(**kwargs: Any) -> object:
        built[kwargs["split"]] = kwargs
        if kwargs["split"] == "val":
            raise Stop
        return StandInDataset()

    def fake_train(model: yolox.YOLOX, *args: Any, **kwargs: Any) -> None:
        built["alpha"] = model.bbox_head.weight_alpha
        built["ratio"] = kwargs["age_loss_ratio"]
        monkeypatch.setattr(training, "load_weights", lambda *a: None)  # pyright: ignore[reportUnknownLambdaType]
        monkeypatch.setattr(training, "NuImagesDataset", fake_dataset)
        with pytest.raises(Stop):
            real_train(model, *args, **kwargs)

    real_train = training.train_yolox_tuned
    monkeypatch.setattr(training, "train_yolox_tuned", fake_train)
    argv = ["training", "--nuimages-root", str(tmp_path), "--output-dir", str(tmp_path / "out"), "--age-debias"]
    monkeypatch.setattr(sys, "argv", [*argv, "--age-loss-ratio", "3", "--age-sampler-boost", "2"])
    training.main()
    assert (built["alpha"], built["ratio"]) == (1.0, 3.0)
    assert built["train"]["person_only"] and built["train"]["age_debiasing"]
    assert built["val"]["person_only"]
