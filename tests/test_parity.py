"""Parity layers, on the verified external data. Marked `parity`: run by `make parity`, never by `make test`."""

import pytest

from dbtw.parity import layer1, layer2


@pytest.mark.parity
def test_layer1_reproduces_the_papers_tables_from_the_released_detections() -> None:
    """Layer 1: our protocol code on the authors' released detections reproduces Tables 7-11 and Table 5's partition.

    Writes `results/parity/layer1_*.csv`. Cells the paper prints wrongly are listed with evidence in
    `layer1.PAPER_ERRORS` and must differ; every other cell must match.
    """
    assert layer1.main([]) == 0, "Layer 1 differs from the paper; see results/parity/layer1_evaluation.csv"


@pytest.mark.parity
def test_layer2_ports_reproduce_the_released_detections() -> None:
    """Layer 2: each port's detections (`make detect`) agree with the authors' first released run, image by image.

    Writes `results/parity/layer2_ports.csv`. A detector fails when more than `layer2.MAX_DISAGREEING_SHARE` of its
    detections are not in a pair within the box-IoU and score tolerances.
    """
    assert layer2.main([]) == 0, "A port differs from the authors' detections; see results/parity/layer2_ports.csv"
