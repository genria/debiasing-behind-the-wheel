"""Parity layers, on the verified external data. Marked `parity`: run by `uv run pytest -m parity`, not `make test`."""

import pytest

from dbtw.parity import layer1, layer2, layer3


@pytest.mark.parity
def test_layer1_reproduces_the_papers_tables_from_the_released_detections() -> None:
    """Layer 1: on the authors' released detections, our code reproduces Tables 7-11, Table 5 and Figs. 2-4.

    The figures are compared with the authors' files behind them. Writes `results/parity/layer1_*.csv`. Cells the
    paper prints wrongly are listed with evidence in `layer1.PAPER_ERRORS` and must differ; every other cell and
    figure check must match.
    """
    assert layer1.main([]) == 0, "Layer 1 differs from the paper; see results/parity/layer1_evaluation.csv"


@pytest.mark.parity
def test_layer2_ports_reproduce_the_released_detections() -> None:
    """Layer 2: each port's detections (`make detect`) agree with the authors' first released run, image by image.

    Writes `results/parity/layer2_ports.csv`. A detector fails when more than `layer2.MAX_DISAGREEING_SHARE` of its
    detections are not in a pair within the box-IoU and score tolerances.
    """
    assert layer2.main([]) == 0, "A port differs from the authors' detections; see results/parity/layer2_ports.csv"


@pytest.mark.parity
def test_layer3_our_detections_reproduce_the_papers_tables() -> None:
    """Layer 3: our detections, scored by our evaluation, give Tables 7-11 and Figs. 2-4 within the allowance.

    Reads the tables layers 1 and 2 wrote, so it runs after them. Writes `results/parity/layer3_end_to_end.csv` and
    `layer3_figures.csv`. A cell fails when ours differs from the paper (or, for Figs. 2-3, from the authors'
    workbook) by more than `layer3.MAX_PEDESTRIAN_DIFFERENCE` pedestrians of its group.
    """
    assert layer3.main([]) == 0, "Our tables differ from the paper; see results/parity/layer3_end_to_end.csv"
