"""Draw the report's figures from the committed tables: the `make report` entry point.

Usage:
    python -m dbtw.report [--tables-dir PATH] [--parity-dir PATH] [--out-dir PATH] [--run-manifest PATH]

Steps:

1. Read the metric tables `make evaluate` wrote (`results/tables/table7.csv` ... `table11.csv`, `figure2.csv` ...
   `figure4.csv`) and layer 3's cell comparison (`results/parity/layer3_end_to_end.csv`).
2. For each of Tables 7-10 and Figs. 2-3, draw two figures, one panel per attribute and scenario (Figs. 2-3: their
   one attribute, per dataset, without an Average row):
   - `mr_table<N>.svg`, `mr_figure<N>.svg`: each group's MR per detector, with its Wilson interval (`CONFIDENCE`)
   - `eod_table<N>.svg`, `eod_figure<N>.svg`: the EOD per detector, with its Newcombe interval; a filled bar is
     significant (`SIGNIFICANCE_LEVEL`)
3. Draw `figure4.svg`: per group, the share of its boxes over the widths and heights of the cells of Deviation D7,
   with the bound the paper states. Draw
   `table11.svg`: per detector, the child MR and the range of the adult MR over the draws, per adult proportion.
4. Draw `parity_layer3.svg`: the paper's MRs and EODs of Tables 7-10 against ours, marked by whether the detector
   passes layer 2.
5. Write the figures to the output folder.

The figures are drawn with matplotlib's `Figure` directly, without pyplot or a display. Each reads only aggregate
tables, so it shows no individual pedestrian. The SVG files are byte-identical from one run to the next: they carry no
date, and matplotlib's element IDs are salted with a fixed string.
"""

# matplotlib's plotting methods take untyped **kwargs, which strict mode reports at every call; the arguments passed
# here are all typed.
# pyright: reportUnknownMemberType=false

import argparse
import csv
import io
import logging
import sys
from pathlib import Path

from matplotlib import rc_context  # pyright: ignore[reportUnknownVariableType]  # its fname takes an untyped PathLike
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .evaluation.additional import CONFIDENCE
from .evaluation.box_sizes import DIMENSIONS, PAPER_SMALL_BOX
from .evaluation.box_sizes import GROUPS as SIZE_GROUPS
from .evaluation.metrics import SIGNIFICANCE_LEVEL
from .evaluation.tables import ATTRIBUTES, DATASETS, DETECTORS, FIGURES
from .run_manifest import RUN_MANIFEST, RunManifestError, data_manifest_hashes, finish_run, refuse, start_run

logger = logging.getLogger(__name__)

TABLES = ("7", "8", "9", "10")
SCENARIOS = {
    "7": ("all",),
    "8": ("day", "night"),
    "9": ("level1", "level2", "level3"),
    "10": ("non-rainy", "rainy"),
    "fig2": DATASETS,
    "fig3": DATASETS,
}
FIGURE_ATTRIBUTE = {figure: attribute for attribute, figure in FIGURES.items()}  # Figs. 2-3: one attribute each
GROUPS = {  # (privileged, unprivileged), as `dbtw.evaluation.metrics` orders them
    "gender": ("male", "female"),
    "age": ("adult", "child"),
    "skin": ("light skin", "dark skin"),
}
LABELS = {
    "yolox": "YOLOX",
    "retinanet": "RetinaNet",
    "faster_rcnn": "Faster R-CNN",
    "cascade_rcnn": "Cascade R-CNN",
    "alfnet": "ALFNet",
    "csp": "CSP",
    "mgan": "MGAN",
    "prnet": "PRNet",
    "average": "Average",
    "citypersons": "CityPersons",
    "eurocity_day": "EuroCity Persons, day",
    "eurocity_night": "EuroCity Persons, night",
    "bdd100k": "BDD100K",
}
PRIVILEGED_COLOUR = "#2a78d6"
UNPRIVILEGED_COLOUR = "#eb6834"
INK = "#52514e"
SIZE_COLOURS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")  # one per Fig. 4 group, in GROUPS order

Line = dict[str, str]


def read_csv(path: Path) -> list[Line]:
    """Every line of a CSV as a dictionary keyed by the header."""
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def attributes(table: str) -> tuple[str, ...]:
    """The attributes a table shows: all three, or the one of Fig. 2 or 3."""
    return (FIGURE_ATTRIBUTE[table],) if table in FIGURE_ATTRIBUTE else ATTRIBUTES


def detectors(table: str) -> tuple[str, ...]:
    """The rows a table shows: the eight detectors, and the Average row except in Figs. 2-3, as in the paper."""
    return DETECTORS if table in FIGURE_ATTRIBUTE else (*DETECTORS, "average")


def title(table: str) -> str:
    """A table's name in a figure title: Table 7, or Fig. 2."""
    return f"Fig. {table[-1]}" if table in FIGURE_ATTRIBUTE else f"Table {table}"


def table_rows(lines: list[Line], attribute: str, scenario: str, wanted: tuple[str, ...]) -> list[Line]:
    """The lines of one attribute and scenario, in the order of `wanted`.

    Raises:
        ValueError: A detector's line is missing.
    """
    by_detector = {
        line["detector"]: line for line in lines if (line["attribute"], line["scenario"]) == (attribute, scenario)
    }
    missing = [d for d in wanted if d not in by_detector]
    if missing:
        raise ValueError(f"No line for {', '.join(missing)} ({attribute}, {scenario})")
    return [by_detector[d] for d in wanted]


def panel_grid(table: str, title_text: str) -> tuple[Figure, list[list[Axes]]]:
    """One panel per attribute (rows) and scenario or dataset (columns), sharing the y axis."""
    columns = len(SCENARIOS[table])
    rows = len(attributes(table))
    figure = Figure(figsize=(max(6.5, 3.4 * columns + 1.4), 2.5 * rows + 0.5), layout="constrained")
    axes = figure.subplots(rows, columns, sharey=True, squeeze=False)
    figure.suptitle(title_text)
    return figure, [list(row) for row in axes]


def label_panel(ax: Axes, attribute: str, scenario: str, table: str, y_label: str) -> None:
    """Title, detector names and a recessive grid."""
    names = [LABELS[d] for d in detectors(table)]
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right")
    if table in FIGURE_ATTRIBUTE:
        ax.set_title(LABELS[scenario])
    else:
        ax.set_title(attribute if table == "7" else f"{attribute}, {scenario}")
    ax.set_ylabel(y_label)
    ax.grid(axis="y", color="#e0e0dc", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def mr_figure(lines: list[Line], table: str) -> Figure:
    """Each group's MR per detector, with Wilson intervals; one panel per attribute and scenario."""
    figure, axes = panel_grid(
        table, f"{title(table)}: miss rate by group (our detections, Wilson {CONFIDENCE:.0%} intervals)"
    )
    for i, attribute in enumerate(attributes(table)):
        for j, scenario in enumerate(SCENARIOS[table]):
            ax = axes[i][j]
            rows = table_rows(lines, attribute, scenario, detectors(table))
            for group, colour, shift in (
                ("privileged", PRIVILEGED_COLOUR, -0.15),
                ("unprivileged", UNPRIVILEGED_COLOUR, 0.15),
            ):
                x = [k + shift for k in range(len(rows))]
                y = [float(row[f"mr_{group}"]) for row in rows]
                low = [value - float(row[f"mr_{group}_ci_low"]) for value, row in zip(y, rows, strict=True)]
                high = [float(row[f"mr_{group}_ci_high"]) - value for value, row in zip(y, rows, strict=True)]
                name = GROUPS[attribute][0 if group == "privileged" else 1]
                ax.errorbar(x, y, yerr=[low, high], fmt="o", markersize=4, color=colour, elinewidth=1, label=name)
            label_panel(ax, attribute, scenario, table, "MR (%)")
        axes[i][-1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    return figure


def eod_figure(lines: list[Line], table: str) -> Figure:
    """The EOD per detector, with Newcombe intervals; filled when significant (`SIGNIFICANCE_LEVEL`)."""
    title_text = f"{title(table)}: EOD, unprivileged minus privileged TPR (filled: p < {SIGNIFICANCE_LEVEL})"
    figure, axes = panel_grid(table, title_text)
    for i, attribute in enumerate(attributes(table)):
        for j, scenario in enumerate(SCENARIOS[table]):
            ax = axes[i][j]
            rows = table_rows(lines, attribute, scenario, detectors(table))
            for k, row in enumerate(rows):
                eod = float(row["eod"])
                significant = row["significant"] == "1"
                ax.bar(
                    k,
                    eod,
                    width=0.6,
                    color=PRIVILEGED_COLOUR if significant else "none",
                    edgecolor=PRIVILEGED_COLOUR,
                    linewidth=1,
                )
                interval = [[eod - float(row["eod_ci_low"])], [float(row["eod_ci_high"]) - eod]]
                ax.errorbar(k, eod, yerr=interval, fmt="none", ecolor=INK, elinewidth=1)
            ax.axhline(0, color=INK, linewidth=0.8)
            label_panel(ax, attribute, scenario, table, "EOD (%)")
    return figure


def box_size_figure(lines: list[Line]) -> Figure:
    """Fig. 4: per group, the share of its boxes per pixel of width and of height, over the cells of D7.

    A cell's count of 1 to `MIN_CELL` - 1 boxes, written as a range, is drawn at the range's middle.
    """
    figure = Figure(figsize=(10, 4.4), layout="constrained")
    axes = figure.subplots(1, len(DIMENSIONS), squeeze=False)[0]
    figure.suptitle("Fig. 4: share of each group's boxes per pixel of width and height (dashed: the paper's bound)")
    bounds = dict(zip(("width", "height"), PAPER_SMALL_BOX, strict=True))
    for ax, dimension in zip(axes, DIMENSIONS, strict=True):
        for group, colour in zip(SIZE_GROUPS, SIZE_COLOURS, strict=True):
            mine = [line for line in lines if line["group"] == group and line["dimension"] == dimension]
            if not mine:
                raise ValueError(f"No box-size line for {group}, {dimension}")
            counts = [count_value(line["pedestrians"]) for line in mine]
            total = sum(counts)
            edges = [int(mine[0]["from_px"]), *(int(line["to_px"]) for line in mine)]
            shares = [
                count / total / (high - low) if total else 0.0
                for count, low, high in zip(counts, edges, edges[1:], strict=False)
            ]
            ax.stairs(shares, edges, color=colour, linewidth=2, label=f"{group} ({total:g} boxes)")
        ax.axvline(bounds[dimension], color=INK, linestyle="--", linewidth=1)
        ax.set_xlabel(f"{dimension} (px)")
        ax.set_ylabel("share of the group's boxes per px")
        ax.grid(axis="y", color="#e0e0dc", linewidth=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, fontsize=7)
    return figure


def count_value(text: str) -> float:
    """A written box count: the number, or the middle of a disclosed range such as "1 to 9"."""
    if " to " in text:
        low, high = text.split(" to ")
        return (int(low) + int(high)) / 2
    return float(text)


def table11_figure(lines: list[Line]) -> Figure:
    """Per detector: the child MR, and the adult MR's range over the draws, at each adult proportion."""
    figure = Figure(figsize=(11, 5.5), layout="constrained")
    axes = figure.subplots(2, 4, sharey=True, squeeze=False)
    figure.suptitle("Table 11: child MR and the range of the adult MR over the draws, by adult proportion")
    for k, detector in enumerate(DETECTORS):
        ax = axes[k // 4][k % 4]
        rows = sorted(
            (line for line in lines if line["detector"] == detector), key=lambda line: int(line["adult_percent"])
        )
        if not rows:
            raise ValueError(f"No Table 11 line for {detector}")
        x = [int(row["adult_percent"]) for row in rows]
        ax.plot(x, [float(row["mr_child"]) for row in rows], color=UNPRIVILEGED_COLOUR, linewidth=2, label="child")
        ax.fill_between(
            x,
            [float(row["mr_adult_min"]) for row in rows],
            [float(row["mr_adult_max"]) for row in rows],
            color=PRIVILEGED_COLOUR,
            alpha=0.35,
            linewidth=0,
            label="adult (range)",
        )
        ax.set_title(LABELS[detector])
        ax.set_xlabel("adults kept (%)")
        ax.set_ylabel("MR (%)")
        ax.grid(axis="y", color="#e0e0dc", linewidth=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if k == 0:
            ax.legend(frameon=False, fontsize=7)
    return figure


def parity_points(lines: list[Line], prefix: str, layer2_passes: bool) -> list[tuple[float, float]]:
    """(paper, ours) for each detector's cells of Tables 7-10 whose metric starts with `prefix` ("mr" or "eod").

    Only the eight detectors' lines are kept: Table 11's adult cells are ranges of draws, not single values, and the
    "Average" rows (the paper's, and the mean of the detectors that pass layer 2) are means of the detectors drawn.
    """
    return [
        (float(line["reference_percent"]), float(line["ours_percent"]))
        for line in lines
        if line["table"] in TABLES
        and line["detector"] in DETECTORS
        and line["metric"].startswith(prefix)
        and line["layer2_passes"] == str(int(layer2_passes))
    ]


def parity_figure(lines: list[Line]) -> Figure:
    """The paper's MRs and EODs of Tables 7-10 against ours (layer 3), marked by whether the detector passes layer 2."""
    figure = Figure(figsize=(10, 4.8), layout="constrained")
    axes = figure.subplots(1, 2, squeeze=False)
    figure.suptitle("Layer 3: the paper's printed values against ours, Tables 7-10")
    for ax, (name, prefix) in zip(axes[0], (("MR", "mr"), ("EOD", "eod")), strict=True):
        for passes, colour, marker, label in (
            (True, PRIVILEGED_COLOUR, "o", "detector passes layer 2"),
            (False, UNPRIVILEGED_COLOUR, "x", "detector fails layer 2"),
        ):
            points = parity_points(lines, prefix, passes)
            ax.scatter([p[0] for p in points], [p[1] for p in points], s=10, color=colour, marker=marker, label=label)
        low, high = ax.get_xlim()
        ax.plot([low, high], [low, high], color=INK, linewidth=0.8)
        ax.set_title(name)
        ax.set_xlabel(f"paper {name} (%)")
        ax.set_ylabel(f"our {name} (%)")
        ax.legend(frameon=False, fontsize=7)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    return figure


def save(figure: Figure, path: Path) -> None:
    """Write an SVG with no date, so the same tables give the same bytes.

    matplotlib ends many lines of path data with a space, which SVG ignores; it is stripped, so the committed files
    pass the repository's whitespace check.
    """
    buffer = io.StringIO()
    figure.savefig(buffer, format="svg", metadata={"Date": None})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{line.rstrip()}\n" for line in buffer.getvalue().splitlines()))
    logger.info("Wrote %s", path)


def report(tables_dir: Path, parity_dir: Path, out_dir: Path) -> int:
    """Steps 1-5 of the module docstring; return the exit status."""
    # A fixed salt for matplotlib's element IDs, and text drawn as paths, so the SVG bytes do not depend on the run
    with rc_context({"svg.hashsalt": "dbtw", "svg.fonttype": "path", "font.size": 8.0}):
        try:
            figures: dict[str, Figure] = {}
            for table in TABLES:
                lines = read_csv(tables_dir / f"table{table}.csv")
                figures[f"mr_table{table}.svg"] = mr_figure(lines, table)
                figures[f"eod_table{table}.svg"] = eod_figure(lines, table)
            for figure_table in FIGURE_ATTRIBUTE:
                lines = read_csv(tables_dir / f"figure{figure_table[-1]}.csv")
                figures[f"mr_figure{figure_table[-1]}.svg"] = mr_figure(lines, figure_table)
                figures[f"eod_figure{figure_table[-1]}.svg"] = eod_figure(lines, figure_table)
            figures["figure4.svg"] = box_size_figure(read_csv(tables_dir / "figure4.csv"))
            figures["table11.svg"] = table11_figure(read_csv(tables_dir / "table11.csv"))
            figures["parity_layer3.svg"] = parity_figure(read_csv(parity_dir / "layer3_end_to_end.csv"))
        except (OSError, KeyError, ValueError) as e:
            print(f"Cannot draw the figures: {e}", file=sys.stderr)
            return 1
        for name, figure in sorted(figures.items()):
            save(figure, out_dir / name)
    print(f"{len(figures)} figures written to {out_dir}")
    return 0


def main(argv: list[str]) -> int:
    """Draw the figures; return 0 on success."""
    parser = argparse.ArgumentParser(prog="python -m dbtw.report", description="Draw the report's figures.")
    parser.add_argument("--tables-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--parity-dir", type=Path, default=Path("results/parity"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--run-manifest", type=Path, default=RUN_MANIFEST, help="the run manifest to append to")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        run = start_run("make report", ["python -m dbtw.report", *argv], None, args.run_manifest)
    except RunManifestError as e:
        return refuse(e)
    status = report(args.tables_dir, args.parity_dir, args.out_dir)
    # The tables the figures are drawn from: the clean-tree check skips results/, so their hashes tell a run on the
    # committed tables from one on tables a later make evaluate rewrote
    inputs = [args.tables_dir / f"table{table}.csv" for table in (*TABLES, "11")]
    inputs += [args.tables_dir / f"figure{figure}.csv" for figure in ("2", "3", "4")]
    inputs.append(args.parity_dir / "layer3_end_to_end.csv")
    finish_run(
        run, status, data_manifest_hashes("make report"), {path.name: path for path in inputs}, args.run_manifest
    )
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
