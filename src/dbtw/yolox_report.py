"""Write the YOLOX comparison report from the tables `make parity` wrote: the `make yolox-report` entry point.

Usage:
    python -m dbtw.yolox_report [--tables-dir PATH] [--out-dir PATH] [--run-manifest PATH]

Steps:

1. Read `group_metrics.csv`, `fairness_gaps.csv`, `roc.csv`, `reliability.csv` and `height_bins.csv` from the tables
   folder (`dbtw.yolox_comparison`).
2. For each attribute, draw (one SVG each, in `<out-dir>/figures/`):
   - `gaps_<attribute>.svg`: every fairness gap per model, on the pooled datasets
   - `fnr_<attribute>.svg`, `fpr_<attribute>.svg`, `precision_<attribute>.svg`, `auroc_<attribute>.svg`,
     `ece_<attribute>.svg`: each group's value per model, one panel per dataset (FNR with Wilson intervals)
   - `roc_<attribute>.svg`, `reliability_<attribute>.svg`, `height_<attribute>.svg`: per model, each group's ROC
     points, per-score-bin precision, and per-height-bin detection rate, on the pooled datasets
3. Write `<out-dir>/report.md`: the models and definitions, then per attribute labelled tables (pooled gaps, pooled
   group metrics, gaps per dataset) and the figures with captions. The text is generated; it states no finding.

Models missing from the tables (a run with `--model`) are left out. The figures are byte-identical from run to run
(`dbtw.report.save`). Every input and output is aggregate.
"""

# matplotlib's plotting methods take untyped **kwargs, which strict mode reports at every call; the arguments passed
# here are all typed.
# pyright: reportUnknownMemberType=false

import argparse
import csv
import logging
import math
import sys
from pathlib import Path

from matplotlib import rc_context  # pyright: ignore[reportUnknownVariableType]  # its fname takes an untyped PathLike
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .evaluation.additional import CONFIDENCE
from .evaluation.box_sizes import MIN_CELL
from .evaluation.fairness import HEIGHT_BINS, SCORE_BINS
from .evaluation.matching import IOU_THRESHOLD, SCORE_THRESHOLD
from .evaluation.metrics import SIGNIFICANCE_LEVEL
from .evaluation.tables import ATTRIBUTES, DATASETS
from .report import save
from .run_manifest import RUN_MANIFEST, RunManifestError, data_manifest_hashes, finish_run, refuse, start_run
from .yolox_comparison import GROUP_NAMES, MODELS, POOLED

logger = logging.getLogger(__name__)

Line = dict[str, str]

TABLES = ("group_metrics.csv", "fairness_gaps.csv", "roc.csv", "reliability.csv", "height_bins.csv")
MODEL_LABELS = {
    "yolox_x": "YOLOX-X (authors)",
    "yolox_s_baseline": "YOLOX-S baseline",
    "yolox_s_finetuned": "YOLOX-S fine-tuned",
}
DATASET_LABELS = {
    "citypersons": "CityPersons",
    "eurocity_day": "ECP day",
    "eurocity_night": "ECP night",
    "bdd100k": "BDD100K",
    POOLED: "All datasets",
}
METRIC_LABELS = {
    "demographic_parity": "Demographic parity (detection rate)",
    "conditional_statistical_parity": "Conditional statistical parity (height-standardised detection rate)",
    "equal_opportunity": "Equal opportunity (TPR)",
    "equalized_odds": "Equalised odds (max TPR gap, FPR gap)",
    "predictive_parity": "Predictive parity (precision)",
    "sufficiency": "Sufficiency (weighted mean / precision gap / per score bin)",
    "fnr": "FNR (miss rate)",
    "fpr": "FPR (false positives per pedestrian)",
    "auroc": "AUROC",
    "ece": "ECE",
}
SHORT_METRIC = {
    "demographic_parity": "DP",
    "conditional_statistical_parity": "CSP",
    "equal_opportunity": "EO",
    "equalized_odds": "EOdds",
    "predictive_parity": "PP",
    "sufficiency": "Suff.",
    "fnr": "FNR",
    "fpr": "FPR",
    "auroc": "AUROC",
    "ece": "ECE",
}
GROUP_METRICS = {  # column of group_metrics.csv -> axis label
    "fnr": "FNR (miss rate)",
    "fpr": "FPR (false positives per pedestrian)",
    "precision": "Precision",
    "auroc": "AUROC",
    "ece": "ECE",
}
# The reference palette's first three categorical slots (dataviz skill, palette.md), one per model in MODELS order
MODEL_COLOURS = ("#257de0", "#f47230", "#00b894")
GROUP_STYLES = (("#257de0", "o", "-"), ("#f47230", "s", "--"))  # (colour, marker, line) privileged, unprivileged
GROUP_HATCHES = ("", "////")  # unprivileged bars are hatched, so the group is not shown by colour alone
INK = "#52514e"
GRID = "#e0e0dc"


def read_csv(path: Path) -> list[Line]:
    """One table's lines."""
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def value(text: str) -> float:
    """A written number, NaN when empty."""
    return float(text) if text else math.nan


def fmt(text: str, digits: int = 3) -> str:
    """A written number for a Markdown table; an em dash when empty."""
    return f"{float(text):.{digits}f}" if text else "—"


def present_models(groups: list[Line]) -> list[str]:
    """The models in the tables, in `MODELS` order."""
    found = {line["model"] for line in groups}
    return [m for m in MODELS if m in found]


def main_dataset(attribute: str) -> str:
    """The pooled row when the attribute is labelled on several datasets, else its one dataset."""
    return "bdd100k" if attribute == "skin" else POOLED


def datasets_of(attribute: str) -> list[str]:
    """The dataset rows of an attribute, pooled last."""
    return ["bdd100k"] if attribute == "skin" else [*DATASETS, POOLED]


def pick(lines: list[Line], **match: str) -> list[Line]:
    """The lines whose columns equal every given value."""
    return [line for line in lines if all(line[k] == v for k, v in match.items())]


def one(lines: list[Line], **match: str) -> Line:
    """The single line matching.

    Raises:
        ValueError: None or several lines match.
    """
    found = pick(lines, **match)
    if len(found) != 1:
        raise ValueError(f"{len(found)} lines for {match}")
    return found[0]


def style(ax: Axes) -> None:
    """A recessive grid and no top or right spine."""
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def gaps_figure(gaps: list[Line], attribute: str, models: list[str]) -> Figure:
    """Every fairness gap per model on the main dataset; filled bars are significant."""
    dataset = main_dataset(attribute)
    unprivileged, privileged = GROUP_NAMES[attribute][1], GROUP_NAMES[attribute][0]
    figure = Figure(figsize=(8.5, 3.6), layout="constrained")
    ax = figure.subplots()
    metrics = list(METRIC_LABELS)
    width = 0.8 / len(models)
    for k, model in enumerate(models):
        for i, metric in enumerate(metrics):
            line = one(gaps, model=model, dataset=dataset, attribute=attribute, metric=metric)
            significant = bool(line["p_value"]) and value(line["p_value"]) < SIGNIFICANCE_LEVEL
            x = i - 0.4 + width * (k + 0.5)
            ax.bar(
                x,
                value(line["difference"]),
                width=width * 0.9,
                color=MODEL_COLOURS[MODELS.index(model)] if significant or not line["p_value"] else "none",
                edgecolor=MODEL_COLOURS[MODELS.index(model)],
                linewidth=1,
                label=MODEL_LABELS[model] if i == 0 else None,
            )
    ax.axhline(0, color=INK, linewidth=0.8)
    ax.set_xticks(range(len(metrics)), [SHORT_METRIC[m] for m in metrics])
    ax.set_ylabel(f"{unprivileged} minus {privileged}")
    ax.set_title(
        f"{attribute.capitalize()}, {DATASET_LABELS[dataset]}: fairness gaps (EOdds and Suff. are magnitudes; "
        f"outlined: tested, p ≥ {SIGNIFICANCE_LEVEL})"
    )
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    style(ax)
    return figure


def group_bars_figure(groups: list[Line], attribute: str, models: list[str], column: str) -> Figure:
    """Each group's value of one column per model, one panel per dataset; FNR carries Wilson intervals."""
    datasets = datasets_of(attribute)
    figure = Figure(figsize=(max(4.0, 2.4 * len(datasets) + 1.6), 3.2), layout="constrained")
    axes = figure.subplots(1, len(datasets), sharey=True, squeeze=False)[0]
    for ax, dataset in zip(axes, datasets, strict=True):
        for g, group in enumerate(GROUP_NAMES[attribute]):
            for k, model in enumerate(models):
                line = one(groups, model=model, dataset=dataset, attribute=attribute, group=group)
                y = value(line[column])
                x = k + (g - 0.5) * 0.38
                ax.bar(
                    x,
                    y,
                    width=0.36,
                    color=MODEL_COLOURS[MODELS.index(model)],
                    hatch=GROUP_HATCHES[g],
                    edgecolor="white",
                    linewidth=0.5,
                )
                if column == "fnr" and line["tpr_low"]:
                    low, high = 1 - value(line["tpr_high"]), 1 - value(line["tpr_low"])
                    ax.errorbar(x, y, yerr=[[y - low], [high - y]], fmt="none", ecolor=INK, elinewidth=0.8)
        ax.set_xticks(range(len(models)), [MODEL_LABELS[m] for m in models], rotation=30, ha="right")
        ax.set_title(DATASET_LABELS[dataset])
        style(ax)
    axes[0].set_ylabel(GROUP_METRICS[column])
    legend_axis = axes[-1]
    for g, group in enumerate(GROUP_NAMES[attribute]):
        legend_axis.bar(0, 0, color="#bbbbb6", hatch=GROUP_HATCHES[g], edgecolor="white", label=group)
    legend_axis.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    interval_note = f" (bars: Wilson {CONFIDENCE:.0%} intervals)" if column == "fnr" else ""
    hatched = GROUP_NAMES[attribute][1]
    figure.suptitle(f"{attribute.capitalize()}: {GROUP_METRICS[column]} by group{interval_note}; hatched: {hatched}")
    return figure


def per_model_axes(models: list[str], title: str) -> tuple[Figure, list[Axes]]:
    """One square panel per model."""
    figure = Figure(figsize=(3.0 * len(models) + 1.2, 3.2), layout="constrained")
    axes = list(figure.subplots(1, len(models), sharey=True, squeeze=False)[0])
    figure.suptitle(title)
    return figure, axes


def group_lines_legend(ax: Axes) -> None:
    """The group legend beside the last panel."""
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))


def roc_figure(roc: list[Line], attribute: str, models: list[str]) -> Figure:
    """Each group's (FPR, TPR) over score thresholds, per model, on the main dataset."""
    dataset = main_dataset(attribute)
    figure, axes = per_model_axes(models, f"{attribute.capitalize()}, {DATASET_LABELS[dataset]}: ROC by group")
    for ax, model in zip(axes, models, strict=True):
        for g, group in enumerate(GROUP_NAMES[attribute]):
            points = pick(roc, model=model, dataset=dataset, attribute=attribute, group=group)
            colour, marker, dash = GROUP_STYLES[g]
            xs = [value(p["fpr"]) for p in points]
            ys = [value(p["tpr"]) for p in points]
            ax.plot(xs, ys, color=colour, linestyle=dash, linewidth=2, marker=marker, markersize=3, label=group)
        ax.plot([0, 1], [0, 1], color=GRID, linewidth=0.8)
        ax.set_title(MODEL_LABELS[model])
        ax.set_xlabel("share of the group's false positives ≥ t")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        style(ax)
    axes[0].set_ylabel("TPR (share of the group's pedestrians ≥ t)")
    group_lines_legend(axes[-1])
    return figure


def reliability_figure(reliability: list[Line], attribute: str, models: list[str]) -> Figure:
    """Each group's precision against mean score per score bin, per model, on the main dataset."""
    dataset = main_dataset(attribute)
    figure, axes = per_model_axes(
        models, f"{attribute.capitalize()}, {DATASET_LABELS[dataset]}: reliability by group (bins of ≥ {MIN_CELL})"
    )
    for ax, model in zip(axes, models, strict=True):
        for g, group in enumerate(GROUP_NAMES[attribute]):
            bins = [
                b
                for b in pick(reliability, model=model, dataset=dataset, attribute=attribute, group=group)
                if b["precision"]
            ]
            colour, marker, dash = GROUP_STYLES[g]
            ax.plot(
                [value(b["mean_score"]) for b in bins],
                [value(b["precision"]) for b in bins],
                color=colour,
                linestyle=dash,
                linewidth=2,
                marker=marker,
                markersize=4,
                label=group,
            )
        ax.plot([SCORE_THRESHOLD, 1], [SCORE_THRESHOLD, 1], color=INK, linewidth=0.8, linestyle=":")
        ax.set_title(MODEL_LABELS[model])
        ax.set_xlabel("mean score in bin")
        ax.set_xlim(SCORE_THRESHOLD, 1.0)
        ax.set_ylim(0, 1.02)
        style(ax)
    axes[0].set_ylabel("precision in bin")
    group_lines_legend(axes[-1])
    return figure


def height_label(line: Line) -> str:
    """A height bin as text."""
    return f"{line['height_low']}–{line['height_high']}" if line["height_high"] else f"≥ {line['height_low']}"


def height_figure(heights: list[Line], attribute: str, models: list[str]) -> Figure:
    """Each group's detection rate per box-height bin, per model, on the main dataset."""
    dataset = main_dataset(attribute)
    figure, axes = per_model_axes(
        models,
        f"{attribute.capitalize()}, {DATASET_LABELS[dataset]}: detection rate by box height (bins of ≥ {MIN_CELL})",
    )
    for ax, model in zip(axes, models, strict=True):
        labels: list[str] = []
        for g, group in enumerate(GROUP_NAMES[attribute]):
            bins = pick(heights, model=model, dataset=dataset, attribute=attribute, group=group)
            labels = [height_label(b) for b in bins]
            shown = [(k, value(b["tpr"])) for k, b in enumerate(bins) if b["tpr"]]
            colour, marker, dash = GROUP_STYLES[g]
            ax.plot(
                [k for k, _ in shown],
                [y for _, y in shown],
                color=colour,
                linestyle=dash,
                linewidth=2,
                marker=marker,
                markersize=4,
                label=group,
            )
        ax.set_xticks(range(len(labels)), labels)
        ax.set_title(MODEL_LABELS[model])
        ax.set_xlabel("box height (px)")
        ax.set_ylim(0, 1.02)
        style(ax)
    axes[0].set_ylabel("TPR (detection rate)")
    group_lines_legend(axes[-1])
    return figure


def gap_cell(line: Line) -> str:
    """A gap for a Markdown table, starred when its test is significant."""
    if not line["difference"]:
        return "—"
    star = "*" if line["p_value"] and value(line["p_value"]) < SIGNIFICANCE_LEVEL else ""
    return f"{float(line['difference']):+.3f}{star}"


def markdown_table(header: list[str], rows: list[list[str]]) -> list[str]:
    """A Markdown table."""
    return [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def pooled_gap_table(gaps: list[Line], attribute: str, models: list[str]) -> list[str]:
    """Metrics as rows, models as columns: privileged, unprivileged and their gap."""
    dataset = main_dataset(attribute)
    header = ["Metric"]
    for model in models:
        header += [f"{MODEL_LABELS[model]}: {g}" for g in GROUP_NAMES[attribute]] + [f"{MODEL_LABELS[model]}: gap"]
    rows: list[list[str]] = []
    for metric, label in METRIC_LABELS.items():
        row = [label]
        for model in models:
            line = one(gaps, model=model, dataset=dataset, attribute=attribute, metric=metric)
            row += [fmt(line["privileged"]), fmt(line["unprivileged"]), gap_cell(line)]
        rows.append(row)
    return markdown_table(header, rows)


def pooled_group_table(groups: list[Line], attribute: str, models: list[str]) -> list[str]:
    """Models and groups as rows, the group metrics as columns."""
    dataset = main_dataset(attribute)
    header = ["Model", "Group", "Pedestrians", f"TPR [{CONFIDENCE:.0%} CI]", "FNR", "Detections", "False positives"]
    header += ["FPR (FP per pedestrian)", "Precision", "AUROC", "ECE"]
    rows: list[list[str]] = []
    for model in models:
        for group in [*GROUP_NAMES[attribute], "all"]:
            line = one(groups, model=model, dataset=dataset, attribute=attribute, group=group)
            tpr = f"{fmt(line['tpr'])} [{fmt(line['tpr_low'])}, {fmt(line['tpr_high'])}]"
            rows.append(
                [
                    MODEL_LABELS[model],
                    group,
                    line["pedestrians"],
                    tpr,
                    fmt(line["fnr"]),
                    line["detections"],
                    line["false_positives"],
                    fmt(line["fpr"]),
                    fmt(line["precision"]),
                    fmt(line["auroc"]),
                    fmt(line["ece"]),
                ]
            )
    return markdown_table(header, rows)


def dataset_gap_table(gaps: list[Line], attribute: str, models: list[str]) -> list[str]:
    """Datasets and models as rows, each metric's gap as columns."""
    header = ["Dataset", "Model", *(SHORT_METRIC[m] for m in METRIC_LABELS)]
    rows: list[list[str]] = []
    for dataset in datasets_of(attribute):
        for model in models:
            row = [DATASET_LABELS[dataset], MODEL_LABELS[model]]
            row += [
                gap_cell(one(gaps, model=model, dataset=dataset, attribute=attribute, metric=m)) for m in METRIC_LABELS
            ]
            rows.append(row)
    return markdown_table(header, rows)


def dataset_group_table(groups: list[Line], attribute: str, models: list[str]) -> list[str]:
    """Each dataset and subgroup with all fairness metrics."""

    header = [
        "Dataset",
        "Model",
        "Group",
        "TPR",
        "FNR",
        "FPR",
        "Precision",
        "AUROC",
        "ECE",
    ]

    rows: list[list[str]] = []

    for dataset in datasets_of(attribute):
        for model in models:
            for group in [*GROUP_NAMES[attribute], "all"]:
                line = one(
                    groups,
                    model=model,
                    dataset=dataset,
                    attribute=attribute,
                    group=group,
                )

                rows.append([
                    DATASET_LABELS[dataset],
                    MODEL_LABELS[model],
                    group,
                    fmt(line["tpr"]),
                    fmt(line["fnr"]),
                    fmt(line["fpr"]),
                    fmt(line["precision"]),
                    fmt(line["auroc"]),
                    fmt(line["ece"]),
                ])

    return markdown_table(header, rows)


def definitions() -> list[str]:
    """The report's fixed text: units of analysis and metric definitions, from the code's constants."""
    heights = ", ".join(f"{low:.0f}" for low in HEIGHT_BINS[:-1])
    return [
        "## Definitions",
        "",
        f"- **Pedestrian level.** Every labelled pedestrian is a positive. It is detected when its highest-IoU "
        f"detection has IoU > {IOU_THRESHOLD} and score ≥ {SCORE_THRESHOLD} (the authors' rule); its score is that "
        "detection's score, or 0.",
        f"- **Detection level.** Every detection with score ≥ {SCORE_THRESHOLD} in a labelled image. It is correct "
        f"when its IoU with a labelled pedestrian is > {IOU_THRESHOLD}, else a false positive (FP). It belongs to the "
        "group of the labelled pedestrian it overlaps most; one overlapping none counts only in the *all* rows.",
        "- **Score floor.** The authors' YOLOX-X files keep scores > 0.5 only; the YOLOX-S detections are cut the same "
        "way, so ROC, AUROC and ECE cover scores in [0.5, 1].",
        "- **TPR / FNR**: detected / pedestrians, and 1 − TPR (the paper's MR).",
        "- **Demographic parity**: detection rate per group. Every unit is a positive, so it equals the TPR.",
        f"- **Conditional statistical parity**: detection rate per group within box-height bins (from {heights} px), "
        "standardised to the two groups' pooled height distribution.",
        "- **Equal opportunity**: TPR gap. **Equalised odds**: the larger of |TPR gap| and |FPR gap|.",
        "- **FPR**: the group's FPs per labelled pedestrian of the group (a detector has no true negatives, so this "
        "is a rate per pedestrian, not a proportion).",
        "- **Predictive parity**: precision per group, correct / detections.",
        f"- **Sufficiency**: precision per group within {SCORE_BINS} score bins on [{SCORE_THRESHOLD}, 1]; the gap is "
        "the mean absolute difference, weighted by the bins' pooled detections.",
        "- **AUROC**: P(a pedestrian of the group scores higher than an FP of the group), ties counting half.",
        f"- **ECE**: over the group's detections, the count-weighted mean |precision − mean score| in {SCORE_BINS} "
        "score bins.",
        f"- **Gaps** are unprivileged minus privileged. `*`: two-proportion z-test p < {SIGNIFICANCE_LEVEL} (TPR, FNR "
        "and precision only; the other gaps have no test). Binned counts under "
        f"{MIN_CELL} are not shown.",
        "",
    ]


def report_text(groups: list[Line], gaps: list[Line], models: list[str], figures: dict[str, Figure]) -> str:
    """The Markdown report."""
    text = [
        "# YOLOX fairness comparison",
        "",
        "Generated by `make yolox-report` from the tables `make parity` writes. Models:",
        "",
        *(f"- **{MODEL_LABELS[m]}** (`{m}`)" for m in models),
        "",
        "Test sets: the authors' labelled images of CityPersons, EuroCity Persons (day and night) and BDD100K. Gender "
        "and age are labelled on all four; skin tone on BDD100K only. Privileged groups: male, adult, light skin.",
        "",
        *definitions(),
    ]
    figure_number = 0
    table_number = 0
    for attribute in ATTRIBUTES:
        dataset = DATASET_LABELS[main_dataset(attribute)]
        text += [f"## {attribute.capitalize()} ({' vs '.join(GROUP_NAMES[attribute])})", ""]
        sections: list[tuple[str, list[str]]] = [
            (f"Fairness metrics per group and gap, {dataset}", pooled_gap_table(gaps, attribute, models)),
            (f"Group metrics, {dataset}", pooled_group_table(groups, attribute, models)),
            ("Gaps per dataset", dataset_gap_table(gaps, attribute, models)),
            ("Group metrics per dataset", dataset_group_table(groups, attribute, models))
        ]
        for caption, table in sections:
            table_number += 1
            text += [f"**Table {table_number}.** {attribute.capitalize()}: {caption}.", "", *table, ""]
        for name in [n for n in figures if n.endswith(f"_{attribute}.svg")]:  # drawing order
            figure_number += 1
            caption = figures[name].get_suptitle() or figures[name].axes[0].get_title()
            text += [f"![Figure {figure_number}](figures/{name})", "", f"*Figure {figure_number}.* {caption}", ""]
    return "\n".join(text).rstrip() + "\n"


def draw(tables: dict[str, list[Line]], models: list[str]) -> dict[str, Figure]:
    """Step 2."""
    figures: dict[str, Figure] = {}
    for attribute in ATTRIBUTES:
        figures[f"gaps_{attribute}.svg"] = gaps_figure(tables["fairness_gaps.csv"], attribute, models)
        for column in GROUP_METRICS:
            figures[f"{column}_{attribute}.svg"] = group_bars_figure(
                tables["group_metrics.csv"], attribute, models, column
            )
        figures[f"roc_{attribute}.svg"] = roc_figure(tables["roc.csv"], attribute, models)
        figures[f"reliability_{attribute}.svg"] = reliability_figure(tables["reliability.csv"], attribute, models)
        figures[f"height_{attribute}.svg"] = height_figure(tables["height_bins.csv"], attribute, models)
    return figures


def write_report(tables_dir: Path, out_dir: Path) -> int:
    """Steps 1-3; return the exit status."""
    with rc_context({"svg.hashsalt": "dbtw", "svg.fonttype": "path", "font.size": 8.0, "hatch.color": "white"}):
        try:
            tables = {name: read_csv(tables_dir / name) for name in TABLES}
            models = present_models(tables["group_metrics.csv"])
            if not models:
                raise ValueError("no model in group_metrics.csv")
            figures = draw(tables, models)
            text = report_text(tables["group_metrics.csv"], tables["fairness_gaps.csv"], models, figures)
        except (OSError, KeyError, ValueError) as e:
            print(f"Cannot write the report: {e}", file=sys.stderr)
            return 1
        for name, figure in sorted(figures.items()):
            save(figure, out_dir / "figures" / name)
    (out_dir / "report.md").write_text(text)
    print(f"Report and {len(figures)} figures written to {out_dir}")
    return 0


def main(argv: list[str]) -> int:
    """Write the report; return 0 on success."""
    parser = argparse.ArgumentParser(prog="python -m dbtw.yolox_report", description="Write the YOLOX report.")
    parser.add_argument("--tables-dir", type=Path, default=Path("results/yolox_comparison"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/yolox_comparison/report"))
    parser.add_argument("--run-manifest", type=Path, default=RUN_MANIFEST, help="the run manifest to append to")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        run = start_run("make yolox-report", ["python -m dbtw.yolox_report", *argv], None, args.run_manifest)
    except RunManifestError as e:
        return refuse(e)
    status = write_report(args.tables_dir, args.out_dir)
    inputs = {name: args.tables_dir / name for name in TABLES}
    finish_run(run, status, data_manifest_hashes("make yolox-report"), inputs, args.run_manifest)
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
