"""Figs. 2-4: the workbook reader, the box-size groups and bins, and the figure parity checks, on synthetic files."""

import zipfile
from pathlib import Path

import pytest

from dbtw.data.authors_files import AuthorsFileError, read_box_sizes
from dbtw.data.workbook import WorkbookError, read_sheet
from dbtw.evaluation.box_sizes import MIN_CELL, disclosed, group_sizes, larger_than, merged_edges, size_lines
from dbtw.evaluation.matching import GroupCounts
from dbtw.evaluation.metrics import group_result
from dbtw.evaluation.tables import DATASETS, DETECTORS, TableRow, read_runs
from dbtw.parity import figures, layer3
from dbtw.parity.figures import WORKBOOK_DATASETS, WORKBOOK_DETECTORS, WORKBOOK_LAYOUT

MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"


def write_workbook(path: Path, sheets: dict[str, dict[str, str | int]]) -> None:
    """A minimal .xlsx: one worksheet per sheet, strings in the shared strings, numbers inline."""
    strings: list[str] = []
    parts: dict[str, str] = {}
    sheet_entries: list[str] = []
    relationships: list[str] = []
    for k, (name, cells) in enumerate(sheets.items(), start=1):
        xml_cells: list[str] = []
        for reference, value in cells.items():
            if isinstance(value, str):
                strings.append(value)
                xml_cells.append(f'<c r="{reference}" t="s"><v>{len(strings) - 1}</v></c>')
            else:
                xml_cells.append(f'<c r="{reference}"><v>{value}</v></c>')
        parts[f"xl/worksheets/sheet{k}.xml"] = (
            f'<worksheet xmlns="{MAIN}"><sheetData><row r="1">{"".join(xml_cells)}</row></sheetData></worksheet>'
        )
        sheet_entries.append(
            f'<sheet name="{name}" sheetId="{k}" r:id="rId{k}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"/>'
        )
        relationships.append(f'<Relationship Id="rId{k}" Target="worksheets/sheet{k}.xml" Type="worksheet"/>')
    parts["xl/workbook.xml"] = f'<workbook xmlns="{MAIN}"><sheets>{"".join(sheet_entries)}</sheets></workbook>'
    parts["xl/_rels/workbook.xml.rels"] = (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f"{''.join(relationships)}</Relationships>"
    )
    shared = "".join(f"<si><t>{s}</t></si>" for s in strings)
    parts["xl/sharedStrings.xml"] = f'<sst xmlns="{MAIN}">{shared}</sst>'
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in parts.items():
            archive.writestr(name, text)


def rq1_workbook(path: Path, privileged: tuple[int, int], unprivileged: tuple[int, int]) -> None:
    """The authors' layout: every detector on every dataset with the same (total, detected) per group."""
    sheets: dict[str, dict[str, str | int]] = {}
    names = {v: k for k, v in WORKBOOK_DATASETS.items()}
    detector_names = {v: k for k, v in WORKBOOK_DETECTORS.items()}
    for sheet, detector_column, dataset_column, columns in WORKBOOK_LAYOUT.values():
        cells: dict[str, str | int] = {}
        for block, dataset in enumerate(DATASETS):
            first = figures.WORKBOOK_FIRST_ROW + block * len(DETECTORS)
            cells[f"{dataset_column}{first}"] = names[dataset]
            for k, detector in enumerate(DETECTORS):
                row = first + k
                cells[f"{detector_column}{row}"] = detector_names[detector]
                for column, value in zip(columns, (*privileged, *unprivileged), strict=True):
                    cells[f"{column}{row}"] = value
        sheets[sheet] = cells
    write_workbook(path, sheets)


def figure_row(figure: str, attribute: str, dataset: str, detector: str, counts: GroupCounts) -> TableRow:
    """One row of Fig. 2 or 3."""
    return TableRow(figure, attribute, dataset, detector, group_result(counts), ())


def all_figure_rows(counts: GroupCounts) -> list[TableRow]:
    """Every (attribute, dataset, detector) of Figs. 2-3 with the same counts."""
    return [
        figure_row(figure, attribute, dataset, detector, counts)
        for attribute, figure in (("gender", "fig2"), ("age", "fig3"))
        for dataset in DATASETS
        for detector in DETECTORS
    ]


def test_read_sheet_resolves_shared_strings_and_numbers(tmp_path: Path) -> None:
    """A string cell comes back as its text, a number as written; a missing sheet is named in the error."""
    path = tmp_path / "book.xlsx"
    write_workbook(path, {"Gender-Graph": {"C3": "YOLOX", "G3": 2357}})
    assert read_sheet(path, "Gender-Graph") == {"C3": "YOLOX", "G3": "2357"}
    with pytest.raises(WorkbookError, match="Age-Graph"):
        read_sheet(path, "Age-Graph")
    (tmp_path / "broken.xlsx").write_text("not a zip")
    with pytest.raises(WorkbookError, match="broken.xlsx"):
        read_sheet(tmp_path / "broken.xlsx", "Gender-Graph")


def test_read_workbook_follows_the_authors_layout(tmp_path: Path) -> None:
    """Both sheets, four dataset blocks of eight detectors; an unknown detector name is a layout error."""
    path = tmp_path / "RQ1-overall.xlsx"
    rq1_workbook(path, (100, 90), (50, 40))
    rows = figures.read_workbook(path)
    assert len(rows) == 2 * len(DATASETS) * len(DETECTORS)
    assert rows[0] == figures.WorkbookRow("gender", "citypersons", "yolox", (100, 50), (90, 40))
    assert {(r.attribute, r.dataset) for r in rows} == {(a, d) for a in ("gender", "age") for d in DATASETS}
    write_workbook(path, {"Gender-Graph": {"E3": "Citypersons", "C3": "NotADetector"}, "Age-Graph": {}})
    with pytest.raises(ValueError, match="unexpected layout"):
        figures.read_workbook(path)


def test_compare_counts_matches_equal_counts_and_flags_a_difference() -> None:
    """Each group's pedestrians and detected pedestrians are compared exactly."""
    workbook = [figures.WorkbookRow("age", "bdd100k", "csp", (100, 50), (90, 40))]
    rows = [figure_row("fig3", "age", "bdd100k", "csp", GroupCounts((90.0, 39.0), (10.0, 11.0)))]
    lines = figures.compare_counts(workbook, rows)
    assert [(line["check"], line["expected"], line["ours"], line["matches"]) for line in lines] == [
        ("age bdd100k csp privileged pedestrians", "100", "100", "1"),
        ("age bdd100k csp privileged detected", "90", "90", "1"),
        ("age bdd100k csp unprivileged pedestrians", "50", "50", "1"),
        ("age bdd100k csp unprivileged detected", "40", "39", "0"),
    ]


def test_significant_detectors_counts_only_the_direction_asked_for() -> None:
    """A significant gap favouring the unprivileged group counts in either direction only."""
    against = GroupCounts((95.0, 60.0), (5.0, 40.0))  # unprivileged missed far more: EOD < 0, p < 0.05
    favouring = GroupCounts((60.0, 95.0), (40.0, 5.0))  # the reverse
    rows = [
        figure_row("fig2", "gender", "eurocity_night", "yolox", against),
        figure_row("fig2", "gender", "eurocity_night", "csp", favouring),
        figure_row("fig2", "gender", "citypersons", "csp", against),
    ]
    assert figures.significant_detectors(rows, "fig2", "eurocity_night", unprivileged_only=True) == 1
    assert figures.significant_detectors(rows, "fig2", "eurocity_night", unprivileged_only=False) == 2
    assert figures.significant_detectors(rows, "fig2", "all", unprivileged_only=True) == 2


def test_group_sizes_split_by_age_and_by_every_detector(tmp_path: Path) -> None:
    """An adult every detector finds is "detected"; a child none finds is "undetected"; a split one is neither."""
    gt = tmp_path / "RQ1_overall" / "GT"
    for dataset in DATASETS:
        (gt / dataset / "age").mkdir(parents=True)
        (gt / dataset / "age" / "img.txt").write_text("0 0 0 10 30\n0 100 0 120 40\n1 300 0 305 20\n")
        for k, detector in enumerate(DETECTORS):
            folder = tmp_path / "DT" / dataset / detector
            folder.mkdir(parents=True)
            second = "0.9 100 0 120 40\n" if k == 0 else ""  # only the first detector finds the second adult
            (folder / "img.txt").write_text(f"0.9 0 0 10 30\n{second}")
    sizes = group_sizes(tmp_path, lambda dataset, detector: read_runs([[tmp_path / "DT" / dataset / detector]]))
    assert sizes[("adult", "bdd100k")] == [(10.0, 30.0), (20.0, 40.0)]
    assert sizes[("child", "bdd100k")] == [(5.0, 20.0)]
    assert sizes[("detected", "bdd100k")] == [(10.0, 30.0)]
    assert sizes[("undetected", "bdd100k")] == [(5.0, 20.0)]
    lines = size_lines(sizes)
    # every group is under MIN_CELL boxes, so each dimension is one cell, its count written as a range
    assert [(line["group"], line["dimension"], line["pedestrians"]) for line in lines][:2] == [
        ("adult", "width", "1 to 9"),
        ("adult", "height", "1 to 9"),
    ]


def test_read_box_sizes_takes_columns_by_name(tmp_path: Path) -> None:
    """Columns are read by the names given; a missing column or a non-number is an error naming the file."""
    path = tmp_path / "detected_bdd100k.csv"
    path.write_text("Category,Height,Width\n0,12,34\n1,5,6\n")
    assert read_box_sizes(path, "Height", "Width") == [(12.0, 34.0), (5.0, 6.0)]
    with pytest.raises(AuthorsFileError, match="no column"):
        read_box_sizes(path, "width", "height")
    path.write_text("Category,Height,Width\n0,12,wide\n")
    with pytest.raises(AuthorsFileError, match="detected_bdd100k.csv"):
        read_box_sizes(path, "Height", "Width")


def test_rate_lines_allow_the_layer3_allowance() -> None:
    """A rate within the allowance passes, one beyond it fails; EOD is the privileged MR minus the unprivileged."""
    workbook = [figures.WorkbookRow("gender", "citypersons", "yolox", (100, 100), (90, 80))]
    ours = [figure_row("fig2", "gender", "citypersons", "yolox", GroupCounts((89.0, 80.0), (11.0, 20.0)))]
    # 0.6 pedestrians per group: 0.6 % for an MR of 100 pedestrians, 1.2 % for an EOD of two such groups
    lines = {
        line["metric"]: line for line in figures.rate_lines(workbook, ours, lambda totals: sum(0.6 / n for n in totals))
    }
    assert lines["mr_privileged"]["expected"] == "10.00"
    assert lines["mr_privileged"]["passes"] == "0"  # 11 % against 10 %: 1 % apart
    assert lines["mr_unprivileged"]["passes"] == "1"
    assert lines["eod"]["expected"] == "-10.00"
    assert lines["eod"]["passes"] == "1"  # -9 % against -10 %: 1 % apart


def test_merged_edges_hold_at_least_min_cell_values_each() -> None:
    """Steps merge from the smallest up until a range holds MIN_CELL values; a short top joins the last range."""
    many = [10.0] * MIN_CELL + [60.0] * (MIN_CELL - 1) + [120.0] * 2 + [460.0]
    assert merged_edges(many) == [(0, 50), (50, 500)]
    assert merged_edges([10.0, 70.0]) == [(0, 100)]
    assert merged_edges([]) == []
    assert larger_than([(201.0, 10.0), (200.0, 400.0)], (200.0, 400.0)) == 1


def test_disclosed_writes_small_counts_as_a_range() -> None:
    """0 and MIN_CELL or more are exact; anything between is the range below MIN_CELL."""
    assert [disclosed(n) for n in (0, 1, MIN_CELL - 1, MIN_CELL)] == ["0", "1 to 9", "1 to 9", "10"]


def test_compare_box_sizes_counts_the_authors_boxes_in_our_cells(tmp_path: Path) -> None:
    """Their boxes are counted in our cells and matched exactly; a small count is written only as a range."""
    sizes: dict[tuple[str, str], list[tuple[float, float]]] = {
        (g, d): [] for g in ("adult", "child", "detected", "undetected") for d in DATASETS
    }
    sizes[("adult", "bdd100k")] = [(10.0, 30.0)] * 12
    sizes[("child", "bdd100k")] = [(10.0, 30.0)] * 3
    (tmp_path / "adult_labels.csv").write_text("height,width\n" + "30,10\n" * 12)
    (tmp_path / "child_labels.csv").write_text("height,width\n" + "30,10\n" * 2)
    for group in ("detected", "undetected"):
        (tmp_path / f"{group}.csv").write_text("Category,Width,Height\n")
        for dataset in DATASETS:
            (tmp_path / f"{group}_{dataset}.csv").write_text("Category,Height,Width\n")
    lines = {line["check"]: line for line in figures.compare_box_sizes(sizes, tmp_path)}
    adult = lines["adult boxes 0-50 px in width"]
    assert (adult["expected"], adult["ours"], adult["matches"]) == ("12", "12", "1")
    child = lines["child boxes 0-50 px in height"]
    assert (child["expected"], child["ours"], child["matches"]) == ("1 to 9", "1 to 9", "0")
    assert lines["undetected pedestrians, eurocity_night"]["matches"] == "1"


def test_compare_small_boxes_writes_counts_as_disclosed(tmp_path: Path) -> None:
    """Boxes above the paper's bound, theirs against ours: matched exactly, written as `disclosed` allows."""
    sizes: dict[tuple[str, str], list[tuple[float, float]]] = {
        (g, d): [] for g in ("adult", "child", "detected", "undetected") for d in DATASETS
    }
    sizes[("child", "bdd100k")] = [(201.0, 10.0), (10.0, 10.0)]
    (tmp_path / "child_labels.csv").write_text("height,width\n10,201\n401,10\n")
    (tmp_path / "undetected.csv").write_text("Category,Width,Height\n")
    lines = {line["check"]: line for line in figures.compare_small_boxes(sizes, tmp_path)}
    child = lines["child boxes wider than 200 px or higher than 400 px"]
    assert (child["expected"], child["ours"], child["matches"]) == ("1 to 9", "1 to 9", "0")
    undetected = lines["undetected boxes wider than 200 px or higher than 400 px"]
    assert (undetected["expected"], undetected["matches"]) == ("0", "1")


def test_whole_refuses_a_fractional_workbook_count() -> None:
    """A workbook count must be whole: an averaged count is an error, not truncated."""
    assert figures.whole("2357") == 2357
    with pytest.raises(ValueError, match="2356.5"):
        figures.whole("2356.5")


def test_statement_lines_judge_only_when_asked_and_failed_skips_the_unjudged() -> None:
    """An unjudged statement keeps its values with an empty verdict, and never fails layer 3."""
    checks = [figures.check("fig2", "a statement", "7", "6")]
    judged = figures.statement_lines(checks, judged=True)
    unjudged = figures.statement_lines(checks, judged=False)
    assert (judged[0]["passes"], unjudged[0]["passes"]) == ("0", "")
    assert (unjudged[0]["expected"], unjudged[0]["ours"]) == ("7", "6")
    assert layer3.failed(unjudged) == []
    assert layer3.failed(judged) == judged
