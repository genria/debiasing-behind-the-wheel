"""Keep the public documents in step with the code and the committed results they describe.

Each check is an inventory test: it loops over every member and fails with the list of all misses.
"""

import csv
import re
from pathlib import Path

from dbtw.data.manifest import read_manifest
from dbtw.detection import DETECTION_FILE_THRESHOLD
from dbtw.evaluation.additional import CONFIDENCE
from dbtw.evaluation.box_sizes import BIN_PIXELS, MIN_CELL, PAPER_SMALL_BOX
from dbtw.evaluation.contrast import CONTRAST_LEVELS
from dbtw.evaluation.matching import IOU_THRESHOLD, SCORE_THRESHOLD
from dbtw.evaluation.metrics import SIGNIFICANCE_LEVEL
from dbtw.evaluation.sensitivity import DRAWS
from dbtw.evaluation.tables import RUNS
from dbtw.parity.layer1 import PAPER_CONTRAST_COUNTS
from dbtw.parity.layer2 import BOX_IOU_TOLERANCE, MAX_DISAGREEING_SHARE, PAIR_IOU, SCORE_TOLERANCE
from dbtw.parity.layer3 import MAX_PEDESTRIAN_DIFFERENCE

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
MAKEFILE = ROOT / "Makefile"
REPORT = ROOT / "results" / "report.md"
PUBLIC_DOCS = [README, ROOT / "CONTRIBUTING.md", ROOT / "DEVIATIONS.md", REPORT]


def makefile_targets() -> set[str]:
    """Return the Makefile's documented targets: those preceded by a `# description` line."""
    lines = MAKEFILE.read_text().splitlines()
    targets: set[str] = set()
    for previous, line in zip(lines, lines[1:], strict=False):
        match = re.match(r"^([a-z][a-z-]*):", line)
        if match and previous.startswith("# "):
            targets.add(match.group(1))
    return targets


def readme_targets() -> set[str]:
    """Return every target the README names as `make <target>`."""
    return set(re.findall(r"\bmake ([a-z][a-z-]*)\b", README.read_text()))


def test_every_make_target_is_in_the_readme() -> None:
    """Every documented Makefile target is named in the README."""
    missing = sorted(makefile_targets() - readme_targets())
    assert not missing, f"Makefile targets missing from README.md: {missing}"


def test_every_make_target_in_the_readme_exists() -> None:
    """Every `make <target>` the README names is a documented Makefile target."""
    unknown = sorted(readme_targets() - makefile_targets())
    assert not unknown, f"README.md names make targets the Makefile does not have: {unknown}"


def test_every_relative_link_resolves() -> None:
    """Every relative link in the public documents points to an existing file."""
    broken: list[str] = []
    for doc in PUBLIC_DOCS:
        for target in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", doc.read_text()):
            if "://" not in target and not (doc.parent / target).exists():
                broken.append(f"{doc.name}: {target}")
    assert not broken, f"Broken relative links: {broken}"


# Words that describe the project's future. The public documents describe only what exists.
FUTURE_TENSE = re.compile(r"\b(will|later|soon|planned|upcoming|not yet|to be added|TODO)\b", re.IGNORECASE)


def test_public_documents_have_no_future_tense() -> None:
    """No public document describes something the project has not built yet."""
    hits: list[str] = []
    for doc in PUBLIC_DOCS:
        for number, line in enumerate(doc.read_text().splitlines(), start=1):
            match = FUTURE_TENSE.search(line)
            if match:
                hits.append(f"{doc.name}:{number}: {match.group(0)!r}")
    assert not hits, f"Future-tense phrases in the public documents: {hits}"


def test_every_manifest_row_is_named_in_the_readme() -> None:
    """Every external input in data_manifest.csv is named in the README, in backquotes."""
    readme = README.read_text()
    rows = read_manifest(ROOT / "data_manifest.csv")
    missing = [row.name for row in rows if f"`{row.name}`" not in readme]
    assert not missing, f"Manifest rows not named in README.md: {missing}"


def test_deviation_ids_in_the_code_and_in_deviations_md_agree() -> None:
    """Every `# Deviation Dn` comment has an entry in DEVIATIONS.md, and every entry is used in the code."""
    used: set[str] = set()
    for path in sorted([*ROOT.joinpath("src").rglob("*.py"), *ROOT.joinpath("scripts").rglob("*.py")]):
        used |= set(re.findall(r"# Deviation (D\d+)", path.read_text()))
    listed = set(re.findall(r"^\| (D\d+) \|", (ROOT / "DEVIATIONS.md").read_text(), re.MULTILINE))
    assert used == listed, f"In the code only: {sorted(used - listed)}; in DEVIATIONS.md only: {sorted(listed - used)}"


# Every phrase in the public documents that states a threshold, tolerance or count, and the constant it states.
STATED_LIMITS: list[tuple[str, float]] = [
    (r"IoU > (\d+(?:\.\d+)?)", IOU_THRESHOLD),
    (r"confidence ≥ (\d+(?:\.\d+)?)", SCORE_THRESHOLD),
    (r"p < (\d+(?:\.\d+)?)", SIGNIFICANCE_LEVEL),
    (r"the (three) levels", CONTRAST_LEVELS),
    (r"range of ([\d,]+) random draws", DRAWS),
    (r"adults ([\d,]+) times per proportion", DRAWS),
    (r"\((ten) stored runs per detector\)", RUNS),
    (r"three levels hold ([\d,]+),", PAPER_CONTRAST_COUNTS[1]),
    (r"three levels hold [\d,]+, ([\d,]+) and", PAPER_CONTRAST_COUNTS[2]),
    (r"three levels hold [\d,]+, [\d,]+ and ([\d,]+) images", PAPER_CONTRAST_COUNTS[3]),
    (r"when that\s+IoU is at least (\d+(?:\.\d+)?)", PAIR_IOU),
    (r"boxes' IoU is at least (\d+(?:\.\d+)?)", BOX_IOU_TOLERANCE),
    (r"confidences differ by at most (\d+(?:\.\d+)?)", SCORE_TOLERANCE),
    (r"passes when at most (\d+(?:\.\d+)?) %", MAX_DISAGREEING_SHARE * 100),
    (r"detections with a confidence above (\d+(?:\.\d+)?)", DETECTION_FILE_THRESHOLD),
    (r"by at most (\d+) pedestrians of that group", MAX_PEDESTRIAN_DIFFERENCE),
    (r"Wilson (\d+) % interval", CONFIDENCE * 100),
    (r"(\d+) px steps merged", BIN_PIXELS),
    (r"holds at least (\d+) boxes", MIN_CELL),
    (r"\b1 to (\d+)\b", MIN_CELL - 1),
    (r"(\d+) px high or \d+ px wide", PAPER_SMALL_BOX[1]),
    (r"\d+ px high or (\d+) px wide", PAPER_SMALL_BOX[0]),
]
WORDS = {"three": 3.0, "ten": 10.0}


def test_stated_limits_match_their_constants() -> None:
    """Each listed phrase appears in a public document, and every number it states equals its constant."""
    problems: list[str] = []
    text = {doc.name: doc.read_text() for doc in PUBLIC_DOCS}
    for pattern, constant in STATED_LIMITS:
        found = [(name, m) for name, body in text.items() for m in re.findall(pattern, body)]
        if not found:
            problems.append(f"{pattern!r} appears in no public document")
        for name, stated in found:
            value = WORDS.get(stated, None) or float(stated.replace(",", ""))
            if value != constant:
                problems.append(f"{name}: {pattern!r} states {stated}, the constant is {constant}")
    assert not problems, problems


# A number with decimals, not part of a longer token such as a version, a file name or a range's other end.
DECIMAL = re.compile(r"(?<![\w.])-?\d+\.\d+(?![\w])")


def committed_values() -> set[str]:
    """Every field of every committed table and parity CSV, and its magnitude; a range `low..high` counts as both ends.

    The magnitude lets the report quote a gap without its sign ("missed more often by 2.13 points").
    """
    values: set[str] = set()
    for path in sorted(
        [*ROOT.joinpath("results", "tables").glob("*.csv"), *ROOT.joinpath("results", "parity").glob("*.csv")]
    ):
        with path.open(newline="") as f:
            for row in csv.reader(f):
                for field in row:
                    ends = field.split("..")
                    values |= set(ends) | {end.removeprefix("-") for end in ends}
    return values


def test_every_number_in_the_report_is_in_a_committed_table() -> None:
    """Each number with decimals that the report quotes is a value in `results/tables/` or `results/parity/`."""
    values = committed_values()
    missing = sorted({number for number in DECIMAL.findall(REPORT.read_text()) if number not in values})
    assert not missing, f"Numbers in results/report.md found in no committed table: {missing}"


def test_every_figure_is_shown_in_the_report() -> None:
    """Each figure `make report` committed is shown in the report."""
    report = REPORT.read_text()
    missing = [
        path.name
        for path in sorted(ROOT.joinpath("results", "figures").glob("*.svg"))
        if f"](figures/{path.name})" not in report
    ]
    assert not missing, f"Figures not shown in results/report.md: {missing}"
