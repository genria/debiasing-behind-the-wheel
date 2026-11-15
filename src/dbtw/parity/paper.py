"""The paper's Tables 7-11 as printed, and the rounding that compares our numbers with them.

`paper_tables.csv` holds one row per printed cell: table, attribute, scenario, detector, metric, the value in percent
as printed (two decimals, sign included) and whether the cell is shaded, which the paper uses to mark a
statistically significant difference. Source: Li et al., TOSEM 34(3), Article 82, 2025 (CC BY 4.0), Tables 7-11.
Two cells are printed irregularly and are stored as their numbers: Table 11's Faster R-CNN and Cascade R-CNN adult
MRs ("5.20 %", with a space) and PRNet's EOD at 20 % ("-19.17", without "%").
"""

import csv
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

PAPER_TABLES = Path(__file__).with_name("paper_tables.csv")
METRICS = ("mr_privileged", "mr_unprivileged", "eod")


@dataclass(frozen=True)
class PaperCell:
    """One printed cell of the paper's Tables 7-11."""

    table: str
    attribute: str
    scenario: str
    detector: str
    metric: str
    percent: str
    shaded: bool


def read_paper_tables(path: Path = PAPER_TABLES) -> list[PaperCell]:
    """Read every printed cell, in file order.

    Raises:
        ValueError: A row has an unknown metric, a value that is not a number with two decimals, or a bad flag.
    """
    cells: list[PaperCell] = []
    with path.open(newline="") as f:
        for number, row in enumerate(csv.DictReader(f), start=2):
            percent = row["percent"]
            if row["metric"] not in METRICS or row["shaded"] not in ("0", "1"):
                raise ValueError(f"{path.name}:{number}: unknown metric or shading flag")
            if Decimal(percent).as_tuple().exponent != -2:
                raise ValueError(f"{path.name}:{number}: {percent!r} does not have two decimals")
            cells.append(
                PaperCell(
                    row["table"],
                    row["attribute"],
                    row["scenario"],
                    row["detector"],
                    row["metric"],
                    percent,
                    row["shaded"] == "1",
                )
            )
    return cells


def as_printed_percent(fraction: float) -> str:
    """Format a fraction as the paper prints it: percent, two decimals, halves rounded away from zero.

    The value is first taken to 15 significant digits, as a spreadsheet does before formatting, so that a binary
    value just below an exact half (0.12345 * 100 = 12.344999...) rounds as the decimal it stands for.
    """
    value = Decimal(f"{fraction * 100:.15g}").quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return "0.00" if value == 0 else str(value)
