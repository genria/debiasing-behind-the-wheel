"""Read the cells of one sheet of an Excel workbook: the boundary module for the authors' result workbooks.

An `.xlsx` file is a zip archive of XML parts. This reads the workbook's sheet list, the shared strings and one
sheet's cells with the standard library, so no spreadsheet package is a dependency. Values come back as text, as the
workbook stores them: a number in its shortest round-trip form, a string from the shared strings, a formula's cached
result. Formulas themselves are not evaluated.
"""

import zipfile
from pathlib import Path
from xml.etree import ElementTree

MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RELATIONSHIP = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
PACKAGE_RELATIONSHIP = "{http://schemas.openxmlformats.org/package/2006/relationships}Relationship"


class WorkbookError(Exception):
    """A workbook cannot be read, or has no sheet of the name asked for."""


def _xml(archive: zipfile.ZipFile, part: str) -> ElementTree.Element:
    """Parse one XML part of the archive."""
    return ElementTree.fromstring(archive.read(part))


def _shared_strings(archive: zipfile.ZipFile) -> list[str]:
    """The workbook's shared strings, each the concatenation of its text runs."""
    if "xl/sharedStrings.xml" not in archive.namelist():
        return []
    root = _xml(archive, "xl/sharedStrings.xml")
    return ["".join(text.text or "" for text in item.iter(f"{MAIN}t")) for item in root.iter(f"{MAIN}si")]


def _sheet_part(archive: zipfile.ZipFile, sheet: str) -> str:
    """The archive path of the named sheet's XML.

    Raises:
        WorkbookError: The workbook has no sheet of that name.
    """
    ids = {s.get("name"): s.get(RELATIONSHIP) for s in _xml(archive, "xl/workbook.xml").iter(f"{MAIN}sheet")}
    if sheet not in ids:
        raise WorkbookError(f"No sheet {sheet!r}; the workbook has {sorted(str(name) for name in ids)}")
    targets = {
        r.get("Id"): r.get("Target", "") for r in _xml(archive, "xl/_rels/workbook.xml.rels").iter(PACKAGE_RELATIONSHIP)
    }
    target = targets[ids[sheet]]
    return target.lstrip("/") if target.startswith("/") else f"xl/{target}"


def read_sheet(path: Path, sheet: str) -> dict[str, str]:
    """Every cell of one sheet that holds a value, keyed by its reference (`"C3"`).

    Raises:
        WorkbookError: The file is not a readable workbook, or has no such sheet.
    """
    try:
        with zipfile.ZipFile(path) as archive:
            strings = _shared_strings(archive)
            root = _xml(archive, _sheet_part(archive, sheet))
    except (OSError, KeyError, zipfile.BadZipFile, ElementTree.ParseError) as e:
        raise WorkbookError(f"Cannot read sheet {sheet!r} of {path.name}: {e}") from e
    cells: dict[str, str] = {}
    for cell in root.iter(f"{MAIN}c"):
        value = cell.find(f"{MAIN}v")
        if value is None or value.text is None:
            continue
        reference = cell.get("r", "")
        cells[reference] = strings[int(value.text)] if cell.get("t") == "s" else value.text
    return cells
