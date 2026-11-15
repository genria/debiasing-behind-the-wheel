"""Keep the README in step with the code it describes.

Each check is an inventory test: it loops over every member and fails with the list of all misses.
"""

import re
from pathlib import Path

from dbtw.data.manifest import read_manifest

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
MAKEFILE = ROOT / "Makefile"
PUBLIC_DOCS = sorted(path for path in [README, ROOT / "CONTRIBUTING.md", ROOT / "DEVIATIONS.md"] if path.exists())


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
