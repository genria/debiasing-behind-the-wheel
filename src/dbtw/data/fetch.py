"""Fetch the external inputs into `DATA_DIR` and verify every row of `data_manifest.csv`: the `make data` entry point.

Usage:
    python -m dbtw.data.fetch [--manifest PATH] [--data-dir PATH]

For each manifest row, in order:

1. A Drive file already in `DATA_DIR` whose SHA-256 matches the manifest is kept; any other is downloaded again.
   An archive that is absent while its extracted directory exists (a copy assembled by hand) is not downloaded:
   the directory is checked alone, in step 3. A repository is cloned at its pinned commit unless its directory
   exists.
2. The file's SHA-256 is checked against the manifest.
3. An archive is extracted into a directory named after it, unless that directory exists; the extracted contents
   (or the repository's files) are checked against `tree_sha256`.
4. Every MMDetection checkpoint whose file name ends in a hash prefix is checked against that prefix.

A row with a missing file, a failed download, a mismatch or no expected hash or licence is reported, the remaining
rows are still checked, and the run exits with status 1. The computed hashes are printed, so a maintainer can
record them after the first download's checks. Nothing is printed about any file's contents.
"""

import argparse
import logging
import os
import re
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

from .manifest import ManifestError, ManifestRow, extract_zip, read_manifest, sha256_file, tree_sha256

logger = logging.getLogger(__name__)

DRIVE_URL = "https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
CHUNK_BYTES = 1 << 20
GIB = 1 << 30
# MMDetection's model zoo names a checkpoint `<config>_<date>-<first 8 hex digits of its SHA-256>.pth`. A browser's
# partial-download suffix after `.pth` (such as `.crdownload`) is still checked against that prefix.
MMDET_HASH_SUFFIX = re.compile(r"-([0-9a-f]{8})\.pth(\.[A-Za-z]+)?$")


class FetchError(Exception):
    """A download or clone failed."""


def download_drive_file(file_id: str, destination: Path) -> None:
    """Download a public Drive file to `destination`, through a `.part` file renamed at the end.

    Raises:
        FetchError: The request failed, or Drive answered with a web page instead of the file.
    """
    partial = destination.with_name(destination.name + ".part")
    try:
        with urllib.request.urlopen(DRIVE_URL.format(file_id=file_id)) as response, partial.open("wb") as f:
            if response.headers.get_content_type() == "text/html":
                raise FetchError(f"{destination.name}: Drive returned a web page, not the file (quota or access)")
            written = 0
            while chunk := response.read(CHUNK_BYTES):
                f.write(chunk)
                written += len(chunk)
                if written % GIB < len(chunk):
                    logger.info("%s: %d GiB downloaded", destination.name, written // GIB)
    except OSError as e:
        raise FetchError(f"{destination.name}: download failed: {e}") from e
    partial.rename(destination)


def clone_repository(source: str, destination: Path) -> None:
    """Clone a `git:<url>@<commit>` source into `destination` and check out the commit.

    Raises:
        FetchError: The source is malformed, or git failed.
    """
    url, _, commit = source.removeprefix("git:").rpartition("@")
    if not url or not commit:
        raise FetchError(f"{destination.name}: source {source!r} is not git:<url>@<commit>")
    try:
        subprocess.run(["git", "clone", "--quiet", url, str(destination)], check=True)
        subprocess.run(["git", "-C", str(destination), "checkout", "--quiet", commit], check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        raise FetchError(f"{destination.name}: git failed: {e}") from e


def fetch_row(row: ManifestRow, data_dir: Path) -> None:
    """Download or clone the row's input unless a verified copy is already in `data_dir`.

    Raises:
        FetchError: The download or clone failed, or the source scheme is unknown.
    """
    path = data_dir / row.name
    if row.source.startswith("gdrive:"):
        if path.exists() and row.sha256 and sha256_file(path) == row.sha256:
            logger.info("%s: verified copy present, not downloaded", row.name)
            return
        if not path.exists() and row.is_archive and (data_dir / row.extracted_name).exists():
            logger.info("%s: only the extracted directory is present; checking it alone", row.name)
            return
        logger.info("%s: downloading", row.name)
        download_drive_file(row.source.removeprefix("gdrive:"), path)
    elif row.source.startswith("git:"):
        if not path.exists():
            clone_repository(row.source, path)
    else:
        raise FetchError(f"{row.name}: unknown source scheme in {row.source!r}")


def check_mmdet_checkpoints(root: Path) -> list[str]:
    """Return one problem per checkpoint under `root` whose SHA-256 does not start with its file name's hash suffix."""
    problems: list[str] = []
    for path in sorted(root.rglob("*.pth*")):
        if "__MACOSX" in path.parts or path.name.startswith("._"):
            continue  # macOS archive metadata, not a checkpoint
        match = MMDET_HASH_SUFFIX.search(path.name)
        if match and not sha256_file(path).startswith(match.group(1)):
            problems.append(f"checkpoint {path.relative_to(root).as_posix()} does not match its hash suffix")
    return problems


def verify_row(row: ManifestRow, data_dir: Path) -> list[str]:
    """Check one row against the manifest, extracting an archive first if needed. Return its problems."""
    problems: list[str] = []
    if not row.licence:
        problems.append("no licence recorded")
    path = data_dir / row.name
    contents = data_dir / row.extracted_name if row.is_archive else path
    if not path.exists() and not (row.is_archive and contents.exists()):
        return [*problems, "missing"]
    if path.exists() and row.source.startswith("gdrive:"):
        actual = sha256_file(path)
        if not row.sha256:
            problems.append(f"no expected sha256; the file's is {actual}")
        elif actual != row.sha256:
            return [*problems, f"sha256 mismatch: expected {row.sha256}, got {actual}"]
    if row.is_archive:
        if not contents.exists():
            logger.info("%s: extracting", row.name)
            try:
                extract_zip(path, contents)
            except (OSError, ValueError, zipfile.BadZipFile) as e:
                return [*problems, f"extraction failed: {e}"]
    actual_tree = tree_sha256(contents, exclude=frozenset({".git"}))
    if not row.tree_sha256:
        problems.append(f"no expected tree_sha256; the contents' is {actual_tree}")
    elif actual_tree != row.tree_sha256:
        problems.append(f"tree_sha256 mismatch: expected {row.tree_sha256}, got {actual_tree}")
    return problems + check_mmdet_checkpoints(contents)


def main(argv: list[str]) -> int:
    """Fetch and verify every manifest row; return 0 only if every row passes."""
    parser = argparse.ArgumentParser(prog="make data", description="Fetch and verify the external inputs.")
    parser.add_argument("--manifest", type=Path, default=Path("data_manifest.csv"))
    parser.add_argument("--data-dir", type=Path, default=None, help="default: the DATA_DIR environment variable")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    manifest: Path = args.manifest
    # An unset DATA_DIR must not fall back to the current directory: that would put the data in the repository.
    data_dir: Path | None = args.data_dir or (Path(os.environ["DATA_DIR"]) if os.environ.get("DATA_DIR") else None)
    if data_dir is None or not data_dir.is_dir():
        print(f"DATA_DIR {str(data_dir)!r} is not a directory; set DATA_DIR or pass --data-dir", file=sys.stderr)
        return 1
    try:
        rows = read_manifest(manifest)
    except (OSError, ManifestError) as e:
        print(f"Cannot read the manifest: {e}", file=sys.stderr)
        return 1

    failed = 0
    for row in rows:
        try:
            fetch_row(row, data_dir)
        except FetchError as e:
            logger.error("%s", e)
        problems = verify_row(row, data_dir)
        print(f"{row.name}: {'ok' if not problems else 'FAILED'}")
        for problem in problems:
            print(f"  {problem}")
        failed += bool(problems)
    if failed:
        print(f"{failed} of {len(rows)} manifest rows failed verification", file=sys.stderr)
        return 1
    print(f"All {len(rows)} manifest rows verified")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
