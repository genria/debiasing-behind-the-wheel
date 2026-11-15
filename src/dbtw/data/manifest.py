"""Read `data_manifest.csv` and compute the hashes it records.

The manifest is the single list of external inputs. Each row names a file under `DATA_DIR`, where it comes from, the
terms it carries, its expected hashes and the `make` target that reads it.
"""

import csv
import hashlib
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

COLUMNS = ("name", "source", "licence", "sha256", "tree_sha256", "used_by")
CHUNK_BYTES = 1 << 20


class ManifestError(Exception):
    """The manifest file is malformed."""


@dataclass(frozen=True)
class ManifestRow:
    """One external input.

    `source` is `gdrive:<file id>` for a file on the authors' Drive, an `https://` URL for a file published elsewhere,
    or `git:<url>@<commit>` for a repository at a pinned commit. `sha256` is the expected hash of a downloaded file; a
    repository has none. `tree_sha256` is the expected hash of an archive's contents or a repository's checked-out
    files (see `tree_sha256`); a single file that is not an archive has none.
    """

    name: str
    source: str
    licence: str
    sha256: str
    tree_sha256: str
    used_by: str

    @property
    def is_archive(self) -> bool:
        """Whether the row is a zip archive that `make data` extracts."""
        return self.name.endswith(".zip")

    @property
    def extracted_name(self) -> str:
        """The directory under `DATA_DIR` that holds the row's contents."""
        return self.name.removesuffix(".zip")


def read_manifest(path: Path) -> list[ManifestRow]:
    """Read every row of the manifest, in file order.

    Raises:
        ManifestError: The header is not `COLUMNS`, or a row has the wrong number of fields or no name or source.
    """
    with path.open(newline="") as f:
        reader = csv.reader(f)
        header = tuple(next(reader, ()))
        if header != COLUMNS:
            raise ManifestError(f"{path.name}: header is {header}, expected {COLUMNS}")
        rows: list[ManifestRow] = []
        for line_number, fields in enumerate(reader, start=2):
            if len(fields) != len(COLUMNS):
                raise ManifestError(f"{path.name}:{line_number}: {len(fields)} fields, expected {len(COLUMNS)}")
            row = ManifestRow(*(field.strip() for field in fields))
            if not row.name or not row.source:
                raise ManifestError(f"{path.name}:{line_number}: a row needs a name and a source")
            rows.append(row)
    return rows


def sha256_file(path: Path) -> str:
    """Return the SHA-256 of a file, as lowercase hex."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def tree_sha256(root: Path, exclude: frozenset[str] = frozenset()) -> str:
    """Return the hash of a directory's contents.

    It is the SHA-256 of one `path  sha256` line per file, sorted by path, where the path is relative to `root` with
    `/` separators. Directories themselves, and top-level entries named in `exclude`, do not count.
    """
    lines: list[str] = []
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if relative.parts[0] in exclude or not path.is_file():
            continue
        lines.append(f"{relative.as_posix()}  {sha256_file(path)}\n")
    return hashlib.sha256("".join(sorted(lines)).encode()).hexdigest()


def extract_zip(archive: Path, destination: Path) -> None:
    """Extract an archive into `destination`, which must not exist yet.

    The archive is extracted next to `destination` first and renamed at the end, so an existing `destination` always
    holds a complete extraction.

    Raises:
        ValueError: A member's path would land outside `destination`.
    """
    partial = destination.with_name(destination.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)  # left by an interrupted extraction
    with zipfile.ZipFile(archive) as zf:
        for member in zf.namelist():
            parts = PurePosixPath(member).parts
            if member.startswith("/") or ".." in parts:
                raise ValueError(f"{archive.name}: member {member!r} would extract outside {destination.name}")
        zf.extractall(partial)
    partial.rename(destination)
