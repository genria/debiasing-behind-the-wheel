"""Tests for the data manifest and `make data` (`dbtw.data.fetch`), on synthetic files only."""

import hashlib
import zipfile
from pathlib import Path

import pytest

from dbtw.data import fetch
from dbtw.data.manifest import COLUMNS, ManifestError, read_manifest, sha256_file, tree_sha256

ARCHIVE_MEMBERS = {"a/one.txt": b"1 10 20 30 40\n", "b/two.txt": b"0 5 5 50 90\n"}


def make_archive(path: Path, members: dict[str, bytes] = ARCHIVE_MEMBERS) -> None:
    """Write a zip holding `members`."""
    with zipfile.ZipFile(path, "w") as zf:
        for name, content in members.items():
            zf.writestr(name, content)


def expected_tree(members: dict[str, bytes]) -> str:
    """Compute the tree hash of `members` by hand, as the manifest defines it."""
    lines = sorted(f"{name}  {hashlib.sha256(content).hexdigest()}\n" for name, content in members.items())
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def write_manifest(path: Path, rows: list[dict[str, str]]) -> Path:
    """Write a manifest with the real columns."""
    lines = [",".join(COLUMNS)] + [",".join(row.get(column, "") for column in COLUMNS) for row in rows]
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    """An empty DATA_DIR."""
    directory = tmp_path / "data"
    directory.mkdir()
    return directory


@pytest.fixture
def archive_row(data_dir: Path) -> dict[str, str]:
    """A verified Drive archive already in DATA_DIR, and its manifest row."""
    make_archive(data_dir / "labels.zip")
    return {
        "name": "labels.zip",
        "source": "gdrive:FILEID",
        "licence": "terms",
        "sha256": sha256_file(data_dir / "labels.zip"),
        "tree_sha256": expected_tree(ARCHIVE_MEMBERS),
        "used_by": "make evaluate",
    }


@pytest.fixture
def no_download(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record download calls instead of reaching the network; a call leaves no file."""
    calls: list[str] = []

    def record(file_id: str, destination: Path) -> None:
        calls.append(file_id)

    monkeypatch.setattr(fetch, "download_drive_file", record)
    return calls


def run(tmp_path: Path, data_dir: Path, rows: list[dict[str, str]]) -> int:
    """Run the entry point on a synthetic manifest."""
    manifest = write_manifest(tmp_path / "data_manifest.csv", rows)
    return fetch.main(["--manifest", str(manifest), "--data-dir", str(data_dir)])


def test_tree_sha256_is_the_hash_of_sorted_path_hash_lines(tmp_path: Path) -> None:
    """The tree hash follows the manifest's definition and ignores excluded top-level entries."""
    for name, content in ARCHIVE_MEMBERS.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(content)
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref")
    assert tree_sha256(tmp_path, exclude=frozenset({".git"})) == expected_tree(ARCHIVE_MEMBERS)


def test_verified_copy_passes_and_is_not_downloaded_again(
    tmp_path: Path, data_dir: Path, archive_row: dict[str, str], no_download: list[str]
) -> None:
    """A file already in DATA_DIR with its expected hash is kept, extracted and verified."""
    assert run(tmp_path, data_dir, [archive_row]) == 0
    assert no_download == []
    assert (data_dir / "labels" / "a" / "one.txt").exists()


def test_wrong_hash_stops_make_data(
    tmp_path: Path,
    data_dir: Path,
    archive_row: dict[str, str],
    no_download: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A file whose hash differs from the manifest is fetched again, and still failing it stops the run."""
    archive_row["sha256"] = "0" * 64
    assert run(tmp_path, data_dir, [archive_row]) == 1
    assert no_download == ["FILEID"]
    assert "sha256 mismatch" in capsys.readouterr().out


def test_wrong_tree_hash_stops_make_data(
    tmp_path: Path, data_dir: Path, archive_row: dict[str, str], no_download: list[str]
) -> None:
    """Extracted contents that differ from the manifest stop the run."""
    archive_row["tree_sha256"] = "0" * 64
    assert run(tmp_path, data_dir, [archive_row]) == 1


def test_missing_file_stops_make_data(
    tmp_path: Path,
    data_dir: Path,
    archive_row: dict[str, str],
    no_download: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A row whose file cannot be fetched stops the run, after the other rows are checked."""
    missing = archive_row | {"name": "models.zip", "source": "gdrive:OTHER"}
    assert run(tmp_path, data_dir, [missing, archive_row]) == 1
    out = capsys.readouterr().out
    assert "models.zip: FAILED\n  missing" in out
    assert "labels.zip: ok" in out


def test_extracted_directory_alone_is_checked_by_its_tree_hash(
    tmp_path: Path, data_dir: Path, archive_row: dict[str, str], no_download: list[str]
) -> None:
    """A copy assembled by hand, without the archive, passes on its tree hash alone and is not downloaded."""
    for name, content in ARCHIVE_MEMBERS.items():
        (data_dir / "labels" / name).parent.mkdir(parents=True, exist_ok=True)
        (data_dir / "labels" / name).write_bytes(content)
    (data_dir / "labels.zip").unlink()
    assert run(tmp_path, data_dir, [archive_row]) == 0
    assert no_download == []
    (data_dir / "labels" / "a" / "one.txt").write_bytes(b"changed")
    assert run(tmp_path, data_dir, [archive_row]) == 1


def test_missing_licence_stops_make_data(
    tmp_path: Path, data_dir: Path, archive_row: dict[str, str], no_download: list[str]
) -> None:
    """A row with no licence fails even when its file verifies."""
    archive_row["licence"] = ""
    assert run(tmp_path, data_dir, [archive_row]) == 1


def test_missing_expected_hash_stops_make_data_and_prints_the_actual_one(
    tmp_path: Path,
    data_dir: Path,
    archive_row: dict[str, str],
    no_download: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A row with no expected hash fails, and the output gives the hash a maintainer would check and record."""
    actual = archive_row["sha256"]
    archive_row["sha256"] = ""
    assert run(tmp_path, data_dir, [archive_row]) == 1
    assert f"no expected sha256; the file's is {actual}" in capsys.readouterr().out


def test_archive_member_outside_the_destination_is_refused(
    tmp_path: Path, data_dir: Path, archive_row: dict[str, str], no_download: list[str]
) -> None:
    """An archive member whose path escapes its directory stops the run, and nothing is extracted."""
    make_archive(data_dir / "labels.zip", {"../escape.txt": b"x"})
    archive_row["sha256"] = sha256_file(data_dir / "labels.zip")
    assert run(tmp_path, data_dir, [archive_row]) == 1
    assert not (data_dir / "escape.txt").exists()
    assert not (data_dir / "labels").exists()


def test_checkpoint_with_wrong_hash_suffix_fails(tmp_path: Path) -> None:
    """An MMDetection checkpoint must match the SHA-256 prefix in its file name, even with a partial-download suffix.

    Names without a hash suffix, and macOS archive metadata, are not checked.
    """
    content = b"weights"
    prefix = hashlib.sha256(content).hexdigest()[:8]
    (tmp_path / f"yolox_20211126-{prefix}.pth").write_bytes(content)
    (tmp_path / "retinanet_20200130-00000000.pth").write_bytes(content)
    (tmp_path / "csp.pth").write_bytes(content)
    (tmp_path / "faster_20210524-00000000.pth.crdownload").write_bytes(content)
    (tmp_path / "__MACOSX").mkdir()
    (tmp_path / "__MACOSX" / "._yolox_20211126-00000000.pth").write_bytes(b"metadata")
    assert fetch.check_mmdet_checkpoints(tmp_path) == [
        "checkpoint faster_20210524-00000000.pth.crdownload does not match its hash suffix",
        "checkpoint retinanet_20200130-00000000.pth does not match its hash suffix",
    ]


def test_manifest_with_wrong_header_is_refused(tmp_path: Path) -> None:
    """A manifest whose columns differ from the documented ones is an error."""
    path = tmp_path / "data_manifest.csv"
    path.write_text("name,source\nlabels.zip,gdrive:X\n")
    with pytest.raises(ManifestError, match="header"):
        read_manifest(path)


def test_missing_data_dir_exits_with_an_error(tmp_path: Path) -> None:
    """The entry point refuses to run without a data directory."""
    manifest = write_manifest(tmp_path / "data_manifest.csv", [])
    assert fetch.main(["--manifest", str(manifest), "--data-dir", str(tmp_path / "absent")]) == 1


def test_committed_manifest_rows_have_a_source_a_licence_and_a_hash() -> None:
    """Every row of the committed manifest names its source and licence and has an expected hash."""
    rows = read_manifest(Path(__file__).resolve().parent.parent / "data_manifest.csv")
    incomplete = [row.name for row in rows if not row.licence or not (row.sha256 or row.tree_sha256)]
    assert not incomplete, f"Manifest rows without a licence or an expected hash: {incomplete}"
