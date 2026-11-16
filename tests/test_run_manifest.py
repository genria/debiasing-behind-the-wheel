"""The run manifest: what each run records, and the refusal to run without the image ID."""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from dbtw import run_manifest
from dbtw.data import fetch
from dbtw.data.manifest import COLUMNS
from dbtw.run_manifest import IMAGE_ID_VARIABLE, RunManifestError, data_manifest_hashes, finish_run, start_run


def write_data_manifest(path: Path) -> Path:
    """A data manifest with two rows read by different targets."""
    path.write_text(
        ",".join(COLUMNS)
        + "\n"
        + "labels.zip,gdrive:A,terms,aaa,bbb,make evaluate; make parity\n"
        + "models.zip,gdrive:B,terms,ccc,ddd,make convert\n"
    )
    return path


def test_a_run_refuses_to_start_without_the_image_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without DBTW_IMAGE_ID the run cannot record its image, so it does not start."""
    monkeypatch.delenv(IMAGE_ID_VARIABLE, raising=False)
    with pytest.raises(RunManifestError, match="make container"):
        start_run("make data", [], None)


def test_make_data_exits_with_an_error_and_records_nothing_without_the_image_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The entry point refuses before it fetches anything, and leaves no manifest entry."""
    monkeypatch.delenv(IMAGE_ID_VARIABLE, raising=False)
    manifest = write_data_manifest(tmp_path / "data_manifest.csv")
    recorded = tmp_path / "run_manifest.json"
    calls: list[str] = []
    monkeypatch.setattr(fetch, "download_file", lambda url, destination: calls.append(url))  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]  # a stand-in
    args = ["--manifest", str(manifest), "--data-dir", str(tmp_path), "--run-manifest", str(recorded)]
    assert fetch.main(args) == 1
    assert calls == [] and not recorded.exists()


def test_each_finished_run_appends_one_entry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two runs give two entries, with the image, the seed, the command, the exit status and the derived hashes."""
    monkeypatch.setenv(IMAGE_ID_VARIABLE, "image-123")
    recorded = tmp_path / "results" / "run_manifest.json"
    checkpoint = tmp_path / "yolox.pt"
    checkpoint.write_bytes(b"weights")
    folder = tmp_path / "detections"
    folder.mkdir()
    (folder / "a.txt").write_text("0.9 0 0 10 20\n")
    run = start_run("make detect", ["python -m dbtw.detection"], 7, recorded)
    derived = {"converted/yolox.pt": checkpoint, "detections/yolox": folder, "detections/csp": tmp_path / "absent"}
    finish_run(run, 0, {"labels.zip": {"sha256": "aaa", "tree_sha256": "bbb"}}, derived, recorded)
    finish_run(run, 1, {}, {}, recorded)

    entries = json.loads(recorded.read_text())
    assert len(entries) == 2
    first = entries[0]
    assert first["stage"] == "make detect" and first["command"] == ["python -m dbtw.detection"]
    assert first["seed"] == 7 and first["image_id"] == "image-123" and first["exit_status"] == 0
    assert first["data_manifest"] == {"labels.zip": {"sha256": "aaa", "tree_sha256": "bbb"}}
    tree_line = f"a.txt  {hashlib.sha256(b'0.9 0 0 10 20\n').hexdigest()}\n"
    assert first["derived_files"] == {
        "converted/yolox.pt": hashlib.sha256(b"weights").hexdigest(),
        "detections/csp": "missing",
        "detections/yolox": hashlib.sha256(tree_line.encode()).hexdigest(),
    }
    assert entries[1]["exit_status"] == 1


def test_data_manifest_hashes_keep_the_rows_the_target_reads(tmp_path: Path) -> None:
    """A row counts for each target its used_by column names; make data reads every row."""
    manifest = write_data_manifest(tmp_path / "data_manifest.csv")
    assert list(data_manifest_hashes("make parity", manifest)) == ["labels.zip"]
    assert data_manifest_hashes("make convert", manifest) == {"models.zip": {"sha256": "ccc", "tree_sha256": "ddd"}}
    assert list(data_manifest_hashes("make data", manifest)) == ["labels.zip", "models.zip"]
    assert data_manifest_hashes("make detect", manifest) == {}


def git(repo: Path, *args: str) -> None:
    """Run git in a scratch repository."""
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True)


def test_the_tree_is_clean_apart_from_the_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Changes under results/ (the manifest, regenerated tables) leave the tree clean; any other change does not."""
    git(tmp_path, "init", "--quiet")
    (tmp_path / "code.py").write_text("x = 1\n")
    git(tmp_path, "add", "code.py")
    git(tmp_path, "commit", "--quiet", "-m", "start")
    monkeypatch.chdir(tmp_path)
    recorded = Path("results/run_manifest.json")
    (tmp_path / "results" / "tables").mkdir(parents=True)
    recorded.write_text("[]\n")
    (tmp_path / "results" / "tables" / "table7.csv").write_text("table\n")
    commit, clean = run_manifest.git_state(recorded)
    assert len(commit) == 40 and clean
    (tmp_path / "code.py").write_text("x = 2\n")
    assert run_manifest.git_state(recorded) == (commit, False)
