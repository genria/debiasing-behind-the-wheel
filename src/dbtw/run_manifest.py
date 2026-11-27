"""Record each experiment run in `results/run_manifest.json`: the one place that records the environment.

Every experiment entry point (`make data`, `make convert`, `make detect`, `make evaluate`, each parity layer) calls
`start_run` before it works and `finish_run` when it ends. `finish_run` appends one entry to the manifest, a JSON
list:

- `stage` and `command`: the entry point and its arguments
- `seed`: the seed the stage uses, or null when it draws no random numbers
- `git_commit` and `git_clean`: the commit the code ran from, and whether the working tree held no other change
  (files under `results/`, which the targets regenerate, do not count)
- `image_id`: the ID of the container image, which `make container` passes in as `DBTW_IMAGE_ID`; a run refuses to
  start without it
- `data_manifest`: for each `data_manifest.csv` row the stage reads (its `used_by` column), the expected hashes,
  which `make data` verifies. They are not computed again on every run: the extracted labels alone are 13 GB in
  three million files
- `derived_files`: the SHA-256 of each file the pipeline derived and the stage read or wrote (a converted checkpoint;
  a detection folder, by its tree hash as `data_manifest.csv` defines it)
- `exit_status` and `finished_utc`
"""

try:
    import fcntl
except ImportError:
    fcntl = None
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .data.manifest import read_manifest, sha256_file, tree_sha256

RUN_MANIFEST = Path("results/run_manifest.json")
DATA_MANIFEST = Path("data_manifest.csv")
IMAGE_ID_VARIABLE = "DBTW_IMAGE_ID"  # set by make container from `podman image inspect`


class RunManifestError(Exception):
    """A run cannot be recorded: no image ID, or no git state."""


@dataclass(frozen=True)
class Run:
    """What `start_run` records before a stage works."""

    stage: str
    command: list[str]
    seed: int | None
    git_commit: str
    git_clean: bool
    image_id: str


def image_id() -> str:
    """The container image's ID, from `DBTW_IMAGE_ID`.

    Raises:
        RunManifestError: The variable is unset, as in a container not created by `make container`.
    """
    value = os.environ.get(IMAGE_ID_VARIABLE, "")
    if not value:
        raise RunManifestError(
            f"{IMAGE_ID_VARIABLE} is not set, so the run cannot record its image; recreate the container on the host:"
            " podman rm -f dbtw && make container"
        )
    return value


def git_state(manifest: Path) -> tuple[str, bool]:
    """The current commit, and whether the working tree is clean apart from `manifest`'s folder, the results.

    Raises:
        RunManifestError: git fails, for example outside a repository.
    """
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True).stdout
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all"], capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        raise RunManifestError(f"Cannot read the git state: {e}") from e
    # Each porcelain line is "XY path", the path relative to the repository's top level. The results the targets
    # regenerate sit beside the manifest; a change there is output, not a change to the code that ran.
    results = manifest.resolve().parent
    changed = [
        line for line in status.splitlines() if not (Path(top.strip()) / line[3:]).resolve().is_relative_to(results)
    ]
    return commit.strip(), not changed


def start_run(stage: str, argv: list[str], seed: int | None, manifest: Path = RUN_MANIFEST) -> Run:
    """Capture the image and the code a stage runs from, before it works.

    Raises:
        RunManifestError: See `image_id` and `git_state`.
    """
    image = image_id()
    commit, clean = git_state(manifest)
    return Run(stage, argv, seed, commit, clean, image)


def data_manifest_hashes(target: str, data_manifest: Path = DATA_MANIFEST) -> dict[str, dict[str, str]]:
    """The expected hashes of each `data_manifest.csv` row whose `used_by` names `target`; every row for "make data"."""
    return {
        row.name: {"sha256": row.sha256, "tree_sha256": row.tree_sha256}
        for row in read_manifest(data_manifest)
        if target == "make data" or target in [use.strip() for use in row.used_by.split(";")]
    }


def file_hash(path: Path) -> str:
    """The SHA-256 of a file, or the tree hash of a directory."""
    return tree_sha256(path) if path.is_dir() else sha256_file(path)


def finish_run(
    run: Run,
    exit_status: int,
    data_manifest: dict[str, dict[str, str]],
    derived_files: dict[str, Path],
    manifest: Path = RUN_MANIFEST,
) -> None:
    """Append the run's entry to the manifest. A derived file that does not exist is recorded as missing.

    The manifest is locked while it is read and rewritten, so detectors run as separate processes do not lose entries.
    """
    entry: dict[str, object] = {
        "stage": run.stage,
        "command": run.command,
        "seed": run.seed,
        "git_commit": run.git_commit,
        "git_clean": run.git_clean,
        "image_id": run.image_id,
        "data_manifest": data_manifest,
        "derived_files": {
            name: file_hash(path) if path.exists() else "missing" for name, path in sorted(derived_files.items())
        },
        "exit_status": exit_status,
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("a+") as f:
        if fcntl is not None:
            fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        text = f.read()
        entries: list[object] = json.loads(text) if text.strip() else []
        entries.append(entry)
        f.seek(0)
        f.truncate()
        f.write(json.dumps(entries, indent=2) + "\n")


def refuse(error: RunManifestError) -> int:
    """Print why a run cannot start, and return the exit status for it."""
    print(f"Cannot record this run: {error}", file=sys.stderr)
    return 1
