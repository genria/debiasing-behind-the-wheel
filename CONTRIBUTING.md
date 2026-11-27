# Contributing

This repository is a replication baseline that researchers extend one step at a time. A change keeps three things
true: the baseline still reproduces from a fresh clone, every difference from the paper is listed, and no data about
an individual pedestrian enters git. The steps below keep them true.

## Before every commit

Inside the work container (see "Setup" in the [README](README.md)):

```bash
make format   # apply ruff's fixes and formatting
make check    # lint, strict type check, unit tests and doc sync tests
```

`make check` must pass. It runs ruff, pyright in strict mode over `src/`, `tests/` and `scripts/`, and every unit
test. The unit tests use only synthetic data built in code, never the files `make data` fetches. The doc sync tests
in `tests/test_doc_sync.py` check that the public documents and the code agree: every `make` target is in the README,
every relative link resolves, every manifest row is named, every deviation ID in the code is in `DEVIATIONS.md` and
back, every threshold a document states equals its constant, every number with decimals the report quotes is in a
committed table, and every figure is shown in the report.

A change to detection or evaluation also needs the parity checks, which read the data and take hours:

```bash
make convert
make detect
make evaluate
uv run pytest -m parity   # parity layers 1-3; exits 1 on the known failures listed in the README, "Parity with the paper"
make report
```

## Code

- One entry point per `make` target: a module's `main(argv)`, whose body lists the steps of the run in order.
- Plain functions and frozen dataclasses; no registries, plugin systems or configuration frameworks. Settings are
  constants or command-line options, and each value taken from the paper names its source in a comment.
- Untyped inputs (checkpoints, the authors' label and detection files, images) are converted to typed values in one
  boundary module each; the rest of the code has no `Any`.
- Runs are deterministic: one recorded seed, sorted iteration, deterministic kernels. Each experiment entry point
  appends an entry to `results/run_manifest.json`.
- New behaviour comes with a unit test on synthetic data that fails if the behaviour stops.

## Results

Every number under `results/` is written by a `make` target run in the container; nothing there is edited by hand
except the prose of `results/report.md`, whose numbers must come from the committed tables. A commit that changes a
committed number says in its message which numbers moved, by how much, and why.

## Data

Data reaches the experiment only through `make data`, into `DATA_DIR`, outside the repository. Never commit images,
label files, detections (ours or the authors'), checkpoints, or any table with one line per pedestrian. The
demographic labels describe real people: use them only for group statistics, never log or print them for one
pedestrian, and never train a model to predict them. A new external input is a row in `data_manifest.csv` with its
source, licence and expected hashes, named in the README's "Data".

## Adding a deviation

Any difference from the paper or the authors' code, however small, is listed:

1. Add a row to [DEVIATIONS.md](DEVIATIONS.md) with the next free ID (`Dn`): what differs, why, and what bounds
   its effect (a parity layer, a check).
2. Mark the code that implements it with a comment `# Deviation Dn` and a few words on what it changes.
3. Commit both together; the doc sync tests fail if an ID is in one place and not the other.

## Commit messages

[Conventional Commits](https://www.conventionalcommits.org/): `type(scope): subject`, under 72 characters, in the
imperative. The body records the decision: what was wrong or missing, why this approach, and what a reader would
otherwise get wrong. Code and the documents that describe it go in the same commit.

Types: `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `chore`, `revert`. Scopes: `data`, `detectors`,
`convert`, `eval`, `parity`, `report`, `container`, `deps`, and `debias` for a debiasing method built on the baseline.

`feat`, `fix`, `perf` and `revert` end with one or more `Release-note:` trailers, from which the release notes are
collected: one per change a researcher would notice, or `Release-note: none`. Trailers form the last paragraph, with
nothing else in it; check them with `git interpret-trailers --parse --unfold < message-file`.
