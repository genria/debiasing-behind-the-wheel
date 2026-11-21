# Debiasing behind the Wheel

A replication baseline of *Bias behind the Wheel: Fairness Testing of Autonomous Driving Systems* (Xinyue Li,
Zhenpeng Chen, Jie M. Zhang, Federica Sarro, Ying Zhang and Xuanzhe Liu, *ACM TOSEM* 34(3), Article 82, 2025,
<https://doi.org/10.1145/3702989>). The paper measures miss-rate gaps across gender, age and skin tone for eight
pre-trained pedestrian detectors on four datasets. This repository reruns that study as a direct pipeline, so a
researcher can change one step and rerun it.

## Setup

Everything runs inside one podman container with the GPU attached: the experiment, the quality checks and every
uv command. Python, the dependencies and the tools are installed in the image, so nothing is installed or cached
on the host. On the host you only build the image and start the container.

### Requirements

- Linux, or Windows with WSL2. Development used WSL2 with an NVIDIA GPU of compute capability 12.0
- [podman](https://podman.io/) (rootless) and make
- An NVIDIA driver whose CUDA version is 13.2 or newer. The image uses PyTorch built for CUDA 13.2
- About 40 GB free for the data directory: the inputs, their extracted contents, the converted checkpoints and the
  detections of all eight detectors take 36 GB
- The [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/), with a
  current CDI spec. Check it with `nvidia-ctk cdi list`, which lists `nvidia.com/gpu=all`

On WSL2, also:

- `nvidia-smi` works in a WSL shell (the Windows driver provides it)
- systemd is enabled in WSL, so the toolkit's `nvidia-cdi-refresh` service regenerates `/var/run/cdi/nvidia.yaml`
  at boot. The spec names the Windows driver's folder, which changes with every driver update. A copy in
  `/etc/cdi/` goes stale until you regenerate it (`sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`) or
  remove it

The container gets the GPU through CDI, so the image holds no NVIDIA driver and no CUDA toolkit. PyTorch's wheels
bring their own CUDA runtime.

### Build the image and start the container

Clone this repository and work from its root. Choose a directory on the host for the data, outside this repository,
and set `HOST_DATA_DIR` to it, for example in `.envrc`:

```bash
export HOST_DATA_DIR=/path/to/data
```

Then, on the host:

```bash
make image       # build the image "dbtw" from the Dockerfile
make container   # create and start the container "dbtw"
make shell       # open a shell in it
```

`make image` installs Python, the locked dependencies (`uv.lock`), the development tools and the conversion scripts'
dependencies into `/opt` in the image, and keeps no package cache. The `Dockerfile` pins the base image and uv by
digest.

`make container` starts a long-running container with the GPU (`--device nvidia.com/gpu=all`), the image's ID in
`DBTW_IMAGE_ID` for the run manifest (see "Reproducing"), and two mounts:

| Host | Container | Environment variable | Holds |
|---|---|---|---|
| This repository | `/workspace/dbtw` | `PROJECT_DIR` | The project files; the working directory |
| `HOST_DATA_DIR` | `/workspace/data` | `DATA_DIR` | The data files: the downloaded inputs and everything derived from them |

Nothing under `DATA_DIR` enters git. Check the GPU:

```bash
podman exec dbtw python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_capability(0))"
```

It prints `True` and the GPU's compute capability.

After changing `pyproject.toml` or `uv.lock` (with `uv add` or `uv lock` inside the container), rebuild the image,
then remove and recreate the container (`podman rm -f dbtw`, then `make container`). Recreate it after every
`make image`: a container keeps running the image it was created from, and records that image's ID.

### Quality checks

Inside the container (`make shell`, or `podman exec dbtw make check` from the host):

```bash
make check   # lint, strict type check, tests
```

`make lint`, `make typecheck` and `make test` run the three parts of `make check`, `make format` applies ruff's
fixes and formatting, `make deps` resyncs the environment with `uv.lock`, and `make clean` removes tool caches.
These targets refuse to run on the host. `make help` lists every target, and runs anywhere. Before committing a
change, follow [CONTRIBUTING.md](CONTRIBUTING.md).

## Data

The experiment reads the authors' copies of their inputs, and one checkpoint from the MMDetection model zoo where
the authors' copy is incomplete. All are listed in `data_manifest.csv` with their sources, terms and expected SHA-256
hashes:

| Input | Holds | Used for |
|---|---|---|
| `labels.zip` | The demographic labels of the test pedestrians, the scenario partitions, and the authors' released detections (8 detectors × 10 runs) | Evaluation, and the parity checks against the authors |
| `overall.zip` | The 8,311 labelled test images from CityPersons, EuroCity Persons and BDD100K | Detection, and the contrast partition |
| `models.zip` | The eight original checkpoints (the authors' "Pedestrian Detection Models.zip") | Converting the weights to the ported detectors |
| `faster_rcnn_x101_64x4d_fpn_mstrain_3x_coco_20210524_124528-26c63de6.pth` | The Faster R-CNN checkpoint, from the MMDetection model zoo: the authors' copy in `models.zip` is a partial download of this file (deviation D5) | Converting the Faster R-CNN weights |
| `authors-repo` | The authors' repository at a pinned commit | Their published contrast values, the counts behind Figs. 2–3 (`results/RQ1/RQ1-overall.xlsx`) and the box sizes of Fig. 4 (`evaluation/scripts/fig3/`), compared with ours by the parity checks; their evaluation code, read by people |

The test images keep their datasets' terms: [Cityscapes](https://www.cityscapes-dataset.com/license/),
[EuroCity Persons](https://eurocity-dataset.tudelft.nl/) and [BDD100K](https://bdd-data.berkeley.edu/). Read and
accept each before you fetch the data. The authors' labels, detections and checkpoints come with no stated licence,
and nor do the MMDetection model zoo's checkpoints; MMDetection itself is released under Apache 2.0.

Inside the container:

```bash
make data
```

`make data` downloads each Drive file and the model-zoo checkpoint into `DATA_DIR`, unless a copy whose hash matches
the manifest is already there, and clones the authors' repository at its pinned commit. It extracts each archive into
a directory of the same name (`labels/`, `overall/`, `models/`) and checks:

- every file's SHA-256, and the hash of each archive's extracted contents (`tree_sha256`: the SHA-256 of the sorted
  `path  sha256` lines of its files)
- each MMDetection checkpoint against the SHA-256 prefix in its file name. The authors' Faster R-CNN checkpoint is a
  partial browser download (`.crdownload` after `.pth`) and fails this check; it passes only because it is a byte
  prefix of the model-zoo checkpoint, which verifies (D5)

It reports every row and exits with an error if any file is missing, any hash differs or any checkpoint fails its check.
Keep a backup of `DATA_DIR` once `labels.zip`
and `overall.zip` verify: the labels and released detections exist only on the authors' Drive, and `make data` reuses a
verified copy instead of downloading it.

The labels describe real people. Use them only for group statistics: never publish, log or commit them for an
individual pedestrian, and never train a model to predict them. No image, label, detection or checkpoint enters
git.

## Reproducing

Every step runs inside the container, one `make` target at a time.

1. `make data` fetches and verifies the inputs (see "Data").
2. `make convert` converts each detector's original checkpoint to a state dict for its port.
3. `make detect` runs the eight ported detectors on the test images and writes their detections.
4. `make evaluate` scores our detections with the paper's protocol and writes the metric tables to `results/tables/`.
5. `make parity` runs the parity checks against the paper and the authors' detections, and writes their tables to
   `results/parity/`. It exits with status 1 on the known failures listed under "Parity with the paper"; any other
   failing test is new.
6. `make report` draws the figures from the committed tables into `results/figures/`.

Each of these runs appends one entry to `results/run_manifest.json`: the stage and its command line, its seed, the git
commit and whether the working tree held changes outside `results/`, the container image's ID, the expected hashes of
the `data_manifest.csv` inputs it reads (which `make data` verifies), and the SHA-256 of each converted checkpoint or
detection folder it reads or writes. A run refuses to start in a container without `DBTW_IMAGE_ID`; recreate it with
`make container`.

### The detectors

The paper's eight detectors run as plain PyTorch modules, one per detector in `src/dbtw/detectors/`, with the original
weights ([DEVIATIONS.md](DEVIATIONS.md), D1). The original frameworks are not installed:

| Detector | Original framework | Port |
|---|---|---|
| YOLOX-X | MMDetection | `yolox.py` |
| RetinaNet, ResNeXt-101 FPN | MMDetection | `retinanet.py` |
| Faster R-CNN, ResNeXt-101 FPN | MMDetection | `faster_rcnn.py` |
| Cascade R-CNN, ResNeXt-101 FPN | MMDetection | `cascade_rcnn.py` |
| ALFNet, ResNet-50, 2 steps | Keras | `alfnet.py` |
| CSP, ResNet-50 | Pedestron | `csp.py` |
| MGAN, VGG-16 | Pedestron | `mgan.py` |
| PRNet, ResNet-50 | Keras | `prnet.py` |

Each module's docstring gives the architecture, the test settings it follows and where they come from, and every
operator it replaces. Modules and layers keep the original names, so the checkpoints load without renaming.

`make convert` runs `scripts/convert_<detector>.py` for each detector. Each reads its checkpoint from `DATA_DIR` (an
MMDetection or Pedestron PyTorch file with `torch.load(..., weights_only=True)`, or a Keras HDF5 weight file with
h5py) and writes `DATA_DIR/converted/<detector>.pt`.

`make detect` (`python -m dbtw.detection`) loads each converted state dict strictly, runs the detector on every test
image and writes the person detections with a confidence above 0.5 to `DATA_DIR/detections/<detector>/<dataset>/`,
one file per image that has any, in the authors' format: `confidence x1 y1 x2 y2`, with integer coordinates for the
MMDetection and Pedestron detectors and floats for ALFNet and PRNet, as in their files. Inference is deterministic;
RoIAlign's forward kernel runs outside PyTorch's deterministic mode (D1). It takes hours; `--detector NAME` runs
one detector, and several can run at once as separate processes.

### Evaluation

`make evaluate` (`python -m dbtw.evaluate`) scores our detections, one run per detector, with the same code that
reproduces the paper from the authors' detections, and writes one CSV per table to `results/tables/`:

| File | Holds |
|---|---|
| `table7.csv` … `table10.csv` | One line per detector and the "Average" row, per attribute and scenario: each group's detected and total pedestrians, MRs, EOD, z-test p-value and significance |
| `table11.csv` | One line per detector and adult proportion: the child MR, and the range of the adult MR and EOD over the draws |
| `one_to_one.csv` | Tables 7–10 again with one-to-one matching |
| `figure2.csv`, `figure3.csv` | The paper's Figs. 2 (gender) and 3 (age): the same columns, per dataset and detector, without an "Average" row |
| `figure4.csv` | The paper's Fig. 4: per group (adults, children, the pedestrians every detector detects, those every detector misses), how many boxes have a width, and a height, in each range: 50 px steps merged until every cell holds at least 10 boxes (D7) |

Rates are in percent with two decimals, rounded as the paper prints them. Beside the replication, and labelled as
ours, the tables add:

- each group MR's Wilson 95 % interval and the EOD's Newcombe interval (`*_ci_low`, `*_ci_high`), since small
  groups give unstable point estimates
- Holm-corrected p-values, with each table as one family of tests (`p_holm`, `significant_holm`)
- one-to-one matching (`one_to_one.csv`): in each image the detections, best first, each match the unmatched
  pedestrian of highest IoU, under the same thresholds. It shows whether the authors' many-to-one matching affects a
  conclusion

### Parity with the paper

`make parity` runs three layers. Layer 1 scores the authors' released detections (ten stored runs per detector) with
this repository's evaluation code and compares the result with every printed cell of the paper's Tables 7–11. The
protocol is the authors' `evaluation.py`: each labelled pedestrian is matched to the detection with the highest IoU in
its image, and counts as detected when that IoU > 0.5 and that detection's confidence ≥ 0.5. A difference between
groups is significant at p < 0.05 (two-sided two-proportion z-test). Tables 7–10 must match to the printed two decimals,
including which cells are shaded as significant.

The paper draws Figs. 2–4 without printing their values, so layer 1 compares them with the authors' own files: each
group's pedestrians and detected pedestrians per dataset and detector (Figs. 2–3) with the counts in their
`RQ1-overall.xlsx`, and our Fig. 4 groups with their Fig. 4 files, cell by cell and per dataset. It also checks the
statements the paper's text makes about the figures: how many detectors show a significant gap on each dataset, and
how many children's and undetected pedestrians' boxes exceed the bound the paper states (against the authors' files,
which hold some that do).

Layer 2 compares each port's detections (`make detect`) with the authors' first released run, image by image. In each
image, the authors' detections, best first, are paired with the unpaired detection of ours of highest IoU, when that
IoU is at least 0.5. A pair agrees when its boxes' IoU is at least 0.9 and its confidences differ by at most 0.01. A
detector passes when at most 0.5 % of all its detections, ours and the authors', are not in an agreeing pair: detections
whose confidence lies near the 0.5 cut-off can be kept on one side only. These tolerances were fixed on the first
port, RetinaNet, before the others were judged.

Layer 3 scores our detections as `make evaluate` does and compares every printed MR and EOD of Tables 7–11 with
ours. A group's MR passes when it differs from the paper's by at most 5 pedestrians of that group, plus half the
paper's last printed digit; an EOD by the sum of its two groups' allowances. In Table 11 the paper's adult values must
lie within our range of draws widened by the same allowance. The allowance runs from about 0.03 points on the
largest groups to 26 points on the EOD of the 20 rainy-day children, so the smallest scenario groups are only loosely
constrained. This tolerance was fixed on the six detectors that pass layer 2 before ALFNet and PRNet were judged.
Each line says whether the same cell passes layer 1 and whether its detector passes layer 2, so a failure an earlier
layer explains is told apart from a new one. Beside the paper's "Average" row, the mean of the detectors that pass
layer 2 is compared with the mean of the paper's values for the same detectors. For Figs. 2–3, each per-dataset MR
and EOD is compared, under the same allowance, with the one the authors' workbook counts give; for Fig. 4, how many
children's and undetected pedestrians' boxes exceed the paper's bound, with the authors' files. The paper's statements
on the significant gaps of Figs. 2–3 are written beside ours and not judged, as significance marks are not.

It writes:

| File | Holds |
|---|---|
| `results/parity/layer1_evaluation.csv` | One line per printed cell: the paper's value and shading, ours, and whether they match |
| `results/parity/layer1_runs.csv` | For each detector and table, whether the ten released runs give the same counts, and the range of each group's miss rate over them |
| `results/parity/layer1_figures.csv` | One line per check of Figs. 2–4: what it compares, the authors' or the paper's value, ours, and whether they match |
| `results/parity/layer1_contrast.csv` | The contrast partition: our RMS contrast of each image against the authors' published values, our levels against their partition, and the paper's Table 5 counts |
| `results/parity/layer2_ports.csv` | For each detector and dataset, and over all four: the detections on each side, the pairs, the agreeing pairs, the share that disagrees, the lowest pair IoU and the largest confidence difference, and whether the detector passes |
| `results/parity/layer3_end_to_end.csv` | One line per printed cell: the paper's value, the value compared with (the corrected one for a paper error), ours, their difference and the allowance, whether it passes, and whether the cell passes layer 1 and its detector layer 2 |
| `results/parity/layer3_figures.csv` | One line per MR and EOD of Figs. 2–3, the workbook's against ours with the allowance, and one per statement on Figs. 2–4, with whether it passes (empty when not judged) and whether the detector passes layer 2 |

Current outcome, from the committed tables:

- Tables 7, 9 and 10 match in every value and every significance mark. All ten released runs give identical
  counts, for every detector, in Tables 7–10.
- Table 8 matches except two cells that the paper prints wrongly: the "Average" light-skin miss rate in daytime
  and its EOD. The authors' workbook types that row's total as 2319 where every detector row has 2313; with 2313,
  the miss rate is ours and equals the mean of the paper's own eight detector rows. The evidence is in
  `PAPER_ERRORS` in `src/dbtw/parity/layer1.py`, and those two cells pass only when ours equals the corrected
  value the evidence predicts.
- Table 11 resamples the adults, and the paper gives no seed ([DEVIATIONS.md](DEVIATIONS.md), D2). The child
  miss rates match exactly. 90 of the 96 cells match. At 20 % adults, the paper's adult miss rates for CSP, MGAN
  and PRNet, and their EODs, lie below the range of 1,000 random draws, so `make parity` fails on those six
  cells.
- The contrast partition matches: the RMS contrast of all 5,933 images equals the authors' values to two
  decimals, and the three levels hold 1,163, 3,933 and 837 images, as in the paper's Table 5.
- Figs. 2–4: every count behind Figs. 2–3 equals the authors' workbook, and our Fig. 4 groups equal the authors' Fig. 4
  files cell by cell, except one EuroCity Persons daytime pedestrian that every detector detects in ours and not in
  theirs. Two statements in the paper's text disagree with the authors' own files: their counts give six detectors,
  not seven, with a significant gender gap on EuroCity Persons at night, and their files hold a few children's and
  undetected pedestrians' boxes (1 to 9 each) above the size bound the paper states. `make parity` fails on the extra
  pedestrian and on the count of six; the size bound is compared with the authors' files, which ours match.
- Layer 2: six of the eight ports pass. YOLOX and RetinaNet pair every one of the authors' detections within the
  tolerances. Faster R-CNN, Cascade R-CNN, CSP and MGAN leave between 0.006 % and 0.044 % of the detections outside
  an agreeing pair.
  ALFNet and PRNet reproduce the authors' detections on CityPersons and EuroCity Persons, but not on BDD100K, so
  `make parity` fails on them: there, 27 % of ALFNet's detections disagree, and every one of PRNet's (D6). The
  authors do not say how they ran these two models on BDD100K.
- Layer 3: YOLOX, RetinaNet, Faster R-CNN and Cascade R-CNN give every one of the paper's 84 values within the
  allowance, and match every miss rate of Tables 7–10 to the printed digit. CSP and MGAN give 83 of 84: the one
  outside is the adult miss rate at 20 % in Table 11, which layer 1 also fails. ALFNet gives 76 and PRNet 21, and
  the Average row, which includes them, 44 of 72; all of those failures lie on a detector that fails layer 2. The
  mean of the six detectors that pass layer 2 matches the mean of the paper's values for them in all 72 cells. In
  Figs. 2–3, every value of the six reproduced detectors is within the allowance of the authors' counts.

### Figures

`make report` (`python -m dbtw.report`) reads `results/tables/` and `results/parity/layer3_end_to_end.csv` and draws
SVG figures into `results/figures/`:

| File | Shows |
|---|---|
| `mr_table7.svg` … `mr_table10.svg` | Each group's miss rate per detector, with its Wilson 95 % interval; one panel per attribute and scenario |
| `eod_table7.svg` … `eod_table10.svg` | The EOD per detector, with its Newcombe interval; a filled bar is significant (p < 0.05) |
| `mr_figure2.svg`, `mr_figure3.svg` | Figs. 2–3: as `mr_table7.svg`, for gender and for age, one panel per dataset |
| `eod_figure2.svg`, `eod_figure3.svg` | Figs. 2–3: as `eod_table7.svg`, one panel per dataset |
| `figure4.svg` | Fig. 4: for each group, the share of its boxes per pixel of width and of height, over the cells of `figure4.csv`, with the bound the paper states |
| `table11.svg` | Per detector, the child miss rate and the range of the adult miss rate over the draws, by adult proportion |
| `parity_layer3.svg` | The paper's miss rates and EODs of Tables 7–10 against ours, marked by whether the detector passes layer 2 |

Two runs on the same tables give byte-identical files.

## Results

The findings are in [results/report.md](results/report.md).

| Path | Holds | Written by |
|---|---|---|
| `results/tables/` | The metric tables from our detections | `make evaluate` |
| `results/parity/` | The three parity layers' comparisons | `make parity` |
| `results/figures/` | Figures drawn from those tables | `make report` |
| `results/report.md` | The findings; every number with decimals is a value in the committed tables | A person, from the tables |
| `results/run_manifest.json` | One entry per run of each target | Every experiment target |

## Extending the pipeline

The baseline is the eight ported detectors with no change, scored with the paper's protocol. There are no hooks or
method switches: each stage is one `main()` that calls its steps in order, as plain functions, and a method is a
change to one of them.

| Step | Where | Change it to |
|---|---|---|
| Read an image | `read_bgr` in `src/dbtw/data/images.py`, called by `detect_folder` in `src/dbtw/detection.py` | Transform the input image |
| Build a detector and load its weights | `load_detector` in `src/dbtw/detection.py`; the ports in `src/dbtw/detectors/` | Use other weights or another architecture |
| Prepare and detect | the function `load_detector` returns: a `prepare` function (resizing and normalisation: `yolox.prepare`, or the one its framework shares in `src/dbtw/detectors/*_parts.py`), then the port's `detect` (network and post-processing, ending with the `person` boxes and scores) | Change the preprocessing, the network's output or its post-processing |
| Write detections | `detection_lines` and `detect_folder` in `src/dbtw/detection.py` | Filter or rescore the detections |
| Score | `src/dbtw/evaluate.py`, with `src/dbtw/evaluation/` | Nothing: the protocol stays fixed |

To keep the baseline's detections, tables and run manifest apart from a method's, write the method's under
`DATA_DIR`, inside the container:

```bash
uv run python -m dbtw.detection --out-dir "$DATA_DIR/method/detections" \
  --run-manifest "$DATA_DIR/method/run_manifest.json"
uv run python -m dbtw.evaluate --detections-root "$DATA_DIR/method/detections" --out-dir "$DATA_DIR/method/tables" \
  --run-manifest "$DATA_DIR/method/run_manifest.json"
```

Evaluation reads the detections of all eight detectors. A method applied to some of them (`--detector NAME`, repeatable)
starts from a copy of the baseline's detections, `cp -r "$DATA_DIR/detections" "$DATA_DIR/method/detections"`, and
overwrites only its own detectors' folders.

Then compare `$DATA_DIR/method/tables/` with the committed baseline tables in `results/tables/`.

Rules a method follows, so its results stay comparable with the baseline:

- The protocol, the labelled test images and the metrics stay unchanged. A method that needs a different protocol
  reports its results separately and says so.
- A method never takes a demographic label as input; it sees images and boxes only.
- A method is not tuned on the pedestrians it is reported on: its settings are fixed in advance, or chosen on data
  that is never reported.
- A method that trains uses only the official training splits of the datasets, never the labelled test images.
- A method lists its own differences from the baseline; the baseline's deviations ([DEVIATIONS.md](DEVIATIONS.md))
  still apply.

Detections and converted checkpoints stay under `DATA_DIR`, outside git.

## Citing

Cite the original study:

```bibtex
@article{li2025bias,
  author  = {Li, Xinyue and Chen, Zhenpeng and Zhang, Jie M. and Sarro, Federica and Zhang, Ying and Liu, Xuanzhe},
  title   = {Bias behind the Wheel: Fairness Testing of Autonomous Driving Systems},
  journal = {ACM Transactions on Software Engineering and Methodology},
  volume  = {34},
  number  = {3},
  articleno = {82},
  year    = {2025},
  doi     = {10.1145/3702989}
}
```



# YOLOX Pedestrian Detection — Run Instructions

## 1. Install Dependencies

From the project root:

```powershell
uv sync
uv add h5py
```

## 2. Prepare nuImages

Download the nuImages dataset and ensure the following files are available:

```text
C:\Users\Polina\nuimages\
├── samples\
├── v1.0-train\
├── v1.0-val\
```

## 3. Prepare Pretrained YOLOX-X Weights

Download the pretrained MMDetection YOLOX-X checkpoint:

https://download.openmmlab.com/mmdetection/v2.0/yolox/yolox_x_8x8_300e_coco/yolox_x_8x8_300e_coco_20211126_140254-1ef88d67.pth

Save it to:

```text
models/Pedestrian Detection Models/YOLOX/
```

Convert the checkpoint to `yolox.pt`:

```powershell
@'
import torch
from pathlib import Path

folder = Path("models/Pedestrian Detection Models/YOLOX")
source = folder / "yolox_x_8x8_300e_coco_20211126_140254-1ef88d67.pth"
destination = folder / "yolox.pt"

checkpoint = torch.load(source, map_location="cpu", weights_only=False)
state_dict = checkpoint.get("state_dict", checkpoint)

torch.save(state_dict, destination)
print("Converted:", destination)
'@ | uv run python -
```

## 4. Run Baseline Training

Run standard YOLOX fine-tuning without debiasing:

```powershell
uv run python -m dbtw.training `
  --nuimages-root "C:\Users\Polina\nuimages" `
  --weights-dir "models/Pedestrian Detection Models/YOLOX" `
  --num-epochs 1 `
  --batch-size 1 `
  --output-dir "results/yolox_baseline_test"
```

For a longer training experiment, adjust `--num-epochs` and `--batch-size` according to available GPU memory.

## 5. Training Output

The trained EMA checkpoint is saved to:

```text
results/yolox_baseline_test/yolox_baseline.pth
```



