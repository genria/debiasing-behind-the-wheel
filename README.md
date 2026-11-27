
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

## Run YOLOX-S Baseline Training

### 1. Start the Training Container

From the repository root in WSL:

```bash
podman start dbtw-training
podman exec -it dbtw-training bash
cd /workspace/dbtw
```

### 2. Verify CUDA Availability

```bash
uv run python -c "import torch; print(torch.cuda.is_available())"
```

Expected output: `True`.

### 3. Download YOLOX-S Pretrained Weights

```bash
cd "/workspace/data/models/Pedestrian Detection Models/YOLOX"

python -c "import urllib.request; urllib.request.urlretrieve('https://download.openmmlab.com/mmdetection/v2.0/yolox/yolox_s_8x8_300e_coco/yolox_s_8x8_300e_coco_20211121_095711-4592a793.pth', 'yolox_s_8x8_300e_coco_20211121_095711-4592a793.pth')"
```

### 4. Convert the Pretrained Weights

```bash
cd /workspace/dbtw

uv run python scripts/convert_yolox.py \
  --out /workspace/data/converted/yolox_s.pt
```

Skip steps 3 and 4 if the converted checkpoint already exists.

### 5. Run Baseline Training

Run standard YOLOX-S fine-tuning without debiasing:

```bash
time uv run python -m dbtw.training \
  --nuimages-root /workspace/data/nuimages \
  --weights-dir /workspace/data/converted \
  --num-epochs 1 \
  --batch-size 1 \
  --output-dir results/yolox_s_baseline_test
```

Adjust `--num-epochs` for longer training experiments. For shorter test
runs, add `--early-stop`: `--num-epochs` then becomes a maximum, and
training stops when two epochs in a row fail to lower the validation loss
below the best so far (one such epoch is tolerated). Leave it off for the
final full run.

Batch size 1 is currently required because the existing training
DataLoader does not handle variable-length bounding box annotations
across multiple images.

### 6. Training Output

Training results and checkpoints are saved under:

```text
results/yolox_s_baseline_test/
```

Use `Ctrl+C` to stop training manually. Checkpoints are not saved
if training is interrupted before the first epoch finishes.

### Troubleshooting

If OpenCV reports missing system libraries, install the following
dependencies inside the container:

```bash
apt-get update
apt-get install -y libxcb1 libgl1 libglib2.0-0t64
```

## YOLOX Fairness Comparison

`make parity` compares three models on the authors' labelled test images
(CityPersons, EuroCity Persons day and night, BDD100K): the authors'
released YOLOX-X detections, a YOLOX-S baseline and a fine-tuned YOLOX-S.
It runs the two YOLOX-S checkpoints on the test images (detections go to
`$DATA_DIR/detections/yolox_s_baseline/` and `yolox_s_finetuned/`), then
writes group fairness tables to `results/yolox_comparison/`. From the host:

```bash
podman exec -w /workspace/dbtw dbtw make parity
podman exec -w /workspace/dbtw dbtw make yolox-report
```

The checkpoints default to `$DATA_DIR/converted/yolox_s.pt` (baseline) and
`results/yolox_s_agedebias_earlystop/yolox_tuned_best.pth` (fine-tuned).
Pass other paths, or reuse earlier detections, with `ARGS`, for example
`make parity ARGS="--finetuned-weights PATH --reuse-detections"`; see
`uv run python -m dbtw.yolox_comparison --help`.

`make yolox-report` writes `results/yolox_comparison/report/report.md` and
its figures from those tables: per attribute (gender, age, skin tone),
tables and figures of demographic parity, conditional statistical parity,
equal opportunity, equalised odds, predictive parity, sufficiency, FNR,
FPR, AUROC and ECE. The report defines each metric. The paper's parity
layers 1-3 still run with `uv run pytest -m parity`.
