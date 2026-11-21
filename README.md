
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



