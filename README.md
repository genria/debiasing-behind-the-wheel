# Debiasing Bias Behind the Wheel
This project focuses on debasing Age and Night biases that were found in [Bias Behind the Wheel](https://arxiv.org/pdf/2308.02935) by Li et al.

The Evaluation Datasets (CityPersons, EuroCity-Day, EuroCity-Night, and BDD100K) and their labels can be accessed and downloaded via their [Fairness-Testing-of-Autonomous-Driving-Systems github repo](https://github.com/xinyuelxy/Bias-Behind-the-Wheel-Fairness-Testing-of-Autonomous-Driving-Systems)

Due to Time and Resource constraints we implemented age and night debiasing techniques on 1 detector: YOLOX. It is important to note that the original paper used YOLOX-x, but we used YOLOX-s

We use NuImages dataset to finetune YOLOX-s for multiple experiments. The dataset can be downloaded from their website [NuScenes/NuImages](https://www.nuscenes.org/nuimages)

Age debiasing techniques include child oversampling, adult undersampling, and loss weighting

Night debiasing techniques include undersampling and [GroupDRO](https://arxiv.org/pdf/1911.08731)

Below are instructions on how to setup and run the code for Age and Night debiasing experiments

Results from the experiments can be found at `results/age_aggregated_report.md` and `results/night_results_tables.md`

Further information about each experiment and their results can be found at `results/age_results` and `results/Night_results`


## Day/Night Group DRO (nuImages)

### 1. Install Dependencies

From the repository root:

```bash
uv sync
uv add h5py
```

### 2. Configure Dataset Path

Set the dataset path according to your operating system.
Change the path if nuImages is stored in a different location.

Windows PowerShell:

```powershell
$env:NUIMAGES_ROOT = Join-Path $HOME "nuimages"
```

Linux / WSL:

```bash
export NUIMAGES_ROOT="$HOME/nuimages"
```

Inside the existing training container:

```bash
export NUIMAGES_ROOT="/workspace/data/nuimages"
```

### 3. Required Dataset Structure

Ensure the following files and directories are available:

```text
<NUIMAGES_ROOT>/
├── samples/
├── v1.0-train/
├── v1.0-val/
├── train_label_inspection.csv
└── val_label_inspection.csv
```
Note: the csv files are the labels for night-time/day-time images.

Ensure the converted single-class YOLOX-S pretrained
checkpoint is available:

```text
weights/
└── yolox_s_person.pt
```

### 4. Verify CUDA Availability

```bash
uv run python -c "import torch; print(torch.cuda.is_available())"
```

Expected output: `True`.

### 5. Group DRO Training Configuration

| Parameter | Value |
|---|---|
| Model | YOLOX-S |
| Dataset | nuImages |
| Number of classes | 1 (pedestrian) |
| Epochs | 5 |
| Batch size | 8 |
| Daytime images | 5000 |
| Nighttime images | 824 |
| Total training images | 5824 |
| Batches per epoch | 728 |
| Group DRO step size | 0.0001 |
| Night sampler | Enabled |

The daytime group is undersampled to 5000 images,
while all 824 available pedestrian-positive nighttime
training images are retained.

### 6. Run Group DRO Training

Windows PowerShell:

```powershell
uv run python -m dbtw.training --nuimages-root "$env:NUIMAGES_ROOT" --weights-dir weights --num-epochs 10 --batch-size 8 --output-dir results/night_dro_10epochs --night-debias --dro-step-size 0.0001 --undersample-day-num 5000 --night-sampler --night-day-labels "$env:NUIMAGES_ROOT/train_label_inspection.csv"
```

Linux / WSL:

```bash
uv run python -m dbtw.training \
  --nuimages-root "$NUIMAGES_ROOT" \
  --weights-dir weights \
  --num-epochs 5 \
  --batch-size 8 \
  --output-dir results/night_dro_5epochs \
  --night-debias \
  --dro-step-size 0.0001 \
  --undersample-day-num 5000 \
  --night-sampler \
  --night-day-labels "$NUIMAGES_ROOT/train_label_inspection.csv"
```

Verify that the training output includes:

```text
loaded 462 tensors, re-initialised 0
Daytime images: 5000
Nighttime images: 824
Total training images: 5824
Batches per epoch: 728
Day/night Group DRO enabled
Group DRO step size: 0.0001
```

### 7. Training Output

Model checkpoints are saved after each epoch.

```text
results/night_dro_5epochs/
├── yolox_group_dro_best.pth
├── yolox_group_dro_epoch1.pth
├── yolox_group_dro_epoch2.pth
├── yolox_group_dro_epoch3.pth
├── yolox_group_dro_epoch4.pth
└── yolox_group_dro_epoch5.pth
```

The best checkpoint is selected based on validation loss.

During training, the following Group DRO information
is reported:

- Average Group DRO loss
- Daytime group loss
- Nighttime group loss
- Daytime group weight
- Nighttime group weight

### 8. Evaluate Day/Night Detection Performance

Compare the pretrained YOLOX-S model against the
Group DRO fine-tuned model.

Windows PowerShell:

```powershell
uv run python -m dbtw.night_comparison --nuimages-root "$env:NUIMAGES_ROOT" --baseline-weights weights/yolox_s_person.pt --dro-weights results/night_dro_5epochs/yolox_group_dro_best.pth --out-dir results/night_comparison_5epochs
```

Linux / WSL:

```bash
uv run python -m dbtw.night_comparison \
  --nuimages-root "$NUIMAGES_ROOT" \
  --baseline-weights weights/yolox_s_person.pt \
  --dro-weights results/night_dro_5epochs/yolox_group_dro_best.pth \
  --out-dir results/night_comparison_5epochs
```

### 9. Evaluation Output

Evaluation results are saved under:

```text
results/night_comparison_5epochs/
├── group_metrics.csv
└── fairness_gaps.csv
```

`group_metrics.csv` contains daytime, nighttime and
overall detection metrics:

- Average Precision (AP50)
- Precision
- Recall
- False Negative Rate (FNR)
- False Positives Per Image (FPPI)
- True Positives (TP)
- False Positives (FP)
- False Negatives (FN)

`fairness_gaps.csv` contains the absolute differences
between daytime and nighttime performance.

A smaller fairness gap indicates lower disparity
between the two groups.

The current evaluation uses the nuImages validation
set and should be considered preliminary.

### 10. Standard Fine-Tuning Comparison (ERM)

The standard fine-tuned model must use the same
experimental configuration as Group DRO:

- Same pretrained checkpoint
- Same training images
- Same sampling strategy
- Same number of epochs
- Same batch size
- Same learning rate schedule
- Group DRO disabled

The final comparison includes:

1. Pretrained YOLOX-S
2. Standard fine-tuned YOLOX-S (ERM)
3. Group DRO fine-tuned YOLOX-S

The comparison evaluates overall detection performance,
day/night fairness gaps and the accuracy-fairness trade-off.

The ERM training command will be added once its sampling
configuration has been verified.

## Age Debiasing Configurations and Evaluations

### Preparation (once)

```bash
# 1. The work container is running. If this prints nothing, create it with: make container
podman ps --filter name=dbtw --format '{{.Names}} {{.Status}}'

# 2. The container's environment matches uv.lock
podman exec -w /workspace/dbtw dbtw make deps

# 3. The GPU is visible; expect True
podman exec -w /workspace/dbtw dbtw uv run python -c "import torch; print(torch.cuda.is_available())"

# 4. nuImages is in place: expect samples, v1.0-train and v1.0-val
podman exec -w /workspace/dbtw dbtw ls data/nuimages

# 5. The checkpoints. Training starts from yolox_s_person.pt (the single-class YOLOX-S);
#    yolox_s.pt (COCO YOLOX-S) is its source. Skip 6-7 for each one that is listed here
podman exec dbtw ls /workspace/data/converted

# 6. (if yolox_s.pt is missing) Convert the COCO YOLOX-S checkpoint
podman exec -w /workspace/dbtw dbtw uv run python scripts/convert_yolox.py --out /workspace/data/converted/yolox_s.pt

# 7. (if yolox_s_person.pt is missing) Cut it down to the person class. convert_person_weights.py reads and
#    writes the fixed paths weights/yolox_s.pt and weights/yolox_s_person.pt in the repository (*.pt is
#    git-ignored), so stage the input there and move the output to the converted folder
podman exec -w /workspace/dbtw dbtw mkdir -p weights
podman exec -w /workspace/dbtw dbtw cp /workspace/data/converted/yolox_s.pt weights/yolox_s.pt
podman exec -w /workspace/dbtw dbtw uv run python convert_person_weights.py
podman exec -w /workspace/dbtw dbtw cp weights/yolox_s_person.pt /workspace/data/converted/yolox_s_person.pt

podman exec -w /workspace/dbtw dbtw uv run python -u -m dbtw.training --nuimages-root data/nuimages \
  --weights-dir /workspace/data/converted --num-epochs 10 --batch-size 8 \
  --output-dir results/finetune_baseline
```

### Commands, in order
```bash
# Run 1: oversample only
podman exec -w /workspace/dbtw dbtw uv run python -u -m dbtw.training --nuimages-root data/nuimages \
  --weights-dir /workspace/data/converted --num-epochs 10 --batch-size 8 \
  --age-debias --age-loss-ratio 1 --age-sampler-boost 2 \
  --output-dir results/age_debias/oversample
podman exec -w /workspace/dbtw dbtw make parity ARGS="--baseline-weights results/finetune_baseline/yolox_tuned_best.pth --finetuned-weights results/age_debias/oversample/yolox_age_debias_best.pth --out-dir results/age_debias/oversample/yolox_comparison"
podman exec -w /workspace/dbtw dbtw make yolox-report ARGS="--tables-dir results/age_debias/oversample/yolox_comparison --out-dir results/age_debias/oversample/report"

# Run 2: undersample only
podman exec -w /workspace/dbtw dbtw uv run python -u -m dbtw.training --nuimages-root data/nuimages \
  --weights-dir /workspace/data/converted --num-epochs 10 --batch-size 8 \
  --age-debias --age-loss-ratio 1 --age-sampler-boost 1 --undersample-adults-num 5000 \
  --output-dir results/age_debias/undersample
podman exec -w /workspace/dbtw dbtw make parity ARGS="--baseline-weights results/finetune_baseline/yolox_tuned_best.pth --finetuned-weights results/age_debias/undersample/yolox_age_debias_best.pth --out-dir results/age_debias/undersample/yolox_comparison"
podman exec -w /workspace/dbtw dbtw make yolox-report ARGS="--tables-dir results/age_debias/undersample/yolox_comparison --out-dir results/age_debias/undersample/report"

# Run 3: over & undersample
podman exec -w /workspace/dbtw dbtw uv run python -u -m dbtw.training --nuimages-root data/nuimages \
  --weights-dir /workspace/data/converted --num-epochs 10 --batch-size 8 \
  --age-debias --age-loss-ratio 1 --age-sampler-boost 2 --undersample-adults-num 5000 \
  --output-dir results/age_debias/over_undersample
podman exec -w /workspace/dbtw dbtw make parity ARGS="--baseline-weights results/finetune_baseline/yolox_tuned_best.pth --finetuned-weights results/age_debias/over_undersample/yolox_age_debias_best.pth --out-dir results/age_debias/over_undersample/yolox_comparison"
podman exec -w /workspace/dbtw dbtw make yolox-report ARGS="--tables-dir results/age_debias/over_undersample/yolox_comparison --out-dir results/age_debias/over_undersample/report"

# Run 4: loss weighting only
podman exec -w /workspace/dbtw dbtw uv run python -u -m dbtw.training --nuimages-root data/nuimages \
  --weights-dir /workspace/data/converted --num-epochs 10 --batch-size 8 \
  --age-debias --age-loss-ratio 1.5 --age-sampler-boost 1 \
  --output-dir results/age_debias/loss_weight
podman exec -w /workspace/dbtw dbtw make parity ARGS="--baseline-weights results/finetune_baseline/yolox_tuned_best.pth --finetuned-weights results/age_debias/loss_weight/yolox_age_debias_best.pth --out-dir results/age_debias/loss_weight/yolox_comparison"
podman exec -w /workspace/dbtw dbtw make yolox-report ARGS="--tables-dir results/age_debias/loss_weight/yolox_comparison --out-dir results/age_debias/loss_weight/report"

# Run 5: loss weighting & over/undersampling
podman exec -w /workspace/dbtw dbtw uv run python -u -m dbtw.training --nuimages-root data/nuimages \
  --weights-dir /workspace/data/converted --num-epochs 10 --batch-size 8 \
  --age-debias --age-loss-ratio 1.5 --age-sampler-boost 2 --undersample-adults-num 5000 \
  --output-dir results/age_debias/loss_weight_over_undersample
podman exec -w /workspace/dbtw dbtw make parity ARGS="--baseline-weights results/finetune_baseline/yolox_tuned_best.pth --finetuned-weights results/age_debias/loss_weight_over_undersample/yolox_age_debias_best.pth --out-dir results/age_debias/loss_weight_over_undersample/yolox_comparison"
podman exec -w /workspace/dbtw dbtw make yolox-report ARGS="--tables-dir results/age_debias/loss_weight_over_undersample/yolox_comparison --out-dir results/age_debias/loss_weight_over_undersample/report"

# Run 6: loss weighting & obj weighting
podman exec -w /workspace/dbtw dbtw uv run python -u -m dbtw.training --nuimages-root data/nuimages \
  --weights-dir /workspace/data/converted --num-epochs 10 --batch-size 8 \
  --age-debias --age-weight-obj --age-loss-ratio 1.5 --age-sampler-boost 1 \
  --output-dir results/age_debias/loss_obj_weight
podman exec -w /workspace/dbtw dbtw make parity ARGS="--baseline-weights results/finetune_baseline/yolox_tuned_best.pth --finetuned-weights results/age_debias/loss_obj_weight/yolox_age_debias_best.pth --out-dir results/age_debias/loss_obj_weight/yolox_comparison"
podman exec -w /workspace/dbtw dbtw make yolox-report ARGS="--tables-dir results/age_debias/loss_obj_weight/yolox_comparison --out-dir results/age_debias/loss_obj_weight/report"

# Run 7: loss weighting, obj weighting, over/undersampling
podman exec -w /workspace/dbtw dbtw uv run python -u -m dbtw.training --nuimages-root data/nuimages \
  --weights-dir /workspace/data/converted --num-epochs 10 --batch-size 8 \
  --age-debias --age-weight-obj --age-loss-ratio 1.5 --age-sampler-boost 2 --undersample-adults-num 5000 \
  --output-dir results/age_debias/loss_obj_weight_over_undersample
podman exec -w /workspace/dbtw dbtw make parity ARGS="--baseline-weights results/finetune_baseline/yolox_tuned_best.pth --finetuned-weights results/age_debias/loss_obj_weight_over_undersample/yolox_age_debias_best.pth --out-dir results/age_debias/loss_obj_weight_over_undersample/yolox_comparison"
podman exec -w /workspace/dbtw dbtw make yolox-report ARGS="--tables-dir results/age_debias/loss_obj_weight_over_undersample/yolox_comparison --out-dir results/age_debias/loss_obj_weight_over_undersample/report"