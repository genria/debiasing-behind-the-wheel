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
