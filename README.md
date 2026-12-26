# Cross-Country Road Damage Detection on Low-Cost Hardware

A small road damage detector that should keep working in a new country and run on low-cost devices such as a Raspberry Pi 5. Graduation project, **work in progress**: no model results yet.

## Dataset

[RDD2022](https://arxiv.org/abs/2209.08538), used through the Kaggle copy [RDD2022 YOLO](https://www.kaggle.com/datasets/sreekaraditya/rdd2022-yolo-crackscan-v2). Only the labeled train and val images of four countries are used. The data is not stored in this repo and has its own license (reported as CC BY-SA 4.0).

Classes: D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole.

### Split

Japan, Czech Republic and United States are split about 70/10/20 in blocks of 50 consecutive file numbers (seed 42), to limit near-identical frames across sets. India is held out completely.

| Set | Images | D00 | D10 | D20 | D40 |
|---|---|---|---|---|---|
| train | 12,701 | 8,251 | 5,451 | 5,026 | 1,861 |
| val | 1,825 | 1,212 | 758 | 699 | 248 |
| test_in | 3,614 | 2,324 | 1,464 | 1,468 | 466 |
| test_india | 7,706 | 1,555 | 68 | 2,021 | 3,187 |

## Evaluation

- **Accuracy:** mAP50 (headline) and mAP50-95, per class and average
- **Held-out gap:** in-country mAP minus India mAP
- **Calibration error:** detections matched at IoU 0.5, confidence >= 0.05
- **Latency:** median ms per image, 640 px, batch 1, 4 threads

Settings and weights are chosen on val only. Final models use 3 seeds if the GPU budget allows.

## Models

| Model | Description |
|---|---|
| M0 | Base convolutional detector |
| M1 | M0 + attention block |
| M2 | M1 + learnable locality bias |
| M3 | + low-resolution pretraining |
| M4 | + knowledge distillation |
| M5 | + calibrated scores |
| M6 | Combined + 8-bit |
| M7 | Pure vision transformer, for comparison |

Baselines: YOLOv8n and YOLO26n, trained with the same recipe.

## Repository layout

```
data_prep/    dataset check and split scripts
training/     training scripts
evaluation/   metrics and latency
configs/      split lists and data.yaml files
notebooks/    thin notebooks that run the scripts
```

## Running on Kaggle

1. Create a notebook, add the dataset above as input, and turn Internet on.
2. Run `notebooks/kaggle_run.ipynb`. It clones the repo and writes the splits to `/kaggle/working/splits`.

To check the dataset: `python data_prep/check_data.py <dataset_path>`
