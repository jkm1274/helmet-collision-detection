# 🏈 NFL Helmet Collision Detection

**CSCI 1430 — Computer Vision | Brown University**
Team: Put Dam, Thomas Usherwood, Jason Manuel

A two-stage computer vision pipeline for automatically detecting helmet-to-helmet collisions in NFL gameplay footage. Stage 1 uses a fine-tuned YOLOv5 model to localize player helmets in each video frame; Stage 2 feeds temporally-stacked frame crops into a 3D CNN to classify whether a collision occurred.

> Full methodology and results are detailed in the [project report](./report.pdf).

---

## Motivation

From 2015–2019 there were 70.6 concussions per 100 preseason NFL games and 61.7 per 100 regular season games. NFL stadiums contain hundreds of cameras recording every play — automated collision detection could flag potential injuries in real time, enabling teams to pull players for immediate evaluation before further damage occurs. This project explores a machine learning approach to that problem using publicly available Kaggle competition data.

---

## Pipeline Overview

```
  ┌───────────────────────────────────────────────────┐
  │                  Input Data (Kaggle)                │
  │  ~9,000 labeled images  +  ~100 labeled videos      │
  └────────────────────┬──────────────────────────────-┘
                       │
          ┌────────────▼─────────────┐
          │     Stage 1: YOLOv5s      │
          │  Helmet Bounding Box      │
          │  Detection (per frame)    │
          │                           │
          │  Precision: 0.926         │
          │  Recall:    0.841         │
          │  AUROC:     0.909         │
          └────────────┬─────────────┘
                       │  bounding box predictions
                       │  (nearest-neighbor mapped
                       │   to ground-truth labels)
          ┌────────────▼─────────────┐
          │  Frame Window Extraction  │
          │  Per player, per frame:   │
          │  crop N adjacent frames   │
          │  around bounding box      │
          │  (window sizes: 5, 9, 13) │
          └────────────┬─────────────┘
                       │  (H × W × N) frame windows
          ┌────────────▼─────────────┐
          │     Stage 2: 3D CNN       │
          │  Collision Classification │
          │  (binary: collision /     │
          │   no collision per box)   │
          └────────────┬─────────────┘
                       │
          ┌────────────▼─────────────┐
          │      Collision Labels     │
          │  (per player, per frame)  │
          └───────────────────────────┘
```

---

## Method

### Stage 1 — Helmet Detection (YOLOv5)

YOLOv5s (smallest variant, chosen for runtime efficiency) was fine-tuned on ~9,000 labeled NFL images from the Kaggle dataset. The preprocessing script (`yolo_preprocess.py`) parses the label CSV to produce per-image `.txt` bounding box files and train/val/test split lists in the format required by YOLOv5.

Training configuration:
- Image size: 1280
- Batch size: 16
- Epochs: 3
- Pretrained weights: YOLOv5s

### Stage 2 — Collision Detection (3D CNN)

For each player bounding box detected by YOLOv5, a window of N adjacent frames is cropped and stacked to form a 3D input (2 spatial + 1 temporal dimension). The CNN predicts a single boolean: did a collision occur at the center frame?

Key engineering decisions:
- **Class imbalance handling**: ~1 million total frames across all videos contained only 755 helmet-to-helmet collision frames. Training was limited to frames where at least one known collision occurred, enriching the collision-to-non-collision ratio while preserving negative examples within each frame.
- **Memory management**: A generator-based pipeline loads fewer than 22 bounding boxes at a time, avoiding GCP memory overflow.
- **Bounding box mapping**: A nearest-neighbor algorithm (Euclidean distance on bounding box centers) maps YOLOv5's unordered predictions to ground-truth collision labels.
- **Window size ablation**: Frame window sizes of 5, 9, and 13 were evaluated; sizes 5 and 13 showed the most favorable accuracy/loss tradeoffs.

---

## Results

### YOLOv5 Helmet Detection

| Metric | Value |
|---|---|
| Precision | 0.926 |
| Recall | 0.841 |
| AUROC | 0.909 |

The model accurately localizes helmets in most frames; the primary failure mode is partial or full occlusion by other players' bodies.

### 3D CNN Collision Classification

Overall accuracy exceeded 90% across all window sizes. However, precision and recall for the collision class remained below 10%, reflecting the severe class imbalance (~20:1 non-collision to collision ratio per frame). The high AUROC (~0.96–0.97) is largely driven by correct classification of the dominant non-collision class.

**Window size comparison:**

| Window Size | AUROC | Notes |
|---|---|---|
| 5 | 0.96 | Fewest false positives; most stable precision |
| 9 | 0.97 | Slightly higher recall than size 13 |
| 13 | 0.97 | Best loss convergence; highest batch accuracy |

For safety-critical deployment, **minimizing false negatives** (missed collisions) is more important than minimizing false positives; this tradeoff warrants further architectural work.

---

## Repository Structure

```
.
├── datasets/
│   └── nfl/
│       ├── images/
│       │   ├── img0.jpg
│       │   └── ...
│       ├── labels/               # YOLOv5-format .txt per image
│       │   ├── img0.txt
│       │   └── ...
│       ├── train_nfl.txt
│       ├── val_nfl.txt
│       └── test_nfl.txt
├── yolov5/                       # YOLOv5 submodule (Ultralytics)
│   ├── .github/
│   ├── models/
│   ├── utils/
│   └── data/
│       └── final_project.yaml    # Custom dataset config
└── CS1430-Final-Project/
    └── code/
        ├── jason/                # 3D CNN model architecture
        ├── put/                  # YOLOv5 setup & pipeline integration
        ├── thomas/
        │   └── yolo_preprocess.py  # Bounding box CSV → YOLOv5 txt labels
        └── data/
            ├── images/
            ├── nflimpact/
            ├── test/
            └── train/
```

---

## Setup & Usage

### Prerequisites

- Python 3.8+
- PyTorch
- Google Cloud Platform (GCP) or equivalent GPU compute
- Kaggle NFL Impact Detection dataset

### 1. Clone and install dependencies

```bash
git clone https://github.com/YOUR_USERNAME/CS1430-Final-Project.git
cd CS1430-Final-Project
pip install -r requirements.txt
```

### 2. Download the Kaggle dataset

```bash
kaggle competitions download -c nfl-impact-detection
unzip nfl-impact-detection.zip -d datasets/nfl/
```

### 3. Preprocess for YOLOv5

```bash
python CS1430-Final-Project/code/thomas/yolo_preprocess.py
```

This generates the per-image `.txt` label files and train/val/test split lists under `datasets/nfl/`.

### 4. Train YOLOv5

```bash
cd yolov5
python train.py \
  --img 1280 \
  --batch 16 \
  --epochs 3 \
  --data data/final_project.yaml \
  --weights yolov5s.pt
```

### 5. Run the 3D CNN collision detector

See `CS1430-Final-Project/code/jason/` for the CNN architecture and training scripts.

---

## Tech Stack

| Component | Tool |
|---|---|
| Helmet detection | YOLOv5s (PyTorch) |
| Collision classification | 3D CNN (PyTorch) |
| Bounding box mapping | Nearest-neighbor (SciPy `cdist`) |
| Training infrastructure | Google Cloud Platform |
| Training visualization | TensorBoard |
| Data source | Kaggle — NFL Impact Detection |

---

## Limitations & Future Work

- The 3D CNN architecture (2 conv layers, no dropout) is relatively shallow; adding max-pooling and dropout layers, or replacing it with a more expressive temporal model (e.g., video transformer), would likely improve collision recall significantly.
- Class imbalance remains the dominant challenge; techniques like focal loss, oversampling, or synthetic data augmentation for collision frames warrant exploration.
- Inference speed was not optimized; real-time deployment would require model quantization or a lighter backbone.

---

## Team Contributions

**Thomas Usherwood** — YOLOv5 data preprocessing, frame window extraction logic, 3D CNN training and testing architecture.

**Put Dam** — YOLOv5 file structure setup and training execution, full pipeline architecture design, preprocessing/training/testing debugging.

**Jason Manuel** — 3D CNN model architecture, preprocessing and training implementation, nearest-neighbor label-mapping algorithm.

---

## References

1. Mayo Clinic — [Chronic Traumatic Encephalopathy (CTE)](https://www.mayoclinic.org/diseases-conditions/chronic-traumatic-encephalopathy/symptoms-causes/syc-20370921)
2. NFL — [Health and Safety Related Rules Changes Since 2002](https://www.nfl.com/playerhealthandsafety/equipment-and-innovation/rules-changes/nfl-health-and-safety-related-rules-changes-since-2002)
3. Mack et al. — *Epidemiology of Concussion in the NFL, 2015–2019*, Sports Health, 2021
4. Ultralytics — [YOLOv5](https://github.com/ultralytics/yolov5)
