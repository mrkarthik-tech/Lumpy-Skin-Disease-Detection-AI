# 🐄 Lumpy Skin Disease (LSD) Detection AI
**PengwinTech Solutions — Academic Project 2026**

A full-stack AI system built with **Flask + YOLOv8** to detect Lumpy Skin Disease
in cattle from uploaded photographs.

---

## 📁 Project Structure

```
lumpy_disease_ai/
├── app.py                      ← Flask app (extended with cattle verification)
├── model.py                    ← AI inference + cattle verifier (extended)
├── database.py                 ← SQLite CRUD
├── requirements.txt
├── render.yaml                 ← Deployment config
│
├── dataset/
│   ├── data.yaml               ← YOLOv8 dataset config
│   ├── images/
│   │   ├── train/              ← 70% of images
│   │   ├── val/                ← 20% of images
│   │   └── test/               ← 10% of images
│   └── labels/
│       ├── train/              ← YOLO .txt labels (class x_c y_c w h)
│       ├── val/
│       └── test/
│
├── models/
│   ├── lsd_detector.pt         ← Active model (copy of best.pt after training)
│   ├── best.pt                 ← Best epoch weights
│   └── last.pt                 ← Last epoch weights
│
├── scripts/
│   ├── 01_collect_dataset.py   ← Image collection from Roboflow / Open Images
│   ├── 02_annotate_dataset.py  ← YOLO-format annotation + train/val/test split
│   └── 03_train_model.py       ← YOLOv8n training (100 epochs, augmentation)
│
├── static/
│   ├── css/main.css
│   ├── js/main.js
│   ├── uploads/                ← User uploads + annotated output images
│   └── reports/                ← Generated HTML reports
│
└── templates/
    ├── base.html · index.html · detect.html · result.html
    ├── dashboard.html · admin.html · report.html · report_print.html
    └── about.html · 404.html
```

---

## 🚀 Quick Start

### 1 — Install dependencies
```bash
cd lumpy_disease_ai
pip install -r requirements.txt
```

### 2 — Run the app (demo mode — no trained model needed)
```bash
python app.py
```
Open **http://localhost:5000** in your browser.

---

## 🏋️ Full Training Pipeline

### Step 1 — Collect Dataset

#### Option A: Automated (recommended)
```bash
python scripts/01_collect_dataset.py
```
This will:
- Try Roboflow Universe API (set `ROBOFLOW_API_KEY` env var)
- Try Open Images v7 via fiftyone
- Report how many images were collected

#### Option B: Manual download (most reliable)

**Infected cattle (LSD):**
1. Go to [Roboflow Universe](https://universe.roboflow.com)
2. Search: `lumpy skin disease cattle`
3. Download as **YOLOv8** format
4. Place images in `dataset/images/raw/lsd_infected/`
5. Place labels in `dataset/labels/` (or use script to auto-annotate)

Also check:
- [Kaggle: Lumpy Skin Disease](https://www.kaggle.com/search?q=lumpy+skin+disease)
- [Mendeley Data: LSD Dataset](https://data.mendeley.com/search?query=lumpy+skin+disease)

**Healthy cattle:**
1. [Open Images v7](https://storage.googleapis.com/openimages/web/index.html) → class: Cattle
2. [Kaggle: Cattle Images](https://www.kaggle.com/search?q=cattle+images)
3. Place in `dataset/images/raw/healthy/`

**Target:** 2,000+ healthy + 2,000+ infected cattle images

---

### Step 2 — Annotate & Split

```bash
python scripts/02_annotate_dataset.py
```

This will:
- Verify every image contains cattle (rejects dogs, cats, humans, etc.)
- Generate YOLO bounding box labels
  - `class 0` = Healthy cattle
  - `class 1` = LSD-infected cattle
- Split dataset: **70% train / 20% val / 10% test**
- Copy images + labels to `dataset/images/` and `dataset/labels/`

Options:
```bash
# Skip cattle verification (faster, less strict)
python scripts/02_annotate_dataset.py --skip-verification
```

---

### Step 3 — Train YOLOv8n

```bash
python scripts/03_train_model.py
```

Default configuration:
| Parameter  | Value |
|------------|-------|
| Model      | YOLOv8n |
| Epochs     | 100 |
| Batch size | 16 |
| Image size | 640×640 |
| Device     | CUDA (auto) / CPU |
| Optimizer  | AdamW |
| Augmentation | Flip, Rotation ±15°, Brightness, Contrast, Scale ±50%, Mosaic, MixUp |

Custom options:
```bash
python scripts/03_train_model.py --epochs 50 --batch 8 --device cpu
python scripts/03_train_model.py --resume   # continue from lsd_detector.pt
python scripts/03_train_model.py --eval     # evaluate on test set
```

After training, weights are automatically copied to `models/`:
```
models/lsd_detector.pt    ← used by app.py
models/best.pt
models/last.pt
```

Restart `python app.py` — the app will load the new model automatically.

---

## 🐄 Cattle Verification

Before running disease detection, every uploaded image is verified:

1. YOLOv8n COCO model checks for the `cow` class
2. If **cow detected** → proceed to LSD detection
3. If **non-cattle detected** (dog, cat, human, car, horse, etc.) → reject with message:
   > "Please upload a cattle image only."

**Close-up skin shots** (no full-body visible) are allowed through — the LSD detector
handles them directly.

---

## 🖥️ Application Workflow

```
User uploads image
       │
       ▼
Step 1: Cattle Verification (YOLOv8n COCO)
       │
   ┌───┴────────────────────────┐
   │ Not cattle                 │ Cattle confirmed
   ▼                            ▼
"Please upload a          Step 2: LSD Detection (YOLOv8 custom)
cattle image only."              │
                          ┌──────┴──────────────┐
                          │                     │
                          ▼                     ▼
                      Healthy           LSD Detected
                          │                     │
                          └──────┬──────────────┘
                                 ▼
                    Result page shows:
                    • Healthy / LSD Detected
                    • Confidence score
                    • Lesion count
                    • Severity (None/Mild/Moderate/Severe)
                    • Annotated image with bounding boxes
                    • Save to DB + dashboard
```

---

## 🗃️ Database Schema

```sql
detections (id, animal_id, image_name, image_path, result,
            confidence, lesion_count, severity, notes, created_at)

reports    (id, detection_id, animal_id, report_filename, created_at)

daily_stats(id, date, total, positive, healthy, uncertain)
```

---

## 🌐 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/detect` | GET | Upload form |
| `/detect` | POST | Run detection |
| `/api/verify-cattle` | POST | Cattle verification only (AJAX) |
| `/result/<id>` | GET | Result page |
| `/report/<id>` | GET | Full report |
| `/report/download/<id>` | GET | Download HTML report |
| `/dashboard` | GET | Statistics dashboard |
| `/api/stats` | GET | JSON stats for charts |
| `/admin` | GET | Admin panel |

---

## ⚙️ Environment Variables

| Variable | Purpose |
|----------|---------|
| `ROBOFLOW_API_KEY` | Roboflow Universe dataset download |

---

## 🚢 Deployment (Render)

```bash
# render.yaml is already configured
# Push to GitHub → connect Render → auto-deploy
```

---

## 📊 Dataset Classes

| ID | Class Name | Description |
|----|-----------|-------------|
| 0  | `Healthy` | Normal cattle with no LSD symptoms |
| 1  | `LumpySkinDisease` | Cattle showing LSD nodules/lesions |

---

## ✅ System Requirements

- Python 3.9+
- 4 GB RAM minimum (8 GB recommended for training)
- NVIDIA GPU strongly recommended for training (CPU training is slow)
- ~10 GB disk space for full dataset + model weights

---

*Built with Flask · YOLOv8 · SQLite · Bootstrap 5 · PengwinTech Solutions 2026*
