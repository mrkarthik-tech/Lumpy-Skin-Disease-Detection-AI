#!/usr/bin/env python3
"""
=============================================================================
  Script 3 of 3 - YOLOv8 Trainer (FIXED v7 - CPU-optimised)
  Lumpy Skin Disease Detection | PengwinTech Solutions 2026
=============================================================================
PURPOSE:
  Train YOLOv8n on the collected and annotated LSD cattle dataset.
  CPU-optimised: 40 epochs, batch=8, workers=2

USAGE:
  python scripts/03_train_model.py
  python scripts/03_train_model.py --epochs 30 --batch 4 --device cpu
=============================================================================
"""

import os
import sys
import shutil
import argparse
from pathlib import Path
from datetime import datetime

try:
    from ultralytics import YOLO
    YOLO_OK = True
except ImportError:
    YOLO_OK = False
    print("ultralytics not installed. Run: pip install ultralytics")
    sys.exit(1)

try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    if DEVICE == "cuda":
        print(f"GPU detected: {torch.cuda.get_device_name(0)}")
    else:
        print("No GPU found -- training on CPU.")
        print("CPU training note: ~30-60 min for 40 epochs on this dataset.")
except ImportError:
    DEVICE = "cpu"

# Paths
BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_YAML  = BASE_DIR / "dataset" / "data.yaml"
MODELS_DIR = BASE_DIR / "models"
RUNS_DIR   = BASE_DIR / "runs" / "train"

MODELS_DIR.mkdir(exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)


def verify_dataset() -> bool:
    train_img = BASE_DIR / "dataset" / "images" / "train"
    val_img   = BASE_DIR / "dataset" / "images" / "val"
    train_lbl = BASE_DIR / "dataset" / "labels" / "train"

    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    n_train = sum(1 for f in train_img.iterdir() if f.suffix.lower() in img_exts) if train_img.exists() else 0
    n_val   = sum(1 for f in val_img.iterdir()   if f.suffix.lower() in img_exts) if val_img.exists()   else 0
    n_labels= len(list(train_lbl.glob("*.txt"))) if train_lbl.exists() else 0

    print(f"   Train images  : {n_train}")
    print(f"   Val   images  : {n_val}")
    print(f"   Train labels  : {n_labels}")

    if n_train == 0:
        print("No training images found! Run: python scripts/00_download_dataset.py")
        return False
    if n_labels == 0:
        print("No label files found!")
        return False
    return True


def train(epochs: int = 40, batch: int = 8, imgsz: int = 640,
          device: str = DEVICE, resume: bool = False):
    print("\n" + "="*65)
    print("  LUMPY SKIN DISEASE - YOLOv8 Trainer (FIXED v7)")
    print("="*65)

    print(f"\nConfiguration:")
    print(f"   Model      : YOLOv8n")
    print(f"   Epochs     : {epochs}")
    print(f"   Batch size : {batch}")
    print(f"   Image size : {imgsz}x{imgsz}")
    print(f"   Device     : {device}")
    print(f"   Data YAML  : {DATA_YAML}")

    print(f"\nVerifying dataset ...")
    if not verify_dataset():
        sys.exit(1)

    run_name = f"lsd_{datetime.now().strftime('%Y%m%d_%H%M')}"

    # Load base model (always start from pretrained YOLOv8n for best transfer learning)
    print(f"\nLoading YOLOv8n base weights ...")
    model = YOLO("yolov8n.pt")

    print(f"\nStarting training ... (run: {run_name})")
    print("-"*65)

    results = model.train(
        data       = str(DATA_YAML),
        epochs     = epochs,
        imgsz      = imgsz,
        batch      = batch,
        device     = device,
        name       = run_name,
        project    = str(BASE_DIR / "runs"),
        workers    = 2,        # reduced for CPU stability

        # Data augmentation
        fliplr     = 0.5,      # horizontal flip
        flipud     = 0.0,      # vertical flip disabled
        degrees    = 10.0,     # rotation +/-10
        translate  = 0.1,      # translation +/-10%
        scale      = 0.4,      # scale +/-40%
        shear      = 0.0,
        perspective= 0.0,
        hsv_h      = 0.015,    # hue jitter
        hsv_s      = 0.7,      # saturation jitter
        hsv_v      = 0.4,      # brightness jitter
        mosaic     = 0.5,      # mosaic augmentation (reduced for CPU)
        mixup      = 0.0,      # disabled on CPU to save time
        copy_paste = 0.0,      # disabled on CPU

        # Training params
        patience   = 15,       # early stopping
        save       = True,
        save_period= 10,
        plots      = True,
        verbose    = True,

        # Optimizer
        optimizer  = "AdamW",
        lr0        = 0.001,
        lrf        = 0.01,
        momentum   = 0.937,
        weight_decay= 0.0005,
        warmup_epochs = 3.0,

        # Detection
        iou        = 0.7,
        max_det    = 50,
        close_mosaic = 5,      # stop mosaic 5 epochs before end
    )

    print("\n" + "-"*65)
    print("Training complete!")

    # Copy weights to models/
    run_dir = Path(results.save_dir)
    print(f"\nSaving weights from: {run_dir}")

    best_candidates = [
        run_dir / "weights" / "best.pt",
        run_dir / "best.pt",
    ]
    last_candidates = [
        run_dir / "weights" / "last.pt",
        run_dir / "last.pt",
    ]

    best_src = next((p for p in best_candidates if p.exists()), None)
    last_src = next((p for p in last_candidates if p.exists()), None)

    # Search recursively if not found
    if best_src is None:
        found = list(run_dir.rglob("best.pt"))
        if found:
            best_src = found[0]

    print(f"\nCopying weights to models/ ...")
    if best_src and best_src.exists():
        shutil.copy(best_src, MODELS_DIR / "best.pt")
        shutil.copy(best_src, MODELS_DIR / "lsd_detector.pt")
        print(f"   best.pt         -> models/best.pt")
        print(f"   lsd_detector.pt -> models/lsd_detector.pt")
    else:
        print(f"   best.pt not found — check runs/ directory")

    if last_src and last_src.exists():
        shutil.copy(last_src, MODELS_DIR / "last.pt")
        print(f"   last.pt         -> models/last.pt")

    # Print final metrics
    print(f"\nFinal Metrics:")
    try:
        m = results.results_dict
        print(f"   mAP@50        : {m.get('metrics/mAP50(B)', 0):.4f}")
        print(f"   mAP@50-95     : {m.get('metrics/mAP50-95(B)', 0):.4f}")
        print(f"   Precision     : {m.get('metrics/precision(B)', 0):.4f}")
        print(f"   Recall        : {m.get('metrics/recall(B)', 0):.4f}")
    except Exception:
        print("   (Metrics not accessible — check runs/ for CSV results)")

    print("\n" + "-"*65)
    print("Done!")
    print(f"   Trained model : models/lsd_detector.pt")
    print(f"   Best weights  : models/best.pt")
    print(f"   Run artifacts : {run_dir}")
    print("-"*65)
    print("Start the app: python app.py")
    print("="*65 + "\n")


def evaluate():
    model_path = MODELS_DIR / "lsd_detector.pt"
    if not model_path.exists():
        print("No trained model found at models/lsd_detector.pt")
        sys.exit(1)
    print("\nEvaluating model on validation set ...")
    model = YOLO(str(model_path))
    metrics = model.val(
        data  = str(DATA_YAML),
        split = "val",
        imgsz = 640,
        conf  = 0.10,
        iou   = 0.5,
    )
    print(f"\nValidation Set Metrics:")
    print(f"   mAP@50    : {metrics.box.map50:.4f}")
    print(f"   mAP@50-95 : {metrics.box.map:.4f}")
    try:
        print(f"   Precision : {metrics.box.p[0]:.4f} (Healthy) | {metrics.box.p[1]:.4f} (LSD)")
        print(f"   Recall    : {metrics.box.r[0]:.4f} (Healthy) | {metrics.box.r[1]:.4f} (LSD)")
    except Exception:
        print(f"   Precision : {metrics.box.mp:.4f}")
        print(f"   Recall    : {metrics.box.mr:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLOv8 LSD detector")
    parser.add_argument("--epochs",  type=int,   default=40)
    parser.add_argument("--batch",   type=int,   default=8)
    parser.add_argument("--imgsz",   type=int,   default=640)
    parser.add_argument("--device",  type=str,   default=DEVICE)
    parser.add_argument("--resume",  action="store_true")
    parser.add_argument("--eval",    action="store_true",
                        help="Evaluate existing model instead of training")
    args = parser.parse_args()

    if args.eval:
        evaluate()
    else:
        train(
            epochs = args.epochs,
            batch  = args.batch,
            imgsz  = args.imgsz,
            device = args.device,
            resume = args.resume
        )
