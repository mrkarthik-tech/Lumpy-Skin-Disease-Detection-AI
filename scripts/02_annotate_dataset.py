#!/usr/bin/env python3
"""
=============================================================================
  Script 2 of 3 — Auto Annotator
  Lumpy Skin Disease Detection | PengwinTech Solutions 2026
=============================================================================
PURPOSE:
  Generate YOLO-format annotations for every cattle image and split the
  dataset into train / val / test sets (70 / 20 / 10 %).

ANNOTATION STRATEGY:
  • Healthy images   → class 0, single bounding box covering 80% of image
  • Infected images  → class 1, uses YOLOv8-SAM or heuristic lesion detection

  When a TRAINED LSD model is already available (models/lsd_detector.pt),
  it is used to generate pseudo-labels for infected images.
  Otherwise, a conservative whole-image bounding box is generated.

YOLO LABEL FORMAT (per line):
  <class_id> <x_center> <y_center> <width> <height>
  (all values normalised 0–1)

USAGE:
  python scripts/02_annotate_dataset.py
  python scripts/02_annotate_dataset.py --skip-verification
=============================================================================
"""

import os
import sys
import shutil
import random
import argparse
from pathlib import Path

try:
    from PIL import Image
    PIL_OK = True
except ImportError:
    PIL_OK = False
    print("⚠️  Install Pillow: pip install Pillow")

try:
    from ultralytics import YOLO
    YOLO_OK = True
except ImportError:
    YOLO_OK = False

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR     = Path(__file__).resolve().parent.parent
RAW_DIR      = BASE_DIR / "dataset" / "images" / "raw"
HEALTHY_RAW  = RAW_DIR / "healthy"
INFECTED_RAW = RAW_DIR / "lsd_infected"

IMG_TRAIN = BASE_DIR / "dataset" / "images" / "train"
IMG_VAL   = BASE_DIR / "dataset" / "images" / "val"
IMG_TEST  = BASE_DIR / "dataset" / "images" / "test"

LBL_TRAIN = BASE_DIR / "dataset" / "labels" / "train"
LBL_VAL   = BASE_DIR / "dataset" / "labels" / "val"
LBL_TEST  = BASE_DIR / "dataset" / "labels" / "test"

MODEL_PATH = BASE_DIR / "models" / "lsd_detector.pt"
COCO_MODEL = "yolov8n.pt"

SPLIT = {"train": 0.70, "val": 0.20, "test": 0.10}

CLASS_HEALTHY  = 0
CLASS_INFECTED = 1

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ── Verifier ──────────────────────────────────────────────────────────────────
_verifier = None

NON_CATTLE_LABELS = {
    "dog", "cat", "horse", "sheep", "goat", "person", "bird",
    "car", "truck", "bus", "airplane", "motorcycle", "bicycle",
    "elephant", "zebra", "giraffe", "bear"
}


def get_verifier():
    global _verifier
    if not YOLO_OK:
        return None
    if _verifier is None:
        _verifier = YOLO(COCO_MODEL)
    return _verifier


def is_cattle(image_path: Path, skip: bool = False) -> bool:
    if skip:
        return True
    model = get_verifier()
    if model is None:
        return True
    results = model.predict(source=str(image_path), conf=0.25, verbose=False)
    for r in results:
        for box in r.boxes:
            name = model.names[int(box.cls[0])].lower()
            if name == "cow":
                return True
    return False


# ── Label Generation ──────────────────────────────────────────────────────────

def get_image_size(path: Path):
    if PIL_OK:
        with Image.open(path) as img:
            return img.size   # (width, height)
    return 640, 640


def make_whole_image_box(class_id: int, margin: float = 0.10) -> str:
    """
    Generate a conservative whole-image bounding box.
    margin shrinks the box so it doesn't hit image edges.
    """
    cx, cy = 0.5, 0.5
    w = h = 1.0 - 2 * margin
    return f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n"


def pseudo_label_infected(image_path: Path, model) -> list:
    """
    Use existing LSD detector (if available) to generate pseudo-labels,
    else fall back to whole-image box for class 1.
    """
    if model is None:
        return [make_whole_image_box(CLASS_INFECTED)]

    results = model.predict(source=str(image_path), conf=0.25, verbose=False)
    lines = []
    w_img, h_img = get_image_size(image_path)

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cx = ((x1 + x2) / 2) / w_img
            cy = ((y1 + y2) / 2) / h_img
            bw = (x2 - x1) / w_img
            bh = (y2 - y1) / h_img
            lines.append(f"{CLASS_INFECTED} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")

    return lines if lines else [make_whole_image_box(CLASS_INFECTED)]


def annotate_healthy(image_path: Path) -> list:
    """Healthy cattle → class 0, full-image bounding box."""
    return [make_whole_image_box(CLASS_HEALTHY)]


# ── Split & Copy ──────────────────────────────────────────────────────────────

def split_files(files: list) -> dict:
    random.shuffle(files)
    n = len(files)
    n_train = int(n * SPLIT["train"])
    n_val   = int(n * SPLIT["val"])
    return {
        "train": files[:n_train],
        "val":   files[n_train:n_train + n_val],
        "test":  files[n_train + n_val:]
    }


def copy_image_and_label(src_img: Path, split: str, label_lines: list,
                         prefix: str = "") -> bool:
    """Copy image + write label to correct split directory."""
    split_dirs = {
        "train": (IMG_TRAIN, LBL_TRAIN),
        "val":   (IMG_VAL,   LBL_VAL),
        "test":  (IMG_TEST,  LBL_TEST),
    }
    img_dir, lbl_dir = split_dirs[split]

    stem = f"{prefix}{src_img.stem}"
    dest_img = img_dir / f"{stem}.jpg"
    dest_lbl = lbl_dir / f"{stem}.txt"

    # Resize / convert image
    if PIL_OK:
        try:
            with Image.open(src_img) as img:
                img = img.convert("RGB")
                img.thumbnail((640, 640))
                img.save(dest_img, "JPEG", quality=90)
        except Exception:
            shutil.copy(src_img, dest_img)
    else:
        shutil.copy(src_img, dest_img)

    # Write label
    with open(dest_lbl, "w") as f:
        f.writelines(label_lines)

    return True


# ── Main Annotation Pipeline ──────────────────────────────────────────────────

def annotate_and_split(skip_verification: bool = False):
    print("\n" + "="*65)
    print("  🏷️   LUMPY SKIN DISEASE — Auto Annotator + Dataset Splitter")
    print("="*65)

    # Create output dirs
    for d in [IMG_TRAIN, IMG_VAL, IMG_TEST, LBL_TRAIN, LBL_VAL, LBL_TEST]:
        d.mkdir(parents=True, exist_ok=True)

    # Load LSD detector if available (for pseudo-labelling infected images)
    lsd_model = None
    if YOLO_OK and MODEL_PATH.exists():
        print(f"\n🔄 Loading existing LSD model for pseudo-labelling: {MODEL_PATH}")
        lsd_model = YOLO(str(MODEL_PATH))
    else:
        print("\n⚠️  No trained LSD model found — using whole-image boxes for infected class.")

    # ── Collect files ──────────────────────────────────────────────────────
    healthy_files  = [p for p in HEALTHY_RAW.rglob("*")
                      if p.suffix.lower() in IMAGE_EXTS and p.is_file()]
    infected_files = [p for p in INFECTED_RAW.rglob("*")
                      if p.suffix.lower() in IMAGE_EXTS and p.is_file()]

    print(f"\n📂 Raw files found:")
    print(f"   Healthy  : {len(healthy_files)}")
    print(f"   Infected : {len(infected_files)}")

    if not healthy_files and not infected_files:
        print("\n❌ No images found in:")
        print(f"   {HEALTHY_RAW}")
        print(f"   {INFECTED_RAW}")
        print("\n   Run: python scripts/01_collect_dataset.py  first.")
        print("   Or place images manually in those directories.")
        sys.exit(1)

    # ── Split ──────────────────────────────────────────────────────────────
    h_split = split_files(healthy_files)
    i_split = split_files(infected_files)

    print(f"\n📊 Split breakdown (70/20/10):")
    for s in ["train", "val", "test"]:
        print(f"   {s:5s}: {len(h_split[s])} healthy + {len(i_split[s])} infected")

    # ── Annotate & copy ────────────────────────────────────────────────────
    total, skipped, verified = 0, 0, 0

    for split_name in ["train", "val", "test"]:
        print(f"\n🏷️  Processing {split_name} split …")

        # Healthy
        for idx, img_path in enumerate(h_split[split_name]):
            if not skip_verification and not is_cattle(img_path):
                print(f"   ✗ Rejected (non-cattle): {img_path.name}")
                skipped += 1
                continue
            label_lines = annotate_healthy(img_path)
            copy_image_and_label(img_path, split_name, label_lines,
                                 prefix=f"h_{idx:05d}_")
            total += 1
            verified += 1
            if total % 100 == 0:
                print(f"   … {total} images processed")

        # Infected
        for idx, img_path in enumerate(i_split[split_name]):
            if not skip_verification and not is_cattle(img_path):
                print(f"   ✗ Rejected (non-cattle): {img_path.name}")
                skipped += 1
                continue
            label_lines = pseudo_label_infected(img_path, lsd_model)
            copy_image_and_label(img_path, split_name, label_lines,
                                 prefix=f"i_{idx:05d}_")
            total += 1
            verified += 1
            if total % 100 == 0:
                print(f"   … {total} images processed")

    # ── Summary ────────────────────────────────────────────────────────────
    print("\n" + "─"*65)
    print(f"✅ Annotation complete!")
    print(f"   Total processed : {total}")
    print(f"   Rejected        : {skipped}")
    print(f"\n   Train set : {len(list(IMG_TRAIN.glob('*.jpg')))}")
    print(f"   Val   set : {len(list(IMG_VAL.glob('*.jpg')))}")
    print(f"   Test  set : {len(list(IMG_TEST.glob('*.jpg')))}")
    print("─"*65)
    print("➡️  Next step: python scripts/03_train_model.py")
    print("="*65 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Annotate and split LSD dataset")
    parser.add_argument("--skip-verification", action="store_true",
                        help="Skip cattle verification (faster, less safe)")
    args = parser.parse_args()
    annotate_and_split(skip_verification=args.skip_verification)
