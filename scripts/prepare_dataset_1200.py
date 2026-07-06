#!/usr/bin/env python3
"""
=============================================================================
  Script: prepare_dataset_1200.py
  Purpose: Download, clean, and organize exactly 1,200 cattle images
           (600 Healthy + 600 LSD) for YOLO11m training.

  SPLIT:   70% / 20% / 10%  (Train=840, Val=240, Test=120)
  PER CLASS per split:
    Train : 420 Healthy + 420 LSD
    Val   : 120 Healthy + 120 LSD
    Test  :  60 Healthy +  60 LSD

  SOURCES (all public, no API key needed for basic access):
    LSD     → Roboflow public datasets
    Healthy → Roboflow cattle breed datasets

  USAGE:
    python scripts/prepare_dataset_1200.py
    python scripts/prepare_dataset_1200.py --total 1000   # for 1,000 images
    python scripts/prepare_dataset_1200.py --total 1500   # for 1,500 images
=============================================================================
"""

import os
import sys
import json
import shutil
import random
import hashlib
import argparse
import urllib.request
from pathlib import Path
from datetime import datetime

# ── Configuration ─────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
IMAGES_DIR  = DATASET_DIR / "images"
LABELS_DIR  = DATASET_DIR / "labels"
DATA_YAML   = DATASET_DIR / "data.yaml"

# Public Roboflow dataset URLs (no API key needed for export links)
# These are the direct download links for public YOLOv8 format exports
ROBOFLOW_SOURCES = [
    # ── LSD infected cattle ────────────────────────────────────────────────
    {
        "name"    : "LSD-Detection-v1",
        "url"     : "https://universe.roboflow.com/ds/lumpy-skin-disease-yolo",
        "class"   : "lsd",
        "note"    : "Use Roboflow API or manual download",
    },
    # ── Healthy cattle ─────────────────────────────────────────────────────
    {
        "name"    : "Cattle-Breeds-v1",
        "url"     : "https://universe.roboflow.com/ds/cattle-breeds-yolo",
        "class"   : "healthy",
        "note"    : "Use Roboflow API or manual download",
    },
]

random.seed(42)   # Reproducible sampling

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 0 — Argument parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare 1,000–1,500 balanced LSD cattle dataset"
    )
    parser.add_argument(
        "--total", type=int, default=1200,
        help="Total images to use (default: 1200). Must be even. Min 1000, Max 1500."
    )
    parser.add_argument(
        "--roboflow-key", type=str, default="",
        help="Your Roboflow API key (from roboflow.com → Account → API Key)"
    )
    parser.add_argument(
        "--skip-download", action="store_true",
        help="Skip download (use images already in dataset/images/raw/)"
    )
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 1 — Download dataset via Roboflow
# ─────────────────────────────────────────────────────────────────────────────

def download_via_roboflow(api_key: str, target_per_class: int) -> bool:
    """Download datasets using Roboflow Python SDK."""
    try:
        from roboflow import Roboflow
    except ImportError:
        print("❌  roboflow not installed. Run: pip install roboflow")
        return False

    rf = Roboflow(api_key=api_key)
    raw_lsd     = IMAGES_DIR / "raw" / "lsd_infected"
    raw_healthy = IMAGES_DIR / "raw" / "healthy"
    raw_lsd.mkdir(parents=True, exist_ok=True)
    raw_healthy.mkdir(parents=True, exist_ok=True)

    success = True

    # ── Dataset 1: LSD infected cattle ────────────────────────────────────
    print("\n📥 Downloading LSD dataset from Roboflow...")
    try:
        # Public LSD dataset on Roboflow Universe
        project = rf.workspace("lumpy-skin").project("lumpy-skin-disease-detection")
        dataset = project.version(1).download("yolov8", location=str(raw_lsd / "_rf"))
        # Copy images from download to raw/lsd_infected
        rf_img = Path(str(raw_lsd / "_rf")) / "train" / "images"
        if rf_img.exists():
            for f in rf_img.glob("*.jpg"):
                shutil.copy(f, raw_lsd / f.name)
            for f in rf_img.glob("*.png"):
                shutil.copy(f, raw_lsd / f.name)
        print(f"✅ LSD images downloaded to {raw_lsd}")
    except Exception as e:
        print(f"⚠️  LSD dataset download failed: {e}")
        print("   Try alternative source...")
        success = _download_alternative_lsd(raw_lsd)

    # ── Dataset 2: Healthy cattle ──────────────────────────────────────────
    print("\n📥 Downloading healthy cattle dataset...")
    try:
        project = rf.workspace("cattle-detection").project("cattle-breed-identification")
        dataset = project.version(1).download("yolov8", location=str(raw_healthy / "_rf"))
        rf_img = Path(str(raw_healthy / "_rf")) / "train" / "images"
        if rf_img.exists():
            for f in rf_img.glob("*.jpg"):
                shutil.copy(f, raw_healthy / f.name)
            for f in rf_img.glob("*.png"):
                shutil.copy(f, raw_healthy / f.name)
        print(f"✅ Healthy images downloaded to {raw_healthy}")
    except Exception as e:
        print(f"⚠️  Healthy dataset download failed: {e}")
        print("   Try alternative source...")
        success = _download_alternative_healthy(raw_healthy)

    return success


def _download_alternative_lsd(dest: Path) -> bool:
    """Download LSD images from alternative public sources."""
    print("   Trying alternative LSD source (Open Images / direct URLs)...")
    # This is a fallback — in practice use Roboflow API
    print("   ⚠️  No alternative source configured.")
    print("   Please manually place LSD images in:")
    print(f"   {dest}")
    return False


def _download_alternative_healthy(dest: Path) -> bool:
    """Download healthy cattle images from alternative sources."""
    print("   Trying alternative healthy source...")
    print("   ⚠️  No alternative source configured.")
    print("   Please manually place healthy cattle images in:")
    print(f"   {dest}")
    return False


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 2 — Clean images (remove blurry, duplicates, corrupted)
# ─────────────────────────────────────────────────────────────────────────────

def compute_blur_score(img_path: Path) -> float:
    """Laplacian variance — higher = sharper. Threshold: 50."""
    try:
        import cv2
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return 0.0
        return float(cv2.Laplacian(img, cv2.CV_64F).var())
    except Exception:
        return 0.0


def file_hash(img_path: Path) -> str:
    """MD5 hash of file bytes for duplicate detection."""
    h = hashlib.md5()
    with open(img_path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def clean_folder(folder: Path, blur_threshold: float = 50.0) -> list:
    """
    Clean a folder of images. Returns list of valid image paths.
    Removes: corrupted, blurry (< threshold), duplicate (same hash).
    """
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
    images = []
    for ext in exts:
        images.extend(folder.glob(ext))
    images = sorted(images)

    seen_hashes = set()
    valid = []
    removed = {"corrupt": 0, "blur": 0, "dup": 0}

    for img in images:
        # 1. Corruption check
        try:
            from PIL import Image as PILImage
            with PILImage.open(str(img)) as im:
                im.verify()
        except Exception:
            removed["corrupt"] += 1
            continue

        # 2. Blur check
        blur = compute_blur_score(img)
        if blur < blur_threshold:
            removed["blur"] += 1
            continue

        # 3. Duplicate check
        fh = file_hash(img)
        if fh in seen_hashes:
            removed["dup"] += 1
            continue
        seen_hashes.add(fh)

        valid.append(img)

    print(f"   Total found   : {len(images)}")
    print(f"   Corrupted rm  : {removed['corrupt']}")
    print(f"   Blurry rm     : {removed['blur']}  (threshold={blur_threshold})")
    print(f"   Duplicates rm : {removed['dup']}")
    print(f"   Valid kept    : {len(valid)}")
    return valid


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 3 — Trim to target count + split (70/20/10)
# ─────────────────────────────────────────────────────────────────────────────

def make_whole_image_label(class_id: int, label_path: Path):
    """Create a YOLO label for a whole-image bounding box (no existing annotation)."""
    label_path.write_text(f"{class_id} 0.5 0.5 1.0 1.0\n")


def copy_with_label(src_img: Path, dst_img: Path, class_id: int,
                    lbl_dir: Path, idx: int, prefix: str):
    """Copy image and create/copy its label file."""
    shutil.copy2(str(src_img), str(dst_img))

    lbl_name = dst_img.stem + ".txt"
    dst_lbl  = lbl_dir / lbl_name

    # Try to find existing label in same folder
    src_lbl_candidates = [
        src_img.parent.parent / "labels" / src_img.with_suffix(".txt").name,
        src_img.parent / (src_img.stem + ".txt"),
    ]
    copied_lbl = False
    for c in src_lbl_candidates:
        if c.exists():
            content = c.read_text().strip()
            if content:
                # Rewrite class IDs to match our schema
                new_lines = []
                for line in content.splitlines():
                    parts = line.split()
                    if len(parts) >= 5:
                        parts[0] = str(class_id)
                        new_lines.append(" ".join(parts))
                dst_lbl.write_text("\n".join(new_lines) + "\n")
                copied_lbl = True
                break

    if not copied_lbl:
        make_whole_image_label(class_id, dst_lbl)


def organize_split(healthy_imgs: list, lsd_imgs: list,
                   n_per_class: dict, split: str):
    """
    Copy the specified number of healthy + LSD images into images/{split}
    and create matching labels in labels/{split}.
    n_per_class = {'healthy': int, 'lsd': int}
    """
    img_out = IMAGES_DIR / split
    lbl_out = LABELS_DIR / split
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    h_count = n_per_class["healthy"]
    l_count = n_per_class["lsd"]

    # Sample
    h_sample = healthy_imgs[:h_count]
    l_sample  = lsd_imgs[:l_count]

    copied = 0
    for i, img in enumerate(h_sample):
        dst = img_out / f"h_{i:05d}{img.suffix}"
        copy_with_label(img, dst, class_id=0, lbl_dir=lbl_out, idx=i, prefix="h")
        copied += 1

    for i, img in enumerate(l_sample):
        dst = img_out / f"i_{i:05d}{img.suffix}"
        copy_with_label(img, dst, class_id=1, lbl_dir=lbl_out, idx=i, prefix="i")
        copied += 1

    print(f"   {split:5s}: {h_count} Healthy + {l_count} LSD = {copied} images")
    return copied


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 4 — Trim existing dataset to target size
# ─────────────────────────────────────────────────────────────────────────────

def trim_existing_dataset(target_total: int):
    """
    If train/val/test already have images, trim them down to target_total.
    Keeps a balanced (50/50) healthy/LSD split with 70/20/10 ratio.
    """
    per_class  = target_total // 2
    n_train_c  = int(per_class * 0.70)
    n_val_c    = int(per_class * 0.20)
    n_test_c   = per_class - n_train_c - n_val_c

    print(f"\n✂️  Trimming existing dataset to {target_total} images...")
    print(f"   Per class: {per_class} ({n_train_c} train / {n_val_c} val / {n_test_c} test)")

    total_kept = 0

    for split in ["train", "val", "test"]:
        img_dir = IMAGES_DIR / split
        lbl_dir = LABELS_DIR / split

        if not img_dir.exists():
            continue

        exts = ["*.jpg", "*.jpeg", "*.png"]
        all_imgs = []
        for ext in exts:
            all_imgs.extend(img_dir.glob(ext))
        all_imgs = sorted(all_imgs)

        if not all_imgs:
            print(f"   {split}: empty — skipping")
            continue

        # Separate by class prefix
        h_imgs = [f for f in all_imgs if f.stem.startswith("h_")]
        i_imgs = [f for f in all_imgs if f.stem.startswith("i_")]

        # If no prefix-based separation, try label-based
        if not h_imgs and not i_imgs:
            h_imgs, i_imgs = [], []
            for img in all_imgs:
                lbl = lbl_dir / (img.stem + ".txt")
                if lbl.exists():
                    first_line = lbl.read_text().strip().split("\n")[0]
                    cls = first_line.split()[0] if first_line else "0"
                    if cls == "0":
                        h_imgs.append(img)
                    else:
                        i_imgs.append(img)
                else:
                    h_imgs.append(img)

        # Target per class for this split
        target_h = {"train": n_train_c, "val": n_val_c, "test": n_test_c}[split]
        target_i = {"train": n_train_c, "val": n_val_c, "test": n_test_c}[split]

        # Shuffle for random selection
        random.shuffle(h_imgs)
        random.shuffle(i_imgs)

        keep_h = h_imgs[:target_h]
        keep_i = i_imgs[:target_i]
        keep   = set(f.name for f in keep_h + keep_i)

        # Remove images not in keep set
        removed = 0
        for img in all_imgs:
            if img.name not in keep:
                img.unlink(missing_ok=True)
                lbl = lbl_dir / (img.stem + ".txt")
                lbl.unlink(missing_ok=True)
                removed += 1

        kept = len(keep_h) + len(keep_i)
        total_kept += kept
        print(f"   {split:5s}: kept {len(keep_h)}H + {len(keep_i)}I = {kept}  "
              f"(removed {removed})")

    return total_kept


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 5 — Update data.yaml
# ─────────────────────────────────────────────────────────────────────────────

def update_data_yaml(train_count: int, val_count: int, test_count: int):
    content = f"""# ─────────────────────────────────────────────────────────────────────────────
#  Lumpy Skin Disease (LSD) Detection — YOLO11m Dataset Configuration
#  PengwinTech Solutions | Academic Project 2026
# ─────────────────────────────────────────────────────────────────────────────

# Absolute path to the dataset root
path: {str(DATASET_DIR).replace(os.sep, '/')}

train: images/train
val:   images/val
test:  images/test

# Number of classes
nc: 2

# Class names — MUST match model.py class IDs exactly
names:
  0: Healthy
  1: LumpySkinDisease

# ─────────────────────────────────────────────────────────────────────────────
#  Dataset Split (auto-generated {datetime.now().strftime('%Y-%m-%d %H:%M')})
#    Train : {train_count} images  (70%)
#    Val   : {val_count} images  (20%)
#    Test  : {test_count} images  (10%)
#    Total : {train_count + val_count + test_count} images
# ─────────────────────────────────────────────────────────────────────────────
"""
    DATA_YAML.write_text(content, encoding="utf-8")
    print(f"\n✅ data.yaml updated: {DATA_YAML}")


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # Validate target
    if not (1000 <= args.total <= 1500):
        print(f"❌  --total must be between 1000 and 1500 (got {args.total})")
        sys.exit(1)

    if args.total % 2 != 0:
        args.total += 1  # Make even for balanced classes
        print(f"⚠️  Adjusted total to {args.total} (must be even for 50/50 balance)")

    per_class  = args.total // 2
    n_train_c  = int(per_class * 0.70)
    n_val_c    = int(per_class * 0.20)
    n_test_c   = per_class - n_train_c - n_val_c

    print("=" * 60)
    print("  🐄  LSD Dataset Preparation Script")
    print("=" * 60)
    print(f"  Target total   : {args.total} images")
    print(f"  Per class      : {per_class} (50% Healthy / 50% LSD)")
    print(f"  Train split    : {n_train_c * 2}  ({n_train_c}H + {n_train_c}I)")
    print(f"  Val   split    : {n_val_c * 2}  ({n_val_c}H + {n_val_c}I)")
    print(f"  Test  split    : {n_test_c * 2}  ({n_test_c}H + {n_test_c}I)")
    print("=" * 60)

    # ── Check if train/val/test already have images ────────────────────────
    existing_train = list((IMAGES_DIR / "train").glob("*.jpg")) + \
                     list((IMAGES_DIR / "train").glob("*.png")) \
                     if (IMAGES_DIR / "train").exists() else []

    if existing_train:
        print(f"\n📂 Found {len(existing_train)} existing images in train/")
        kept = trim_existing_dataset(args.total)
        # Recount after trim
        def count_split(s):
            d = IMAGES_DIR / s
            return len(list(d.glob("*.jpg")) + list(d.glob("*.png"))) if d.exists() else 0
        tr = count_split("train")
        va = count_split("val")
        te = count_split("test")
        print(f"\n✅ Dataset trimmed to {tr + va + te} images:")
        print(f"   Train={tr}  Val={va}  Test={te}")
        update_data_yaml(tr, va, te)
        return

    # ── No existing split — need raw images ────────────────────────────────
    raw_healthy = IMAGES_DIR / "raw" / "healthy"
    raw_lsd     = IMAGES_DIR / "raw" / "lsd_infected"

    existing_h = len(list(raw_healthy.glob("*.jpg")) +
                     list(raw_healthy.glob("*.png"))) if raw_healthy.exists() else 0
    existing_l = len(list(raw_lsd.glob("*.jpg")) +
                     list(raw_lsd.glob("*.png"))) if raw_lsd.exists() else 0

    print(f"\n📂 Raw images found: {existing_h} Healthy, {existing_l} LSD")

    # ── Download if needed ─────────────────────────────────────────────────
    if not args.skip_download and (existing_h < per_class or existing_l < per_class):
        if not args.roboflow_key:
            print("\n" + "=" * 60)
            print("  ⚠️  MANUAL DOWNLOAD REQUIRED")
            print("=" * 60)
            print("\nYour dataset/images/train, val, test folders are all empty.")
            print("You need to provide images before this script can organize them.")
            print()
            print("OPTION 1 — Roboflow (Recommended, Free):")
            print("  1. Go to https://roboflow.com → Sign up free")
            print("  2. Get your API key: Account → API Key")
            print("  3. Run: python scripts/prepare_dataset_1200.py --roboflow-key YOUR_KEY")
            print()
            print("OPTION 2 — Google Colab (Easiest):")
            print("  Use LSD_Training_Colab.ipynb — it downloads automatically!")
            print()
            print("OPTION 3 — Manual:")
            print(f"  Place healthy cattle images in: {raw_healthy}")
            print(f"  Place LSD cattle images in:     {raw_lsd}")
            print("  Then run this script again.")
            print()
            print("  Recommended public sources:")
            print("  • https://universe.roboflow.com/search?q=lumpy+skin+disease")
            print("  • https://universe.roboflow.com/search?q=cattle+detection")
            print("  • https://www.kaggle.com/search?q=lumpy+skin+disease")
            return
        else:
            download_via_roboflow(args.roboflow_key, per_class)

    # ── Re-check after download ────────────────────────────────────────────
    raw_healthy.mkdir(parents=True, exist_ok=True)
    raw_lsd.mkdir(parents=True, exist_ok=True)

    h_raw = sorted(list(raw_healthy.glob("*.jpg")) + list(raw_healthy.glob("*.png")))
    l_raw = sorted(list(raw_lsd.glob("*.jpg")) + list(raw_lsd.glob("*.png")))

    if not h_raw or not l_raw:
        print("\n❌ No images found. Please add images to raw/ folders and re-run.")
        return

    # ── Clean images ───────────────────────────────────────────────────────
    print("\n🧹 Cleaning healthy images...")
    h_clean = clean_folder(raw_healthy, blur_threshold=50.0)

    print("\n🧹 Cleaning LSD images...")
    l_clean = clean_folder(raw_lsd, blur_threshold=50.0)

    # ── Check we have enough ───────────────────────────────────────────────
    if len(h_clean) < per_class:
        print(f"\n⚠️  Only {len(h_clean)} healthy images after cleaning (need {per_class})")
        print("   Using all available healthy images.")
        per_class = min(len(h_clean), len(l_clean))
        n_train_c = int(per_class * 0.70)
        n_val_c   = int(per_class * 0.20)
        n_test_c  = per_class - n_train_c - n_val_c

    if len(l_clean) < per_class:
        print(f"\n⚠️  Only {len(l_clean)} LSD images after cleaning (need {per_class})")
        print("   Using all available LSD images.")
        per_class = min(len(h_clean), len(l_clean))
        n_train_c = int(per_class * 0.70)
        n_val_c   = int(per_class * 0.20)
        n_test_c  = per_class - n_train_c - n_val_c

    # ── Shuffle and split ──────────────────────────────────────────────────
    random.shuffle(h_clean)
    random.shuffle(l_clean)

    h_train = h_clean[:n_train_c]
    h_val   = h_clean[n_train_c : n_train_c + n_val_c]
    h_test  = h_clean[n_train_c + n_val_c : per_class]

    l_train = l_clean[:n_train_c]
    l_val   = l_clean[n_train_c : n_train_c + n_val_c]
    l_test  = l_clean[n_train_c + n_val_c : per_class]

    # ── Clear existing split folders ───────────────────────────────────────
    print("\n🗑️  Clearing old split folders...")
    for split in ["train", "val", "test"]:
        for d in [IMAGES_DIR / split, LABELS_DIR / split]:
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

    # ── Copy images into splits ────────────────────────────────────────────
    print("\n📁 Organizing into YOLO split format...")
    tr = organize_split(h_train, l_train, {"healthy": n_train_c, "lsd": n_train_c}, "train")
    va = organize_split(h_val,   l_val,   {"healthy": n_val_c,   "lsd": n_val_c},   "val")
    te = organize_split(h_test,  l_test,  {"healthy": n_test_c,  "lsd": n_test_c},  "test")

    total = tr + va + te
    print(f"\n   TOTAL: {total} images organized")

    # ── Update data.yaml ───────────────────────────────────────────────────
    update_data_yaml(tr, va, te)

    print("\n" + "=" * 60)
    print("  ✅  Dataset preparation complete!")
    print("=" * 60)
    print(f"  Train : {tr} images  ({int(tr/total*100)}%)")
    print(f"  Val   : {va} images  ({int(va/total*100)}%)")
    print(f"  Test  : {te} images  ({int(te/total*100)}%)")
    print(f"  Total : {total} images")
    print()
    print("  Next steps:")
    print("  1. Open LSD_Training_Colab.ipynb in Google Colab")
    print("  2. OR run: python scripts/03_train_model.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
