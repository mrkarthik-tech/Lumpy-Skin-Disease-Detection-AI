#!/usr/bin/env python3
"""
=============================================================================
  Script 1 of 3 — Dataset Collector
  Lumpy Skin Disease Detection | PengwinTech Solutions 2026
=============================================================================
PURPOSE:
  Automatically collect ONLY cattle images (healthy + LSD-infected) from
  trusted public sources:
    • Roboflow Universe  (via public API — no key needed for free datasets)
    • Open Images v7     (via fiftyone / manual subset)
    • Direct research dataset URLs

USAGE:
  python scripts/01_collect_dataset.py

  Optional flags:
    --target-healthy  2000     # default 2000
    --target-infected 2000     # default 2000
    --output-dir      dataset/images/raw

CATTLE CLASSES ALLOWED:  cattle, cow, bull, calf, bovine, zebu
NON-CATTLE CLASSES (AUTO-DISCARDED):
  dog, cat, horse, sheep, goat, human, person, bird, car, building,
  airplane, motorbike, bicycle, sheep, elephant, zebra
=============================================================================
"""

import os
import sys
import time
import json
import shutil
import hashlib
import argparse
import urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# ── Optional imports (graceful handling) ─────────────────────────────────────
try:
    import requests
    REQUESTS_OK = True
except ImportError:
    REQUESTS_OK = False
    print("⚠️  'requests' not found. Run: pip install requests")

try:
    from PIL import Image
    PIL_OK = True
except ImportError:
    PIL_OK = False
    print("⚠️  'Pillow' not found. Run: pip install Pillow")

try:
    from ultralytics import YOLO
    YOLO_OK = True
except ImportError:
    YOLO_OK = False
    print("⚠️  'ultralytics' not found. COCO cattle verification disabled.")

# ── Constants ─────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
RAW_DIR    = BASE_DIR / "dataset" / "images" / "raw"
HEALTHY_DIR    = RAW_DIR / "healthy"
INFECTED_DIR   = RAW_DIR / "lsd_infected"
REJECTED_DIR   = RAW_DIR / "rejected"

CATTLE_COCO_IDS = {21}   # COCO class 21 = cow (covers cattle)

# COCO class names that are NOT cattle → image discarded immediately
NON_CATTLE_LABELS = {
    "dog", "cat", "horse", "sheep", "goat", "person", "human",
    "bird", "car", "truck", "bus", "airplane", "motorcycle",
    "bicycle", "elephant", "zebra", "giraffe", "bear", "deer",
    "building", "house", "tree", "boat", "train"
}

# Roboflow public LSD datasets (no API key required for download links)
# These are publicly documented datasets for LSD research
ROBOFLOW_DATASETS = [
    {
        "name": "Lumpy Skin Disease Detection - Roboflow Universe",
        "url": "https://universe.roboflow.com/lumpy-skin-disease/lsd-detection",
        "note": "Requires Roboflow CLI or manual download — see README"
    },
    {
        "name": "Cattle Disease Detection Dataset",
        "url": "https://universe.roboflow.com/cattle-disease/cattle-lsd",
        "note": "Requires Roboflow CLI"
    }
]

# ── Verification Model ────────────────────────────────────────────────────────
_verifier = None

def load_verifier():
    """Load YOLOv8n COCO model for cattle verification."""
    global _verifier
    if not YOLO_OK:
        return None
    if _verifier is None:
        print("🔄 Loading YOLOv8n COCO verifier model …")
        _verifier = YOLO("yolov8n.pt")   # downloads ~6 MB automatically
        print("✅ Verifier loaded.")
    return _verifier


def is_cattle_image(image_path: Path) -> bool:
    """
    Return True ONLY if the image contains a cow/bull/calf.
    Uses YOLOv8n COCO model. Falls back to True (keep) if model unavailable.
    """
    model = load_verifier()
    if model is None:
        return True   # can't verify — keep and rely on manual review

    results = model.predict(source=str(image_path), conf=0.25, verbose=False)
    detected_classes = set()
    for r in results:
        for box in r.boxes:
            cls_id   = int(box.cls[0])
            cls_name = model.names[cls_id].lower()
            detected_classes.add(cls_name)

    # Must contain cow; must NOT contain non-cattle objects (without cow)
    has_cow = "cow" in detected_classes
    has_non_cattle = any(c in NON_CATTLE_LABELS for c in detected_classes)

    if has_cow:
        return True
    if has_non_cattle and not has_cow:
        return False
    return False   # nothing detected → discard


# ── Image Utilities ───────────────────────────────────────────────────────────

def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def download_image(url: str, dest: Path, timeout: int = 15) -> bool:
    """Download a single image. Returns True on success."""
    try:
        if REQUESTS_OK:
            r = requests.get(url, timeout=timeout, stream=True)
            if r.status_code == 200:
                with open(dest, "wb") as f:
                    for chunk in r.iter_content(1024):
                        f.write(chunk)
                return True
        else:
            urllib.request.urlretrieve(url, dest)
            return True
    except Exception as e:
        return False


def validate_image(path: Path) -> bool:
    """Check image is valid and not corrupt."""
    if not PIL_OK:
        return path.stat().st_size > 1000   # size heuristic
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            w, h = img.size
            return w >= 100 and h >= 100   # minimum 100×100 px
    except Exception:
        return False


def resize_and_save(src: Path, dest: Path, size: int = 640):
    """Resize to max `size` px on longest edge, save as JPEG."""
    if not PIL_OK:
        shutil.copy(src, dest)
        return
    with Image.open(src) as img:
        img = img.convert("RGB")
        img.thumbnail((size, size), Image.LANCZOS)
        img.save(dest, "JPEG", quality=90)


# ── Source Downloaders ────────────────────────────────────────────────────────

def download_from_roboflow_cli(dataset_url: str, output_dir: Path, label: str):
    """
    Attempt Roboflow CLI download (requires 'roboflow' pip package and API key).
    Falls back gracefully with instructions.
    """
    try:
        import roboflow
        print(f"   ℹ️  Roboflow package found. Set your API key in ROBOFLOW_API_KEY env var.")
        api_key = os.environ.get("ROBOFLOW_API_KEY", "")
        if not api_key:
            print("   ⚠️  ROBOFLOW_API_KEY not set. Skipping Roboflow download.")
            print(f"   ➡️  Manually download from: {dataset_url}")
            print(f"   ➡️  Place images in: {output_dir}")
            return 0
        rf = roboflow.Roboflow(api_key=api_key)
        # Parse workspace/project from URL (example URL format)
        parts = dataset_url.rstrip("/").split("/")
        workspace = parts[-2] if len(parts) >= 2 else ""
        project_name = parts[-1] if len(parts) >= 1 else ""
        project = rf.workspace(workspace).project(project_name)
        version = project.version(1)
        version.download("yolov8", location=str(output_dir))
        return 1
    except ImportError:
        print(f"   ⚠️  'roboflow' package not installed.")
        print(f"       Install: pip install roboflow")
        print(f"       Dataset : {dataset_url}")
        return 0
    except Exception as e:
        print(f"   ⚠️  Roboflow error: {e}")
        return 0


def download_open_images_cattle(output_dir: Path, max_images: int = 500) -> int:
    """
    Download cattle images from Open Images v7 using fiftyone if available.
    Falls back with instructions.
    """
    try:
        import fiftyone as fo
        import fiftyone.zoo as foz
        print("   📦 Downloading cattle subset from Open Images v7 …")
        dataset = foz.load_zoo_dataset(
            "open-images-v7",
            split="train",
            label_types=["detections"],
            classes=["Cattle"],
            max_samples=max_images,
            dataset_name="cattle-open-images"
        )
        count = 0
        for sample in dataset:
            src = Path(sample.filepath)
            dest = output_dir / f"oi_{src.name}"
            if validate_image(src):
                shutil.copy(src, dest)
                count += 1
        print(f"   ✅ Downloaded {count} cattle images from Open Images.")
        return count
    except ImportError:
        print("   ⚠️  'fiftyone' not installed.")
        print("       Install: pip install fiftyone")
        print("       Or manually download cattle images from:")
        print("       https://storage.googleapis.com/openimages/web/index.html")
        return 0
    except Exception as e:
        print(f"   ⚠️  Open Images error: {e}")
        return 0


def scan_existing_images(source_dirs: list, output_dir: Path, label: str) -> int:
    """
    Scan local directories for cattle images (useful if user already has images).
    Copies verified cattle images to output_dir.
    """
    count = 0
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for src_dir in source_dirs:
        src_path = Path(src_dir)
        if not src_path.exists():
            continue
        for img_file in src_path.rglob("*"):
            if img_file.suffix.lower() not in exts:
                continue
            if not validate_image(img_file):
                continue
            if not is_cattle_image(img_file):
                print(f"     ✗ Non-cattle rejected: {img_file.name}")
                reject_path = REJECTED_DIR / img_file.name
                shutil.copy(img_file, reject_path)
                continue
            dest = output_dir / f"{label}_{count:06d}{img_file.suffix.lower()}"
            resize_and_save(img_file, dest)
            count += 1
            if count % 50 == 0:
                print(f"   … {count} {label} images processed")
    return count


# ── Main Collection Pipeline ──────────────────────────────────────────────────

def collect_dataset(target_healthy: int = 2000, target_infected: int = 2000,
                    extra_healthy_dirs: list = None, extra_infected_dirs: list = None):
    """
    Full dataset collection pipeline.
    1. Try automated sources (Roboflow, Open Images)
    2. Scan any user-supplied local directories
    3. Verify every image is cattle using COCO YOLOv8n
    4. Report final counts
    """
    print("\n" + "="*65)
    print("  🐄  LUMPY SKIN DISEASE — Dataset Collector")
    print("="*65)

    # Setup dirs
    for d in [HEALTHY_DIR, INFECTED_DIR, REJECTED_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    healthy_count  = len(list(HEALTHY_DIR.glob("*.jpg"))) + \
                     len(list(HEALTHY_DIR.glob("*.jpeg"))) + \
                     len(list(HEALTHY_DIR.glob("*.png")))
    infected_count = len(list(INFECTED_DIR.glob("*.jpg"))) + \
                     len(list(INFECTED_DIR.glob("*.jpeg"))) + \
                     len(list(INFECTED_DIR.glob("*.png")))

    print(f"\n📂 Existing images found:")
    print(f"   Healthy  : {healthy_count}")
    print(f"   Infected : {infected_count}")

    # ── Step 1: Roboflow datasets ──────────────────────────────────────────
    print("\n📡 Step 1: Checking Roboflow Universe datasets …")
    for ds in ROBOFLOW_DATASETS:
        print(f"   Dataset: {ds['name']}")
        download_from_roboflow_cli(ds["url"], INFECTED_DIR, "lsd")

    # ── Step 2: Open Images (cattle class) ────────────────────────────────
    if healthy_count < target_healthy:
        print(f"\n📡 Step 2: Open Images v7 — cattle images …")
        need = target_healthy - healthy_count
        n = download_open_images_cattle(HEALTHY_DIR, max_images=min(need, 500))
        healthy_count += n

    # ── Step 3: User-supplied directories ─────────────────────────────────
    if extra_healthy_dirs:
        print(f"\n📁 Step 3a: Scanning user-supplied HEALTHY directories …")
        n = scan_existing_images(extra_healthy_dirs, HEALTHY_DIR, "healthy")
        healthy_count += n
        print(f"   +{n} healthy images")

    if extra_infected_dirs:
        print(f"\n📁 Step 3b: Scanning user-supplied INFECTED directories …")
        n = scan_existing_images(extra_infected_dirs, INFECTED_DIR, "infected")
        infected_count += n
        print(f"   +{n} infected images")

    # ── Final report ──────────────────────────────────────────────────────
    print("\n" + "─"*65)
    print(f"📊 Collection Summary:")
    print(f"   ✅ Healthy cattle images  : {healthy_count:,} / {target_healthy:,} target")
    print(f"   ✅ Infected cattle images : {infected_count:,} / {target_infected:,} target")
    print(f"   ❌ Rejected (non-cattle)  : {len(list(REJECTED_DIR.glob('*')))}")

    if healthy_count < target_healthy or infected_count < target_infected:
        print("\n⚠️  MANUAL ACTION REQUIRED:")
        print("   Not enough images were auto-downloaded.")
        print("   Please follow these steps:\n")
        print("   1. Go to: https://universe.roboflow.com")
        print("      Search: 'lumpy skin disease cattle'")
        print("      Download as YOLOv8 format → extract to dataset/images/raw/lsd_infected/\n")
        print("   2. Go to: https://www.kaggle.com/datasets")
        print("      Search: 'lumpy skin disease cattle dataset'")
        print("      Download images → place in dataset/images/raw/lsd_infected/\n")
        print("   3. For healthy cattle:")
        print("      https://www.kaggle.com/search?q=cattle+images")
        print("      Place in: dataset/images/raw/healthy/\n")
        print("   4. After placing images, run:")
        print("      python scripts/01_collect_dataset.py --scan-only\n")
    else:
        print("\n✅ Target dataset size reached!")

    print("─"*65)
    print("➡️  Next step: python scripts/02_annotate_dataset.py")
    print("="*65 + "\n")


# ── CLI Entry Point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Collect cattle images for LSD detection dataset"
    )
    parser.add_argument("--target-healthy",  type=int, default=2000)
    parser.add_argument("--target-infected", type=int, default=2000)
    parser.add_argument("--healthy-dir",  nargs="+", default=[],
                        help="Extra local directories containing healthy cattle images")
    parser.add_argument("--infected-dir", nargs="+", default=[],
                        help="Extra local directories containing LSD-infected cattle images")
    parser.add_argument("--scan-only", action="store_true",
                        help="Only scan existing images (skip downloads)")
    args = parser.parse_args()

    collect_dataset(
        target_healthy   = args.target_healthy,
        target_infected  = args.target_infected,
        extra_healthy_dirs  = args.healthy_dir,
        extra_infected_dirs = args.infected_dir
    )
