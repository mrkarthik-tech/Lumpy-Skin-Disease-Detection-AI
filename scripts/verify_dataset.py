#!/usr/bin/env python3
"""
=============================================================================
  Dataset Verification Utility
  Lumpy Skin Disease Detection | PengwinTech Solutions 2026
=============================================================================
PURPOSE:
  Quickly verify the state of the dataset — count images, labels, check for
  mismatches, and report whether training is ready to start.

USAGE:
  python scripts/verify_dataset.py
=============================================================================
"""

import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

def count_files(directory: Path, ext: str) -> int:
    if not directory.exists():
        return 0
    return len(list(directory.rglob(f"*.{ext}")))


def verify():
    print("\n" + "="*60)
    print("  🔍  Dataset Verification Report")
    print("="*60)

    splits = ["train", "val", "test"]

    total_images = 0
    total_labels = 0
    all_ok = True

    for split in splits:
        img_dir = BASE_DIR / "dataset" / "images" / split
        lbl_dir = BASE_DIR / "dataset" / "labels" / split

        n_jpg  = count_files(img_dir, "jpg")
        n_png  = count_files(img_dir, "png")
        n_imgs = n_jpg + n_png
        n_lbl  = count_files(lbl_dir, "txt")

        status = "✅" if n_imgs > 0 and n_lbl >= n_imgs * 0.9 else "⚠️"
        if n_imgs == 0:
            status = "❌"
            all_ok = False

        print(f"\n  {split.upper()} split  {status}")
        print(f"    Images : {n_imgs:,}  ({n_jpg} jpg + {n_png} png)")
        print(f"    Labels : {n_lbl:,}")
        if n_imgs > 0 and n_lbl < n_imgs:
            print(f"    ⚠️  {n_imgs - n_lbl} images may be missing labels")

        total_images += n_imgs
        total_labels += n_lbl

    # Raw dir
    raw_healthy  = BASE_DIR / "dataset" / "images" / "raw" / "healthy"
    raw_infected = BASE_DIR / "dataset" / "images" / "raw" / "lsd_infected"
    n_h = count_files(raw_healthy,  "jpg") + count_files(raw_healthy,  "png")
    n_i = count_files(raw_infected, "jpg") + count_files(raw_infected, "png")

    print(f"\n  RAW images (before split):")
    print(f"    Healthy  : {n_h:,}")
    print(f"    Infected : {n_i:,}")

    print(f"\n  TOTALS:")
    print(f"    Split images : {total_images:,}")
    print(f"    Split labels : {total_labels:,}")

    # Models
    print(f"\n  MODELS:")
    for m in ["lsd_detector.pt", "best.pt", "last.pt"]:
        p = BASE_DIR / "models" / m
        if p.exists():
            size_mb = p.stat().st_size / 1_048_576
            print(f"    ✅ {m} ({size_mb:.1f} MB)")
        else:
            print(f"    ❌ {m} — not found")
            all_ok = False

    print("\n" + "─"*60)
    if all_ok and total_images > 0:
        print("  🎉 Dataset is ready for training!")
        print("     Run: python scripts/03_train_model.py")
    elif total_images == 0:
        print("  ❌ No dataset found. Run the collection and annotation scripts first:")
        print("     1. python scripts/01_collect_dataset.py")
        print("     2. python scripts/02_annotate_dataset.py")
    else:
        print("  ⚠️  Dataset partially ready. Check warnings above.")
    print("="*60 + "\n")


if __name__ == "__main__":
    verify()
