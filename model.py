"""
=============================================================================
  model.py — Inference Engine v9 (YOLO11m Edition)
  Lumpy Skin Disease Detection | PengwinTech Solutions 2026
=============================================================================
PIPELINE:
  1. Cattle Verifier  — YOLOv8n-COCO  (built-in, auto-downloaded)
  2. LSD Detector     — YOLO11m        (fine-tuned, models/lsd_detector.pt)

IMPROVEMENTS v9:
  • verify_cattle() now returns dict (was bool — caused KeyError in app.py)
  • annotated_image key unified with app.py (was annotated_path — caused KeyError)
  • CATTLE_COCO_CLASSES fixed: only class 19 (cow) — removed elephant/bear
  • LSD_CONF_THRESHOLD raised 0.10→0.15 (reduce false positives)
  • LSD_POSITIVE_CONF raised 0.20→0.25 (stricter positive classification)
  • Annotated images saved to uploads/ so result.html can find them
  • Warm-up uses a safe dummy array

OUTPUTS:
  predict(image_path) → {
      'result':          'Healthy' | 'Positive' | 'Uncertain',
      'confidence':      float  (0.0 – 1.0),
      'lesion_count':    int,
      'severity':        'None' | 'Mild' | 'Moderate' | 'Severe',
      'annotated_image': str  (filename inside static/uploads/),
      'notes':           str,
  }
  verify_cattle(image_path) → {
      'is_cattle':        bool,
      'confidence':       float,
      'detected_objects': list[str],
      'reason':           str,
  }
=============================================================================
"""

from __future__ import annotations

import os
import cv2
import time
import logging
import numpy as np
from pathlib import Path
from typing import Dict, Any

log = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / 'models'
UPLOAD_DIR = BASE_DIR / 'static' / 'uploads'   # annotated images go here too

for _d in (MODELS_DIR, UPLOAD_DIR):
    _d.mkdir(parents=True, exist_ok=True)

LSD_MODEL_PATH = MODELS_DIR / 'lsd_detector.pt'

# ── COCO cattle class (COCO class 19 = "cow") ─────────────────────────────────
# Only class 19 is a genuine cattle class. Do NOT include 20 (elephant) / 21 (bear).
CATTLE_COCO_CLASSES = {19}
CATTLE_KEYWORDS     = {'cow', 'cattle', 'bull', 'calf', 'ox', 'heifer'}

# Objects that should REJECT a non-cattle image if found without any cattle
NON_CATTLE_REJECT = {
    'dog', 'cat', 'horse', 'sheep', 'goat', 'person',
    'bird', 'car', 'truck', 'bus', 'airplane', 'motorcycle',
    'bicycle', 'elephant', 'zebra', 'giraffe', 'bear',
    'boat', 'train'
}

# ── Thresholds ─────────────────────────────────────────────────────────────────
CATTLE_CONF_THRESHOLD = 0.25   # min confidence to call it cattle
LSD_CONF_THRESHOLD    = 0.15   # min confidence for a detection box (raised from 0.10)
LSD_POSITIVE_CONF     = 0.25   # ≥ this → "Positive" (raised from 0.20)
LSD_UNCERTAIN_CONF    = 0.15   # ≥ this → "Uncertain"

# ── Global model handles (loaded once at startup) ──────────────────────────────
_verifier = None    # COCO model for cattle verification
_detector = None    # fine-tuned YOLO11m LSD model


# ─────────────────────────────────────────────────────────────────────────────
#  MODEL LOADING
# ─────────────────────────────────────────────────────────────────────────────

def _load_models() -> None:
    """Load both models into memory. Called once on first request."""
    global _verifier, _detector

    os.environ.setdefault('YOLO_VERBOSE', 'False')

    try:
        from ultralytics import YOLO

        # ── Verifier (COCO — auto-downloads yolov8n.pt if missing) ──────────
        if _verifier is None:
            log.info("Loading cattle verifier (YOLOv8n-COCO)...")
            _verifier = YOLO('yolov8n.pt')
            # Warm-up pass — suppresses first-run delay in Flask
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            _verifier.predict(dummy, verbose=False, conf=0.5)
            log.info("Cattle verifier ready.")

        # ── Detector (YOLO11m fine-tuned for LSD) ───────────────────────────
        if _detector is None:
            if not LSD_MODEL_PATH.exists():
                log.warning(
                    "lsd_detector.pt not found — disease detection disabled. "
                    "Train the model first (see LSD_Training_Colab.ipynb)."
                )
                return
            log.info(f"Loading LSD detector: {LSD_MODEL_PATH}")
            _detector = YOLO(str(LSD_MODEL_PATH))
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            _detector.predict(dummy, verbose=False, conf=LSD_CONF_THRESHOLD)
            log.info("LSD detector (YOLO11m) ready.")

    except ImportError:
        log.error("ultralytics not installed. Run: pip install ultralytics>=8.3.0")
    except Exception as e:
        log.error(f"Model load error: {e}")


def load_model():
    """Public alias for startup loading (called from app.py __main__)."""
    _load_models()


# ─────────────────────────────────────────────────────────────────────────────
#  CATTLE VERIFICATION
# ─────────────────────────────────────────────────────────────────────────────

def verify_cattle(image_path: str | Path) -> dict:
    """
    Verify that the uploaded image contains a cow/cattle.

    Returns dict:
        {
          'is_cattle':        bool,
          'confidence':       float (0-1),
          'detected_objects': list[str],
          'reason':           str
        }
    """
    _load_models()

    # ── No verifier available → fail-open ────────────────────────────────────
    if _verifier is None:
        return {
            'is_cattle':        True,
            'confidence':       0.5,
            'detected_objects': [],
            'reason':           'Verifier unavailable — skipped (fail-open)'
        }

    # ── Run COCO inference ────────────────────────────────────────────────────
    try:
        res = _verifier.predict(str(image_path), verbose=False,
                                conf=CATTLE_CONF_THRESHOLD)
    except Exception as e:
        log.error(f"Cattle verification error: {e}")
        return {
            'is_cattle':        True,    # fail-open: don't block on error
            'confidence':       0.5,
            'detected_objects': [],
            'reason':           f'Verification error — skipped: {e}'
        }

    # ── Parse detections ──────────────────────────────────────────────────────
    detected      = {}    # name → max_confidence
    cattle_conf   = 0.0
    non_cattle_set = set()

    if res and res[0].boxes and len(res[0].boxes) > 0:
        for box in res[0].boxes:
            cls_id   = int(box.cls[0])
            conf_val = float(box.conf[0])
            cls_name = _verifier.names.get(cls_id, 'unknown').lower()

            # Track max confidence per class
            detected[cls_name] = max(detected.get(cls_name, 0.0), conf_val)

        for name, conf_val in detected.items():
            is_cattle_class = (
                any(kw in name for kw in CATTLE_KEYWORDS)
            )
            if is_cattle_class:
                cattle_conf = max(cattle_conf, conf_val)
            if name in NON_CATTLE_REJECT:
                non_cattle_set.add(name)

    detected_list = list(detected.keys())

    # ── Decision logic ────────────────────────────────────────────────────────
    if cattle_conf >= CATTLE_CONF_THRESHOLD:
        return {
            'is_cattle':        True,
            'confidence':       round(cattle_conf, 4),
            'detected_objects': detected_list,
            'reason':           f'Cattle detected (conf={cattle_conf:.2f})'
        }

    if non_cattle_set and cattle_conf < 0.20:
        rejected = ', '.join(sorted(non_cattle_set))
        return {
            'is_cattle':        False,
            'confidence':       0.0,
            'detected_objects': detected_list,
            'reason':           f'Non-cattle objects detected: {rejected}'
        }

    # Nothing detected at all — allow through (may be a close-up skin shot)
    if not detected:
        return {
            'is_cattle':        True,
            'confidence':       0.30,
            'detected_objects': [],
            'reason':           'No objects detected — allowing close-up image'
        }

    # Mixed or ambiguous result
    return {
        'is_cattle':        False,
        'confidence':       0.0,
        'detected_objects': detected_list,
        'reason':           'Could not confirm cattle in image'
    }


# ─────────────────────────────────────────────────────────────────────────────
#  LSD DETECTION HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _run_lsd_detection(image_path: str | Path) -> tuple[str, float, int]:
    """
    Run YOLO11m LSD detector.
    Returns (class_name, confidence, lesion_count).
    """
    if _detector is None:
        return 'Healthy', 0.50, 0

    try:
        res = _detector.predict(str(image_path), verbose=False,
                                conf=LSD_CONF_THRESHOLD)

        if not res or not res[0].boxes or len(res[0].boxes) == 0:
            # No detections → try with augmentation for a second opinion
            res_aug = _detector.predict(str(image_path), verbose=False,
                                        conf=LSD_CONF_THRESHOLD * 0.6,
                                        augment=True)
            if res_aug and res_aug[0].boxes and len(res_aug[0].boxes) > 0:
                res = res_aug
            else:
                return 'Healthy', 0.50, 0

        boxes       = res[0].boxes
        class_names = _detector.names

        detections = []
        for box in boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            cls_nm = class_names.get(cls_id, 'Unknown')
            detections.append((cls_id, cls_nm, conf))

        if not detections:
            return 'Healthy', 0.50, 0

        detections.sort(key=lambda x: x[2], reverse=True)

        lsd_dets     = [d for d in detections if 'lump' in d[1].lower() or d[0] == 1]
        healthy_dets = [d for d in detections if d[0] == 0]

        if lsd_dets:
            return 'LumpySkinDisease', lsd_dets[0][2], len(lsd_dets)
        elif healthy_dets:
            return 'Healthy', healthy_dets[0][2], 0
        else:
            return detections[0][1], detections[0][2], 0

    except Exception as e:
        log.error(f"LSD detection error: {e}")
        return 'Healthy', 0.50, 0


def _calculate_severity(lesion_count: int, lsd_confidence: float) -> str:
    """Assign severity based on lesion count and confidence."""
    if lesion_count == 0:
        return 'None'
    elif lesion_count <= 2 or lsd_confidence < 0.35:
        return 'Mild'
    elif lesion_count <= 5 or lsd_confidence < 0.65:
        return 'Moderate'
    else:
        return 'Severe'


def _annotate_and_save(image_path: str | Path,
                       lsd_result: str,
                       confidence: float,
                       lesion_count: int,
                       original_filename: str) -> str:
    """
    Draw bounding boxes and a status banner on the image.
    Saves annotated file to static/uploads/ as 'annotated_<original_filename>'.
    Returns the filename (not full path) so app.py / result.html can use it.
    """
    out_filename = f"annotated_{original_filename}"
    out_path     = UPLOAD_DIR / out_filename

    try:
        img = cv2.imread(str(image_path))
        if img is None:
            log.warning(f"Could not read image for annotation: {image_path}")
            return original_filename    # fallback: show original

        h, w = img.shape[:2]

        # ── Draw YOLO detection boxes ─────────────────────────────────────────
        if _detector is not None:
            try:
                res = _detector.predict(str(image_path), verbose=False,
                                        conf=LSD_CONF_THRESHOLD)
                if res and res[0].boxes and len(res[0].boxes) > 0:
                    class_names = _detector.names
                    for box in res[0].boxes:
                        cls_id  = int(box.cls[0])
                        conf    = float(box.conf[0])
                        cls_nm  = class_names.get(cls_id, 'Unknown')
                        is_lsd  = 'lump' in cls_nm.lower() or cls_id == 1
                        color   = (0, 0, 220) if is_lsd else (40, 180, 40)

                        xyxy = box.xyxy[0].cpu().numpy().astype(int)
                        x1, y1, x2, y2 = xyxy
                        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

                        label = f'{cls_nm} {conf:.2f}'
                        (lw, lh), _ = cv2.getTextSize(
                            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                        cv2.rectangle(img, (x1, y1 - lh - 8), (x1 + lw + 6, y1), color, -1)
                        cv2.putText(img, label, (x1 + 3, y1 - 4),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                    (255, 255, 255), 1, cv2.LINE_AA)
            except Exception as e:
                log.warning(f"Box drawing skipped: {e}")

        # ── Status banner ─────────────────────────────────────────────────────
        banner_h = 52
        banner   = np.zeros((banner_h, w, 3), dtype=np.uint8)

        if lsd_result in ('LumpySkinDisease', 'Positive'):
            banner_color = (0, 0, 180)
            status_text  = (f'LUMPY SKIN DISEASE DETECTED  |  '
                            f'Conf: {confidence:.1%}  |  Lesions: {lesion_count}')
        elif lsd_result == 'Healthy':
            banner_color = (30, 140, 30)
            status_text  = f'HEALTHY CATTLE  |  Confidence: {confidence:.1%}'
        else:
            banner_color = (30, 130, 160)
            status_text  = f'UNCERTAIN — Recheck required  |  Conf: {confidence:.1%}'

        banner[:] = banner_color
        cv2.putText(banner, status_text, (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (255, 255, 255), 2, cv2.LINE_AA)

        annotated = np.vstack([banner, img])
        cv2.imwrite(str(out_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return out_filename

    except Exception as e:
        log.error(f"Annotation error: {e}")
        return original_filename


# ─────────────────────────────────────────────────────────────────────────────
#  PUBLIC API
# ─────────────────────────────────────────────────────────────────────────────

def predict(image_path: str | Path, original_filename: str = '') -> Dict[str, Any]:
    """
    Run full LSD detection pipeline on a cattle image.

    Args:
        image_path:         Full path to the uploaded image file.
        original_filename:  The filename as stored in DB (used for annotated name).
                            If empty, derived from image_path.

    Returns dict with keys:
        result, confidence, lesion_count, severity, annotated_image, notes
    """
    _load_models()
    t0 = time.time()

    if not original_filename:
        original_filename = Path(image_path).name

    # ── Step 1: Cattle verification ───────────────────────────────────────────
    cattle_info = verify_cattle(image_path)
    if not cattle_info['is_cattle']:
        return {
            'result':          'NotCattle',
            'confidence':      cattle_info['confidence'],
            'lesion_count':    0,
            'severity':        'None',
            'annotated_image': original_filename,
            'notes':           (
                'Not a cattle image — verification failed. '
                f"Detected: {', '.join(cattle_info['detected_objects']) or 'nothing'}."
            ),
        }

    # ── Step 2: LSD detection ────────────────────────────────────────────────
    raw_class, lsd_conf, lesion_count = _run_lsd_detection(image_path)

    # ── Step 3: Map to result label ──────────────────────────────────────────
    if 'lump' in raw_class.lower() or raw_class == 'LumpySkinDisease':
        result = 'Positive' if lsd_conf >= LSD_POSITIVE_CONF else 'Uncertain'
    else:
        result = 'Healthy'

    # ── Step 4: Severity ──────────────────────────────────────────────────────
    severity = _calculate_severity(
        lesion_count if result == 'Positive' else 0,
        lsd_conf
    )

    # ── Step 5: Notes ─────────────────────────────────────────────────────────
    notes_map = {
        'Positive':  (f'LSD detected with {lsd_conf:.1%} confidence. '
                      f'{lesion_count} lesion region(s) identified. '
                      'Isolate the animal and consult a veterinarian immediately.'),
        'Uncertain': (f'Inconclusive result ({lsd_conf:.1%} confidence). '
                      'Please consult a veterinarian for a physical examination.'),
        'Healthy':   (f'No LSD signs detected (confidence {lsd_conf:.1%}). '
                      'Continue routine monitoring.'),
    }
    notes = notes_map.get(result, '')

    # ── Step 6: Annotate image ────────────────────────────────────────────────
    annotated_image = _annotate_and_save(
        image_path, raw_class, lsd_conf, lesion_count, original_filename
    )

    elapsed = time.time() - t0
    log.info(
        f"predict() → result={result}, conf={lsd_conf:.3f}, "
        f"lesions={lesion_count}, time={elapsed:.2f}s"
    )

    return {
        'result':          result,
        'confidence':      round(lsd_conf, 4),
        'lesion_count':    lesion_count,
        'severity':        severity,
        'annotated_image': annotated_image,   # filename in static/uploads/
        'notes':           notes,
    }