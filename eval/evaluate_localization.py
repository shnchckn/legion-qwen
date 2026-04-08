
"""
Evaluate artifact localization quality.

Metrics:
  - mIoU (mean IoU of foreground + background)
  - F1 score (pixel-level)
"""

import argparse
import json
import os
import sys
import re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from utils.metrics import compute_localization_metrics


def load_masks_from_predictions(pred_dir: str):
    """Load predicted combined masks from a directory of .png files.

    Expects combined masks named '{base_name}_mask.png' (one per image).
    Per-artifact masks named '{base_name}_mask{j}.png' are skipped here
    since evaluation compares against the combined GT mask.
    """
    masks = {}
    for f in sorted(os.listdir(pred_dir)):
        if not f.endswith(".png"):
            continue
        # Match combined masks (e.g. image001_mask.png) but not
        # per-artifact masks (e.g. image001_mask0.png)
        match = re.match(r"^(.+)_mask\.png$", f)
        if match:
            name = match.group(1)
            mask = cv2.imread(os.path.join(pred_dir, f), cv2.IMREAD_GRAYSCALE)
            mask = (mask > 127).astype(np.float32)
            masks[name] = mask
    return masks


def create_gt_mask(artifacts, h, w):
    """Create a combined GT mask from polygon annotations."""
    combined = np.zeros((h, w), dtype=np.uint8)
    for art in artifacts:
        polygon = art.get("mask", art.get("polygon", []))
        if polygon and len(polygon) >= 3:
            pts = np.array(polygon, dtype=np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(combined, [pts], 1)
    return combined.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Evaluate localization quality")
    parser.add_argument("--pred_dir", type=str, required=True,
                        help="Directory with predicted mask PNGs")
    parser.add_argument("--references", type=str, required=True,
                        help="Path to ground truth annotation JSON")
    parser.add_argument("--image_dir", type=str, required=True,
                        help="Path to image directory (for original dimensions)")
    parser.add_argument("--mask_size", type=int, default=256,
                        help="Size to resize masks for comparison")
    parser.add_argument("--output", type=str, default=None,
                        help="Path to save results JSON")
    args = parser.parse_args()

    # Load predictions
    pred_masks = load_masks_from_predictions(args.pred_dir)

    # Load references
    from data.inspect_annotations import load_and_normalize
    refs = load_and_normalize(args.references)

    pred_list = []
    gt_list = []

    for ref in refs:
        img_name = ref["image"]
        base_name = os.path.splitext(img_name)[0]

        if base_name not in pred_masks:
            continue

        # Get original image dimensions
        img_path = os.path.join(args.image_dir, img_name)
        if os.path.exists(img_path):
            img = cv2.imread(img_path)
            h, w = img.shape[:2]
        else:
            h, w = args.mask_size, args.mask_size

        # Create GT mask
        gt_mask = create_gt_mask(ref.get("artifacts", []), h, w)
        gt_mask = cv2.resize(gt_mask, (args.mask_size, args.mask_size),
                             interpolation=cv2.INTER_NEAREST)

        # Resize prediction to same size
        pred_mask = cv2.resize(pred_masks[base_name],
                               (args.mask_size, args.mask_size),
                               interpolation=cv2.INTER_NEAREST)

        pred_list.append(pred_mask)
        gt_list.append(gt_mask)

    print(f"Evaluating {len(pred_list)} mask pairs...")

    results = compute_localization_metrics(pred_list, gt_list)

    print(f"\nLocalization Results:")
    print(f"  mIoU:   {results['miou']:.4f}")
    print(f"  FG IoU: {results['fg_iou']:.4f}")
    print(f"  BG IoU: {results['bg_iou']:.4f}")
    print(f"  F1:     {results['f1']:.4f}")

    results["num_samples"] = len(pred_list)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {output_path}")

    return results


if __name__ == "__main__":
    main()
