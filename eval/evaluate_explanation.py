"""
Evaluate explanation generation quality.

Metrics:
  - ROUGE-L (precision, recall, F1)
  - CSS (Cosine Similarity Score)
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.metrics import (
    compute_rouge_l,
    compute_cosine_similarity,
    compute_detection_accuracy,
)


def main():
    parser = argparse.ArgumentParser(description="Evaluate explanation quality")
    parser.add_argument("--predictions", type=str, required=True,
                        help="Path to JSON with generated explanations")
    parser.add_argument("--references", type=str, required=True,
                        help="Path to ground truth annotation JSON")
    parser.add_argument("--css_model", type=str, default="all-MiniLM-L6-v2",
                        help="Sentence-transformers model for CSS")
    parser.add_argument("--output", type=str, default=None,
                        help="Path to save results JSON")
    parser.add_argument("--min_words", type=int, default=5,
                        help="Minimum words for an explanation to count as 'detected' "
                             "(length-based proxy, not real deepfake detection)")
    parser.add_argument("--min_chars", type=int, default=0,
                        help="Optional additional minimum-character threshold")
    args = parser.parse_args()

    # Load predictions: expected format [{"image": "x.jpg", "explanation": "..."}]
    with open(args.predictions) as f:
        preds = json.load(f)

    # Load references via the same normalizer the training pipeline uses
    from data.inspect_annotations import load_and_normalize
    refs = load_and_normalize(args.references)

    # Build lookup by image name.
    # Use artifact descriptions (what loc_exp is trained to produce)
    # when available, falling back to caption for exp_only.
    ref_lookup = {}
    for r in refs:
        artifacts = r.get("artifacts", [])
        if artifacts:
            # Join artifact descriptions — matches build_training_target output
            ref_lookup[r["image"]] = " ".join(
                a.get("description", "") for a in artifacts
            ).strip()
        else:
            ref_lookup[r["image"]] = r.get("explanation", "")

    pred_texts = []
    ref_texts = []
    for p in preds:
        img = p["image"]
        if img in ref_lookup and ref_lookup[img]:
            pred_texts.append(p["explanation"])
            ref_texts.append(ref_lookup[img])

    print(f"Evaluating {len(pred_texts)} samples...")

    # ROUGE-L
    rouge_results = compute_rouge_l(pred_texts, ref_texts)
    print(f"\nROUGE-L:")
    print(f"  Precision: {rouge_results['rouge_l_precision']:.4f}")
    print(f"  Recall:    {rouge_results['rouge_l_recall']:.4f}")
    print(f"  F1:        {rouge_results['rouge_l_f1']:.4f}")

    # CSS
    css_score = compute_cosine_similarity(pred_texts, ref_texts, args.css_model)
    print(f"\nCSS (Cosine Similarity Score): {css_score:.4f}")

    # Detection accuracy (length-based proxy — see utils/metrics.py)
    det = compute_detection_accuracy(
        pred_texts, min_words=args.min_words, min_chars=args.min_chars,
    )
    print(f"\nDetection accuracy (≥{args.min_words} words"
          f"{f', ≥{args.min_chars} chars' if args.min_chars else ''}):")
    print(f"  Detected:    {det['n_detected']}/{det['total']} "
          f"({det['detection_accuracy']*100:.1f}%)")
    print(f"  Word length: mean={det['word_len_mean']:.1f}  "
          f"median={det['word_len_median']:.1f}  "
          f"min={det['word_len_min']}  max={det['word_len_max']}")

    # Compile results
    results = {
        **rouge_results,
        "css": css_score,
        "detection": det,
        "num_samples": len(pred_texts),
    }

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {output_path}")

    return results


if __name__ == "__main__":
    main()
