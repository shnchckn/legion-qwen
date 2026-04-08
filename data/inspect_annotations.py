"""
SynthScars annotation loader.

JSON format: a list of single-key dicts, where each key is a string
index and the value contains the annotation:

[
  {
    "0": {
      "caption": "Upon examining the image...",
      "img_file_name": "fake_xxx.png",
      "refs": [
        {
          "sentence": "Female eyes in the picture",
          "explanation": "Swollen eyes and...",
          "bbox": null,
          "segmentation": [[x1,y1,x2,y2,...]]
        }
      ]
    }
  },
  { "1": { ... } },
  ...
]

Run standalone to inspect:
    python data/inspect_annotations.py data/SynthScars/train/annotations/train.json
"""

import json
import sys
from typing import List


def load_and_normalize(json_path: str) -> List[dict]:
    """
    Load a SynthScars annotation JSON and normalize every sample to:
        {
            "image": str,
            "is_synthetic": bool,
            "explanation": str,
            "artifacts": [
                {"polygon": [[x,y], ...], "category": str, "description": str}
            ]
        }
    """
    with open(json_path, "r") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array, got {type(data).__name__}")

    if len(data) == 0:
        print(f"[SynthScars] WARNING: empty JSON array in {json_path}")
        return []

    # Each element is a single-key dict like {"0": {actual data}}.
    # Unwrap to get the actual annotation dicts.
    entries = []
    for item in data:
        if isinstance(item, dict):
            for key, val in item.items():
                if isinstance(val, dict):
                    entries.append(val)

    if not entries:
        print(f"[SynthScars] WARNING: could not parse any entries from {json_path}")
        print(f"  First item type: {type(data[0])}")
        if isinstance(data[0], dict):
            print(f"  First item keys: {list(data[0].keys())}")
        return []

    first_keys = list(entries[0].keys())
    print(f"[SynthScars] Entry keys: {first_keys}")

    samples = []
    for entry in entries:
        image = entry.get("img_file_name", "")
        if not image:
            continue

        caption = entry.get("caption", "")

        artifacts = []
        for ref in entry.get("refs", []):
            # segmentation is [[x1,y1,x2,y2,...]] — flat coords in a list
            polygon = []
            seg = ref.get("segmentation", [])
            if seg and isinstance(seg, list) and len(seg) > 0:
                flat = seg[0] if isinstance(seg[0], list) else seg
                polygon = [[flat[i], flat[i + 1]]
                           for i in range(0, len(flat) - 1, 2)]

            artifacts.append({
                "polygon": polygon,
                "category": "",
                "description": ref.get("explanation", ref.get("sentence", "")),
            })

        samples.append({
            "image": image,
            "is_synthetic": True,
            "explanation": caption,
            "artifacts": artifacts,
        })

    print(f"[SynthScars] Loaded {len(samples)} samples from {json_path}")
    return samples


def main():
    if len(sys.argv) < 2:
        print("Usage: python data/inspect_annotations.py <path_to_json>")
        sys.exit(1)

    json_path = sys.argv[1]
    samples = load_and_normalize(json_path)

    n_synthetic = sum(1 for s in samples if s["is_synthetic"])
    n_real = len(samples) - n_synthetic
    n_with_artifacts = sum(1 for s in samples if s["artifacts"])
    n_with_explanation = sum(1 for s in samples if s["explanation"])
    total_artifacts = sum(len(s["artifacts"]) for s in samples)

    print(f"\n  Total samples:          {len(samples)}")
    print(f"  Synthetic / real:       {n_synthetic} / {n_real}")
    print(f"  With artifacts:         {n_with_artifacts}")
    print(f"  With explanation:       {n_with_explanation}")
    print(f"  Total artifact regions: {total_artifacts}")
    if n_with_artifacts:
        print(f"  Avg artifacts/sample:   {total_artifacts / n_with_artifacts:.1f}")

    if samples:
        s = samples[0]
        print(f"\n  First sample:")
        print(f"    image:        {s['image']}")
        print(f"    is_synthetic: {s['is_synthetic']}")
        exp = s["explanation"]
        print(f"    explanation:  {exp[:120]}{'...' if len(exp) > 120 else ''}")
        print(f"    artifacts:    {len(s['artifacts'])}")
        for i, a in enumerate(s["artifacts"][:3]):
            pts = len(a["polygon"])
            desc = a["description"]
            print(f"      [{i}] polygon_pts={pts}, "
                  f"desc={desc[:80]}{'...' if len(desc) > 80 else ''}")


if __name__ == "__main__":
    main()
