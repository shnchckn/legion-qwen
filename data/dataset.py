"""
SynthScars Dataset loader for LEGION-Qwen.

Handles loading images, annotations (masks + explanations), and preprocessing
for both exp_only and loc_exp modes.

SynthScars annotation format (train.json / test.json):
[
  {
    "image": "xxx.jpg",
    "is_synthetic": true,
    "artifacts": [
      {
        "category": "physics" | "distortion" | "structure",
        "description": "The shadow direction is inconsistent...",
        "mask": [[x1,y1], [x2,y2], ...]   // polygon vertices
      },
      ...
    ],
    "explanation": "This image shows signs of AI generation because..."
  },
  ...
]
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import Qwen2_5_VLProcessor

from data.conversation import build_conversation, build_training_target
from data.inspect_annotations import load_and_normalize


class SynthScarsDataset(Dataset):
    """
    Dataset for SynthScars with support for explanation-only and
    localization+explanation modes.

    Automatically detects and normalizes annotation format via the
    adapter in inspect_annotations.py.
    """

    def __init__(
        self,
        json_path: str,
        image_dir: str,
        processor: Qwen2_5_VLProcessor,
        mode: str = "exp_only",
        split: str = "train",
        image_size: int = 448,
        mask_size: int = 256,
        max_seq_length: int = 2048,
        seg_token: str = "<SEG>",
        max_samples: int = 0,
    ):
        """
        Args:
            json_path:      Path to annotation JSON
            image_dir:      Path to image directory
            processor:      Qwen2.5-VL processor (tokenizer + image processor)
            mode:           "exp_only" or "loc_exp"
            split:          "train" or "test"
            image_size:     Image size for Qwen2.5-VL input
            mask_size:      Mask output size for localization
            max_seq_length: Maximum token sequence length
            seg_token:      Special segmentation token string
        """
        super().__init__()
        self.image_dir = image_dir
        self.processor = processor
        self.mode = mode
        self.split = split
        self.image_size = image_size
        self.mask_size = mask_size
        self.max_seq_length = max_seq_length
        self.seg_token = seg_token

        # Load and normalize annotations (auto-detects format)
        self.annotations = load_and_normalize(json_path)

        # Filter to only samples whose images exist
        existing = []
        for ann in self.annotations:
            img_path = os.path.join(self.image_dir, ann["image"])
            if os.path.exists(img_path):
                existing.append(ann)
        if len(existing) < len(self.annotations):
            print(f"[SynthScarsDataset] Warning: {len(self.annotations) - len(existing)} "
                  f"images not found, using {len(existing)} samples")
        self.annotations = existing

        if max_samples > 0:
            self.annotations = self.annotations[:max_samples]

        print(f"[SynthScarsDataset] Ready: {len(self.annotations)} samples "
              f"(mode={mode}, split={split})")

    def __len__(self) -> int:
        return len(self.annotations)

    def _load_image(self, image_name: str) -> Image.Image:
        """Load and return PIL image."""
        path = os.path.join(self.image_dir, image_name)
        image = Image.open(path).convert("RGB")
        return image

    def _create_masks_from_polygons(
        self,
        artifacts: List[dict],
        orig_h: int,
        orig_w: int,
    ) -> torch.Tensor:
        """
        Render polygon annotations into binary masks.

        Args:
            artifacts: list of artifact dicts with 'mask' polygon vertices
            orig_h, orig_w: original image dimensions

        Returns:
            masks: (N_artifacts, mask_size, mask_size) binary tensor
        """
        masks = []
        for art in artifacts:
            polygon = art.get("mask", art.get("polygon", []))
            if not polygon or len(polygon) < 3:
                # Empty mask if no polygon
                masks.append(torch.zeros(self.mask_size, self.mask_size))
                continue

            # Render polygon onto original-resolution mask, then resize
            mask_np = np.zeros((orig_h, orig_w), dtype=np.uint8)
            pts = np.array(polygon, dtype=np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(mask_np, [pts], 1)

            # Resize to mask_size
            mask_resized = cv2.resize(
                mask_np, (self.mask_size, self.mask_size),
                interpolation=cv2.INTER_NEAREST,
            )
            masks.append(torch.from_numpy(mask_resized).float())

        if len(masks) == 0:
            return torch.zeros(1, self.mask_size, self.mask_size)

        return torch.stack(masks, dim=0)

    def _preprocess_for_sam(self, image: Image.Image) -> torch.Tensor:
        """
        Preprocess image for SAM encoder input.
        Resize to 1024x1024 and normalize.
        """
        image_np = np.array(image.resize((1024, 1024)))
        # SAM normalization: ImageNet mean/std
        mean = np.array([123.675, 116.28, 103.53])
        std = np.array([58.395, 57.12, 57.375])
        image_np = (image_np.astype(np.float32) - mean) / std
        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).float()
        return image_tensor

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ann = self.annotations[idx]
        image_name = ann["image"]
        image = self._load_image(image_name)
        orig_w, orig_h = image.size

        artifacts = ann.get("artifacts", [])
        explanation = ann.get("explanation", "")

        # ─── Build conversation messages ───
        messages = build_conversation(self.mode)

        # ─── Build target response ───
        if self.split == "train":
            if self.mode == "loc_exp":
                target_text = build_training_target(
                    self.mode, explanation, artifacts
                )
            else:
                target_text = build_training_target(self.mode, explanation)

            # Append assistant response to messages
            messages.append({"role": "assistant", "content": target_text})

        # ─── Process with Qwen2.5-VL processor ───
        # Build the text from messages for the processor
        text_prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=(self.split != "train"),
        )

        inputs = self.processor(
            text=[text_prompt],
            images=[image],
            return_tensors="pt",
        )

        no_squeeze = {"pixel_values", "image_grid_thw"}
        item = {k: v if k in no_squeeze else v.squeeze(0)
                for k, v in inputs.items()}

        # ─── Create labels (mask non-target tokens with -100) ───
        if self.split == "train":
            input_ids = item["input_ids"]
            labels = input_ids.clone()

            # Find where the assistant response starts
            # Mask everything before the assistant response with -100
            # We approximate by finding the last occurrence of the assistant
            # header tokens in the tokenized sequence
            assistant_header = self.processor.tokenizer.encode(
                "assistant\n", add_special_tokens=False
            )
            # Simple heuristic: find the last "assistant" token position
            ids_list = input_ids.tolist()
            assistant_start = -1
            for i in range(len(ids_list) - len(assistant_header), -1, -1):
                if ids_list[i : i + len(assistant_header)] == assistant_header:
                    assistant_start = i + len(assistant_header)
                    break

            if assistant_start > 0:
                labels[:assistant_start] = -100
            # Also mask padding tokens
            labels[labels == self.processor.tokenizer.pad_token_id] = -100

            item["labels"] = labels

            n_sup = (labels!= -100).sum().item()
            n_tot = labels.numel()
            if assistant_start <= 0:
                print("assistant header not found")
            elif n_sup > n_tot:
                print("tokens/header matched in wrong place")

        # ─── Localization data (loc_exp mode) ───
        if self.mode == "loc_exp":
            # SAM-preprocessed image
            item["pixel_values_sam"] = self._preprocess_for_sam(image)

            # Ground truth masks
            if self.split == "train" and len(artifacts) > 0:
                gt_masks = self._create_masks_from_polygons(artifacts, orig_h, orig_w)
                item["gt_masks"] = gt_masks
            else:
                # Placeholder
                item["gt_masks"] = torch.zeros(1, self.mask_size, self.mask_size)

        # ─── Metadata ───
        item["image_name"] = image_name
        item["is_synthetic"] = ann.get("is_synthetic", True)

        return item


def collate_fn(batch: List[Dict]) -> Dict:
    """Collate with proper handling for every field type."""
    out = {}
    keys = batch[0].keys()

    for k in keys:
        vals = [b[k] for b in batch]

        if k in ("input_ids", "attention_mask", "labels"):
            max_len = max(t.shape[0] for t in vals)
            pad_val = -100 if k == "labels" else 0
            out[k] = torch.stack([
                torch.cat([t, torch.full((max_len - t.shape[0],), pad_val, dtype=t.dtype)])
                for t in vals
            ])

        elif k == "pixel_values":
            # (N_tiles, C, H, W) per sample — cat along tile dim
            out[k] = torch.cat(vals, dim=0)

        elif k == "image_grid_thw":
            # (N, 3) per sample — cat along dim 0
            normed = [t.unsqueeze(0) if t.dim() == 1 else t for t in vals]
            out[k] = torch.cat(normed, dim=0)

        elif k == "pixel_values_sam":
            # (3, 1024, 1024) per sample — stack
            out[k] = torch.stack(vals, dim=0)

        elif k == "gt_masks":
            # (N_seg, H, W) per sample — pad N_seg to max
            max_n = max(t.shape[0] for t in vals)
            H, W = vals[0].shape[-2:]
            padded = torch.zeros(len(batch), max_n, H, W)
            for i, t in enumerate(vals):
                padded[i, :t.shape[0]] = t
            out[k] = padded

        elif k == "image_name":
            out[k] = vals  # list of strings

        else:
            try:
                out[k] = torch.stack(vals)
            except (RuntimeError, TypeError):
                out[k] = vals

    return out
