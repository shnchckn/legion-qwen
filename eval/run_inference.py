"""
Batch inference script for LEGION-Qwen.

Generates explanations (and optionally masks) on a test set,
saving results for evaluation.

Usage:
    python eval/run_inference.py \
        --config configs/exp_only.yaml \
        --checkpoint outputs/exp_only/checkpoints/checkpoint-epoch15-stepbest \
        --output_dir outputs/exp_only/predictions
"""

import argparse
import json
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from model.legion_qwen import LegionQwen
from data.dataset import SynthScarsDataset, collate_fn
from data.conversation import build_conversation


def load_config(config_path: str) -> OmegaConf:
    """Load and merge configuration files."""
    cfg = OmegaConf.load(config_path)
    if "defaults" in cfg:
        base_dir = Path(config_path).parent
        base_cfg = OmegaConf.create({})
        for base in cfg.defaults:
            if isinstance(base, str):
                base_cfg = OmegaConf.merge(base_cfg, OmegaConf.load(base_dir / f"{base}.yaml"))
        cfg = OmegaConf.merge(base_cfg, cfg)
    return cfg


def load_model(config, checkpoint_path: str, device: torch.device) -> LegionQwen:
    """Load model with checkpoint weights."""
    inference_config = OmegaConf.merge(config, {"model": {"use_lora": False}})
    model = LegionQwen(inference_config)
    model = model.to(device)

    # Load LoRA weights
    lora_path = os.path.join(checkpoint_path, "qwen_lora")
    if os.path.exists(lora_path):
        from peft import PeftModel
        model.qwen_model = PeftModel.from_pretrained(
            model.qwen_model, lora_path
        ).to(device)
        print(f"Loaded LoRA adapter from {lora_path}")

    else:
        print("no lora adapter found")

    # Load extra components (projection, pixel decoder)
    extra_path = os.path.join(checkpoint_path, "extra_components.pt")
    if os.path.exists(extra_path):
        extra_state = torch.load(extra_path, map_location=device)
        model.load_state_dict(extra_state, strict=False)

    else:
        print("no extra components found")

    model.eval()
    return model


@torch.no_grad()
def run_inference(
    model: LegionQwen,
    dataloader: DataLoader,
    output_dir: str,
    device: torch.device,
    save_masks: bool = False,
):
    """
    Run inference on test set and save results.

    Saves:
      - predictions.json: [{image, explanation}, ...]
      - masks/ directory: predicted mask PNGs (loc_exp mode only)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if save_masks:
        mask_dir = output_dir / "masks"
        mask_dir.mkdir(exist_ok=True)

    predictions = []

    for batch in tqdm(dataloader, desc="Inference"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        pixel_values = batch.get("pixel_values")
        if pixel_values is not None:
            pixel_values = pixel_values.to(device, dtype=torch.bfloat16)
        image_grid_thw = batch.get("image_grid_thw")
        if image_grid_thw is not None:
            image_grid_thw = image_grid_thw.to(device)
        pixel_values_sam = batch.get("pixel_values_sam")
        if pixel_values_sam is not None:
            pixel_values_sam = pixel_values_sam.to(device, dtype=torch.float32)

        image_names = batch["image_name"]

        # Generate
        result = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_sam=pixel_values_sam,
            max_new_tokens=512,
            use_cache=True,
            do_sample=False,
            repetition_penalty=1.1
        )

        texts = result["text"]
        masks = result.get("masks")

        for i, (img_name, text) in enumerate(zip(image_names, texts)):
            # Clean up text
            clean_text = text.strip()

            pred_entry = {
                "image": img_name,
                "explanation": clean_text,
            }

            # Save masks
            if save_masks and masks is not None:
                base_name = os.path.splitext(img_name)[0]
                n_masks = masks.shape[1]
                mask_paths = []

                # Save per-artifact masks
                for j in range(n_masks):
                    mask_np = masks[i, j].cpu().numpy()
                    mask_uint8 = (mask_np * 255).astype(np.uint8)
                    artifact_path = mask_dir / f"{base_name}_mask{j}.png"
                    cv2.imwrite(str(artifact_path), mask_uint8)
                    mask_paths.append(str(artifact_path))

                # Save combined (union) mask for evaluation
                combined = np.zeros_like(masks[i, 0].cpu().numpy())
                for j in range(n_masks):
                    combined = np.maximum(combined, masks[i, j].cpu().numpy())
                combined_uint8 = (combined * 255).astype(np.uint8)
                combined_path = mask_dir / f"{base_name}_mask.png"
                cv2.imwrite(str(combined_path), combined_uint8)

                pred_entry["num_masks"] = n_masks
                pred_entry["mask_paths"] = mask_paths
                pred_entry["combined_mask_path"] = str(combined_path)

            predictions.append(pred_entry)

    # Save predictions
    pred_path = output_dir / "predictions.json"
    with open(pred_path, "w") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {len(predictions)} predictions to {pred_path}")

    return predictions


def main():
    parser = argparse.ArgumentParser(description="LEGION-Qwen Inference")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()

    config = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    print("Loading model...")
    model = load_model(config, args.checkpoint, device)

    # Build test dataset
    print("Loading test data...")
    test_dataset = SynthScarsDataset(
        json_path=config.data.test_json,
        image_dir=config.data.test_image_dir,
        processor=model.processor,
        mode=config.experiment.mode,
        split="test",
        image_size=config.data.image_size,
        mask_size=config.data.get("mask_size", 256),
        max_seq_length=config.data.max_seq_length,
        max_samples=1000
    )
#        max_samples=config.data.get("max_samples", 0),
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    # Run inference
    save_masks = config.experiment.mode == "loc_exp"
    run_inference(model, test_loader, args.output_dir, device, save_masks)

    print("Inference complete!")


if __name__ == "__main__":
    main()
