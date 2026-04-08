"""
Unified training script for LEGION-Qwen.

"""
import argparse
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, DistributedSampler
from transformers import get_scheduler

from model.legion_qwen import LegionQwen
from data.dataset import SynthScarsDataset, collate_fn
from utils.dist_utils import (
    setup_distributed,
    cleanup_distributed,
    is_main_process,
    set_seed,
    print_rank0,
)


def load_config(config_path: str) -> OmegaConf:
    """Load and merge configuration files."""
    cfg = OmegaConf.load(config_path)

    # If config specifies a base, merge with it
    if "defaults" in cfg:
        base_names = cfg.defaults
        base_dir = Path(config_path).parent
        base_cfg = OmegaConf.create({})
        for base in base_names:
            if isinstance(base, str):
                base_path = base_dir / f"{base}.yaml"
                base_cfg = OmegaConf.merge(base_cfg, OmegaConf.load(base_path))
        cfg = OmegaConf.merge(base_cfg, cfg)

    return cfg


def build_optimizer(model: LegionQwen, config) -> torch.optim.Optimizer:
    """Build optimizer with separate parameter groups."""
    # Separate params: LoRA params, projection params, decoder params
    lora_params = []
    projection_params = []
    decoder_params = []
    other_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "lora" in name:
            lora_params.append(param)
        elif "lp_projection" in name:
            projection_params.append(param)
        elif "pixel_decoder" in name:
            decoder_params.append(param)
        else:
            other_params.append(param)

    param_groups = [
        {"params": lora_params, "lr": config.training.learning_rate, "name": "lora"},
        {"params": projection_params, "lr": config.training.learning_rate, "name": "projection"},
        {"params": decoder_params, "lr": config.training.learning_rate * 2, "name": "decoder"},
        {"params": other_params, "lr": config.training.learning_rate, "name": "other"},
    ]

    # Filter empty groups
    param_groups = [g for g in param_groups if len(g["params"]) > 0]

    optimizer = torch.optim.AdamW(
        param_groups,
        weight_decay=config.training.weight_decay,
    )
    return optimizer


def train_epoch(
    model: LegionQwen,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    config,
    scaler=None,
):
    """Run one training epoch."""
    model.train()
    total_loss = 0.0
    total_ce = 0.0
    total_bce = 0.0
    total_dice = 0.0
    num_steps = 0

    for step, batch in enumerate(dataloader):
        # Move tensors to device
        device = next(model.parameters()).device
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch.get("labels")
        if labels is not None:
            labels = labels.to(device)

        # Handle Qwen2.5-VL pixel values
        pixel_values = batch.get("pixel_values")
        if pixel_values is not None:
            pixel_values = pixel_values.to(device, dtype=torch.bfloat16)
        image_grid_thw = batch.get("image_grid_thw")
        if image_grid_thw is not None:
            image_grid_thw = image_grid_thw.to(device)

        # SAM inputs (loc_exp mode)
        pixel_values_sam = batch.get("pixel_values_sam")
        if pixel_values_sam is not None:
            pixel_values_sam = pixel_values_sam.to(device, dtype=torch.float32)
        gt_masks = batch.get("gt_masks")
        if gt_masks is not None:
            gt_masks = gt_masks.to(device)

        # Forward
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=config.training.bf16):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                labels=labels,
                pixel_values_sam=pixel_values_sam,
                gt_masks=gt_masks,
            )

        loss = outputs.loss / config.training.gradient_accumulation_steps

        # Backward
        loss.backward()

        # Gradient accumulation
        if (step + 1) % config.training.gradient_accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.training.max_grad_norm
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        # Logging
        total_loss += outputs.loss.item()
        total_ce += outputs.ce_loss.item() if outputs.ce_loss is not None else 0
        total_bce += outputs.bce_loss.item() if outputs.bce_loss is not None else 0
        total_dice += outputs.dice_loss.item() if outputs.dice_loss is not None else 0
        num_steps += 1

        if (step + 1) % config.training.logging.log_interval == 0 and is_main_process():
            avg_loss = total_loss / num_steps
            avg_ce = total_ce / num_steps
            avg_bce = total_bce / num_steps
            avg_dice = total_dice / num_steps
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"  Epoch {epoch} | Step {step+1}/{len(dataloader)} | "
                f"Loss: {avg_loss:.4f} (CE: {avg_ce:.4f}, "
                f"BCE: {avg_bce:.4f}, Dice: {avg_dice:.4f}) | "
                f"LR: {lr:.2e}"
            )

        # Save checkpoint
        if (
            (step + 1) % config.training.logging.save_interval == 0
            and is_main_process()
        ):
            save_checkpoint(model, optimizer, epoch, step, config)

    return total_loss / max(num_steps, 1)


def save_checkpoint(model, optimizer, epoch, step, config):
    """Save model checkpoint."""
    output_dir = Path(config.training.logging.output_dir) / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)

    ckpt_name = f"checkpoint-epoch{epoch}-step{step}"
    ckpt_path = output_dir / ckpt_name

    # For LoRA models, save only the adapter weights
    if hasattr(model, "qwen_model") and hasattr(model.qwen_model, "save_pretrained"):
        model.qwen_model.save_pretrained(str(ckpt_path / "qwen_lora"))
    elif hasattr(model, "module"):
        # DDP wrapped
        unwrapped = model.module
        if hasattr(unwrapped, "qwen_model"):
            unwrapped.qwen_model.save_pretrained(str(ckpt_path / "qwen_lora"))

    # Save extra components (projection, decoder)
    extra_state = {}
    state_dict = model.state_dict() if not hasattr(model, "module") else model.module.state_dict()
    for key, val in state_dict.items():
        if "lp_projection" in key or "pixel_decoder" in key:
            extra_state[key] = val.cpu()

    if extra_state:
        torch.save(extra_state, ckpt_path / "extra_components.pt")

    # Save optimizer state
    torch.save(optimizer.state_dict(), ckpt_path / "optimizer.pt")

    print_rank0(f"  Checkpoint saved to {ckpt_path}")


def main():
    parser = argparse.ArgumentParser(description="LEGION-Qwen Training")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument("--local_rank", type=int, default=-1, help="Local rank (set by torchrun)")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--dry_run", action="store_true",
                        help="Run 2 training steps then exit. "
                             "Validates data loading, forward/backward pass, "
                             "and reports GPU memory usage.")
    args = parser.parse_args()

    # ─── Config ───
    config = load_config(args.config)
    print_rank0(f"Config loaded: {config.experiment.name} (mode={config.experiment.mode})")

    # ─── Distributed setup ───
    rank, world_size, local_rank = setup_distributed()
    set_seed(config.training.seed + rank)
    device = torch.device(f"cuda:{local_rank}")

    print_rank0(f"Distributed: rank={rank}, world_size={world_size}, local_rank={local_rank}")

    # ─── Model ───
    print_rank0("Building model...")
    model = LegionQwen(config)
    model = model.to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print_rank0(f"Total params: {total_params:,} | Trainable: {trainable_params:,} "
                f"({100 * trainable_params / total_params:.2f}%)")

    # ─── Dataset ───
    print_rank0("Loading dataset...")
    train_dataset = SynthScarsDataset(
        json_path=config.data.train_json,
        image_dir=config.data.train_image_dir,
        processor=model.processor,
        mode=config.experiment.mode,
        split="train",
        image_size=config.data.image_size,
        mask_size=config.data.get("mask_size", 256),
        max_seq_length=config.data.max_seq_length,
        max_samples=config.data.get("max_samples", 0),
    )

    # Distributed sampler
    if world_size > 1:
        train_sampler = DistributedSampler(
            train_dataset, num_replicas=world_size, rank=rank, shuffle=True
        )
    else:
        train_sampler = None

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size_per_gpu,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=config.data.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True,
    )

    # ─── Optimizer & Scheduler ───
    optimizer = build_optimizer(model, config)

    num_training_steps = (
        len(train_loader) // config.training.gradient_accumulation_steps
    ) * config.training.epochs

    scheduler = get_scheduler(
        config.training.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=int(num_training_steps * config.training.warmup_ratio),
        num_training_steps=num_training_steps,
    )

    # ─── DDP Wrapper ───
    if world_size > 1:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], find_unused_parameters=True
        )

    # ─── Training Loop ───
    print_rank0(f"\n{'='*60}")
    print_rank0(f"Starting training: {config.experiment.name}")
    print_rank0(f"  Mode:           {config.experiment.mode}")
    print_rank0(f"  Epochs:         {config.training.epochs}")
    print_rank0(f"  Batch/GPU:      {config.training.batch_size_per_gpu}")
    print_rank0(f"  Grad accum:     {config.training.gradient_accumulation_steps}")
    print_rank0(f"  Effective batch: {config.training.batch_size_per_gpu * world_size * config.training.gradient_accumulation_steps}")
    print_rank0(f"  LR:             {config.training.learning_rate}")
    print_rank0(f"  Total steps:    {num_training_steps}")
    print_rank0(f"  Output dir:     {config.training.logging.output_dir}")
    print_rank0(f"{'='*60}\n")

    best_loss = float("inf")

    # ─── Dry run: validate 2 steps then report and exit ───
    if args.dry_run:
        print_rank0("\n*** DRY RUN: running 2 training steps ***\n")
        model.train()
        for step, batch in enumerate(train_loader):
            if step >= 2:
                break
            device = next(model.parameters()).device
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch.get("labels")
            if labels is not None:
                labels = labels.to(device)
            pixel_values = batch.get("pixel_values")
            if pixel_values is not None:
                pixel_values = pixel_values.to(device, dtype=torch.bfloat16)
            image_grid_thw = batch.get("image_grid_thw")
            if image_grid_thw is not None:
                image_grid_thw = image_grid_thw.to(device)
            pixel_values_sam = batch.get("pixel_values_sam")
            if pixel_values_sam is not None:
                pixel_values_sam = pixel_values_sam.to(device, dtype=torch.float32)
            gt_masks = batch.get("gt_masks")
            if gt_masks is not None:
                gt_masks = gt_masks.to(device)

            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=config.training.bf16):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    labels=labels,
                    pixel_values_sam=pixel_values_sam,
                    gt_masks=gt_masks,
                )
            loss = outputs.loss
            loss.backward()
            optimizer.zero_grad()

            print_rank0(f"  Step {step+1}: loss={outputs.loss.item():.4f} "
                        f"(CE={outputs.ce_loss.item():.4f}"
                        f"{f', BCE={outputs.bce_loss.item():.4f}, Dice={outputs.dice_loss.item():.4f}' if outputs.bce_loss is not None else ''})")

        # Report GPU memory
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                alloc = torch.cuda.max_memory_allocated(i) / 1024**3
                reserved = torch.cuda.max_memory_reserved(i) / 1024**3
                total = torch.cuda.get_device_properties(i).total_mem / 1024**3
                print_rank0(f"  GPU {i}: {alloc:.1f}GB allocated / "
                            f"{reserved:.1f}GB reserved / {total:.1f}GB total")

        print_rank0(f"\n*** DRY RUN PASSED ***")
        print_rank0(f"  Model loads:     OK")
        print_rank0(f"  Data loading:    OK")
        print_rank0(f"  Forward pass:    OK")
        print_rank0(f"  Backward pass:   OK")
        print_rank0(f"  Ready for full training.")
        cleanup_distributed()
        return

    for epoch in range(config.training.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        print_rank0(f"\n--- Epoch {epoch + 1}/{config.training.epochs} ---")
        t0 = time.time()

        avg_loss = train_epoch(
            model, train_loader, optimizer, scheduler, epoch + 1, config
        )

        elapsed = time.time() - t0
        print_rank0(f"  Epoch {epoch + 1} done in {elapsed:.1f}s | Avg loss: {avg_loss:.4f}")

        # Save best model
        if avg_loss < best_loss and is_main_process():
            best_loss = avg_loss
            save_checkpoint(model, optimizer, epoch + 1, "best", config)
            print_rank0(f"  New best model saved (loss={best_loss:.4f})")


    # ─── Final save ───
    if is_main_process():
        save_checkpoint(model, optimizer, config.training.epochs, "final", config)
        print_rank0("\nTraining complete!")

    cleanup_distributed()


if __name__ == "__main__":
    main()
