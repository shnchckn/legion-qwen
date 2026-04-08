"""
LegionQwen: LEGION framework with Qwen2.5-VL-3B as the LLM backbone.

Supports two modes:
  - exp_only:  Qwen2.5-VL generates artifact explanations (no localization)
  - loc_exp:   Qwen2.5-VL generates explanations with <SEG> tokens, which are
               projected to SAM decoder for pixel-level artifact masks

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    Qwen2_5_VLProcessor,
    AutoTokenizer,
)
from peft import LoraConfig, get_peft_model

from model.projections import LPProjection
from model.pixel_decoder import PixelDecoder


class LegionOutput(dict):
    """Output container for LegionQwen forward pass.

    Inherits from dict so that DDP's _find_tensors can traverse the
    tensor values and correctly identify used/unused parameters.
    Supports both dict-style (output["loss"]) and attribute-style
    (output.loss) access.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)

    def __setattr__(self, name, value):
        self[name] = value


class LegionQwen(nn.Module):
    """
    LEGION framework adapted to use Qwen2.5-VL-3B as backbone.

    Args:
        config: OmegaConf config object from configs/
    """

    SEG_TOKEN = "<SEG>"

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.mode = config.experiment.mode  # "exp_only" or "loc_exp"

        # ─── Load Qwen2.5-VL ───
        self.processor = Qwen2_5_VLProcessor.from_pretrained(
            config.model.qwen_model_name,
            trust_remote_code=True,
            local_files_only=True,
            min_pixels=256*28*28,
            max_pixels=1280*28*28
        )
        self.tokenizer = self.processor.tokenizer

        self.qwen_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            config.model.qwen_model_name,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            local_files_only=True,
            attn_implementation="flash_attention_2",
        )

        # Add <SEG> special token
        num_added = self.tokenizer.add_special_tokens(
            {"additional_special_tokens": [self.SEG_TOKEN]}
        )
        if num_added > 0:
            self.qwen_model.resize_token_embeddings(len(self.tokenizer))
            with torch.no_grad():
                in_emb = self.qwen_model.get_input_embeddings()
                avg_in = in_emb.weight[:-num_added].mean(dim=0)
                in_emb.weight[-num_added:] = avg_in
                out_emb = self.qwen_model.get_output_embeddings()
                if out_emb is not None and out_emb.weight is not in_emb.weight:
                    avg_out = out_emb_weight[:-num_added].mean(dim=0)
                    out_emb.weight[-num_added:] = avg_out

        self.seg_token_id = self.tokenizer.convert_tokens_to_ids(self.SEG_TOKEN)

        # ─── Apply LoRA ───
        if config.model.use_lora:
            # modules_to_save makes embed_tokens and lm_head fully trainable
            # so the newly added <SEG> token can learn a proper embedding
            # and output projection (PEFT would otherwise freeze them at
            # their random initialization).
            lora_cfg = LoraConfig(
                r=config.model.lora.r,
                lora_alpha=config.model.lora.alpha,
                lora_dropout=config.model.lora.dropout,
                target_modules=list(config.model.lora.target_modules),
                modules_to_save=["embed_tokens", "lm_head"],
                bias="none",
                task_type="CAUSAL_LM",
            )
            self.qwen_model = get_peft_model(self.qwen_model, lora_cfg)
            self.qwen_model.print_trainable_parameters()

        # ─── Localization components (loc_exp mode only) ───
        self.use_sam = getattr(config.model, "use_sam", False)
        if self.use_sam:
            self._init_sam(config)
            self.lp_projection = LPProjection(
                llm_hidden_size=config.model.qwen_hidden_size,
                prompt_dim=config.model.lp_projection_dim,
            )
            self.pixel_decoder = PixelDecoder(
                hidden_dim=config.model.pixel_decoder.hidden_dim,
                sam_feature_dim=256,  # SAM ViT-H output channel dim
                transformer_depth=config.model.pixel_decoder.transformer_depth,
            )

    def _init_sam(self, config):
        """Initialize frozen SAM encoder for grounding image features."""
        from segment_anything import sam_model_registry

        sam = sam_model_registry[config.model.sam.model_type](
            checkpoint=config.model.sam.checkpoint,
        )
        self.sam_encoder = sam.image_encoder

        if config.model.sam.freeze_encoder:
            for param in self.sam_encoder.parameters():
                param.requires_grad = False
            self.sam_encoder.eval()

    @torch.no_grad()
    def encode_sam_image(self, pixel_values_sam: torch.Tensor) -> torch.Tensor:
        """
        Run frozen SAM encoder on images resized to SAM's expected input.

        Args:
            pixel_values_sam: (B, 3, 1024, 1024) preprocessed for SAM
        Returns:
            features: (B, 256, 64, 64) SAM image features
        """
        self.sam_encoder.eval()
        return self.sam_encoder(pixel_values_sam)

    def _extract_seg_hidden_states(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[int]]:
        """
        Extract hidden states at <SEG> token positions.

        Args:
            hidden_states: (B, L, D) last hidden states from Qwen2.5-VL
            input_ids: (B, L) input token IDs

        Returns:
            seg_hidden: (B, max_N_seg, D) padded hidden states at <SEG> positions
            seg_counts: list of int, number of <SEG> tokens per sample
        """
        B, L_hidden, D = hidden_states.shape
        L_ids = input_ids.shape[1]
        seg_counts = []
        seg_hidden_list = []

        for i in range(B):
            seg_mask = input_ids[i] == self.seg_token_id
            seg_positions = seg_mask.nonzero(as_tuple=True)[0]
            seg_positions = seg_positions[seg_positions < L_hidden]
            seg_counts.append(len(seg_positions))
            if len(seg_positions) > 0:
                seg_hidden_list.append(hidden_states[i, seg_positions])  # (N_seg, D)
            else:
                seg_hidden_list.append(torch.zeros(0, D, device=hidden_states.device,
                                                   dtype=hidden_states.dtype))

        # Pad to max number of <SEG> tokens in batch using torch.cat
        # to preserve gradient flow from mask losses back to the LLM.
        # (In-place assignment on a zeros tensor severs the autograd graph.)
        max_seg = max(seg_counts) if max(seg_counts) > 0 else 1
        padded_list = []
        for h in seg_hidden_list:
            n = h.shape[0]
            if n < max_seg:
                pad = torch.zeros(max_seg - n, D, device=hidden_states.device,
                                  dtype=hidden_states.dtype)
                padded_list.append(torch.cat([h, pad], dim=0))
            else:
                padded_list.append(h[:max_seg])
        padded = torch.stack(padded_list, dim=0)

        return padded, seg_counts

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        pixel_values_sam: Optional[torch.Tensor] = None,
        gt_masks: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> LegionOutput:
        """
        Forward pass for training.

        Args:
            input_ids:       (B, L) tokenized input with <SEG> tokens
            attention_mask:  (B, L)
            pixel_values:    Qwen2.5-VL image tensors
            image_grid_thw:  Qwen2.5-VL image grid info
            labels:          (B, L) target token IDs for CE loss (-100 = ignore)
            pixel_values_sam:(B, 3, 1024, 1024) SAM-preprocessed images (loc_exp only)
            gt_masks:        (B, N_seg, H, W) ground truth masks (loc_exp only)
        """
        # ─── Qwen2.5-VL forward ───
        outputs = self.qwen_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            labels=labels,
            output_hidden_states=True if self.use_sam else False,
            **kwargs,
        )

        ce_loss = outputs.loss  # standard causal LM loss
        result = LegionOutput(
            ce_loss=ce_loss,
            bce_loss=torch.tensor(0.0, device=ce_loss.device),
            dice_loss=torch.tensor(0.0, device=ce_loss.device),
            logits=outputs.logits,
            predicted_masks=None,
        )

        # ─── Localization branch (loc_exp mode) ───
        if self.use_sam and gt_masks is not None and pixel_values_sam is not None:
            # Get hidden states at <SEG> positions
            last_hidden = outputs.hidden_states[-1]  # (B, L, D)
            seg_hidden, seg_counts = self._extract_seg_hidden_states(
                last_hidden, input_ids
            )

            if max(seg_counts) > 0:
                # L-P projection: map to SAM prompt space
                prompt_embeds = self.lp_projection(seg_hidden)  # (B, N_seg, D_prompt)

                # SAM encoder (frozen)
                sam_features = self.encode_sam_image(pixel_values_sam)  # (B, 256, 64, 64)

                # Pixel decoder: produce masks
                pred_masks = self.pixel_decoder(
                    sam_features, prompt_embeds,
                    target_size=gt_masks.shape[-2:],
                )  # (B, N_seg, H, W)

                result.predicted_masks = pred_masks

                # Compute segmentation losses only for valid <SEG> positions
                result.bce_loss, result.dice_loss = self._compute_mask_losses(
                    pred_masks, gt_masks, seg_counts
                )

        # ─── Total loss ───
        w = self.config.training.loss_weights
        result.loss = (w.ce * result.ce_loss
                       + w.bce * result.bce_loss
                       + w.dice * result.dice_loss)

        return result

    def _compute_mask_losses(
        self,
        pred_masks: torch.Tensor,
        gt_masks: torch.Tensor,
        seg_counts: List[int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute BCE and Dice losses for valid mask predictions."""
        bce_total = 0.0
        dice_total = 0.0
        valid_count = 0

        B = pred_masks.shape[0]
        for i in range(B):
            n = min(seg_counts[i], pred_masks.shape[1], gt_masks.shape[1])
            if n == 0:
                continue
            pred_i = pred_masks[i, :n]  # (n, H, W)
            gt_i = gt_masks[i, :n]      # (n, H, W)

            # BCE
            bce_total += F.binary_cross_entropy_with_logits(pred_i, gt_i.float())

            # Dice
            for j in range(n):
                dice_total += self._crop_dice_loss(pred_i[j], gt_i[j])

            valid_count += n

        if valid_count == 0:
            device = pred_masks.device
            return torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)

        return bce_total / B, dice_total / valid_count
    
    @staticmethod
    def _crop_dice_loss(
        pred: torch.Tensor,
        gt: torch.Tensor,
        pad_ratio: float = 0.25,
    ) -> torch.Tensor:

        H, W = gt.shape
        fg = gt.nonzero(as_tuple=False)
        if fg.numel() == 0:
            # No foreground — Dice is undefined, return 0
            return pred.new_tensor(0.0)

        y_min, y_max = fg[:, 0].min(), fg[:, 0].max()
        x_min, x_max = fg[:, 1].min(), fg[:, 1].max()

        # Pad the bounding box
        bh = y_max - y_min + 1
        bw = x_max - x_min + 1
        pad_h = int(bh * pad_ratio)
        pad_w = int(bw * pad_ratio)
        y_min = max(0, y_min - pad_h)
        y_max = min(H, y_max + pad_h + 1)
        x_min = max(0, x_min - pad_w)
        x_max = min(W, x_max + pad_w + 1)

        pred_crop = torch.sigmoid(pred[y_min:y_max, x_min:x_max]).flatten()
        gt_crop = gt[y_min:y_max, x_min:x_max].float().flatten()

        intersection = (pred_crop * gt_crop).sum()
        union = pred_crop.sum() + gt_crop.sum()
        return 1 - (2 * intersection + 1) / (union + 1)


    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        pixel_values_sam: Optional[torch.Tensor] = None,
        max_new_tokens: int = 512,
        **generate_kwargs,
    ) -> Dict:
        """
        Inference: generate explanation text and optionally produce masks.

        Returns dict with keys:
            - "text": list of generated explanation strings
            - "masks": (B, N_seg, H, W) predicted masks (loc_exp mode only)
        """
        # Generate text
        generated_ids = self.qwen_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            max_new_tokens=max_new_tokens,
            output_hidden_states=True if self.use_sam else False,
            return_dict_in_generate=True if self.use_sam else False,
            **generate_kwargs,
        )


        result = {}

        if self.use_sam and pixel_values_sam is not None:
            # generated_ids is a GenerateOutput with .sequences and .hidden_states
            sequences = generated_ids.sequences
            generated_only = sequences[:, input_ids.shape[1]:]
            text = self.tokenizer.batch_decode(generated_only, skip_special_tokens=True)
            result["text"] = text

            # For mask generation, we need a forward pass with the generated sequence
            # to get hidden states at <SEG> positions
            '''
            prefill_hidden = generated_ids.hidden_states[0][-1]
            step_hiddens = [s[-1] for s in generated_ids.hidden_states[1:]]
            gen_hidden = torch.cat(step_hiddens, dim=1)
            full_hidden = torch.cat([prefill_hidden, gen_hidden], dim=1)
            seg_hidden, seg_counts = self._extract_seg_hidden_states(
                full_hidden, sequences)
            '''
            gen_len = sequences.shape[1] - input_ids.shape[1]
            extended_mask = torch.cat([
                attention_mask,
                attention_mask.new_ones(attention_mask.shape[0], gen_len),
            ], dim=1)
            outputs = self.qwen_model(
                input_ids=sequences,
                attention_mask=extended_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                output_hidden_states=True,
            )
            last_hidden = outputs.hidden_states[-1]
            seg_hidden, seg_counts = self._extract_seg_hidden_states(
                last_hidden, sequences
            )
            
            if max(seg_counts) > 0:
                prompt_embeds = self.lp_projection(seg_hidden)
                sam_features = self.encode_sam_image(pixel_values_sam)
                pred_masks = self.pixel_decoder(
                    sam_features, prompt_embeds,
                    target_size=(256, 256),
                )
                result["masks"] = torch.sigmoid(pred_masks)
            else:
                result["masks"] = None
        else:
            # exp_only mode: generated_ids is just token IDs
            if isinstance(generated_ids, torch.Tensor):
                sequences = generated_ids
            else:
                sequences = generated_ids.sequences if hasattr(generated_ids, 'sequences') else generated_ids
            predicted = sequences[:, input_ids.shape[1]:]
            text = self.tokenizer.batch_decode(predicted, skip_special_tokens=True)
            result["text"] = text
            result["masks"] = None

        return result
