"""
Pixel Decoder for artifact localization.

Based on the SAM decoder architecture, this module takes:
  1. Image features from the frozen SAM encoder
  2. Prompt embeddings from the L-P projection (derived from <SEG> tokens)

And produces binary segmentation masks indicating artifact locations.

Reference: LEGION paper Section 3.2 (Artifact Localization)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class TwoWayAttentionBlock(nn.Module):
    """Bidirectional attention block between prompt tokens and image features."""

    def __init__(self, hidden_dim: int = 256, num_heads: int = 8):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.cross_attn_prompt_to_image = nn.MultiheadAttention(
            hidden_dim, num_heads, batch_first=True
        )
        self.cross_attn_image_to_prompt = nn.MultiheadAttention(
            hidden_dim, num_heads, batch_first=True
        )
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)
        self.norm4 = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        prompt_tokens: torch.Tensor,
        image_features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Self-attention on prompt tokens
        q = k = v = self.norm1(prompt_tokens)
        prompt_tokens = prompt_tokens + self.self_attn(q, k, v)[0]

        # Cross-attention: prompt attends to image
        q = self.norm2(prompt_tokens)
        k = v = image_features
        prompt_tokens = prompt_tokens + self.cross_attn_prompt_to_image(q, k, v)[0]

        # MLP on prompt tokens
        prompt_tokens = prompt_tokens + self.mlp(self.norm3(prompt_tokens))

        # Cross-attention: image attends to prompt
        q = self.norm4(image_features)
        k = v = prompt_tokens
        image_features = image_features + self.cross_attn_image_to_prompt(q, k, v)[0]

        return prompt_tokens, image_features


class PixelDecoder(nn.Module):
    """
    SAM-style pixel decoder that produces binary segmentation masks.

    Takes frozen SAM encoder features + L-P projected prompt embeddings
    and outputs per-<SEG>-token binary masks.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        sam_feature_dim: int = 256,
        transformer_depth: int = 2,
        num_heads: int = 8,
        feature_size: int = 64,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.feature_size = feature_size

        # Project SAM encoder features to decoder hidden dim
        self.image_proj = nn.Conv2d(sam_feature_dim, hidden_dim, kernel_size=1)

        # Learnable spatial positional embedding for image tokens.
        # Without this, the cross-attention can't tell which (x, y) location
        # each image token corresponds to → masks can't localize accurately.
        self.image_pos_embed = nn.Parameter(
            torch.zeros(1, hidden_dim, feature_size, feature_size)
        )
        nn.init.trunc_normal_(self.image_pos_embed, std=0.02)

        # Two-way transformer blocks
        self.transformer_blocks = nn.ModuleList([
            TwoWayAttentionBlock(hidden_dim, num_heads)
            for _ in range(transformer_depth)
        ])

        # Final upscaling to full mask resolution
        self.output_upscaling = nn.Sequential(
            nn.ConvTranspose2d(hidden_dim, hidden_dim // 4, kernel_size=2, stride=2),
            nn.GroupNorm(16, hidden_dim // 4),
            nn.GELU(),
            nn.ConvTranspose2d(hidden_dim // 4, hidden_dim // 8, kernel_size=2, stride=2),
            nn.GELU(),
        )

        # Mask prediction head: produces 1 mask per prompt token
        self.mask_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 8),
        )

    def forward(
        self,
        sam_image_features: torch.Tensor,
        prompt_embeddings: torch.Tensor,
        target_size: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """
        Args:
            sam_image_features: (B, C, H, W) from frozen SAM encoder
            prompt_embeddings: (B, N_seg, D_prompt) from L-P projection
            target_size: (H, W) target mask size, default (256, 256)

        Returns:
            masks: (B, N_seg, H_out, W_out) predicted binary masks
        """
        if target_size is None:
            target_size = (256, 256)

        B, N_seg, D = prompt_embeddings.shape

        # Project image features
        img_feat = self.image_proj(sam_image_features)  # (B, D, H, W)
        _, C, H, W = img_feat.shape

        # Add learnable spatial positional embedding so cross-attention
        # can distinguish image tokens by their (x, y) location.
        pos = self.image_pos_embed
        if pos.shape[-2:] != (H, W):
            pos = F.interpolate(pos, size=(H, W), mode="bilinear", align_corners=False)
        img_feat = img_feat + pos.to(img_feat.dtype)

        # Flatten spatial dims for attention
        img_flat = img_feat.reshape(B, C, H * W).permute(0, 2, 1)  # (B, HW, D)

        # Run two-way transformer
        prompt_tokens = prompt_embeddings
        image_tokens = img_flat
        for block in self.transformer_blocks:
            prompt_tokens, image_tokens = block(prompt_tokens, image_tokens)

        # Reshape image tokens back to spatial
        image_tokens = image_tokens.permute(0, 2, 1).reshape(B, C, H, W)

        # Upscale image features
        upscaled = self.output_upscaling(image_tokens)  # (B, D//8, H*4, W*4)

        # Get mask weights from prompt tokens
        mask_weights = self.mask_head(prompt_tokens)  # (B, N_seg, D//8)

        # Compute masks via dot product
        B, D_up, H_up, W_up = upscaled.shape
        upscaled_flat = upscaled.reshape(B, D_up, H_up * W_up)  # (B, D_up, HW)
        masks = torch.bmm(mask_weights, upscaled_flat)  # (B, N_seg, HW)
        masks = masks.reshape(B, N_seg, H_up, W_up)

        # Resize to target
        masks = F.interpolate(masks, size=target_size, mode="bilinear", align_corners=False)

        return masks
