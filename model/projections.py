"""
Projection layers for bridging different representation spaces.

- VLProjection: Not needed since Qwen2.5-VL has native V-L alignment.
- LPProjection: Language-to-Prompt projection that maps <SEG> token hidden
  states from Qwen2.5-VL's embedding space to SAM decoder's prompt space.
"""

import torch
import torch.nn as nn


class LPProjection(nn.Module):
    """
    Language-to-Prompt projection layer.

    Maps the LLM hidden representation of <SEG> tokens into the SAM pixel
    decoder's prompt embedding space. This is the bridge between the text
    domain (Qwen2.5-VL) and the segmentation domain (SAM decoder).

    Architecture follows GLaMM/LEGION: 2-layer MLP with GELU activation.
    """

    def __init__(self, llm_hidden_size: int = 2048, prompt_dim: int = 256):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(llm_hidden_size, llm_hidden_size),
            nn.GELU(),
            nn.Linear(llm_hidden_size, prompt_dim),
        )

    def forward(self, seg_hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            seg_hidden_states: (B, N_seg, D_llm) hidden states at <SEG> positions
        Returns:
            prompt_embeddings: (B, N_seg, D_prompt) prompt embeddings for SAM decoder
        """
        return self.proj(seg_hidden_states.to(self.proj[0].weight.dtype))


class MLPClassifier(nn.Module):
    """
    Two-layer MLP for binary deepfake detection (real vs fake).

    In the original LEGION this uses the CLS token from CLIP.
    Here we use the pooled representation from Qwen2.5-VL.
    """

    def __init__(self, input_dim: int = 2048, hidden_dim: int = 512, num_classes: int = 2):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (B, D) pooled features
        Returns:
            logits: (B, num_classes)
        """
        return self.classifier(features)
