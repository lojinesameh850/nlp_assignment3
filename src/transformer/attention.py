"""Vectorized Multi-Head Attention from scratch (Section 2 — Member 1).

STRICT COMPLIANCE:
  - Note 2: Does NOT use `nn.MultiheadAttention` or
    `torch.nn.functional.scaled_dot_product_attention`.
  - Part 1 Modification 2: NO dropout on attention weights.
  - Note 7: Returns attention weights `(B, H, L_q, L_k)` for visualization.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    """Scaled dot-product Multi-Head Attention implemented purely via tensor ops.

    Supports all three Transformer attention roles with one interface:
      1. Encoder self-attention:          forward(enc, enc, enc, src_mask)
      2. Decoder causal self-attention:   forward(dec, dec, dec, tgt_mask)
      3. Encoder-decoder cross-attention: forward(dec, enc, enc, src_mask)
    """

    def __init__(self, hidden_size: int, num_attention_heads: int) -> None:
        super().__init__()
        if hidden_size <= 0 or num_attention_heads <= 0:
            raise ValueError("hidden_size and num_attention_heads must be positive.")
        if hidden_size % num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by "
                f"num_attention_heads ({num_attention_heads})."
            )

        self.hidden_size = hidden_size
        self.num_heads = num_attention_heads
        self.head_dim = hidden_size // num_attention_heads
        self.scale = math.sqrt(self.head_dim)

        # Learned linear projections for Q, K, V and the combined output.
        self.w_q = nn.Linear(hidden_size, hidden_size)
        self.w_k = nn.Linear(hidden_size, hidden_size)
        self.w_v = nn.Linear(hidden_size, hidden_size)
        self.w_o = nn.Linear(hidden_size, hidden_size)

        # Intentionally NO attention-weight dropout (Part 1 Modification 2).

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Reshape `(B, L, D)` -> `(B, H, L, head_dim)` without looping over heads."""
        batch_size, seq_len, _ = x.shape
        return x.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Reshape `(B, H, L, head_dim)` -> `(B, L, D)`."""
        batch_size, _, seq_len, _ = x.shape
        return x.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)

    @staticmethod
    def _normalize_mask(
        mask: torch.Tensor,
        batch_size: int,
        query_len: int,
        key_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Normalize supported boolean mask shapes into broadcastable `(B|1, 1, L_q|1, L_k)`."""
        mask = mask.to(device=device, dtype=torch.bool)
        if mask.dim() == 2:
            # Either (B, L_k) key padding mask or (L_q, L_k) causal mask.
            if mask.shape == (query_len, key_len) and query_len != batch_size:
                mask = mask.unsqueeze(0).unsqueeze(0)
            elif mask.shape == (batch_size, key_len):
                mask = mask.unsqueeze(1).unsqueeze(2)
            elif mask.shape == (query_len, key_len):
                mask = mask.unsqueeze(0).unsqueeze(0)
            else:
                raise ValueError(
                    f"2D mask shape {tuple(mask.shape)} is incompatible with "
                    f"(B={batch_size}, L_q={query_len}, L_k={key_len})."
                )
        elif mask.dim() == 3:
            # (B, L_q, L_k) -> (B, 1, L_q, L_k)
            mask = mask.unsqueeze(1)
        elif mask.dim() != 4:
            raise ValueError(
                f"Expected mask with 2, 3, or 4 dimensions, got {mask.dim()} "
                f"(shape={tuple(mask.shape)})."
            )
        return mask

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute vectorized multi-head scaled dot-product attention.

        Args:
            query: `(B, L_q, D)`
            key:   `(B, L_k, D)`
            value: `(B, L_k, D)`
            mask:  Optional boolean tensor where `True` = attend, `False` = mask out.
                   Common shapes: `(B, 1, 1, L_k)`, `(1, 1, L_q, L_k)`, `(B, 1, L_q, L_k)`.

        Returns:
            output:       `(B, L_q, D)`
            attn_weights: `(B, H, L_q, L_k)` normalized probabilities (0.0 on masked keys)
        """
        batch_size, query_len, _ = query.shape
        key_len = key.shape[1]

        # 1. Project inputs and split across heads in parallel: (B, H, L, d_k)
        q = self._split_heads(self.w_q(query))
        k = self._split_heads(self.w_k(key))
        v = self._split_heads(self.w_v(value))

        # 2. Scaled dot-product scores: (B, H, L_q, L_k)
        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale

        # 3. Apply padding / causal mask before softmax (NaN-safe for all-masked rows)
        if mask is not None:
            bool_mask = self._normalize_mask(mask, batch_size, query_len, key_len, scores.device)
            # Finite negative fill avoids softmax([-inf, ...]) = NaN when a full row is masked.
            neg_fill = -1e9 if scores.dtype in (torch.float32, torch.float64) else -1e4
            scores = scores.masked_fill(~bool_mask, neg_fill)
            attn_weights = torch.softmax(scores, dim=-1)
            # Explicitly zero masked positions so pad/future tokens always have exact 0.0 weight.
            attn_weights = attn_weights * bool_mask.to(attn_weights.dtype)
        else:
            attn_weights = torch.softmax(scores, dim=-1)

        # 4. Weighted sum over values (no attention dropout per Part 1 Mod 2)
        context = torch.matmul(attn_weights, v)  # (B, H, L_q, d_k)

        # 5. Concatenate heads and project back to hidden_size
        output = self.w_o(self._merge_heads(context))  # (B, L_q, D)
        return output, attn_weights
