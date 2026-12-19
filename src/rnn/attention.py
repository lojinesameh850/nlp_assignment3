"""Masked Additive (Bahdanau) attention (Section 5 — Member 2).

Formulation:
    e_t,i   = v^T tanh(W1 h_enc_i + W2 h_dec)      alignment score
    alpha_t = softmax(e_t)                          attention distribution
    a_t     = sum_i alpha_t,i * h_enc_i             context vector
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn

# Large negative FINITE number: exp() underflows to exactly 0.0 for masked positions,
# but unlike -inf it can never produce NaN (even if a whole row were masked).
MASK_VALUE = -1e9


class AdditiveAttention(nn.Module):
    """score(h_enc_i, s) = v^T tanh(W1 h_enc_i + W2 s)."""

    def __init__(self, query_size: int, key_size: int, attn_size: int) -> None:
        super().__init__()
        self.W1 = nn.Linear(key_size, attn_size, bias=True)     # projects encoder states h_enc_i
        self.W2 = nn.Linear(query_size, attn_size, bias=False)  # projects decoder state s
        self.v = nn.Linear(attn_size, 1, bias=False)            # weight vector v

    def project_keys(self, encoder_outputs: torch.Tensor) -> torch.Tensor:
        """W1 h_enc_i for every source position: (B, S, enc_dim) -> (B, S, attn).

        It does not depend on the decoder step, so callers compute it ONCE per
        sentence and pass it to every step (saves T-1 matrix multiplications).
        """
        return self.W1(encoder_outputs)

    def forward(
        self,
        query: torch.Tensor,
        encoder_outputs: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        projected_keys: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query:           (B, h) decoder hidden state (top layer).
            encoder_outputs: (B, S, enc_dim).
            src_mask:        (B, S) bool, True = real token, False = PAD.
            projected_keys:  optional cached W1 @ encoder_outputs, (B, S, attn).

        Returns:
            context: (B, enc_dim)  weighted sum of encoder states.
            weights: (B, S)        attention distribution (0.0 on PAD, sums to 1).
        """
        if projected_keys is None:
            projected_keys = self.project_keys(encoder_outputs)

        # (B, S, attn) + (B, 1, attn) -> broadcast the query over all S positions.
        energy = torch.tanh(projected_keys + self.W2(query).unsqueeze(1))
        scores = self.v(energy).squeeze(-1)  # (B, S)

        if src_mask is not None:
            scores = scores.masked_fill(~src_mask, MASK_VALUE)

        weights = torch.softmax(scores, dim=-1)  # (B, S)
        # (B, 1, S) @ (B, S, enc_dim) -> (B, 1, enc_dim)
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, weights
