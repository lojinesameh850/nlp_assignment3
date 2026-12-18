"""Transformer embedding, feedforward, and Add&Norm sub-modules (Section 3 — Member 1).

STRICT COMPLIANCE:
  - Part 1 Mod 1 & Note 3: Custom embedding summing token + LEARNED positional embeddings.
  - Part 1 Mod 2: NO dropout in the embedding layer.
  - Note 4: Feedforward and LayerNorm layers use `torch.nn` directly.
"""

import math

import torch
import torch.nn as nn


class TransformerEmbedding(nn.Module):
    """Token embeddings + learned positional embeddings with NO dropout.

    Encoder and decoder instantiate separate `TransformerEmbedding` layers
    because French and English have distinct vocabularies and sequence patterns.
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        max_sequence_length: int,
        pad_id: int = 0,
        scale_embeddings: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.max_sequence_length = max_sequence_length
        self.pad_id = pad_id
        self.scale_embeddings = scale_embeddings

        self.token_embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=pad_id)
        # Learned positional embeddings (Part 1 Modification 1 — NOT sinusoidal).
        self.position_embedding = nn.Embedding(max_sequence_length, hidden_size)
        # Intentionally NO dropout layer (Part 1 Modification 2).

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Convert token IDs `(B, L)` into summed embeddings `(B, L, D)`."""
        _, seq_len = input_ids.shape
        if seq_len > self.max_sequence_length:
            raise ValueError(
                f"Input sequence length ({seq_len}) exceeds max_sequence_length "
                f"({self.max_sequence_length}). Truncate inputs in `src/data.py` or "
                "increase `max_sequence_length` in `TransformerConfig`."
            )

        tok_emb = self.token_embedding(input_ids)
        if self.scale_embeddings:
            tok_emb = tok_emb * math.sqrt(self.hidden_size)

        positions = torch.arange(seq_len, dtype=torch.long, device=input_ids.device).unsqueeze(0)
        pos_emb = self.position_embedding(positions)  # broadcasts across batch: (1, L, D)
        return tok_emb + pos_emb


class FeedForward(nn.Module):
    """Position-wise feedforward network applied independently to each token (Note 4)."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_dropout_prob: float = 0.1,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        if activation == "gelu":
            act_layer: nn.Module = nn.GELU()
        elif activation == "relu":
            act_layer = nn.ReLU()
        else:
            raise ValueError(f"Unsupported activation '{activation}'. Use 'gelu' or 'relu'.")

        self.net = nn.Sequential(
            nn.Linear(hidden_size, intermediate_size),
            act_layer,
            nn.Dropout(hidden_dropout_prob),
            nn.Linear(intermediate_size, hidden_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AddAndNorm(nn.Module):
    """Post-LN residual connection + LayerNorm matching the PDF diagram (Note 4).

    Applies dropout (`hidden_dropout_prob`) to the sub-layer output before
    adding the residual shortcut and normalizing across the hidden dimension.
    """

    def __init__(
        self,
        hidden_size: int,
        hidden_dropout_prob: float = 0.1,
        layer_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.dropout = nn.Dropout(hidden_dropout_prob)
        self.norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)

    def forward(self, x: torch.Tensor, sublayer_output: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.dropout(sublayer_output))
