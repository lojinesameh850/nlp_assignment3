"""Bi-LSTM encoder + learned decoder-state bridge (Section 4 — Member 2).

PDF Part 2:
  - "Encoder (Bi-LSTM): two LSTMs process the input in opposite directions.
     Their hidden states are concatenated."
  - "Decoder Initialization: the decoder's initial hidden and cell states are
     derived from the encoder's final states using learned linear projections."

Bidirectional recurrence:
    forward  h_t = f1(h_{t-1}, x_t),  t = 1..n
    backward h_t = f2(h_{t+1}, x_t),  t = n..1
    output   h_t = [forward h_t ; backward h_t]
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class BiLSTMEncoder(nn.Module):
    """Embeds source tokens, runs a (bi)directional LSTM, and builds the decoder's (h0, c0)."""

    def __init__(
        self,
        vocab_size: int,
        embed_size: int,
        hidden_size: int,
        num_layers: int = 1,
        bidirectional: bool = True,
        dropout: float = 0.3,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_directions = 2 if bidirectional else 1
        # Size of every encoder output vector h_i (2h when bidirectional, h otherwise).
        self.output_size = hidden_size * self.num_directions

        # padding_idx: the PAD row is all zeros and never receives gradient.
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=bidirectional,
            batch_first=True,
            # nn.LSTM only applies dropout BETWEEN stacked layers, so it is
            # meaningless (and warns) when num_layers == 1.
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Learned bridge: [h_fwd ; h_bwd] (2h) -> decoder state (h), one per layer.
        self.bridge_h = nn.Linear(self.output_size, hidden_size)
        self.bridge_c = nn.Linear(self.output_size, hidden_size)

    def _merge_directions(self, state: torch.Tensor) -> torch.Tensor:
        """(num_layers * num_dirs, B, h) -> (num_layers, B, num_dirs * h).

        PyTorch orders h_n as [layer0_fwd, layer0_bwd, layer1_fwd, layer1_bwd, ...],
        so viewing it as (num_layers, num_dirs, B, h) groups both directions of a layer.
        """
        batch_size = state.size(1)
        state = state.view(self.num_layers, self.num_directions, batch_size, self.hidden_size)
        return torch.cat([state[:, d] for d in range(self.num_directions)], dim=-1)

    def forward(
        self,
        src: torch.Tensor,
        src_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Encode a padded source batch.

        Args:
            src:         (B, S) token IDs (right-padded with pad_id).
            src_lengths: (B,) true lengths; computed from pad_id when omitted.

        Returns:
            encoder_outputs: (B, S, num_dirs * h) — zeros at padded positions.
            (h0, c0):        each (num_layers, B, h) — the decoder's initial state.
        """
        if src_lengths is None:
            src_lengths = (src != self.pad_id).sum(dim=1)
        # pack_padded_sequence requires lengths on the CPU and every length >= 1.
        lengths_cpu = src_lengths.detach().to("cpu").clamp(min=1)

        embedded = self.dropout(self.embedding(src))  # (B, S, d)

        # Packing makes the LSTM stop at each sentence's real last token, so the
        # BACKWARD direction starts from the real last token instead of from PAD.
        packed = pack_padded_sequence(
            embedded, lengths_cpu, batch_first=True, enforce_sorted=False
        )
        packed_out, (h_n, c_n) = self.lstm(packed)
        encoder_outputs, _ = pad_packed_sequence(
            packed_out, batch_first=True, total_length=src.size(1)
        )  # (B, S, num_dirs * h)

        h_cat = self._merge_directions(h_n)  # (num_layers, B, num_dirs * h)
        c_cat = self._merge_directions(c_n)

        # h0 goes through tanh because LSTM hidden states (o * tanh(c)) live in (-1, 1).
        # c0 stays linear because the LSTM cell state is unbounded.
        h0 = torch.tanh(self.bridge_h(h_cat))  # (num_layers, B, h)
        c0 = self.bridge_c(c_cat)              # (num_layers, B, h)
        return encoder_outputs, (h0.contiguous(), c0.contiguous())
