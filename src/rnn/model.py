"""Unidirectional LSTM decoder + full RNN Seq2Seq model (Section 6 — Member 2).

PDF Part 2:
  - "Decoder Step: a unidirectional LSTM generates the translation one token at a
     time, using the previous token embedding and the attention context vector."
  - "Output Layer: combines the decoder hidden state, context vector, and previous
     token embedding to produce scores over the target vocabulary."

The decoder is unidirectional because generation is left-to-right: future target
tokens are unknown at inference time. It acts as a conditional language model,
P(y_t | y_1..y_{t-1}, source).
"""

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn

from src.config import RNNConfig
from src.data import create_rnn_padding_mask
from src.rnn.attention import AdditiveAttention
from src.rnn.encoder import BiLSTMEncoder

State = Tuple[torch.Tensor, torch.Tensor]  # (h, c), each (num_layers, B, h)


class LSTMDecoder(nn.Module):
    """One decoding step: attention -> LSTM -> output layer over [h ; context ; emb]."""

    def __init__(
        self,
        vocab_size: int,
        embed_size: int,
        hidden_size: int,
        enc_output_size: int,
        num_layers: int = 1,
        dropout: float = 0.3,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.attention = AdditiveAttention(
            query_size=hidden_size, key_size=enc_output_size, attn_size=hidden_size
        )
        # Input at every step = [previous token embedding ; context vector].
        self.lstm = nn.LSTM(
            input_size=embed_size + enc_output_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        # Output layer over [decoder hidden ; context ; previous token embedding].
        self.output_projection = nn.Linear(
            hidden_size + enc_output_size + embed_size, vocab_size
        )

    def forward_step(
        self,
        prev_token: torch.Tensor,
        state: State,
        encoder_outputs: torch.Tensor,
        src_mask: torch.Tensor,
        projected_keys: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, State, torch.Tensor]:
        """
        Args:
            prev_token:      (B,) previous target token y_{t-1} (BOS at t = 1).
            state:           (h, c) from the previous step (or the encoder bridge).
            encoder_outputs: (B, S, enc_dim).
            src_mask:        (B, S) bool.
        Returns:
            logits (B, V), new state, attention weights (B, S).
        """
        h, c = state
        embedded = self.dropout(self.embedding(prev_token))  # (B, d)

        # Bahdanau: the query is the PREVIOUS top-layer hidden state s_{t-1} = h[-1],
        # so the context can be fed INTO this step's LSTM.
        context, attn_weights = self.attention(
            h[-1], encoder_outputs, src_mask, projected_keys
        )  # (B, enc_dim), (B, S)

        lstm_input = torch.cat([embedded, context], dim=-1).unsqueeze(1)  # (B, 1, d+enc)
        output, (h, c) = self.lstm(lstm_input, (h, c))
        output = output.squeeze(1)  # (B, h) — the new top-layer hidden state s_t

        features = torch.cat([output, context, embedded], dim=-1)  # (B, h+enc+d)
        logits = self.output_projection(self.dropout(features))   # (B, V)
        return logits, (h, c), attn_weights


class RNNSeq2Seq(nn.Module):
    """Bi-LSTM encoder + additive attention + LSTM decoder (PDF Part 2) in one class."""

    def __init__(self, config: RNNConfig) -> None:
        super().__init__()
        self.config = config
        self.src_pad_id = config.pad_id
        self.tgt_pad_id = config.tgt_pad_id if config.tgt_pad_id is not None else config.pad_id

        self.encoder = BiLSTMEncoder(
            vocab_size=config.src_vocab_size,
            embed_size=config.embed_size,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            bidirectional=config.encoder_bidirectional,
            dropout=config.lstm_dropout,
            pad_id=self.src_pad_id,
        )
        self.decoder = LSTMDecoder(
            vocab_size=config.tgt_vocab_size,
            embed_size=config.embed_size,
            hidden_size=config.hidden_size,
            enc_output_size=self.encoder.output_size,
            num_layers=config.num_layers,
            dropout=config.lstm_dropout,
            pad_id=self.tgt_pad_id,
        )

    def encode(
        self,
        src: torch.Tensor,
        src_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, State, torch.Tensor]:
        """(B, S) -> (encoder_outputs (B, S, enc_dim), (h0, c0), src_mask (B, S))."""
        src_mask = create_rnn_padding_mask(src, self.src_pad_id)
        encoder_outputs, state = self.encoder(src, src_lengths)
        return encoder_outputs, state, src_mask

    def decode_step(
        self,
        prev_token: torch.Tensor,
        state: State,
        encoder_outputs: torch.Tensor,
        src_mask: torch.Tensor,
        projected_keys: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, State, torch.Tensor]:
        """Shared decoding contract used by greedy / beam search (Member 3)."""
        return self.decoder.forward_step(
            prev_token, state, encoder_outputs, src_mask, projected_keys
        )

    def forward(
        self,
        src: torch.Tensor,
        tgt_in: torch.Tensor,
        src_lengths: Optional[torch.Tensor] = None,
        teacher_forcing_ratio: float = 1.0,
        return_attentions: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Run the decoder over the whole target, one step at a time.

        teacher_forcing_ratio = probability of feeding the GOLD previous token
        (1.0 = pure teacher forcing, 0.0 = always feed the model's own prediction).

        Returns logits (B, T, V) and, optionally, attention (B, T, S).
        """
        encoder_outputs, state, src_mask = self.encode(src, src_lengths)
        projected_keys = self.decoder.attention.project_keys(encoder_outputs)

        batch_size, tgt_len = tgt_in.shape
        step_logits, step_attns = [], []
        prev_token = tgt_in[:, 0]  # BOS

        for t in range(tgt_len):
            logits, state, attn = self.decoder.forward_step(
                prev_token, state, encoder_outputs, src_mask, projected_keys
            )
            step_logits.append(logits)
            step_attns.append(attn)

            if t + 1 < tgt_len:
                # Per-sentence coin flip: gold token with prob = teacher_forcing_ratio.
                use_gold = torch.rand(batch_size, device=src.device) < teacher_forcing_ratio
                predicted = logits.argmax(dim=-1)
                prev_token = torch.where(use_gold, tgt_in[:, t + 1], predicted)

        all_logits = torch.stack(step_logits, dim=1)  # (B, T, V)
        if return_attentions:
            return all_logits, torch.stack(step_attns, dim=1)  # (B, T, S)
        return all_logits

    def count_parameters(self, trainable_only: bool = True) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)
