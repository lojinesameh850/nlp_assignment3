"""Modular Transformer blocks combined into `TransformerSeq2Seq` (Section 3 — Member 1).

STRICT COMPLIANCE:
  - Note 5: Modular sub-modules (`EncoderLayer`, `DecoderLayer`, `TransformerEncoder`,
    `TransformerDecoder`) assembled into a single `TransformerSeq2Seq` class.
  - Part 1 Mod 3: Weight tying between decoder input embeddings and output projection.
  - Separate encoder and decoder embedding layers.
  - Padding ignored in self-attention and cross-attention.
"""

from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from src.config import TransformerConfig
from src.data import create_decoder_mask, create_padding_mask
from src.transformer.attention import MultiHeadAttention
from src.transformer.layers import AddAndNorm, FeedForward, TransformerEmbedding


class EncoderLayer(nn.Module):
    """One Transformer encoder block: Self-MHA -> Add&Norm -> FFN -> Add&Norm."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(config.hidden_size, config.num_attention_heads)
        self.add_norm1 = AddAndNorm(
            config.hidden_size, config.hidden_dropout_prob, config.layer_norm_eps
        )
        self.ffn = FeedForward(
            config.hidden_size,
            config.intermediate_size,
            config.hidden_dropout_prob,
            config.activation,
        )
        self.add_norm2 = AddAndNorm(
            config.hidden_size, config.hidden_dropout_prob, config.layer_norm_eps
        )

    def forward(
        self,
        x: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        attn_out, attn_weights = self.self_attn(x, x, x, mask=src_mask)
        x = self.add_norm1(x, attn_out)
        ffn_out = self.ffn(x)
        x = self.add_norm2(x, ffn_out)
        return x, attn_weights


class DecoderLayer(nn.Module):
    """One Transformer decoder block: Masked Self-MHA -> Cross-MHA -> FFN (each Add&Norm)."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(config.hidden_size, config.num_attention_heads)
        self.add_norm1 = AddAndNorm(
            config.hidden_size, config.hidden_dropout_prob, config.layer_norm_eps
        )
        self.cross_attn = MultiHeadAttention(config.hidden_size, config.num_attention_heads)
        self.add_norm2 = AddAndNorm(
            config.hidden_size, config.hidden_dropout_prob, config.layer_norm_eps
        )
        self.ffn = FeedForward(
            config.hidden_size,
            config.intermediate_size,
            config.hidden_dropout_prob,
            config.activation,
        )
        self.add_norm3 = AddAndNorm(
            config.hidden_size, config.hidden_dropout_prob, config.layer_norm_eps
        )

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self_out, self_weights = self.self_attn(x, x, x, mask=tgt_mask)
        x = self.add_norm1(x, self_out)

        cross_out, cross_weights = self.cross_attn(x, memory, memory, mask=src_mask)
        x = self.add_norm2(x, cross_out)

        ffn_out = self.ffn(x)
        x = self.add_norm3(x, ffn_out)
        return x, self_weights, cross_weights


class TransformerEncoder(nn.Module):
    """Stack of `num_encoder_layers` encoder blocks."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [EncoderLayer(config) for _ in range(config.num_encoder_layers)]
        )

    def forward(
        self,
        x: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        attentions: List[torch.Tensor] = []
        for layer in self.layers:
            x, attn = layer(x, src_mask=src_mask)
            attentions.append(attn)
        return x, attentions


class TransformerDecoder(nn.Module):
    """Stack of `num_decoder_layers` decoder blocks."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [DecoderLayer(config) for _ in range(config.num_decoder_layers)]
        )

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        self_attentions: List[torch.Tensor] = []
        cross_attentions: List[torch.Tensor] = []
        for layer in self.layers:
            x, self_attn, cross_attn = layer(
                x, memory, tgt_mask=tgt_mask, src_mask=src_mask
            )
            self_attentions.append(self_attn)
            cross_attentions.append(cross_attn)
        return x, self_attentions, cross_attentions


class TransformerSeq2Seq(nn.Module):
    """Complete encoder-decoder Transformer for French -> English NMT (Part 1)."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.src_pad_id = config.pad_id
        self.tgt_pad_id = config.tgt_pad_id if config.tgt_pad_id is not None else config.pad_id

        # Separate source and target embedding layers (learned pos emb, no dropout).
        self.encoder_embedding = TransformerEmbedding(
            vocab_size=config.src_vocab_size,
            hidden_size=config.hidden_size,
            max_sequence_length=config.max_sequence_length,
            pad_id=self.src_pad_id,
            scale_embeddings=config.scale_embeddings,
        )
        self.decoder_embedding = TransformerEmbedding(
            vocab_size=config.tgt_vocab_size,
            hidden_size=config.hidden_size,
            max_sequence_length=config.max_sequence_length,
            pad_id=self.tgt_pad_id,
            scale_embeddings=config.scale_embeddings,
        )

        self.encoder = TransformerEncoder(config)
        self.decoder = TransformerDecoder(config)

        # Output vocabulary projection (bias=False for direct weight tying).
        self.output_projection = nn.Linear(
            config.hidden_size, config.tgt_vocab_size, bias=False
        )

        self._init_parameters()

        # Part 1 Modification 3: Tie decoder input token embeddings and output projection.
        if config.tie_weights:
            self.output_projection.weight = self.decoder_embedding.token_embedding.weight

    def _init_parameters(self) -> None:
        """Initialize linear weights with Xavier uniform and embeddings with N(0, 0.02)."""
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.padding_idx is not None:
                    with torch.no_grad():
                        module.weight[module.padding_idx].zero_()
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def encode(
        self,
        src: torch.Tensor,
        return_attentions: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]],
    ]:
        """Encode source tokens `(B, S)` -> `(memory, src_mask)` (plus optional attentions)."""
        src_mask = create_padding_mask(src, self.src_pad_id)
        src_emb = self.encoder_embedding(src)
        memory, enc_attentions = self.encoder(src_emb, src_mask=src_mask)
        if return_attentions:
            return memory, src_mask, enc_attentions
        return memory, src_mask

    def decode(
        self,
        tgt_in: torch.Tensor,
        memory: torch.Tensor,
        src_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """Decode shifted targets `(B, T)` given encoder `memory` and `src_mask`."""
        tgt_mask = create_decoder_mask(tgt_in, self.tgt_pad_id)
        tgt_emb = self.decoder_embedding(tgt_in)
        hidden, self_attentions, cross_attentions = self.decoder(
            tgt_emb, memory, tgt_mask=tgt_mask, src_mask=src_mask
        )
        logits = self.output_projection(hidden)  # (B, T, V_tgt)
        return logits, self_attentions, cross_attentions

    def decode_step(
        self,
        tgt_seq: torch.Tensor,
        memory: torch.Tensor,
        src_mask: torch.Tensor,
        return_attentions: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        """Autoregressive helper for Member 3's greedy & beam search decoding.

        Args:
            tgt_seq: Tokens generated so far `(B, T_so_far)`, starting with `BOS`.
            memory:  Encoder output `(B, S, D)` from `encode()`.
            src_mask: Source padding mask `(B, 1, 1, S)` from `encode()`.

        Returns:
            last_logits: `(B, V_tgt)` scores for the next token.
            cross_attns: Optional list of `(B, H, T_so_far, S)` per decoder layer.
        """
        logits, _, cross_attentions = self.decode(tgt_seq, memory, src_mask)
        last_logits = logits[:, -1, :]
        if return_attentions:
            return last_logits, cross_attentions
        return last_logits, None

    def forward(
        self,
        src: torch.Tensor,
        tgt_in: torch.Tensor,
        return_attentions: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, List[torch.Tensor]]]]:
        """Full teacher-forced forward pass returning vocabulary logits `(B, T, V_tgt)`."""
        memory, src_mask, enc_attns = self.encode(src, return_attentions=True)
        logits, dec_self_attns, cross_attns = self.decode(tgt_in, memory, src_mask)

        if return_attentions:
            attentions = {
                "encoder_self": enc_attns,
                "decoder_self": dec_self_attns,
                "cross": cross_attns,
            }
            return logits, attentions
        return logits

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Count unique parameters (tied weights are counted once by PyTorch)."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())
