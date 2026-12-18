"""Configuration dataclasses for Lab 3 (Section 1 — Member 1).

Stores the exact baseline hyperparameters specified in the Lab 3 PDF for both
the Transformer (Part 1) and the Bi-LSTM + Additive Attention RNN (Part 2),
along with validation and serialization helpers for checkpointing (Note 8).
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


@dataclass
class TransformerConfig:
    """Hyperparameters for the encoder-decoder Transformer (Part 1).

    Defaults match the baseline table on Page 2 of the Lab 3 PDF.
    """

    # Vocabulary & special token IDs (populated from the BPE tokenizers)
    src_vocab_size: int = 8000
    tgt_vocab_size: int = 8000
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    tgt_pad_id: Optional[int] = None

    # PDF baseline architecture parameters
    hidden_size: int = 32
    intermediate_size: int = 32 * 4  # 128
    num_attention_heads: int = 4
    num_encoder_layers: int = 3
    num_decoder_layers: int = 3
    max_sequence_length: int = 32
    hidden_dropout_prob: float = 0.1

    # PDF baseline training parameters
    batch_size: int = 32
    learning_rate: float = 1e-3
    max_epochs: int = 10

    # Explicit architectural options (documented in MEMBER1_EXPLANATION.md)
    activation: str = "gelu"
    layer_norm_eps: float = 1e-5
    scale_embeddings: bool = False
    tie_weights: bool = True  # Part 1 Modification 3 (required by default)

    def __post_init__(self) -> None:
        if self.tgt_pad_id is None:
            self.tgt_pad_id = self.pad_id
        self.validate()

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    def validate(self) -> None:
        if self.src_vocab_size <= 0 or self.tgt_vocab_size <= 0:
            raise ValueError("Vocabulary sizes must be positive integers.")
        if self.hidden_size <= 0:
            raise ValueError("hidden_size must be positive.")
        if self.intermediate_size <= 0:
            raise ValueError("intermediate_size must be positive.")
        if self.num_attention_heads <= 0:
            raise ValueError("num_attention_heads must be positive.")
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})."
            )
        if self.num_encoder_layers <= 0 or self.num_decoder_layers <= 0:
            raise ValueError("Encoder and decoder layer counts must be positive.")
        if self.max_sequence_length <= 0:
            raise ValueError("max_sequence_length must be positive.")
        if not (0.0 <= self.hidden_dropout_prob < 1.0):
            raise ValueError("hidden_dropout_prob must be in [0.0, 1.0).")
        if self.activation not in {"gelu", "relu"}:
            raise ValueError(f"Unsupported activation '{self.activation}'. Use 'gelu' or 'relu'.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TransformerConfig":
        return cls(**data)


@dataclass
class RNNConfig:
    """Hyperparameters for the Bi-LSTM + Additive Attention Seq2Seq (Part 2).

    Shared here so Member 2 (RNN & Trainer) and Member 3 (Evaluation &
    Experiments) use the exact same config/serialization contract as Member 1.
    Defaults match the baseline table on Page 3 of the Lab 3 PDF.
    """

    src_vocab_size: int = 8000
    tgt_vocab_size: int = 8000
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    tgt_pad_id: Optional[int] = None

    # PDF baseline architecture parameters
    embed_size: int = 256
    hidden_size: int = 512
    encoder_bidirectional: bool = True
    num_layers: int = 1
    lstm_dropout: float = 0.3

    # PDF baseline training parameters
    batch_size: int = 32
    learning_rate: float = 1e-3
    max_epochs: int = 10
    max_sequence_length: int = 32

    def __post_init__(self) -> None:
        if self.tgt_pad_id is None:
            self.tgt_pad_id = self.pad_id
        self.validate()

    def validate(self) -> None:
        if self.src_vocab_size <= 0 or self.tgt_vocab_size <= 0:
            raise ValueError("Vocabulary sizes must be positive integers.")
        if self.embed_size <= 0 or self.hidden_size <= 0:
            raise ValueError("embed_size and hidden_size must be positive.")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive.")
        if not (0.0 <= self.lstm_dropout < 1.0):
            raise ValueError("lstm_dropout must be in [0.0, 1.0).")
        if self.max_sequence_length <= 0:
            raise ValueError("max_sequence_length must be positive.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RNNConfig":
        return cls(**data)


@dataclass
class DataConfig:
    """Paths and loader settings for parallel French-English splits."""

    data_dir: str = "data"
    src_tokenizer_path: Optional[str] = None
    tgt_tokenizer_path: Optional[str] = None
    train_src: Optional[str] = None
    train_tgt: Optional[str] = None
    val_src: Optional[str] = None
    val_tgt: Optional[str] = None
    test_src: Optional[str] = None
    test_tgt: Optional[str] = None
    max_sequence_length: int = 32
    batch_size: int = 32
    num_workers: int = 0
    seed: int = 42
    max_train_samples: Optional[int] = None
    max_val_samples: Optional[int] = None
    max_test_samples: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
