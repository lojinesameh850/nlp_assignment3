"""Saving / loading checkpoints for both models (Section 7 — Member 2, Note 8).

A checkpoint is one `torch.save`d dict holding everything needed to either
  (a) RESUME training exactly where it stopped (weights + optimizer + scheduler + epoch), or
  (b) REBUILD the model from scratch for evaluation / the live demo (model type + config).
"""

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from src.config import RNNConfig, TransformerConfig
from src.rnn import RNNSeq2Seq
from src.transformer import TransformerSeq2Seq

MODEL_REGISTRY = {
    "transformer": (TransformerSeq2Seq, TransformerConfig),
    "rnn": (RNNSeq2Seq, RNNConfig),
}


def model_type_of(model: nn.Module) -> str:
    for name, (model_cls, _) in MODEL_REGISTRY.items():
        if isinstance(model, model_cls):
            return name
    raise TypeError(f"Unknown model class: {type(model).__name__}")


def build_model(model_type: str, config: Any) -> nn.Module:
    model_cls, _ = MODEL_REGISTRY[model_type]
    return model_cls(config)


def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    epoch: int,
    best_val_loss: float,
    config: Any,
    metadata: Optional[Dict[str, Any]] = None,
    scheduler: Optional[Any] = None,
) -> None:
    """Write a checkpoint atomically (temp file + rename), so a crash never leaves a broken file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {
        "model_type": model_type_of(model),
        "config": config.to_dict(),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "metadata": metadata or {},
    }
    tmp_path = path + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    map_location: Any = "cpu",
    scheduler: Optional[Any] = None,
) -> Dict[str, Any]:
    """Load weights (and optionally optimizer/scheduler state) into existing objects.

    Returns the checkpoint's bookkeeping: epoch, best_val_loss, config, metadata, model_type.
    """
    # weights_only=True: only tensors / plain Python containers are unpickled (safe).
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and ckpt.get("optimizer_state") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    if scheduler is not None and ckpt.get("scheduler_state") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state"])
    return {
        "model_type": ckpt["model_type"],
        "epoch": ckpt["epoch"],
        "best_val_loss": ckpt["best_val_loss"],
        "config": ckpt["config"],
        "metadata": ckpt.get("metadata", {}),
    }


def build_model_from_checkpoint(
    path: str, device: Any = "cpu"
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Rebuild the exact architecture stored in the checkpoint and load its weights.

    Used by evaluation / visualization / the live demo: no need to remember hyperparameters.
    Returns (model in eval mode, checkpoint info dict).
    """
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model_type = ckpt["model_type"]
    _, config_cls = MODEL_REGISTRY[model_type]
    config = config_cls.from_dict(ckpt["config"])
    model = build_model(model_type, config).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    info = {
        "model_type": model_type,
        "config": config,
        "epoch": ckpt["epoch"],
        "best_val_loss": ckpt["best_val_loss"],
        "metadata": ckpt.get("metadata", {}),
    }
    return model, info


class CheckpointManager:
    """Keeps `latest.pt` (every epoch), `best.pt` (lowest val loss) and `history.json`."""

    def __init__(self, output_dir: str) -> None:
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.latest_path = os.path.join(output_dir, "latest.pt")
        self.best_path = os.path.join(output_dir, "best.pt")
        self.history_path = os.path.join(output_dir, "history.json")

    def save_epoch(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        val_loss: float,
        best_val_loss: float,
        config: Any,
        metadata: Optional[Dict[str, Any]] = None,
        scheduler: Optional[Any] = None,
    ) -> Tuple[float, bool]:
        """Save latest.pt, and best.pt if val_loss improved. Returns (new best, is_best)."""
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
        save_checkpoint(
            self.latest_path, model, optimizer, epoch, best_val_loss, config, metadata, scheduler
        )
        if is_best:
            save_checkpoint(
                self.best_path, model, optimizer, epoch, best_val_loss, config, metadata, scheduler
            )
        return best_val_loss, is_best

    def save_history(self, history: List[Dict[str, Any]]) -> None:
        with open(self.history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    def load_history(self) -> List[Dict[str, Any]]:
        if not os.path.exists(self.history_path):
            return []
        with open(self.history_path, "r", encoding="utf-8") as f:
            return json.load(f)
