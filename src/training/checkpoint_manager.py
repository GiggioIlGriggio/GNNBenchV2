"""Fold checkpoint save/load manager."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import torch

from src.training.label_normalizer import LabelNormalizer
from src.training.metrics import MetricDict


# ---------------------------------------------------------------------------
# Checkpoint container
# ---------------------------------------------------------------------------

@dataclass
class FoldCheckpoint:
    """Contents of a saved fold checkpoint.

    Attributes
    ----------
    fold_idx : int
        Fold index.
    best_model_state_dict : dict
        PyTorch model state dict from the best epoch.
    last_model_state_dict : dict
        PyTorch model state dict from the final epoch.
    normalizer : LabelNormalizer
        Fitted label normaliser for this fold.
    best_metrics : MetricDict
        Validation metrics at the best epoch.
    best_epoch : int
        Epoch index of the best checkpoint.
    last_metrics : MetricDict
        Validation metrics at the last epoch.
    last_epoch : int
        Epoch index of the last checkpoint.
    """

    fold_idx: int = 0
    best_model_state_dict: dict = None  # type: ignore[assignment]
    last_model_state_dict: dict = None  # type: ignore[assignment]
    normalizer: Optional[LabelNormalizer] = None
    best_metrics: MetricDict = None  # type: ignore[assignment]
    best_epoch: int = 0
    last_metrics: MetricDict = None  # type: ignore[assignment]
    last_epoch: int = 0


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------

class CheckpointManager:
    """Save and load per-fold checkpoints.

    Parameters
    ----------
    checkpoint_dir : str | Path
        Root directory for all checkpoints.
    """

    def __init__(self, checkpoint_dir: str | Path) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)

    def save_fold_checkpoint(
        self,
        fold_idx: int,
        best_model_state_dict: dict,
        last_model_state_dict: dict,
        label_normalizer: LabelNormalizer,
        best_metrics: MetricDict,
        best_epoch: int,
        last_metrics: MetricDict,
        last_epoch: int,
        model_config: Optional[Dict] = None,
        feature_config: Optional[Dict] = None,
    ) -> Path:
        """Save best and last model checkpoints, normaliser, and metrics for one fold.

        Parameters
        ----------
        fold_idx : int
        best_model_state_dict : dict
            State dict from the epoch with the best validation metric.
        last_model_state_dict : dict
            State dict from the final training epoch.
        label_normalizer : LabelNormalizer
        best_metrics : MetricDict
        best_epoch : int
        last_metrics : MetricDict
        last_epoch : int
        model_config : Optional[Dict]
            Serialised ModelConfig (for checkpoint self-containment).
        feature_config : Optional[Dict]
            Serialised FeatureConfig (for checkpoint self-containment).

        Returns
        -------
        Path
            Directory where the checkpoint was saved.
        """
        fold_dir = self.get_fold_dir(fold_idx)
        fold_dir.mkdir(parents=True, exist_ok=True)

        torch.save(best_model_state_dict, fold_dir / "model_best.pt")
        torch.save(last_model_state_dict, fold_dir / "model_last.pt")

        with open(fold_dir / "normalizer.pkl", "wb") as f:
            pickle.dump(label_normalizer, f)

        with open(fold_dir / "metrics.json", "w") as f:
            json.dump(
                {
                    "best": {"metrics": best_metrics, "epoch": best_epoch},
                    "last": {"metrics": last_metrics, "epoch": last_epoch},
                },
                f,
                indent=2,
            )

        if model_config is not None:
            with open(fold_dir / "model_config.json", "w") as f:
                json.dump(model_config, f, indent=2)

        if feature_config is not None:
            with open(fold_dir / "feature_config.json", "w") as f:
                json.dump(feature_config, f, indent=2)

        return fold_dir

    def load_fold_checkpoint(self, fold_idx: int) -> FoldCheckpoint:
        """Load a fold's checkpoint from disk.

        Parameters
        ----------
        fold_idx : int

        Returns
        -------
        FoldCheckpoint

        Raises
        ------
        FileNotFoundError
            If the checkpoint directory for the fold does not exist.
        """
        raise NotImplementedError(
            "TODO: load model state_dict, normalizer, and metrics"
        )

    def get_fold_dir(self, fold_idx: int) -> Path:
        """Return the path to a fold's checkpoint directory.

        Parameters
        ----------
        fold_idx : int

        Returns
        -------
        Path
        """
        return self.checkpoint_dir / f"fold_{fold_idx}"
