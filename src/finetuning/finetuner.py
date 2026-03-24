"""Pretrained model loading, layer freezing, and fine-tuning loop."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch_geometric.data

from src.configs.finetuning_config import FinetuningConfig
from src.configs.model_config import ModelConfig
from src.configs.feature_config import FeatureConfig
from src.configs.trainer_config import TrainerConfig
from src.datasets.label_builder import LabelBuilder
from src.interfaces.adapters import load_partial_state_dict
from src.models.base_model import BrainGNN
from src.models.registry import get_model
from src.training.label_normalizer import LabelNormalizer

log = logging.getLogger(__name__)


class Finetuner:
    """Orchestrates fine-tuning of a pretrained :class:`BrainGNN`.

    Parameters
    ----------
    cfg : FinetuningConfig
        Fine-tuning configuration (checkpoint path, frozen layers, LR groups).
    """

    def __init__(self, cfg: FinetuningConfig) -> None:
        self.cfg = cfg
        self._pretrained_state_dict: Optional[dict] = None
        self._source_model_config: Optional[ModelConfig] = None
        self._source_feature_config: Optional[FeatureConfig] = None
        self._checkpoint_path: Optional[Path] = None

    # ------------------------------------------------------------------
    # Checkpoint loading
    # ------------------------------------------------------------------

    def load_pretrained(self, checkpoint_path: Path) -> None:
        """Load a pretrained checkpoint from a fold directory.

        Reads ``model_config.json``, ``feature_config.json``, and the
        selected model weights (``model_best.pt`` or ``model_last.pt``).

        Parameters
        ----------
        checkpoint_path : Path
            Path to a fold checkpoint directory (e.g. ``checkpoints/fold_0``).

        Raises
        ------
        FileNotFoundError
            If required checkpoint files are missing.
        """
        checkpoint_path = Path(checkpoint_path)
        fold_dir = checkpoint_path / f"fold_{self.cfg.checkpoint_fold}"

        # Load architecture configs
        model_cfg_path = fold_dir / "model_config.json"
        feature_cfg_path = fold_dir / "feature_config.json"
        if not model_cfg_path.exists():
            raise FileNotFoundError(
                f"model_config.json not found in {fold_dir}. "
                "Was the checkpoint saved with config metadata?"
            )
        if not feature_cfg_path.exists():
            raise FileNotFoundError(
                f"feature_config.json not found in {fold_dir}. "
                "Was the checkpoint saved with config metadata?"
            )

        with open(model_cfg_path) as f:
            self._source_model_config = ModelConfig(**json.load(f))
        with open(feature_cfg_path) as f:
            self._source_feature_config = FeatureConfig(**json.load(f))

        # Load weights
        variant = self.cfg.checkpoint_variant
        weights_file = fold_dir / f"model_{variant}.pt"
        if not weights_file.exists():
            raise FileNotFoundError(
                f"model_{variant}.pt not found in {fold_dir}."
            )

        self._pretrained_state_dict = torch.load(
            weights_file, map_location="cpu", weights_only=True
        )
        self._checkpoint_path = checkpoint_path
        log.info(
            "Loaded pretrained checkpoint: %s (%s variant, %d keys)",
            fold_dir,
            variant,
            len(self._pretrained_state_dict),
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _load_weights_for_fold(self, checkpoint_path: Path, fold_idx: int) -> dict:
        """Load pretrained weights from a specific fold checkpoint.

        Used to match pretrained weights to the current CV fold so that
        the backbone never sees the fold's test subjects during pretraining.
        """
        fold_dir = Path(checkpoint_path) / f"fold_{fold_idx}"
        variant = self.cfg.checkpoint_variant
        weights_file = fold_dir / f"model_{variant}.pt"
        if not weights_file.exists():
            raise FileNotFoundError(
                f"model_{variant}.pt not found in {fold_dir}. "
                "Ensure a pretrained checkpoint exists for every CV fold."
            )
        state_dict = torch.load(weights_file, map_location="cpu", weights_only=True)
        log.info(
            "Fold %d: loaded pretrained weights from %s (%d keys)",
            fold_idx,
            fold_dir,
            len(state_dict),
        )
        return state_dict

    # ------------------------------------------------------------------
    # Model factory
    # ------------------------------------------------------------------

    def make_model_factory(
        self,
        num_nodes: int = 0,
    ) -> Callable[[], BrainGNN]:
        """Return a model factory that creates models with pretrained backbone + fresh head.

        Each call to the returned factory:
        1. Instantiates a fresh model with the pretrained architecture.
        2. Loads the pretrained state dict (backbone weights).
        3. Reinitialises the prediction head.
        4. Freezes layers specified in ``cfg.frozen_layers``.

        Parameters
        ----------
        num_nodes : int
            Number of nodes per graph (needed for MLP models).

        Returns
        -------
        Callable[[], BrainGNN]
        """
        if self._pretrained_state_dict is None:
            raise RuntimeError("Call load_pretrained() before make_model_factory().")

        model_cfg = self._source_model_config
        feature_cfg = self._source_feature_config
        state_dict = self._pretrained_state_dict
        frozen_layers = self.cfg.frozen_layers

        def factory() -> BrainGNN:
            model = get_model(
                name=model_cfg.name,
                cfg=model_cfg,
                node_feat_dim=feature_cfg.node_feat_dim,
                edge_feat_dim=feature_cfg.edge_feat_dim,
                num_nodes=num_nodes,
            )

            # Load pretrained weights (matching keys only)
            loaded, skipped = load_partial_state_dict(model, state_dict)
            log.info(
                "Loaded %d/%d keys from pretrained checkpoint (%d skipped)",
                len(loaded),
                len(loaded) + len(skipped),
                len(skipped),
            )

            # Reinitialise the prediction head
            _reinit_head(model)

            # Freeze specified layers
            _freeze_layers(model, frozen_layers)

            return model

        return factory

    # ------------------------------------------------------------------
    # Parameter groups
    # ------------------------------------------------------------------

    def build_param_groups(self, model: BrainGNN) -> List[Dict]:
        """Build optimizer parameter groups with per-layer learning rates.

        Unfrozen parameters not matching any ``lr_groups`` prefix use the
        default learning rate from the trainer config.

        Parameters
        ----------
        model : BrainGNN

        Returns
        -------
        List[Dict]
            Parameter groups suitable for ``torch.optim`` constructors.
        """
        lr_groups = self.cfg.lr_groups
        grouped_params: Dict[str, List[torch.nn.Parameter]] = {}
        default_params: List[torch.nn.Parameter] = []

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue

            matched = False
            for prefix, lr in lr_groups.items():
                if name.startswith(prefix):
                    grouped_params.setdefault(prefix, []).append(param)
                    matched = True
                    break

            if not matched:
                default_params.append(param)

        param_groups: List[Dict] = []
        for prefix, params in grouped_params.items():
            param_groups.append({"params": params, "lr": lr_groups[prefix]})

        if default_params:
            param_groups.append({"params": default_params})

        return param_groups

    # ------------------------------------------------------------------
    # Full finetuning run
    # ------------------------------------------------------------------

    def run(
        self,
        dataset: List[torch_geometric.data.Data],
        labels: np.ndarray,
        trainer_cfg: TrainerConfig,
        logger: "WandbLogger",  # noqa: F821
        label_builder: Optional[LabelBuilder] = None,
        label_components: Optional[pd.DataFrame] = None,
        glm_col_range: Optional[Tuple[int, int]] = None,
        glm_normalize: bool = True,
    ):
        """Run finetuning with cross-validation (same seed as pretraining).

        Parameters
        ----------
        dataset : List[Data]
            Full dataset of PyG graphs.
        labels : np.ndarray
            Target labels for the finetuning task.
        trainer_cfg : TrainerConfig
            Trainer config (seed controls CV split reproducibility).
        logger : WandbLogger
            Experiment logger.
        label_builder : Optional[LabelBuilder]
            For composite labels.
        label_components : Optional[pd.DataFrame]
            Raw component columns for composite labels.
        glm_col_range : Optional[Tuple[int, int]]
            GLM feature column range for per-fold normalisation.
        glm_normalize : bool
            Whether to z-score GLM features.

        Returns
        -------
        CVResult
        """
        from src.training.cross_validation import CrossValidator
        from src.training.trainer import Trainer

        # Override epochs from finetuning config
        ft_trainer_cfg = trainer_cfg.model_copy(
            update={"epochs": self.cfg.epochs}
        )

        num_nodes = dataset[0].num_nodes if dataset else 0
        finetuner = self
        ckpt_path = self._checkpoint_path

        # Build a sample model (from cfg.checkpoint_fold) to initialise param
        # groups for the Trainer.  Architecture is identical across all folds.
        _sample_state = self._load_weights_for_fold(ckpt_path, self.cfg.checkpoint_fold)
        _sample_model = get_model(
            name=self._source_model_config.name,
            cfg=self._source_model_config,
            node_feat_dim=self._source_feature_config.node_feat_dim,
            edge_feat_dim=self._source_feature_config.edge_feat_dim,
            num_nodes=num_nodes,
        )
        load_partial_state_dict(_sample_model, _sample_state)
        param_groups = self.build_param_groups(_sample_model)
        del _sample_model, _sample_state

        # Fold-aware factory: finetuning fold k loads pretrained weights from
        # pretraining fold k, so the backbone never saw fold k's test subjects.
        fold_counter = [0]

        def _ft_model_factory_with_groups():
            fold_idx = fold_counter[0]
            fold_counter[0] += 1

            state_dict = finetuner._load_weights_for_fold(ckpt_path, fold_idx)
            model = get_model(
                name=finetuner._source_model_config.name,
                cfg=finetuner._source_model_config,
                node_feat_dim=finetuner._source_feature_config.node_feat_dim,
                edge_feat_dim=finetuner._source_feature_config.edge_feat_dim,
                num_nodes=num_nodes,
            )
            load_partial_state_dict(model, state_dict)
            _reinit_head(model)
            _freeze_layers(model, finetuner.cfg.frozen_layers)
            ft_trainer._param_groups = finetuner.build_param_groups(model)
            return model

        ft_trainer = Trainer(
            cfg=ft_trainer_cfg,
            logger=logger,
            param_groups=param_groups,
        )

        cross_validator = CrossValidator(cfg=ft_trainer_cfg)

        log.info(
            "Starting finetuning %d-fold cross-validation (%d epochs)...",
            ft_trainer_cfg.n_folds,
            ft_trainer_cfg.epochs,
        )

        results = cross_validator.run(
            model_factory=_ft_model_factory_with_groups,
            dataset=dataset,
            labels=labels,
            trainer=ft_trainer,
            label_builder=label_builder,
            label_components=label_components,
            glm_col_range=glm_col_range,
            glm_normalize=glm_normalize,
            model_config=self._source_model_config.model_dump(),
            feature_config=self._source_feature_config.model_dump(),
        )

        return results

    @property
    def source_model_config(self) -> Optional[ModelConfig]:
        """Return the pretrained model's ModelConfig (after loading)."""
        return self._source_model_config

    @property
    def source_feature_config(self) -> Optional[FeatureConfig]:
        """Return the pretrained model's FeatureConfig (after loading)."""
        return self._source_feature_config


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _reinit_head(model: BrainGNN) -> None:
    """Reinitialise the prediction head of a BrainGNN model."""
    if hasattr(model, "head"):
        for m in model.head.modules():
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.kaiming_uniform_(m.weight)
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)
        log.info("Reinitialised prediction head")


def _freeze_layers(model: BrainGNN, frozen_prefixes: List[str]) -> None:
    """Freeze parameters whose names start with any of the given prefixes."""
    frozen_count = 0
    for name, param in model.named_parameters():
        if any(name.startswith(prefix) for prefix in frozen_prefixes):
            param.requires_grad = False
            frozen_count += 1
    if frozen_count:
        log.info("Froze %d parameters matching prefixes: %s", frozen_count, frozen_prefixes)
