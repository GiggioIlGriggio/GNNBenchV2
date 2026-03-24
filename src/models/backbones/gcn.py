"""GCN backbone using :class:`torch_geometric.nn.GCNConv`."""

from __future__ import annotations

import torch.nn as nn
from torch_geometric.nn import GCNConv

from src.configs.model_config import ModelConfig
from src.models.backbones.base_backbone import GNNBackbone


class GCNBackbone(GNNBackbone):
    """Graph Convolutional Network backbone.

    Parameters
    ----------
    cfg : ModelConfig
        Model hyperparameters (``hidden_dim``, ``num_layers``, ``dropout``,
        ``jk_mode``).
    in_channels : int
        Dimensionality of input node features.
    """

    def __init__(self, cfg: ModelConfig, in_channels: int) -> None:
        super().__init__(cfg, in_channels)

        self.convs.append(GCNConv(in_channels, cfg.hidden_dim))
        for _ in range(1, cfg.num_layers):
            self.convs.append(GCNConv(cfg.hidden_dim, cfg.hidden_dim))

        for _ in range(cfg.num_layers):
            self.norms.append(nn.BatchNorm1d(cfg.hidden_dim))

        self._build_jk()
