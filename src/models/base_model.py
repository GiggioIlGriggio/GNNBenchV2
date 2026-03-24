"""Abstract base class for all brain GNN models."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn
import torch_geometric.data


class BrainGNN(nn.Module, ABC):
    """Abstract base for all brain GNN models.

    Subclasses compose a :class:`GNNBackbone`, an optional
    :class:`ModalityFusion` module, and a :class:`PredictionHead`.

    The ``forward`` method is final — override ``encode`` and ``decode``
    in subclasses.
    """

    @abstractmethod
    def encode(self, data: torch_geometric.data.Data) -> torch.Tensor:
        """Produce a graph-level embedding from a PyG Data object.

        Parameters
        ----------
        data : torch_geometric.data.Data
            Must have ``x: [N, node_feat_dim]`` and
            ``edge_attr: [E, edge_feat_dim]``.

        Returns
        -------
        torch.Tensor
            Shape ``[batch_size, embedding_dim]``.
        """

    @abstractmethod
    def decode(self, embedding: torch.Tensor) -> torch.Tensor:
        """Map graph-level embedding to scalar prediction.

        Parameters
        ----------
        embedding : torch.Tensor
            Shape ``[batch_size, embedding_dim]``.

        Returns
        -------
        torch.Tensor
            Shape ``[batch_size, 1]``.
        """

    def forward(self, data: torch_geometric.data.Data) -> torch.Tensor:
        """Full forward pass: ``encode`` → ``decode``.

        **Do not override.**

        Parameters
        ----------
        data : torch_geometric.data.Data

        Returns
        -------
        torch.Tensor
            Shape ``[batch_size, 1]``.
        """
        embedding = self.encode(data)
        return self.decode(embedding)
