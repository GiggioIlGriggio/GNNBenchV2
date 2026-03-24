"""Tests for the model module.

All tests use synthetic data — no real datasets.
"""

from __future__ import annotations

import pytest
import torch
import torch_geometric.data

from src.configs.model_config import ModelConfig
from src.models.base_model import BrainGNN
from src.models.backbones.base_backbone import GNNBackbone
from src.models.backbones.gcn import GCNBackbone
from src.models.backbones.gat import GATBackbone
from src.models.backbones.gin import GINBackbone
from src.models.backbones.transformer import GraphTransformerBackbone
from src.models.fusion.base_fusion import ModalityFusion
from src.models.fusion.concat_fusion import ConcatFusion
from src.models.fusion.attention_fusion import CrossAttentionFusion
from src.models.fusion.gated_fusion import GatedFusion
from src.models.heads.regression_head import RegressionHead
from src.models.registry import MODEL_REGISTRY, get_model


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_synthetic_data(
    num_nodes: int = 50,
    node_feat_dim: int = 2,
    num_edges: int = 200,
    edge_feat_dim: int = 1,
) -> torch_geometric.data.Data:
    """Create a synthetic PyG Data object for testing."""
    return torch_geometric.data.Data(
        x=torch.randn(num_nodes, node_feat_dim),
        edge_index=torch.randint(0, num_nodes, (2, num_edges)),
        edge_attr=torch.randn(num_edges, edge_feat_dim),
        y=torch.tensor([3.14], dtype=torch.float32),
    )


# ---------------------------------------------------------------------------
# Backbone tests
# ---------------------------------------------------------------------------

class TestGCNBackbone:
    """Tests for GCN backbone."""

    def test_forward_output_shape(self) -> None:
        """GCN forward should produce [num_nodes, hidden_dim]."""
        raise NotImplementedError(
            "TODO: instantiate GCNBackbone, forward synthetic data, "
            "assert output shape == [num_nodes, hidden_dim]"
        )

    def test_get_output_dim(self) -> None:
        """get_output_dim should match hidden_dim."""
        raise NotImplementedError(
            "TODO: assert backbone.get_output_dim() == cfg.hidden_dim"
        )


class TestGATBackbone:
    """Tests for GAT backbone."""

    def test_forward_output_shape(self) -> None:
        """GAT forward should produce [num_nodes, hidden_dim]."""
        raise NotImplementedError("TODO: same as GCN test but with GAT")

    def test_heads_divisibility(self) -> None:
        """hidden_dim must be divisible by heads."""
        raise NotImplementedError(
            "TODO: set hidden_dim=63, heads=4, assert error or assertion"
        )


class TestGINBackbone:
    """Tests for GIN backbone."""

    def test_forward_output_shape(self) -> None:
        """GIN forward should produce [num_nodes, hidden_dim]."""
        raise NotImplementedError("TODO: same structure as GCN test")


class TestGraphTransformerBackbone:
    """Tests for Graph Transformer backbone."""

    def test_forward_output_shape(self) -> None:
        """Transformer forward should produce [num_nodes, hidden_dim]."""
        raise NotImplementedError("TODO: same structure as GAT test")


# ---------------------------------------------------------------------------
# Fusion tests
# ---------------------------------------------------------------------------

class TestConcatFusion:
    """Tests for ConcatFusion."""

    def test_output_shape(self) -> None:
        """Output dim should be d_sc + d_fc."""
        raise NotImplementedError(
            "TODO: instantiate ConcatFusion(32, 32), forward two [B, 32] tensors, "
            "assert output shape [B, 64]"
        )

    def test_get_output_dim(self) -> None:
        """get_output_dim should return d_sc + d_fc."""
        raise NotImplementedError("TODO: assert get_output_dim() == 64")


class TestCrossAttentionFusion:
    """Tests for CrossAttentionFusion."""

    def test_output_shape(self) -> None:
        """Output should match d_out."""
        raise NotImplementedError("TODO: forward, assert shape [B, d_out]")


class TestGatedFusion:
    """Tests for GatedFusion."""

    def test_output_shape(self) -> None:
        """Output should match d_out."""
        raise NotImplementedError("TODO: forward, assert shape [B, d_out]")


# ---------------------------------------------------------------------------
# Prediction head tests
# ---------------------------------------------------------------------------

class TestRegressionHead:
    """Tests for RegressionHead."""

    def test_output_shape(self) -> None:
        """Output should be [B, 1]."""
        raise NotImplementedError(
            "TODO: instantiate RegressionHead, forward [B, embedding_dim], "
            "assert output [B, 1]"
        )


# ---------------------------------------------------------------------------
# Registry tests
# ---------------------------------------------------------------------------

class TestModelRegistry:
    """Tests for model registry."""

    def test_get_unknown_raises(self) -> None:
        """get_model with unregistered name should raise KeyError."""
        raise NotImplementedError(
            "TODO: call get_model('nonexistent', ...), assert KeyError"
        )

    def test_duplicate_registration_raises(self) -> None:
        """Registering the same name twice should raise ValueError."""
        raise NotImplementedError(
            "TODO: try to register a model with an existing name, assert ValueError"
        )
