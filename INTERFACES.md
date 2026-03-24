# INTERFACES.md — Full Interface Report

> Auto-generated interface documentation for the GNN Brain Connectivity
> Benchmarking Platform. Every public class and function is documented below.

---

## 1. Configuration Module (`src/configs/`)

### 1.1 `DatasetConfig` — `src/configs/dataset_config.py`

| Field | Content |
|---|---|
| **Purpose** | Pydantic v2 schema for all dataset-related configuration. |
| **Fields** | `name: str` — registered dataset name (e.g., `"orbit"`). `root: str` — filesystem root of the dataset. `timepoints: List[str]` — which timepoints to load (e.g., `["T0"]` or `["T0","T1"]`). `modality: Literal["sc","fc","multimodal"]` — connectivity modality. `atlas: str` — parcellation atlas name (e.g., `"schaefer400"`). `sc_type: str` — structural connectivity variant. `fc_task: str` — functional task condition (e.g., `"rest"`). `edge_threshold_mode: Literal["absolute","topk_percent","none"]`. `edge_threshold_value: float`. `num_workers: int` — DataLoader workers. `batch_size: int`. |
| **Config keys consumed** | `dataset.*` from Hydra |
| **Extension point** | Add new fields for new datasets; existing code reads only known fields. |

---

### 1.2 `FeatureConfig` — `src/configs/feature_config.py`

| Field | Content |
|---|---|
| **Purpose** | Declares which node and edge features to compute. |
| **Fields** | `node_features: List[str]` — names of enabled node feature methods. `edge_features: List[str]` — names of enabled edge feature methods. `node_feat_dim: int` — expected output dimension (readonly, computed). `edge_feat_dim: int` — expected output dimension (readonly, computed). |
| **Config keys consumed** | `features.*` |
| **Extension point** | Add new feature name to the list; implement the matching method in `FeatureBuilder`. |

---

### 1.3 `LabelConfig` — `src/configs/label_config.py`

| Field | Content |
|---|---|
| **Purpose** | Specifies which label column(s) to extract and composite method. |
| **Fields** | `target: Optional[str]` — single column name. `composite: Optional[Dict[str,float]]` — weighted composite `{column: weight}`. `composite_method: Literal["weighted","pca"]`. `metadata_file: str` — relative path within dataset root. |
| **Config keys consumed** | `labels.*` |

---

### 1.4 `ModelConfig` — `src/configs/model_config.py`

| Field | Content |
|---|---|
| **Purpose** | All model hyperparameters. |
| **Fields** | `name: str` — registered model name. `backbone: str` — backbone type. `hidden_dim: int`. `num_layers: int`. `dropout: float`. `heads: int` — for attention-based models. `pooling: Literal["mean","max","add","attention"]`. `fusion: Optional[str]` — fusion strategy name (null for unimodal). `jk_mode: Literal["last","cat","max"]`. `embedding_dim: int`. |
| **Config keys consumed** | `model.*` |
| **Extension point** | New backbone/fusion registered in `registry.py`; config name matches registry key. |

---

### 1.5 `TrainerConfig` — `src/configs/trainer_config.py`

| Field | Content |
|---|---|
| **Purpose** | Training loop and cross-validation parameters. |
| **Fields** | `optimizer: str` — optimizer class name. `lr: float`. `weight_decay: float`. `epochs: int`. `scheduler: Optional[str]`. `scheduler_params: Dict[str,Any]`. `early_stopping_patience: int`. `early_stopping_metric: str`. `early_stopping_min_delta: float`. `n_folds: int`. `val_ratio: float`. `test_ratio: float`. `stratify_bins: int`. `seed: int`. `gradient_clip_val: Optional[float]`. |
| **Config keys consumed** | `trainer.*` |

---

### 1.6 `SweepConfig` — `src/configs/sweep_config.py`

| Field | Content |
|---|---|
| **Purpose** | Hyperparameter sweep configuration. |
| **Fields** | `enabled: bool`. `method: Literal["bayesian","random","grid"]`. `n_trials: int`. `objective_metric: str`. `direction: Literal["minimize","maximize"]`. |
| **Config keys consumed** | `sweep.*` |

---

### 1.7 `FinetuningConfig` — `src/configs/finetuning_config.py`

| Field | Content |
|---|---|
| **Purpose** | Fine-tuning and transfer-learning parameters. |
| **Fields** | `enabled: bool`. `checkpoint_path: str`. `frozen_layers: List[str]`. `lr_groups: Dict[str,float]`. `epochs: int`. `adapter_dim: Optional[int]`. |
| **Config keys consumed** | `finetuning.*` |

---

### 1.8 `LoggingConfig` — `src/configs/logging_config.py`

| Field | Content |
|---|---|
| **Purpose** | Weights & Biases logging configuration. |
| **Fields** | `enabled: bool`. `project: str`. `entity: Optional[str]`. `run_name: Optional[str]`. `tags: List[str]`. `log_frequency: int`. |
| **Config keys consumed** | `logging.*` |

---

## 2. Dataset Module (`src/datasets/`)

### 2.1 `BrainGraphDataset` (abstract) — `src/datasets/base_dataset.py`

| Field | Content |
|---|---|
| **Purpose** | Abstract base for all brain graph datasets. |
| **Inputs** | `cfg: DatasetConfig`, `feature_cfg: FeatureConfig`, `label_cfg: LabelConfig` |
| **Outputs** | N/A (constructor) |
| **Config keys consumed** | `dataset.*`, `features.*`, `labels.*` |

#### `load_raw(self) -> None`

| Field | Content |
|---|---|
| **Purpose** | Load raw data from disk into internal state. |
| **Inputs** | None (reads `self.cfg`) |
| **Outputs** | None — populates `self._subject_ids: List[str]` |
| **Raises** | `FileNotFoundError` if dataset root does not exist |
| **Compatibility constraints** | Must be called before `build_graph` or `get_dataset` |

#### `build_graph(self, subject_id: str) -> torch_geometric.data.Data`

| Field | Content |
|---|---|
| **Purpose** | Construct a PyG Data object for a single subject. |
| **Inputs** | `subject_id: str` |
| **Outputs** | `Data` satisfying the compatibility contract (§6): `x:[N, node_feat_dim]`, `edge_index:[2, E]`, `edge_attr:[E, edge_feat_dim]`, `y:[1]` |
| **Raises** | `KeyError` if subject not found; `ValueError` if contract violated |
| **Compatibility constraints** | Output validated by `validate_graph_contract()` |
| **Extension point** | Subclass and implement for new datasets |

#### `get_dataset(self) -> List[Data]`

| Field | Content |
|---|---|
| **Purpose** | Call `build_graph` for all subjects; return the list. |
| **Inputs** | None |
| **Outputs** | `List[Data]` |

#### `get_labels(self) -> np.ndarray`

| Field | Content |
|---|---|
| **Purpose** | Return label array of shape `[N]` via `LabelBuilder`. |
| **Outputs** | `np.ndarray` of shape `[num_subjects]` |

#### `get_subject_ids(self) -> List[str]`

| Field | Content |
|---|---|
| **Purpose** | Return subject IDs populated by `load_raw`. |
| **Outputs** | `List[str]` |

---

### 2.2 `RawGraphData` — `src/datasets/base_dataset.py`

| Field | Content |
|---|---|
| **Purpose** | Per-subject raw graph data container (edge-list format). |
| **Fields** | `subject_id: str`. `sc_edge_index: Optional[Tensor]` `[2, E_sc]`. `sc_edge_attr: Optional[Tensor]` `[E_sc, feat_dim]`. `fc_edge_index: Optional[Tensor]` `[2, E_fc]`. `fc_edge_attr: Optional[Tensor]` `[E_fc, feat_dim]`. `num_nodes: int`. `metadata: Dict[str, Any]` (age, sex, scores). |
| **Compatibility constraints** | At least one of SC/FC must be populated for the requested modality. |

---

### 2.3 `FeatureBuilder` — `src/datasets/feature_builder.py`

| Field | Content |
|---|---|
| **Purpose** | Assembles node and edge features from declarative config. |
| **Inputs** | `cfg: FeatureConfig` |
| **Config keys consumed** | `features.node_features`, `features.edge_features` |
| **Extension point** | Add a method named `_node_feat_<name>` and enable it in YAML — no other file changes. |

#### `build_node_features(self, graph_data: RawGraphData) -> torch.Tensor`

| Field | Content |
|---|---|
| **Purpose** | Compute all enabled node features and concatenate. |
| **Inputs** | `graph_data: RawGraphData` |
| **Outputs** | `Tensor` of shape `[num_nodes, node_feat_dim]` |
| **Raises** | `ValueError` if a requested feature method is not found |

#### `build_edge_features(self, graph_data: RawGraphData) -> torch.Tensor`

| Field | Content |
|---|---|
| **Purpose** | Compute all enabled edge features and concatenate. |
| **Inputs** | `graph_data: RawGraphData` |
| **Outputs** | `Tensor` of shape `[num_edges, edge_feat_dim]` |

#### `get_node_feat_dim(self) -> int` / `get_edge_feat_dim(self) -> int`

| Field | Content |
|---|---|
| **Purpose** | Return the output dimensionality of features. |
| **Outputs** | `int` |

---

### 2.4 `LabelBuilder` — `src/datasets/label_builder.py`

#### `build(self, subject_ids: List[str], metadata: pd.DataFrame) -> np.ndarray`

| Field | Content |
|---|---|
| **Purpose** | Extract labels for given subjects from metadata. |
| **Inputs** | `subject_ids: List[str]`, `metadata: pd.DataFrame` |
| **Outputs** | `np.ndarray` of shape `[len(subject_ids)]` |
| **Raises** | `ValueError` if any subject missing from metadata |
| **Config keys consumed** | `labels.target`, `labels.composite`, `labels.composite_method` |

#### `get_label_names(self) -> List[str]`

| Field | Content |
|---|---|
| **Purpose** | Human-readable names of label components for logging. |
| **Outputs** | `List[str]` |

---

### 2.5 `ORBITDataset` — `src/datasets/orbit_dataset.py`

| Field | Content |
|---|---|
| **Purpose** | ORBIT-specific brain graph dataset loader. |
| **Inputs** | `cfg: DatasetConfig`, `feature_cfg: FeatureConfig`, `label_cfg: LabelConfig` |
| **Compatibility constraints** | Root must contain `T0/`/`T1/` with `Structural_Mats/`, `Functional_Mats/`, `Tabular_Data/`. SC files: `sub-XXX.mat`. FC files: `sub-XXX/<task>/fc_matrix.npy`. |
| **Extension point** | Subclass `BrainGraphDataset`; register via `@register_dataset("orbit")` |

---

### 2.6 Dataset Registry — `src/datasets/registry.py`

#### `register_dataset(name: str)` (decorator)

| Field | Content |
|---|---|
| **Purpose** | Register a `BrainGraphDataset` subclass by name. |
| **Inputs** | `name: str` |

#### `get_dataset(name: str, ...) -> BrainGraphDataset`

| Field | Content |
|---|---|
| **Purpose** | Instantiate a dataset by registered name. |
| **Raises** | `KeyError` if name not registered |

---

## 3. Model Module (`src/models/`)

### 3.1 `BrainGNN` (abstract) — `src/models/base_model.py`

| Field | Content |
|---|---|
| **Purpose** | Abstract base for all brain GNN models. |
| **Extension point** | Subclass; compose backbone + optional fusion + head. |

#### `encode(self, data: Data) -> Tensor`

| Field | Content |
|---|---|
| **Purpose** | Produce graph-level embedding from PyG Data. |
| **Inputs** | `data: Data` with `x:[N, node_feat_dim]`, `edge_attr:[E, edge_feat_dim]` |
| **Outputs** | `Tensor [batch_size, embedding_dim]` |

#### `decode(self, embedding: Tensor) -> Tensor`

| Field | Content |
|---|---|
| **Purpose** | Map embedding to scalar prediction. |
| **Inputs** | `Tensor [batch_size, embedding_dim]` |
| **Outputs** | `Tensor [batch_size, 1]` |

#### `forward(self, data: Data) -> Tensor`

| Field | Content |
|---|---|
| **Purpose** | Calls `encode` → `decode`. Do not override. |
| **Outputs** | `Tensor [batch_size, 1]` |

---

### 3.2 `GNNBackbone` (abstract) — `src/models/backbones/base_backbone.py`

#### `forward(self, data: Data) -> Tensor`

| Field | Content |
|---|---|
| **Purpose** | Produce node-level embeddings. Global pooling handled by `BrainGNN`. |
| **Outputs** | `Tensor [num_nodes, hidden_dim]` |

#### `get_output_dim(self) -> int`

| Field | Content |
|---|---|
| **Purpose** | Dimensionality of node embeddings produced. |

---

### 3.3 Concrete Backbones

#### `GCNBackbone` — `src/models/backbones/gcn.py`

| Field | Content |
|---|---|
| **Purpose** | GCN-based backbone using `GCNConv`. |
| **Config keys consumed** | `model.hidden_dim`, `model.num_layers`, `model.dropout`, `model.jk_mode` |

#### `GATBackbone` — `src/models/backbones/gat.py`

| Field | Content |
|---|---|
| **Purpose** | GAT-based backbone using `GATConv`. |
| **Config keys consumed** | Same as GCN plus `model.heads` |

#### `GINBackbone` — `src/models/backbones/gin.py`

| Field | Content |
|---|---|
| **Purpose** | GIN-based backbone using `GINConv`. |

#### `GraphTransformerBackbone` — `src/models/backbones/transformer.py`

| Field | Content |
|---|---|
| **Purpose** | Transformer-based backbone using `TransformerConv`. |
| **Config keys consumed** | Same as GAT |

---

### 3.4 `ModalityFusion` (abstract) — `src/models/fusion/base_fusion.py`

#### `forward(self, emb_sc: Tensor, emb_fc: Tensor) -> Tensor`

| Field | Content |
|---|---|
| **Purpose** | Fuse SC and FC graph-level embeddings. |
| **Inputs** | `emb_sc: [B, d_sc]`, `emb_fc: [B, d_fc]` |
| **Outputs** | `Tensor [B, d_out]` |

#### `get_output_dim(self) -> int`

---

### 3.5 Concrete Fusion Strategies

#### `ConcatFusion` — `src/models/fusion/concat_fusion.py`

| Field | Content |
|---|---|
| **Purpose** | Concatenate SC and FC embeddings. `d_out = d_sc + d_fc`. |

#### `CrossAttentionFusion` — `src/models/fusion/attention_fusion.py`

| Field | Content |
|---|---|
| **Purpose** | Cross-attention fusion between modality embeddings. |

#### `GatedFusion` — `src/models/fusion/gated_fusion.py`

| Field | Content |
|---|---|
| **Purpose** | Learnable gating mechanism to weight modality contributions. |

---

### 3.6 `PredictionHead` (abstract) — `src/models/heads/base_head.py`

#### `forward(self, embedding: Tensor) -> Tensor`

| Field | Content |
|---|---|
| **Purpose** | Map embedding to prediction. |
| **Inputs** | `[B, embedding_dim]` |
| **Outputs** | `[B, 1]` |

---

### 3.7 `RegressionHead` — `src/models/heads/regression_head.py`

| Field | Content |
|---|---|
| **Purpose** | MLP-based regression head for continuous targets. |

---

### 3.8 Model Registry — `src/models/registry.py`

Same pattern as dataset registry.

---

## 4. Training Module (`src/training/`)

### 4.1 `Trainer` — `src/training/trainer.py`

#### `fit(self, model, train_loader, val_loader, label_normalizer, fold_idx) -> TrainResult`

| Field | Content |
|---|---|
| **Purpose** | Train one fold: full training loop with early stopping. |
| **Inputs** | `model: BrainGNN`, `train_loader: DataLoader`, `val_loader: DataLoader`, `label_normalizer: LabelNormalizer`, `fold_idx: int` |
| **Outputs** | `TrainResult` — final metrics, best epoch, training history |
| **Config keys consumed** | `trainer.lr`, `trainer.epochs`, `trainer.optimizer`, `trainer.scheduler`, `trainer.early_stopping_*`, `trainer.gradient_clip_val` |

#### `evaluate(self, model, loader, label_normalizer, split) -> MetricDict`

| Field | Content |
|---|---|
| **Purpose** | Evaluate model on a data split. |
| **Inputs** | `model: BrainGNN`, `loader: DataLoader`, `label_normalizer: LabelNormalizer`, `split: Literal["val","test"]` |
| **Outputs** | `MetricDict` |

---

### 4.2 `LabelNormalizer` — `src/training/label_normalizer.py`

| Field | Content |
|---|---|
| **Purpose** | Per-fold label normalization. Prevents data leakage. |
| **Config keys consumed** | `trainer.label_norm_strategy` (implicit, via `TrainerConfig`) |

#### `fit(self, y_train: np.ndarray) -> None`

#### `transform(self, y: np.ndarray) -> np.ndarray`

#### `inverse_transform(self, y: np.ndarray) -> np.ndarray`

#### `fit_transform(self, y_train: np.ndarray) -> np.ndarray`

#### `save(self, path: Path) -> None` / `load(cls, path: Path) -> LabelNormalizer`

| Field | Content |
|---|---|
| **Compatibility constraints** | Serializable alongside fold checkpoints. |
| **Supported strategies** | `standard`, `robust`, `minmax`, `none` |

---

### 4.3 `CrossValidator` — `src/training/cross_validation.py`

#### `split(self, dataset, labels) -> Iterator[Tuple[List[int], List[int], List[int]]]`

| Field | Content |
|---|---|
| **Purpose** | Yield (train, val, test) index tuples per fold. |
| **Inputs** | `dataset: List[Data]`, `labels: np.ndarray` |
| **Compatibility constraints** | Stratification bins continuous labels into quantile buckets. |
| **Config keys consumed** | `trainer.n_folds`, `trainer.val_ratio`, `trainer.test_ratio`, `trainer.stratify_bins`, `trainer.seed` |

#### `run(self, model_factory, dataset, labels, trainer) -> CVResult`

| Field | Content |
|---|---|
| **Purpose** | Orchestrate full cross-validation: loop over folds, train/evaluate, aggregate. |
| **Inputs** | `model_factory: Callable[[], BrainGNN]`, `dataset: List[Data]`, `labels: np.ndarray`, `trainer: Trainer` |
| **Outputs** | `CVResult` — per-fold metrics + aggregated summary |

---

### 4.4 `compute_metrics` / `aggregate_fold_metrics` — `src/training/metrics.py`

#### `compute_metrics(y_true, y_pred) -> MetricDict`

| Field | Content |
|---|---|
| **Purpose** | Compute MAE, RMSE, R², Pearson r. |
| **Inputs** | `y_true: np.ndarray`, `y_pred: np.ndarray` |
| **Outputs** | `MetricDict` (`Dict[str, float]`) |

#### `aggregate_fold_metrics(fold_metrics: List[MetricDict]) -> AggregatedMetrics`

| Field | Content |
|---|---|
| **Purpose** | Mean ± std and 95% CI per metric across folds. |

---

### 4.5 `CheckpointManager` — `src/training/checkpoint_manager.py`

#### `save_fold_checkpoint(self, fold_idx, model, label_normalizer, metrics) -> Path`

| Field | Content |
|---|---|
| **Purpose** | Save model + normalizer + metrics for one fold. |

#### `load_fold_checkpoint(self, fold_idx) -> FoldCheckpoint`

| Field | Content |
|---|---|
| **Purpose** | Load a fold's saved checkpoint. |
| **Raises** | `FileNotFoundError` if checkpoint not found |

---

## 5. Sweep Module (`src/sweeps/`)

### 5.1 `SweepRunner` (abstract) — `src/sweeps/base_sweep.py`

#### `run(self) -> None`

| Field | Content |
|---|---|
| **Purpose** | Execute hyperparameter sweep. Each trial: instantiate, cross-validate, report objective. |

### 5.2 `HydraSweep` — `src/sweeps/hydra_sweep.py`

| Field | Content |
|---|---|
| **Purpose** | Wraps Hydra Sweeper plugin. Search space from YAML. |

---

## 6. Fine-tuning Module (`src/finetuning/`)

### 6.1 `Finetuner` — `src/finetuning/finetuner.py`

#### `load_pretrained(self, checkpoint_path: Path) -> BrainGNN`

| Field | Content |
|---|---|
| **Purpose** | Load pretrained model; handle partial state dict + feature dim adapter. |
| **Raises** | Logs (not raises) missing/unexpected keys |

#### `configure_for_finetuning(self, model: BrainGNN) -> BrainGNN`

| Field | Content |
|---|---|
| **Purpose** | Freeze/unfreeze layers; assign per-group learning rates. |
| **Config keys consumed** | `finetuning.frozen_layers`, `finetuning.lr_groups` |

#### `finetune(self, model, train_loader, val_loader, label_normalizer) -> BrainGNN`

---

## 7. Logging Module (`src/logging/`)

### 7.1 `WandbLogger` — `src/logging/wandb_logger.py`

| Field | Content |
|---|---|
| **Purpose** | Thin, modular wandb wrapper. One method per logical event. |
| **Config keys consumed** | `logging.project`, `logging.entity`, `logging.run_name`, `logging.tags`, `logging.log_frequency` |

Methods: `log_fold_metrics`, `log_model_summary`, `log_dataset_stats`, `log_sweep_trial`, `log_final_summary`, `log_prediction_scatter`.

### 7.2 `log_schema` — `src/logging/log_schema.py`

| Field | Content |
|---|---|
| **Purpose** | All wandb key strings as `Final[str]` constants. No bare strings elsewhere. |

---

## 8. Interface Adapters (`src/interfaces/adapters.py`)

### `unimodal_to_multimodal_data(data, modality) -> MultimodalData`

| Field | Content |
|---|---|
| **Purpose** | Wrap single-modality Data into multimodal container. |
| **Inputs** | `data: Data`, `modality: str` |
| **Outputs** | `MultimodalData` |

### `labels_to_tensor(y, device) -> Tensor`

| Field | Content |
|---|---|
| **Purpose** | Cast label ndarray to float32 tensor on device. |

### `adapt_input_features(model, source_feat_dim, target_feat_dim) -> BrainGNN`

| Field | Content |
|---|---|
| **Purpose** | Insert linear adapter when feature dims differ (for transfer). |

### `load_partial_state_dict(model, state_dict) -> Tuple[List[str], List[str]]`

| Field | Content |
|---|---|
| **Purpose** | Load matching keys, skip mismatched ones. |
| **Outputs** | `(loaded_keys, skipped_keys)` |

---

## 9. Utilities (`src/utils/`)

### `seed_everything(seed: int) -> None` — `src/utils/seed.py`

| Field | Content |
|---|---|
| **Purpose** | Set all random seeds (Python, NumPy, PyTorch, CUDA). |

### `io.py` — `src/utils/io.py`

| **Purpose** | File I/O helpers: load `.mat`, `.npy`, `.csv`, save/load JSON. |

---

## 10. Entry Point (`scripts/run_experiment.py`)

| Field | Content |
|---|---|
| **Purpose** | Hydra entry point. Composes config, validates with pydantic, runs experiment. |
| **Config keys consumed** | All config groups |
