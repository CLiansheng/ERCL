from pathlib import Path
from dataclasses import dataclass, replace
from typing import Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent


@dataclass
class Config:
    # 数据：默认保留 CUB，其他 MAT 数据通过 CLI 指定
    dataset_name: str = "CUB"
    data_path: Path = ROOT_DIR.parent / "DIMvLN_CTRL/data/cub_googlenet_doc2vec_c10.mat"
    input_dims: Tuple[int, ...] = (1024, 300)
    num_classes: int = 10
    train_ratio: float = 0.7
    val_ratio: float = 0.1
    test_ratio: float = 0.2
    view_missing_rate: float = 0.5
    label_missing_rate: float = 0.9
    missing_views_per_sample: int = 1

    # MAT 适配；auto 只在样本轴能够唯一确定时自动转置
    feature_key: Optional[str] = None
    label_key: Optional[str] = None
    feature_layout: str = "auto"
    normalization: str = "standard"  # standard/none/l2
    std_floor: float = 1e-6
    mask_policy: str = "nested"  # nested/legacy
    label_policy: str = "fixed"  # fixed 独立视图掩码；legacy 原分组采样

    # 网络：保留 VAE、RAPF、DDEL、CVEC、EPRC、SAC 公式
    hidden_dim: int = 256
    encoder_depth: int = 1
    encoder_hidden_dim: Optional[int] = None
    latent_dim: int = 128
    ddel_direction_hidden_dim: Optional[int] = None
    ddel_strength_hidden_dim: Optional[int] = None
    ddel_direction_depth: int = 1
    ddel_strength_depth: int = 1
    ddel_activation: str = "leaky_relu"
    ddel_layer_norm: bool = False
    cvec_use_pseudo: bool = False
    ddel_direction_ce_weight: float = 0.0
    ddel_disagreement: bool = False
    dropout: float = 0.2
    encoder_dropout: Optional[float] = 0.0
    encoder_activation: str = "gelu"
    output_dropout: float = 0.0
    decoder_activation: str = "leaky_relu"
    decoder_dropout: Optional[float] = None
    decoder_layer_norm: bool = False
    decoder_hidden_dim: Optional[int] = None
    decoder_depth: int = 1
    rapf_hidden_dim: Optional[int] = None
    rapf_depth: int = 1
    rapf_activation: str = "leaky_relu"
    rapf_layer_norm: bool = False
    rapf_weight_mode: str = "scalar"
    rapf_variance_prior: bool = False
    logvar_bounds: Optional[Tuple[float, float]] = (-10.0, 10.0)
    vectorized_pairs: bool = True

    # 训练
    seed: int = 1
    split_seed: Optional[int] = None
    mask_seed: Optional[int] = None
    label_seed: Optional[int] = None
    train_seed: Optional[int] = None
    batch_size: int = 32
    learning_rate: float = 0.00075
    weight_decay: float = 0.0
    max_epochs: int = 300
    warmup_epochs: int = 30
    patience: int = 30
    min_semi_epochs: int = 30
    balanced_batches: bool = True
    grad_clip_norm: Optional[float] = 5.0
    num_workers: int = 0
    pin_memory: bool = False  # 大数据集 profiling 后开启
    save_last: bool = True
    strict_deterministic: bool = False

    # 原始损失公式、权重和阈值不变；新增选项仅用于对照
    lambda1: float = 0.5
    lambda2: float = 0.005
    lambda3: float = 0.01
    lambda4: float = 0.5
    lambda5: float = 0.5
    lambda6: float = 0.1
    sac_negative_policy: str = "legacy"
    sac_metric: str = "cosine"
    sac_soft_negatives: bool = False
    sac_semantic_positives: bool = False
    tau_z: float = 0.5
    eta: float = 0.02
    gamma: float = 0.1
    eprc_prototype_metric: str = "cosine"
    eprc_adaptive_fusion: bool = False
    eprc_js_weight: bool = False
    tau_p: float = 0.2
    delta: float = 0.05
    rho: float = 0.5
    eps: float = 1e-8

    result_dir: Path = ROOT_DIR / "result"

    @property
    def num_views(self) -> int:
        return len(self.input_dims)

    def seeds(self):
        return {
            "split": self.seed if self.split_seed is None else self.split_seed,
            "mask": self.seed if self.mask_seed is None else self.mask_seed,
            "label": self.seed + 3 if self.label_seed is None else self.label_seed,
            "train": self.seed if self.train_seed is None else self.train_seed,
        }


def make_config(profile="optimized", **overrides):
    """legacy 保留 GitHub 原版数值与采样策略，用于公平对照。"""
    base = Config()
    if profile == "legacy":
        base = replace(
            base, normalization="none", mask_policy="legacy",
            label_policy="legacy", output_dropout=base.dropout,
            encoder_activation="leaky_relu", encoder_dropout=None,
            decoder_activation="none", logvar_bounds=None,
            balanced_batches=False, grad_clip_norm=None,
            vectorized_pairs=False, min_semi_epochs=0,
        )
    elif profile != "optimized":
        raise ValueError(f"未知配置方案: {profile}")
    if profile == "legacy" and "dropout" in overrides and "output_dropout" not in overrides:
        overrides["output_dropout"] = overrides["dropout"]
    return replace(base, **overrides)


cfg = Config()
