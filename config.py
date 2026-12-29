from pathlib import Path
from dataclasses import dataclass
from typing import Tuple, Optional


# 项目根目录
ROOT_DIR = Path(__file__).resolve().parent


@dataclass
class Config:

    # ==================== 数据配置 ====================

    dataset_name: str = "CUB"

    # 引用旧项目的数据，不复制或修改原始数据
    data_path: Path = (
        ROOT_DIR.parent
        / "DIMvLN_CTRL"
        / "data"
        / "cub_googlenet_doc2vec_c10.mat"
    )

    # 各视图输入维度
    input_dims: Tuple[int, ...] = (1024, 300)

    num_classes: int = 10

    # 数据集划分比例
    train_ratio: float = 0.7
    val_ratio: float = 0.1
    test_ratio: float = 0.2

    # 不完整样本比例与标签缺失率
    view_missing_rate: float = 0.5
    label_missing_rate: float = 0.9

    # 当前数据协议：每个不完整样本缺失一个视图
    missing_views_per_sample: int = 1

    # ==================== 网络配置 ====================

    hidden_dim: int = 256
    latent_dim: int = 128
    dropout: float = 0.2

    # ==================== 训练配置 ====================

    seed: int = 1
    batch_size: int = 32
    learning_rate: float = 0.00075
    weight_decay: float = 0.0

    max_epochs: int = 300
    warmup_epochs: int = 30
    patience: int = 30

    # ==================== 损失权重 ====================

    lambda1: float = 0.5    # SAC 对比损失
    lambda2: float = 0.005  # 高斯 KL 损失

    # 新增损失权重，正式训练前确定
    lambda3: float = 0.01
    lambda4: float = 0.5
    lambda5: float = 0.5
    lambda6: float = 0.1

    # ==================== 模块超参数 ====================

    tau_z: float = 0.5  # SAC 对比温度

    # CVEC 参数
    eta: float = 0.02
    gamma: float = 0.1

    # EPRC 参数
    tau_p: float = 0.2
    delta: float = 0.05
    rho: float = 0.5

    # 数值稳定常数
    eps: float = 1e-8

    # ==================== 结果配置 ====================

    result_dir: Path = ROOT_DIR / "results"

    # ==================== 动态属性 ====================

    @property
    def num_views(self) -> int:
        """根据输入维度自动确定视图数量。"""
        return len(self.input_dims)


cfg = Config()