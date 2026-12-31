import torch
import torch.nn as nn


def make_activation(name):
    """根据配置创建 Encoder 激活函数。"""
    activations = {
        "leaky_relu": nn.LeakyReLU,
        "relu": nn.ReLU,
        "gelu": nn.GELU,
        "silu": nn.SiLU,
    }

    if name not in activations:
        raise ValueError(f"未知 Encoder 激活函数: {name}")

    return activations[name]()


class VariationalEncoder(nn.Module):
    """单个视图的变分编码器。"""

    def __init__(self, input_dim, hidden_dim,
                 latent_dim, dropout, output_dropout=0.0, logvar_bounds=(-10.0, 10.0), depth=1,
                 activation="leaky_relu"):

        super().__init__()

        self.logvar_bounds = logvar_bounds

        # 特征映射网络
        if depth < 1 or hidden_dim < 1:
            raise ValueError("Encoder 深度和宽度必须为正整数")

        # 每层保持原有归一化和激活函数
        layers = []
        for i in range(depth):
            layers.extend([
                nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                make_activation(activation),
                nn.Dropout(dropout)
            ])
        self.backbone = nn.Sequential(*layers)

        # 均值预测分支
        self.mu_head = nn.Sequential(
            nn.Linear(hidden_dim, latent_dim),
            nn.Dropout(output_dropout)
        )

        # 对数方差预测分支
        self.logvar_head = nn.Sequential(
            nn.Linear(hidden_dim, latent_dim),
            nn.Dropout(output_dropout)
        )

    def forward(self, x):

        h = self.backbone(x)

        mu = self.mu_head(h)
        logvar = self.logvar_head(h)
        # 在生成参数处统一限制极端 logvar，三条损失分支共享同一个值
        if self.logvar_bounds is not None:
            logvar = logvar.clamp(*self.logvar_bounds)

        return mu, logvar


def reparameterize(mu, logvar, sample=True):
    """高斯分布重参数化采样。"""

    # 不采样时直接返回均值
    if not sample:
        return mu

    # 将对数方差转换为标准差
    std = torch.exp(0.5 * logvar)

    # 生成标准正态分布噪声
    eps = torch.randn_like(std)

    return mu + std * eps


class MultiViewEncoder(nn.Module):
    """支持任意预定义视图数量的编码器。"""

    def __init__(self, input_dims, hidden_dim,
                 latent_dim, dropout, output_dropout=0.0, logvar_bounds=(-10.0, 10.0), depth=1,
                 activation="leaky_relu"):

        super().__init__()

        self.num_views = len(input_dims)
        self.latent_dim = latent_dim

        # 为每个视图建立独立编码器
        self.encoders = nn.ModuleList([
            VariationalEncoder(
                input_dim,
                hidden_dim,
                latent_dim,
                dropout,
                output_dropout,
                logvar_bounds,
                depth=depth,
                activation=activation
            )
            for input_dim in input_dims
        ])

    def forward(self, views, view_mask, sample=True):

        batch_size = view_mask.shape[0]

        if len(views) != self.num_views:
            raise ValueError("输入视图数量不正确")

        if view_mask.shape != (batch_size, self.num_views):
            raise ValueError("视图掩码形状不正确")

        if not view_mask.any(dim=1).all():
            raise ValueError("存在全部视图缺失的样本")

        mu_list = []
        logvar_list = []
        z_list = []

        # 遍历所有视图
        for v, encoder in enumerate(self.encoders):

            x = views[v]

            # 找到当前视图可见的样本
            valid = view_mask[:, v].bool()
            indices = valid.nonzero(as_tuple=True)[0]

            # 为当前视图建立输出占位
            mu = x.new_zeros(batch_size, self.latent_dim)
            logvar = torch.zeros_like(mu)
            z = torch.zeros_like(mu)

            if indices.numel() > 0:

                # 只对真实可见视图进行编码
                valid_mu, valid_logvar = encoder(x[valid])

                # 重参数化采样
                valid_z = reparameterize(
                    valid_mu,
                    valid_logvar,
                    sample=sample
                )

                # 将有效结果放回原始样本位置
                mu = mu.index_copy(0, indices, valid_mu)

                logvar = logvar.index_copy(
                    0, indices, valid_logvar
                )

                z = z.index_copy(0, indices, valid_z)

            mu_list.append(mu)
            logvar_list.append(logvar)
            z_list.append(z)

        # 沿视图维度进行堆叠
        return {
            "mu": torch.stack(mu_list, dim=1),
            "logvar": torch.stack(logvar_list, dim=1),
            "z": torch.stack(z_list, dim=1)
        }