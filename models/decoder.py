import torch.nn as nn


class ViewDecoder(nn.Module):
    """单个目标视图的解码器。"""

    def __init__(self, latent_dim, hidden_dim,
                 output_dim, dropout, activation="leaky_relu"):

        super().__init__()

        layers = [nn.Linear(latent_dim, hidden_dim)]
        if activation == "leaky_relu":
            layers.append(nn.LeakyReLU())
        elif activation != "none":
            raise ValueError(f"未知解码器激活函数: {activation}")
        # legacy 保持原版层索引与权重兼容
        layers.extend([nn.Dropout(dropout), nn.Linear(hidden_dim, output_dim)])
        self.network = nn.Sequential(*layers)

    def forward(self, z):

        return self.network(z)


class MultiViewDecoder(nn.Module):
    """多个视图专属解码器。"""

    def __init__(self, input_dims, hidden_dim,
                 latent_dim, dropout, activation="leaky_relu"):

        super().__init__()

        # 为每个目标视图建立解码器
        self.decoders = nn.ModuleList([
            ViewDecoder(
                latent_dim,
                hidden_dim,
                output_dim,
                dropout,
                activation
            )
            for output_dim in input_dims
        ])

    def forward(self, z, target_view):
        """使用指定目标视图的解码器重建特征。"""

        return self.decoders[target_view](z)