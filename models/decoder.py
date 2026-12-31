import torch.nn as nn


class ViewDecoder(nn.Module):
    """单个目标视图的解码器。"""

    def __init__(self, latent_dim, hidden_dim,
                 output_dim, dropout, activation="leaky_relu", layer_norm=False, depth=1):

        super().__init__()

        if depth < 1 or hidden_dim < 1:
            raise ValueError("Decoder 深度和宽度必须为正整数")

        layers = []

        # 构建指定数量的隐藏层
        for i in range(depth):
            layers.append(nn.Linear(
                latent_dim if i == 0 else hidden_dim,
                hidden_dim
            ))

            if layer_norm:
                layers.append(nn.LayerNorm(hidden_dim))

            if activation == "leaky_relu":
                layers.append(nn.LeakyReLU())
            elif activation == "gelu":
                layers.append(nn.GELU())
            elif activation != "none":
                raise ValueError(f"未知解码器激活函数: {activation}")

            layers.append(nn.Dropout(dropout))

        # 恢复目标视图的原始特征维度
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, z):

        return self.network(z)


class MultiViewDecoder(nn.Module):
    """多个视图专属解码器。"""

    def __init__(self, input_dims, hidden_dim,
                 latent_dim, dropout, activation="leaky_relu", layer_norm=False, depth=1):

        super().__init__()

        # 为每个目标视图建立解码器
        self.decoders = nn.ModuleList([
            ViewDecoder(
                latent_dim,
                hidden_dim,
                output_dim,
                dropout,
                activation,
                layer_norm,
                depth
            )
            for output_dim in input_dims
        ])

    def forward(self, z, target_view):
        """使用指定目标视图的解码器重建特征。"""

        return self.decoders[target_view](z)