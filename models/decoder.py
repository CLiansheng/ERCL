import torch.nn as nn


class ViewDecoder(nn.Module):
    """单个目标视图的解码器。"""

    def __init__(self, latent_dim, hidden_dim,
                 output_dim, dropout):

        super().__init__()

        self.network = nn.Sequential(

            # 潜在空间映射到隐藏层
            nn.Linear(latent_dim, hidden_dim),

            nn.Dropout(dropout),

            # 恢复目标视图的原始维度
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, z):

        return self.network(z)


class MultiViewDecoder(nn.Module):
    """多个视图专属解码器。"""

    def __init__(self, input_dims, hidden_dim,
                 latent_dim, dropout):

        super().__init__()

        # 为每个目标视图建立解码器
        self.decoders = nn.ModuleList([
            ViewDecoder(
                latent_dim,
                hidden_dim,
                output_dim,
                dropout
            )
            for output_dim in input_dims
        ])

    def forward(self, z, target_view):
        """使用指定目标视图的解码器重建特征。"""

        return self.decoders[target_view](z)