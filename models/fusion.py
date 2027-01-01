import torch
import torch.nn as nn


class RAPF(nn.Module):
    """可靠性感知的自适应概率融合。"""

    def __init__(self, num_views, latent_dim,
                 hidden_dim, eps=1e-8, depth=1,
                 activation="leaky_relu", layer_norm=False,
                 weight_mode="scalar", variance_prior=False):

        super().__init__()

        self.num_views = num_views
        self.latent_dim = latent_dim
        self.eps = eps

        if weight_mode not in ("scalar", "feature"):
            raise ValueError("未知 RAPF 权重模式")

        self.weight_mode = weight_mode
        self.variance_prior = variance_prior

        if depth < 1 or hidden_dim < 1:
            raise ValueError("RAPF 深度和宽度必须为正整数")

        # 每个视图使用独立的可靠性评分网络
        def make_score_net():
            layers = []

            for i in range(depth):
                layers.append(nn.Linear(
                    latent_dim * 2 if i == 0 else hidden_dim,
                    hidden_dim
                ))

                if layer_norm:
                    layers.append(nn.LayerNorm(hidden_dim))

                if activation == "leaky_relu":
                    layers.append(nn.LeakyReLU())
                elif activation == "gelu":
                    layers.append(nn.GELU())
                else:
                    raise ValueError(f"未知 RAPF 激活函数: {activation}")

            output_dim = (
                latent_dim if weight_mode == "feature" else 1
            )
            layers.append(nn.Linear(hidden_dim, output_dim))
            return nn.Sequential(*layers)

        self.score_nets = nn.ModuleList([
            make_score_net()
            for _ in range(num_views)
        ])

    def forward(self, mu, logvar, view_mask):

        view_mask = view_mask.bool()

        if mu.shape != logvar.shape:
            raise ValueError("均值与对数方差形状不一致")

        if view_mask.shape != mu.shape[:2]:
            raise ValueError("视图掩码形状不正确")

        if mu.shape[1] != self.num_views:
            raise ValueError("视图数量不正确")

        if not view_mask.any(dim=1).all():
            raise ValueError("存在全部视图缺失的样本")

        # 扩展掩码形状：[B,V] -> [B,V,1]
        mask = view_mask.unsqueeze(-1)

        # 屏蔽缺失视图的参数
        mu = mu.masked_fill(~mask, 0)
        logvar = logvar.masked_fill(~mask, 0)

        scores = []

        # 计算每个样本的各视图评分
        for v, score_net in enumerate(self.score_nets):

            # 拼接均值与对数方差
            features = torch.cat(
                [mu[:, v, :], logvar[:, v, :]],
                dim=-1
            )

            # 输出当前视图的标量评分
            score = score_net(features)

            # R7：显式方差可靠性先验
            if self.variance_prior:
                log_precision = -logvar[:, v, :].detach().mean(
                    dim=-1, keepdim=True
                )
                score = score + log_precision

            scores.append(score)

        if self.weight_mode == "feature":
            # 特征级评分：[B,V,D]
            scores = torch.stack(scores, dim=1)

            # 缺失视图的所有特征维度均被屏蔽
            scores = scores.masked_fill(
                ~mask, float("-inf")
            )

            # 每个潜在维度独立计算视图权重
            weights = torch.softmax(scores, dim=1)
            a = weights

        else:
            # 保留原版标量级融合
            scores = torch.cat(scores, dim=1)
            scores = scores.masked_fill(
                ~view_mask, float("-inf")
            )

            weights = torch.softmax(scores, dim=1)
            a = weights.unsqueeze(-1)

        # 对数方差转换为方差
        var = torch.exp(logvar)

        # 加权融合均值
        fused_mu = (a * mu).sum(dim=1)

        # 各视图均值与融合均值的差异
        difference = (
            mu - fused_mu.unsqueeze(1)
        ).masked_fill(~mask, 0)

        # 矩匹配融合方差
        fused_var = (
            a * (var + difference.square())
        ).sum(dim=1)

        # 融合方差转换为对数方差
        fused_logvar = torch.log(
            fused_var.clamp_min(self.eps)
        )

        return {
            "mu": fused_mu,
            "var": fused_var,
            "logvar": fused_logvar,
            "weights": weights,
            "view_mask": view_mask
        }