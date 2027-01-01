import torch
import torch.nn as nn
import torch.nn.functional as F


class DDEL(nn.Module):
    """解耦式 Dirichlet 证据分类网络。"""

    def __init__(self, latent_dim, num_views,
                 num_classes, hidden_dim,
                 direction_hidden_dim=None,
                 strength_hidden_dim=None,
                 direction_depth=1,
                 strength_depth=1,
                 activation="leaky_relu",
                 layer_norm=False, use_disagreement=False):

        super().__init__()

        self.num_classes = num_classes
        self.num_views = num_views
        self.use_disagreement = use_disagreement

        # 构建独立分支
        activations = {
            "leaky_relu": nn.LeakyReLU,
            "gelu": nn.GELU,
        }

        def build_head(input_dim, width, depth, output_dim):
            layers = []
            for _ in range(depth):
                layers.append(nn.Linear(input_dim, width))
                if layer_norm:
                    layers.append(nn.LayerNorm(width))
                layers.append(activations[activation]())
                input_dim = width
            layers.append(nn.Linear(input_dim, output_dim))
            return nn.Sequential(*layers)

        self.direction_head = build_head(
            latent_dim + num_views,
            direction_hidden_dim or hidden_dim,
            direction_depth,
            num_classes
        )

        self.strength_head = build_head(
            latent_dim * 2 + num_views + int(use_disagreement),
            strength_hidden_dim or hidden_dim,
            strength_depth,
            1
        )

    def forward(self, mu, logvar, view_mask, disagreement=None):

        # 将布尔掩码转换为浮点数
        mask = view_mask.to(dtype=mu.dtype)

        # ==================== 方向预测 ====================

        direction_input = torch.cat(
            [mu, mask], dim=-1
        )

        direction_logits = self.direction_head(
            direction_input
        )

        # 稳定计算类别证据分配比例
        log_pi = F.log_softmax(
            direction_logits, dim=-1
        )
        pi = log_pi.exp()

        # ==================== 强度预测 ====================

        strength_input = torch.cat(
            [mu, logvar, mask], dim=-1
        )

        # E8：增加跨视图分歧比例
        if self.use_disagreement:
            if disagreement is None or disagreement.shape != (mu.shape[0], 1):
                raise ValueError("分歧特征形状不正确")
            strength_input = torch.cat(
                [strength_input, disagreement], dim=-1
            )

        # 总证据强度：[B,1]
        s = F.softplus(
            self.strength_head(strength_input)
        )

        # ==================== 证据建模 ====================

        # 各类别证据
        e = s * pi

        # Dirichlet 分布浓度参数
        alpha = e + 1.0

        # 所有类别参数之和
        # 总证据参数直接由类别数量与证据强度计算
        # 避免证据不足度通过浮点误差向方向头传播梯度
        S = alpha.shape[-1] + s

        # 类别预测概率
        p = alpha / S

        # 类别信念度
        b = e / S

        # 样本证据不足程度
        u = self.num_classes / S

        return {
            "direction_logits": direction_logits,
            "log_pi": log_pi,
            "pi": pi,
            "s": s,
            "e": e,
            "alpha": alpha,
            "S": S,
            "p": p,
            "b": b,
            "u": u
        }