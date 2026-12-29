import torch
import torch.nn as nn
import torch.nn.functional as F


class DDEL(nn.Module):
    """解耦式 Dirichlet 证据分类网络。"""

    def __init__(self, latent_dim, num_views,
                 num_classes, hidden_dim):

        super().__init__()

        self.num_classes = num_classes
        self.num_views = num_views

        # 方向分支：输入融合均值和视图掩码
        self.direction_head = nn.Sequential(
            nn.Linear(
                latent_dim + num_views,
                hidden_dim
            ),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, num_classes)
        )

        # 强度分支：输入均值、对数方差和掩码
        self.strength_head = nn.Sequential(
            nn.Linear(
                latent_dim * 2 + num_views,
                hidden_dim
            ),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, mu, logvar, view_mask):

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