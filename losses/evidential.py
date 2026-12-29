import torch
import torch.nn.functional as F

from torch.distributions import Dirichlet
from torch.distributions.kl import kl_divergence


def evidential_loss(outputs, labels, label_mask):
    """真实标签下的 Dirichlet 证据学习损失。"""

    # 仅选取有真实标签的样本
    valid = label_mask.bool()

    alpha = outputs["alpha"][valid]
    S = outputs["S"][valid]

    labels = labels[valid]

    count = labels.numel()

    # 当前批次没有真实标签时，损失为零
    if count == 0:

        zero = outputs["alpha"].new_zeros(())

        return {
            "edl": zero,
            "dkl": zero,
            "labeled_count": 0
        }

    # 类别数量
    num_classes = alpha.shape[-1]

    # 将真实标签转换为 one-hot
    y = F.one_hot(
        labels,
        num_classes=num_classes
    ).to(alpha.dtype)

    # ==================== 期望交叉熵 ====================

    # 计算 Dirichlet 期望交叉熵
    edl = (
        y * (
            torch.digamma(S)
            - torch.digamma(alpha)
        )
    ).sum(dim=-1).mean()

    # ==================== Dirichlet KL ====================

    # 正确类别浓度参数置为 1
    # 错误类别保留原有浓度参数
    alpha_tilde = y + (1.0 - y) * alpha

    # 构建预测分布与均匀先验
    predicted_dist = Dirichlet(alpha_tilde)

    prior_dist = Dirichlet(
        torch.ones_like(alpha_tilde)
    )

    # 计算两个 Dirichlet 分布之间的 KL 散度
    dkl = kl_divergence(
        predicted_dist,
        prior_dist
    ).mean()

    return {
        "edl": edl,
        "dkl": dkl,
        "labeled_count": count
    }