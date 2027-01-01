from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class PrototypeBank:
    """保存真实标注样本的类别原型信息。"""

    # 各类别融合特征之和
    sums: torch.Tensor

    # 各类别有标签样本数
    counts: torch.Tensor

    # 缓存每个真实标注样本的融合特征
    sample_features: dict

    @property
    def valid_classes(self):
        """是否具有真实标签原型。"""

        return self.counts > 0

    @property
    def centers(self):
        """计算各类别原型中心。"""

        return (
            self.sums
            / self.counts.clamp_min(1).unsqueeze(-1)
        )


@torch.no_grad()
def refresh_prototypes(model, loader, device, metric="cosine"):
    """利用真实标注训练样本刷新类别原型。"""

    num_classes = model.num_classes
    if metric not in ("cosine", "wasserstein"):
        raise ValueError(f"未知原型度量: {metric}")

    latent_dim = model.latent_dim
    if metric == "wasserstein":
        latent_dim *= 2

    # 保存模型原来的训练状态
    was_training = model.training

    # 原型计算阶段关闭 Dropout
    model.eval()

    sums = torch.zeros(
        num_classes, latent_dim,
        device=device
    )

    counts = torch.zeros(
        num_classes,
        dtype=torch.long,
        device=device
    )

    sample_features = {}

    try:

        for batch in loader:

            # 只使用真实标注样本
            valid = batch["label_mask"].bool()

            if not valid.any():
                continue

            views = [
                x[valid].to(device)
                for x in batch["views"]
            ]

            view_mask = batch["view_mask"][valid].to(device)
            labels = batch["labels"][valid].to(device)

            sample_ids = batch["sample_id"][valid].tolist()

            # 确定性变分编码
            stats = model.encode(
                views,
                view_mask,
                sample=False
            )

            # 计算融合均值
            fused = model.fusion(
                stats["mu"],
                stats["logvar"],
                view_mask
            )

            features = fused["mu"]

            if metric == "wasserstein":
                std = torch.exp(0.5 * fused["logvar"])
                features = torch.cat([features, std], dim=-1)

            # 保存真实标注样本特征
            for i, sample_id in enumerate(sample_ids):

                if sample_id in sample_features:
                    raise ValueError("原型刷新中出现重复样本")

                sample_features[sample_id] = (
                    features[i].detach().clone()
                )

            # 按类别累加特征与样本数量
            sums.index_add_(0, labels, features)

            counts.index_add_(
                0,
                labels,
                torch.ones_like(labels)
            )

    finally:

        # 恢复原来的训练状态
        model.train(was_training)

    return PrototypeBank(
        sums=sums,
        counts=counts,
        sample_features=sample_features
    )

def semantic_predict(
    mu, labels, label_mask,
    sample_ids, bank, tau_p, logvar=None, metric="cosine"
):
    """根据类别原型计算语义预测概率。"""

    if tau_p is None or tau_p <= 0:
        raise ValueError("请配置合法的原型温度 tau_p")

    batch_size = mu.shape[0]

    # 取得停止梯度的类别原型
    centers = bank.centers.detach()

    if metric == "cosine":
        # 原版余弦原型预测
        features = F.normalize(mu, dim=-1)
        centers = F.normalize(centers, dim=-1)
        logits = features @ centers.T / tau_p

    elif metric == "wasserstein":
        # 对角高斯分布参数
        if logvar is None:
            raise ValueError("高斯原型需要 logvar")

        std = torch.exp(0.5 * logvar)
        features = torch.cat([mu, std], dim=-1)

        # 与 SAC 一致：按潜在维度归一化的 W2 距离平方
        distance = (
            features[:, None, :] - centers[None, :, :]
        ).square().sum(dim=-1) / mu.shape[-1]

        logits = -distance / tau_p

    else:
        raise ValueError(f"未知原型度量: {metric}")

    logits = logits.clone()

    # 记录具有有效原型的类别
    valid_classes = bank.valid_classes

    class_mask = valid_classes.unsqueeze(0).expand(
        batch_size, -1
    ).clone()

    # 有效原型不足两类时，暂不进行语义监督
    row_valid = class_mask.sum(dim=1) >= 2

    # 对真实标注样本执行 Leave-One-Out
    labeled_indices = label_mask.nonzero(
        as_tuple=True
    )[0]

    for i in labeled_indices.tolist():

        c = int(labels[i].item())
        sample_id = int(sample_ids[i].item())

        count = int(bank.counts[c].item())

        # 本类别只有一个真实标注样本时跳过
        if count <= 1:
            row_valid[i] = False
            continue

        if sample_id not in bank.sample_features:
            raise ValueError("真实标注样本不在原型缓存中")

        # 从类别特征总和中扣除样本自身
        loo_center = (
            bank.sums[c]
            - bank.sample_features[sample_id]
        ) / (count - 1)

        # 使用排除自身后的类别原型
        if metric == "wasserstein":
            similarity = -(
                features[i] - loo_center
            ).square().sum() / mu.shape[-1]

        else:
            similarity = F.cosine_similarity(
                mu[i],
                loo_center,
                dim=0
            )

        logits[i, c] = similarity / tau_p

    # 有效的样本-类别位置
    effective_mask = (
        class_mask & row_valid.unsqueeze(-1)
    )

    # 排除不存在的类别原型
    logits = logits.masked_fill(
        ~effective_mask,
        float("-inf")
    )

    # 避免无效行全部为负无穷导致 NaN
    safe_logits = torch.where(
        row_valid.unsqueeze(-1),
        logits,
        torch.zeros_like(logits)
    )

    # 计算语义对数概率及概率
    log_h = F.log_softmax(safe_logits, dim=-1)

    h = log_h.exp().masked_fill(
        ~effective_mask, 0
    )

    # 无效位置不参与后续语义损失
    log_h = log_h.masked_fill(
        ~effective_mask, 0
    )

    return {
        "h": h,
        "log_h": log_h,
        "row_valid": row_valid,
        "class_mask": effective_mask
    }    