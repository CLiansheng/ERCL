import torch
import torch.nn.functional as F


@torch.no_grad()
def select_pseudo_labels(
    evidence, semantic, label_mask, delta, rho,
    adaptive_fusion=False, js_weight=False, eps=1e-8
):
    """双轨一致性与联合可靠性伪标签筛选。"""

    if delta is None or not 0 <= delta < 1:
        raise ValueError("请配置合法的筛选阈值 delta")

    if rho is None or not 0 <= rho <= 1:
        raise ValueError("请配置合法的软标签融合比例 rho")

    # DDEL 预测结果
    p = evidence["p"]
    b = evidence["b"]
    pi = evidence["pi"]

    # 原型相似度预测结果
    h = semantic["h"]

    # 第一轨预测类别
    pred = p.argmax(dim=1)

    # 第二轨预测类别
    sem_pred = h.argmax(dim=1)

    # 判断两轨是否预测一致
    agreement = pred == sem_pred

    # 获取预测类别对应的信念度
    pred_b = b.gather(1, pred.unsqueeze(1))

    # 获取预测类别对应的语义概率
    pred_h = h.gather(1, pred.unsqueeze(1))

    # 联合可靠性评分
    r = pred_b * pred_h

    # 判断预测类别是否具有有效原型
    valid_class = semantic["class_mask"].gather(
        1, pred.unsqueeze(1)
    ).squeeze(1)

    # 仅筛选无标签样本
    unlabeled = ~label_mask.bool()

    # 根据全部条件筛选可靠伪标签
    accepted = (
        unlabeled
        & agreement
        & semantic["row_valid"]
        & valid_class
        & (r.squeeze(1) > delta)
    )

    # 融合两条轨道的类别分布
    if adaptive_fusion:
        # 根据双轨评分动态分配融合权重
        rho_i = pred_b / (pred_b + pred_h).clamp_min(eps)
        q = rho_i * pi + (1 - rho_i) * h
    else:
        q = rho * pi + (1 - rho) * h

    # P3：利用 JS 散度调整监督权重
    # 原始 r 仍然负责伪标签筛选
    loss_weight = r

    if js_weight:
        midpoint = 0.5 * (pi + h)

        log_mid = midpoint.clamp_min(eps).log()
        log_pi_safe = pi.clamp_min(eps).log()
        log_h_safe = h.clamp_min(eps).log()

        kl_pi = (
            pi * (log_pi_safe - log_mid)
        ).sum(dim=-1, keepdim=True)

        kl_h = (
            h * (log_h_safe - log_mid)
        ).sum(dim=-1, keepdim=True)

        js = 0.5 * (kl_pi + kl_h)

        consistency = (
            1.0 - js / 0.6931471805599453
        ).clamp(0.0, 1.0)

        loss_weight = r * consistency

    # 未通过筛选的样本不保留软目标
    q = q.masked_fill(
        ~accepted.unsqueeze(1), 0
    )

    return {
        "accepted": accepted,
        "q": q,
        "r": r,
        "loss_weight": loss_weight,
        "pred": pred,
        "sem_pred": sem_pred,
        "agreement": agreement
    }

def pseudo_label_loss(evidence, pseudo, eps=1e-8, return_weight=False):
    """利用可靠软伪标签监督方向分类分支。"""

    # 获取通过筛选的样本
    accepted = pseudo["accepted"]

    if not accepted.any():
        zero = evidence["pi"].new_zeros(())
        return (zero, 0.0) if return_weight else zero

    # 软伪标签与可靠性权重
    q = pseudo["q"][accepted]
    r = pseudo.get("loss_weight", pseudo["r"])[accepted].squeeze(1)

    # 当前方向分支的对数概率
    log_pi = evidence["log_pi"][accepted]

    # 每个样本的软标签交叉熵
    ce = -(q * log_pi).sum(dim=-1)

    # 根据可靠性进行加权平均
    loss = (r * ce).sum() / (r.sum() + eps)
    return (loss, r.sum().detach().item()) if return_weight else loss    

def semantic_loss(
    semantic, pseudo,
    labels, label_mask, eps=1e-8, return_weight=False
):
    """利用真实标签和软伪标签优化语义表征。"""

    h = semantic["h"]
    log_h = semantic["log_h"]

    num_classes = h.shape[1]

    # 初始化监督目标与样本权重
    targets = torch.zeros_like(h)
    weights = h.new_zeros(h.shape[0])

    # ==================== 真实标签监督 ====================

    labeled = (
        label_mask.bool()
        & semantic["row_valid"]
    )

    if labeled.any():

        # 真实标签转换为 one-hot
        targets[labeled] = F.one_hot(
            labels[labeled],
            num_classes=num_classes
        ).to(h.dtype)

        # 真实标签权重为 1
        weights[labeled] = 1.0

    # ==================== 伪标签监督 ====================

    accepted = (
        pseudo["accepted"]
        & ~label_mask.bool()
        & semantic["row_valid"]
    )

    if accepted.any():

        # 软伪标签作为监督目标
        targets[accepted] = pseudo["q"][accepted]

        # 可靠性作为样本权重
        weights[accepted] = (
            pseudo.get("loss_weight", pseudo["r"])[accepted].squeeze(1)
        )

    # 排除没有有效原型的类别
    targets = targets.masked_fill(
        ~semantic["class_mask"], 0
    )

    # 计算有效目标的概率质量
    mass = targets.sum(dim=1, keepdim=True)

    # 在有效原型类别上重新归一化
    targets = targets / mass.clamp_min(eps)

    # 筛选真正参与语义监督的样本
    valid = (
        (weights > 0)
        & (mass.squeeze(1) > eps)
        & semantic["row_valid"]
    )

    if not valid.any():
        zero = h.new_zeros(())
        return (zero, 0.0) if return_weight else zero

    # 计算语义交叉熵
    ce = -(
        targets[valid] * log_h[valid]
    ).sum(dim=-1)

    valid_weights = weights[valid]

    # 加权平均
    loss = (
        (valid_weights * ce).sum()
        / (valid_weights.sum() + eps)
    )
    return (loss, valid_weights.sum().detach().item()) if return_weight else loss

def build_known_classes(labels, label_mask, pseudo=None):
    """构建 SAC 使用的已知类别信息。"""

    # 复制真实标签，避免修改数据集
    known_class = labels.detach().clone()

    # 所有无标签样本先设为未知
    known_class[~label_mask.bool()] = -1

    if pseudo is not None:

        # 只填充通过筛选的无标签样本
        accepted = (
            pseudo["accepted"]
            & ~label_mask.bool()
        )

        known_class[accepted] = (
            pseudo["pred"][accepted]
        )

    return known_class    

def coupling_loss(
    evidence, semantic, pseudo,
    labels, label_mask, cfg
):
    """计算 EPRC 耦合学习损失。"""

    loss_pseudo, pseudo_weight = pseudo_label_loss(
        evidence,
        pseudo,
        cfg.eps, return_weight=True
    )

    loss_sem, sem_weight = semantic_loss(
        semantic,
        pseudo,
        labels,
        label_mask,
        cfg.eps, return_weight=True
    )

    total = (
        cfg.lambda5 * loss_pseudo
        + cfg.lambda6 * loss_sem
    )

    return {
        "total": total,
        "pseudo": loss_pseudo,
        "sem": loss_sem,
        "pseudo_weight": pseudo_weight,
        "sem_weight": sem_weight,
        "num_pseudo": int(
            pseudo["accepted"].sum().item()
        )
    }    