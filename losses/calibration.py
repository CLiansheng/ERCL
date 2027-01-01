import torch
import torch.nn.functional as F


def _legacy_cvec_loss(model, outputs, labels,
              label_mask, view_mask, eta, gamma):
    """反事实视图缺失证据校准损失。"""

    if eta is None or eta < 0:
        raise ValueError("请配置合法的 CVEC 差异阈值 eta")

    if gamma is None or not 0 < gamma < 1:
        raise ValueError("请配置合法的 CVEC 排序间隔 gamma")

    # 获取原始编码结果和证据预测
    stats = outputs["stats"]
    evidence = outputs["evidence"]

    mu = stats["mu"]
    logvar = stats["logvar"]

    # 原始方向预测与证据不足程度
    pi_a = evidence["pi"]
    u_a = evidence["u"].squeeze(-1)

    num_views = view_mask.shape[1]
    num_classes = pi_a.shape[1]

    # 只有真实标签且至少两个可见视图才能参与
    eligible = (
        label_mask.bool()
        & (view_mask.sum(dim=1) >= 2)
    )

    loss_sum = mu.new_zeros(())

    candidate_count = 0
    valid_count = 0
    positive_count = 0
    negative_count = 0
    satisfied_count = 0

    # 逐一遮蔽各个可见视图
    for v in range(num_views):

        # 选取当前可以遮蔽视图 v 的样本
        valid = eligible & view_mask[:, v]

        count = int(valid.sum().item())

        if count == 0:
            continue

        candidate_count += count

        # 构建遮蔽后的掩码
        masked_view = view_mask[valid].clone()
        masked_view[:, v] = False

        # 复用原始编码参数，只重新融合和分类
        masked_output = model.predict_from_stats(
            mu[valid],
            logvar[valid],
            masked_view
        )

        # 遮蔽后的方向预测与证据不足程度
        pi_b = masked_output["evidence"]["pi"]

        u_b = masked_output["evidence"]["u"].squeeze(-1)

        # 原始状态对应的方向预测和证据不足程度
        original_pi = pi_a[valid]
        original_u = u_a[valid]

        # 真实标签转换为 one-hot
        y = F.one_hot(
            labels[valid],
            num_classes=num_classes
        ).to(pi_b.dtype)

        # 计算遮蔽前后的方向平方误差
        error_a = (original_pi - y).square().sum(dim=-1)
        error_b = (pi_b - y).square().sum(dim=-1)

        # 分类质量差异，并阻断目标端梯度
        delta = (error_b - error_a).detach()

        # 排除分类质量变化不明显的比较对
        active = delta.abs() > eta

        active_count = int(active.sum().item())

        if active_count == 0:
            continue

        # 实际证据不足程度的排序差值
        gap = (
            delta[active].sign()
            * (u_b[active] - original_u[active])
        )

        # 排序间隔损失
        pair_loss = F.relu(gamma - gap)

        loss_sum = loss_sum + pair_loss.sum()

        # 更新统计信息
        valid_count += active_count

        positive_count += int(
            (delta[active] > 0).sum().item()
        )

        negative_count += int(
            (delta[active] < 0).sum().item()
        )

        satisfied_count += int(
            (gap.detach() >= gamma).sum().item()
        )

    # 对所有有效比较对取平均
    if valid_count == 0:
        loss = mu.new_zeros(())
    else:
        loss = loss_sum / valid_count

    return {
        "loss": loss,
        "candidate_count": candidate_count,
        "valid_count": valid_count,
        "positive_count": positive_count,
        "negative_count": negative_count,
        "satisfied_count": satisfied_count
    }

def cvec_loss(model, outputs, labels, label_mask, view_mask, eta, gamma,
              vectorized=True):
    """逐一遮蔽各可见视图：批量处理原有比较对，不改变目标、排序或梯度。"""
    if not vectorized:
        return _legacy_cvec_loss(model, outputs, labels, label_mask,
                                 view_mask, eta, gamma)
    if eta is None or eta < 0 or gamma is None or not 0 < gamma < 1:
        raise ValueError("CVEC 阈值或排序间隔非法")
    stats = outputs["stats"]
    ev = outputs["evidence"]
    mu = stats["mu"]
    eligible = label_mask.bool() & (view_mask.sum(1) >= 2)
    rows, removed = (view_mask & eligible.unsqueeze(1)).nonzero(as_tuple=True)
    n = rows.numel()
    empty = {"loss": mu.new_zeros(()), "candidate_count": n, "valid_count": 0,
             "positive_count": 0, "negative_count": 0, "satisfied_count": 0}
    if n == 0:
        return empty
    masks = view_mask[rows].clone()
    masks[torch.arange(n, device=rows.device), removed] = False
    masked = model.predict_from_stats(mu[rows], stats["logvar"][rows], masks)["evidence"]
    y = F.one_hot(labels[rows], num_classes=ev["pi"].shape[1]).to(mu.dtype)
    # 原始与遮蔽方向仅用作停止梯度的质量监督
    delta = ((masked["pi"] - y).square().sum(1) -
             (ev["pi"][rows] - y).square().sum(1)).detach()
    active = delta.abs() > eta
    d = delta[active]
    if d.numel() == 0:
        return empty
    gap = d.sign() * (masked["u"].squeeze(1)[active] -
                      ev["u"].squeeze(1)[rows][active])
    return {"loss": F.relu(gamma - gap).mean(), "candidate_count": n,
            "valid_count": d.numel(), "positive_count": int((d > 0).sum().item()),
            "negative_count": int((d < 0).sum().item()),
            "satisfied_count": int((gap.detach() >= gamma).sum().item())}


def pseudo_cvec_loss(
    model, outputs, pseudo, label_mask, view_mask, eta, gamma
):
    """可靠软伪标签辅助反事实证据校准。"""

    stats = outputs["stats"]
    evidence = outputs["evidence"]

    mu = stats["mu"]
    logvar = stats["logvar"]

    pi_a = evidence["pi"]
    u_a = evidence["u"].squeeze(-1)

    # 固定软伪标签和可靠性，不向筛选过程传播梯度
    q = pseudo["q"].detach()
    reliability = pseudo["r"].detach().reshape(-1)

    view_mask = view_mask.bool()

    eligible = (
        pseudo["accepted"].bool()
        & ~label_mask.bool()
        & (view_mask.sum(dim=1) >= 2)
    )

    loss_sum = mu.new_zeros(())
    candidates = 0
    valid_count = 0
    satisfied_count = 0

    # 逐一删除可见视图，保持原版 CVEC 机制
    for v in range(view_mask.shape[1]):

        valid = eligible & view_mask[:, v]
        count = int(valid.sum().item())

        if count == 0:
            continue

        candidates += count

        masked_view = view_mask[valid].clone()
        masked_view[:, v] = False

        masked = model.predict_from_stats(
            mu[valid], logvar[valid], masked_view
        )["evidence"]

        pi_b = masked["pi"]
        u_b = masked["u"].squeeze(-1)

        target = q[valid]

        # 遮蔽前后使用同一个软伪标签目标
        error_a = (pi_a[valid] - target).square().sum(dim=-1)
        error_b = (pi_b - target).square().sum(dim=-1)

        delta = (error_b - error_a).detach()
        active = delta.abs() > eta

        n = int(active.sum().item())

        if n == 0:
            continue

        gap = delta[active].sign() * (
            u_b[active] - u_a[valid][active]
        )

        pair_loss = F.relu(gamma - gap)

        # 使用 EPRC 已有的可靠性进行加权
        weight = reliability[valid][active]

        loss_sum = loss_sum + (weight * pair_loss).sum()

        valid_count += n
        satisfied_count += int(
            (gap.detach() >= gamma).sum().item()
        )

    loss = loss_sum / max(valid_count, 1)

    return {
        "loss": loss,
        "candidate_count": candidates,
        "valid_count": valid_count,
        "satisfied_count": satisfied_count,
    }
