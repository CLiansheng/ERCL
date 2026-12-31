import torch
import torch.nn.functional as F


def reconstruction_loss(
    views, view_mask, z, decoder, eps=1e-8, vectorized=True
):
    """计算通用多视图重建损失。"""

    num_views = len(views)

    intra_sum = z.new_zeros(())
    cross_sum = z.new_zeros(())

    intra_count = 0
    cross_count = 0

    # 同一目标视图的所有源视图拼接，一次解码，不改变有效路径和归一化公式
    for v in range(num_views):
        if vectorized:
            valid_pairs = (view_mask & view_mask[:, v:v+1]).nonzero()
            if valid_pairs.numel() == 0:
                continue
            rows, sources = valid_pairs.unbind(dim=1)
            reconstruction = decoder(z[rows, sources], target_view=v)
            error = (reconstruction - views[v][rows]).square().mean(dim=-1)
            intra = sources == v
            intra_sum = intra_sum + error[intra].sum()
            cross_sum = cross_sum + error[~intra].sum()
            intra_count += int(intra.sum().item())
            cross_count += int((~intra).sum().item())
        else:
            # 历史计算路径用于严格对照
            for t in range(num_views):
                valid = view_mask[:, v] & view_mask[:, t]
                count = int(valid.sum().item())
                if not count:
                    continue
                error = (decoder(z[valid, t], target_view=v) - views[v][valid]).square().mean(dim=-1)
                if v == t:
                    intra_sum = intra_sum + error.sum()
                    intra_count += count
                else:
                    cross_sum = cross_sum + error.sum()
                    cross_count += count

    # 按照有效重建路径数量归一化
    intra_loss = intra_sum / (intra_count + eps)
    cross_loss = cross_sum / (cross_count + eps)

    return intra_loss, cross_loss, {
        "intra_count": intra_count,
        "cross_count": cross_count
    }

def gaussian_kl_loss(
    mu, logvar, view_mask, eps=1e-8
):
    """计算可见视图与标准正态分布的 KL 散度。"""

    # 只取有效视图的高斯分布参数
    valid_mu = mu[view_mask]
    valid_logvar = logvar[view_mask]

    count = valid_mu.shape[0]

    if count == 0:
        return mu.new_zeros(())

    # 计算每个有效视图的 KL 散度
    kl = 0.5 * (
        valid_mu.square()
        + valid_logvar.exp()
        - 1
        - valid_logvar
    ).sum(dim=-1)

    # 按有效视图数量取平均
    return kl.sum() / (count + eps)

def sac_loss(z, view_mask, known_class, tau_z=0.5,
             known_negatives_only=False,
             metric="cosine", mu=None, logvar=None,
             class_prob=None, class_conf=None,
             semantic_positives=False):
    """语义感知的多视图实例对比损失。"""

    if tau_z <= 0:
        raise ValueError("对比学习温度必须大于零")

    # 获取所有可见视图对应的样本编号
    sample_indices, _ = view_mask.nonzero(
        as_tuple=True
    )

    # 提取所有可见视图的潜在特征
    if metric == "cosine":
        # 原版：采样潜在向量的余弦相似度
        features = F.normalize(
            z[view_mask], p=2, dim=-1
        )

    elif metric in ("wasserstein", "bhattacharyya"):
        # S5：对角高斯分布参数
        if mu is None or logvar is None:
            raise ValueError("Wasserstein SAC 需要 mu 和 logvar")

        valid_mu = mu[view_mask]
        valid_std = torch.exp(0.5 * logvar[view_mask])

        # 对角高斯分布的 W2 距离等价于联合参数的欧氏距离
        features = torch.cat([valid_mu, valid_std], dim=-1)

    else:
        raise ValueError(f"未知 SAC 度量: {metric}")

    n = features.shape[0]

    if n == 0:
        return z.new_zeros(()), {"num_anchors": 0}

    # 获取每个可见视图所属样本的类别
    classes = known_class.detach()[sample_indices]

    # 计算相似度矩阵
    if metric == "cosine":
        logits = features @ features.T / tau_z
    else:
        # 按潜在维度归一化的 Wasserstein 距离平方
        if metric == "wasserstein":
            distance = torch.cdist(features, features, p=2).square()
            distance = distance / mu.shape[-1]
        else:
            # 对角高斯分布的 Bhattacharyya 距离
            m = mu[view_mask]
            lv = logvar[view_mask]
            v = lv.exp()

            avg_v = (v[:, None, :] + v[None, :, :]) * 0.5

            mean_term = 0.125 * (
                (m[:, None, :] - m[None, :, :]).square()
                / avg_v
            ).mean(dim=-1)

            cov_term = 0.5 * (
                avg_v.log()
                - 0.5 * (lv[:, None, :] + lv[None, :, :])
            ).mean(dim=-1)

            distance = (mean_term + cov_term).clamp_min(0)

        # 距离越小，相似度得分越大
        logits = -distance / tau_z

    # 判断是否来自同一个样本
    same_sample = (
        sample_indices[:, None]
        == sample_indices[None, :]
    )

    # 排除特征向量自身
    self_mask = torch.eye(
        n, device=z.device, dtype=torch.bool
    )

    # 同一样本的其他视图作为正样本
    positive_mask = same_sample & ~self_mask

    # 判断两个不同样本是否属于已知同类
    same_class = (
        (classes[:, None] == classes[None, :])
        & (classes[:, None] >= 0)
        & (classes[None, :] >= 0)
    )

    # 排除已知同类的不同样本
    both_known = (
        (classes[:, None] >= 0)
        & (classes[None, :] >= 0)
    )
    # 默认使用原版负样本策略
    negative_mask = ~same_sample & ~same_class

    # 仅保留双方类别已知的异类样本对
    if known_negatives_only:
        negative_mask = negative_mask & both_known

    # 正样本与有效负样本共同参与计算
    # 可靠同类的不同实例也可成为正样本
    if semantic_positives:
        positive_mask = positive_mask | (~same_sample & same_class)

    candidate_mask = positive_mask | negative_mask

    # 只保留至少拥有一个正样本的锚点
    valid_anchor = positive_mask.any(dim=1)

    num_anchors = int(valid_anchor.sum().item())

    if num_anchors == 0:
        return z.new_zeros(()), {"num_anchors": 0}

    logits = logits[valid_anchor]
    positive_mask = positive_mask[valid_anchor]
    candidate_mask = candidate_mask[valid_anchor]

    # S4：仅对包含未知类别的负样本对进行软加权
    denominator_logits = logits

    if class_prob is not None and class_conf is not None:
        prob = class_prob.detach()[sample_indices]
        conf = class_conf.detach()[sample_indices].reshape(-1)

        # 同类概率与双方可信度
        same_prob = (prob @ prob.T).clamp(0, 1)
        pair_conf = conf[:, None] * conf[None, :]

        # 越可能属于同类，负样本权重越小
        soft_weight = 1.0 - pair_conf * same_prob

        unknown_pair = (
            (classes[:, None] < 0)
            | (classes[None, :] < 0)
        )

        weight = torch.where(
            negative_mask & unknown_pair,
            soft_weight,
            torch.ones_like(soft_weight)
        )

        # 分母中的 exp(logit) 乘以权重
        denominator_logits = (
            logits + weight[valid_anchor].clamp_min(1e-8).log()
        )

    # 对有效候选计算对数分母
    log_denominator = torch.logsumexp(
        denominator_logits.masked_fill(
            ~candidate_mask, float("-inf")
        ),
        dim=1
    )

    # 计算每个锚点的正样本平均相似度
    positive_mean = (
        logits.masked_fill(~positive_mask, 0).sum(dim=1)
        / positive_mask.sum(dim=1)
    )

    # 多正样本对比损失
    loss = (
        log_denominator - positive_mean
    ).mean()

    return loss, {
        "num_anchors": num_anchors
    }


def representation_loss(
    views,
    view_mask,
    stats,
    decoder,
    known_class,
    cfg,
    semi_supervised=False,
    class_prob=None,
    class_conf=None
):
    """计算基础表征学习的总损失。"""

    intra, cross, recon_stats = reconstruction_loss(
        views,
        view_mask,
        stats["z"],
        decoder,
        cfg.eps,
        vectorized=cfg.vectorized_pairs
    )

    gaussian_kl = gaussian_kl_loss(
        stats["mu"],
        stats["logvar"],
        view_mask,
        cfg.eps
    )

    # 根据配置及训练阶段选择负样本策略
    policy = getattr(cfg, "sac_negative_policy", "legacy")

    if policy not in ("legacy", "known_only", "staged"):
        raise ValueError(f"未知 SAC 策略: {policy}")

    known_only = (
        policy == "known_only"
        or (policy == "staged" and semi_supervised)
    )

    sac, sac_stats = sac_loss(
        stats["z"],
        view_mask,
        known_class,
        cfg.tau_z,
        known_negatives_only=known_only,
        metric=getattr(cfg, "sac_metric", "cosine"),
        mu=stats["mu"],
        logvar=stats["logvar"],
        class_prob=class_prob,
        class_conf=class_conf,
        semantic_positives=(
            semi_supervised
            and getattr(cfg, "sac_semantic_positives", False)
        )
    )

    # 四项损失加权求和
    total = (
        intra
        + cross
        + cfg.lambda1 * sac
        + cfg.lambda2 * gaussian_kl
    )

    return {
        "total": total,
        "intra": intra,
        "cross": cross,
        "sac": sac,
        "gaussian_kl": gaussian_kl,
        **recon_stats,
        **sac_stats
    }
