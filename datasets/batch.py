import math
from decimal import Decimal, ROUND_HALF_UP

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from sklearn.model_selection import train_test_split


def split_dataset(labels, cfg):
    """仅使用类别分层进行 7:1:2 划分，不接触训练阶段的隐藏标签。"""
    idx = np.arange(len(labels))
    seed = cfg.seeds()["split"]
    pool, test = train_test_split(
        idx, test_size=cfg.test_ratio, random_state=seed, stratify=labels
    )
    train, val = train_test_split(
        pool, test_size=cfg.val_ratio / (1 - cfg.test_ratio),
        random_state=seed, stratify=labels[pool]
    )
    return {"train": train, "val": val, "test": test}


def round_count(n, rate):
    # 明确四舍五入，避免 420*(1-.9) 的浮点取整偏差
    return int((Decimal(n) * Decimal(str(rate))).quantize(
        Decimal("1"), rounding=ROUND_HALF_UP
    ))


def make_view_mask(n, num_views, missing_rate, missing_views, seed, policy="nested"):
    if n < 0 or num_views < 1 or not 0 <= missing_rate <= 1:
        raise ValueError("视图数量、样本数或缺失率不合法")
    rng = np.random.default_rng(seed)
    mask = np.ones((n, num_views), dtype=bool)
    if policy == "legacy":
        # 原版协议，专门用于历史对照
        missing_n = n - int(n * (1 - missing_rate))
    elif policy == "nested":
        missing_n = round_count(n, missing_rate)
    else:
        raise ValueError(f"未知视图掩码协议: {policy}")
    if missing_n == 0:
        return mask
    if not 1 <= missing_views < num_views:
        raise ValueError("每个样本必须保留至少一个可见视图")
    if policy == "legacy":
        selected = rng.choice(n, size=missing_n, replace=False)
        if missing_views == 1:
            mask[selected, rng.integers(0, num_views, size=missing_n)] = False
        else:
            for i in selected:
                mask[i, rng.choice(num_views, size=missing_views, replace=False)] = False
    else:
        # 同一 seed 下，PER 越大只能逐渐增加缺失样本
        order = rng.permutation(n)
        columns = np.stack([
            rng.choice(num_views, size=missing_views, replace=False)
            for _ in range(n)
        ])
        selected = order[:missing_n]
        mask[selected[:, None], columns[selected]] = False
    return mask


def make_label_mask(view_mask, missing_rate, seed, policy="fixed"):
    if not 0 <= missing_rate <= 1:
        raise ValueError("标签缺失率不合法")
    rng = np.random.default_rng(seed)
    n = len(view_mask)
    mask = np.zeros(n, dtype=bool)
    if policy == "legacy":
        complete = view_mask.all(axis=1)
        for group in (np.where(complete)[0], np.where(~complete)[0]):
            count = int(len(group) * (1 - missing_rate) + 1e-8)
            mask[rng.choice(group, size=count, replace=False)] = True
    elif policy == "fixed":
        # 先确定标签对象，独立于 PER；固定预算
        count = n - round_count(n, missing_rate)
        mask[rng.choice(n, size=count, replace=False)] = True
    else:
        raise ValueError(f"未知标签协议: {policy}")
    return mask


class MultiViewDataset(Dataset):
    """只暴露可见标签、可见特征和全局样本 ID。"""
    def __init__(self, views, labels, indices, view_mask, label_mask):
        indices = np.asarray(indices, dtype=np.int64)
        view_mask = np.asarray(view_mask, dtype=bool)
        label_mask = np.asarray(label_mask, dtype=bool)
        labels = np.asarray(labels)
        n = len(indices)
        if view_mask.shape != (n, len(views)) or label_mask.shape != (n,):
            raise ValueError("掩码形状不匹配")
        if not view_mask.any(axis=1).all():
            raise ValueError("存在全部视图缺失的样本")
        if np.any(indices < 0) or np.any(indices >= len(labels)) or len(np.unique(indices)) != n:
            raise ValueError("样本索引越界或重复")
        if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError("标签必须是整数向量")
        self.sample_ids = torch.tensor(indices, dtype=torch.long)
        self.view_mask = torch.tensor(view_mask, dtype=torch.bool)
        self.label_mask = torch.tensor(label_mask, dtype=torch.bool)
        self.views = []
        for v, features in enumerate(views):
            features = np.asarray(features)
            if features.ndim != 2 or len(features) != len(labels):
                raise ValueError("视图样本数量不一致")
            x = torch.tensor(features[indices], dtype=torch.float32)
            x[~self.view_mask[:, v]] = 0.0
            if not torch.isfinite(x).all():
                raise ValueError(f"第 {v} 个视图存在非有限值")
            self.views.append(x)
        self.labels = torch.tensor(labels[indices], dtype=torch.long)
        self.labels[~self.label_mask] = -1

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {
            "views": [x[index] for x in self.views],
            "view_mask": self.view_mask[index],
            "labels": self.labels[index],
            "label_mask": self.label_mask[index],
            "sample_id": self.sample_ids[index],
        }


class BalancedBatchSampler(Sampler):
    """有/无标签按比例分配到各批，每个样本每轮恰好使用一次。"""
    def __init__(self, label_mask, batch_size, generator):
        self.labeled = torch.where(torch.as_tensor(label_mask, dtype=torch.bool))[0]
        self.unlabeled = torch.where(~torch.as_tensor(label_mask, dtype=torch.bool))[0]
        self.n = self.labeled.numel() + self.unlabeled.numel()
        if self.n == 0 or batch_size <= 0:
            raise ValueError("空训练集或非法 batch_size")
        self.batch_size = batch_size
        self.generator = generator
        self.num_batches = math.ceil(self.n / batch_size)

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        l = self.labeled[torch.randperm(len(self.labeled), generator=self.generator)]
        u = self.unlabeled[torch.randperm(len(self.unlabeled), generator=self.generator)]
        full, remainder = divmod(self.n, self.num_batches)
        sizes = [full + (i < remainder) for i in range(self.num_batches)]
        lp = up = seen = 0
        for size in sizes:
            seen += size
            # 累计按比例分配，保留精确标签预算，不重复或丢弃样本
            target_l = (seen * len(l)) // self.n
            nl = target_l - lp
            nu = size - nl
            batch = torch.cat((l[lp:lp + nl], u[up:up + nu]))
            lp += nl
            up += nu
            batch = batch[torch.randperm(len(batch), generator=self.generator)]
            yield batch.tolist()
        assert lp == len(l) and up == len(u)
