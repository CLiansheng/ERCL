import numpy as np
import torch

from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split


def split_dataset(labels, cfg):
    """按照配置进行分层数据集划分。"""

    indices = np.arange(len(labels))

    # 首先划分测试集
    pool, test = train_test_split(
        indices,
        test_size=cfg.test_ratio,
        random_state=cfg.seed,
        stratify=labels
    )

    # 从剩余样本中进一步划分验证集
    val_ratio = cfg.val_ratio / (1 - cfg.test_ratio)

    train, val = train_test_split(
        pool,
        test_size=val_ratio,
        random_state=cfg.seed,
        stratify=labels[pool]
    )

    return {
        "train": train,
        "val": val,
        "test": test
    }


def make_view_mask(n, num_views, missing_rate,
                   missing_views, seed):
    """生成通用多视图缺失掩码。"""

    if num_views < 1 or not 0 <= missing_rate <= 1:
        raise ValueError("视图数量或缺失率不合法")

    rng = np.random.default_rng(seed)

    # True 表示视图存在
    mask = np.ones((n, num_views), dtype=bool)

    # 随机选择不完整样本
    missing_n = n - int(n * (1 - missing_rate))

    if missing_n == 0:
        return mask

    # 保证每个样本至少保留一个视图
    if not 1 <= missing_views < num_views:
        raise ValueError("缺失视图数量不合法")

    missing_indices = rng.choice(
        n, size=missing_n, replace=False
    )

    # 缺失一个视图时，保持原 CUB 随机生成方式
    if missing_views == 1:
        missing_columns = rng.integers(
            0, num_views, size=missing_n
        )

        mask[missing_indices, missing_columns] = False

    else:
        # 通用情况：允许每个样本缺失多个视图
        for i in missing_indices:
            columns = rng.choice(
                num_views,
                size=missing_views,
                replace=False
            )
            mask[i, columns] = False

    return mask


def make_label_mask(view_mask, missing_rate, seed):
    """分别从完整组和不完整组中保留真实标签。"""

    if not 0 <= missing_rate <= 1:
        raise ValueError("标签缺失率不合法")

    rng = np.random.default_rng(seed)

    label_mask = np.zeros(len(view_mask), dtype=bool)

    # 区分完整和不完整样本
    complete = view_mask.all(axis=1)

    complete_idx = np.where(complete)[0]
    incomplete_idx = np.where(~complete)[0]

    # 分别随机选择有标签样本
    for group in [complete_idx, incomplete_idx]:

        labeled_n = int(
            len(group) * (1 - missing_rate) + 1e-8
        )

        selected = rng.choice(
            group,
            size=labeled_n,
            replace=False
        )

        label_mask[selected] = True

    return label_mask


class MultiViewDataset(Dataset):
    """支持任意预定义视图数量的数据集。"""

    def __init__(self, views, labels,
                 indices, view_mask, label_mask):

        if not view_mask.any(axis=1).all():
            raise ValueError("存在全部视图缺失的样本")

        self.views = []
        self.sample_ids = torch.tensor(
            indices, dtype=torch.long
        )

        self.view_mask = torch.tensor(
            view_mask, dtype=torch.bool
        )

        self.label_mask = torch.tensor(
            label_mask, dtype=torch.bool
        )

        # 根据数据划分选取各视图特征
        for v, features in enumerate(views):

            x = torch.tensor(
                features[indices],
                dtype=torch.float32
            )

            # 缺失视图特征置零
            x[~self.view_mask[:, v]] = 0

            self.views.append(x)

        # 将无标签样本的真实标签隐藏
        self.labels = torch.tensor(
            labels[indices],
            dtype=torch.long
        )

        self.labels[~self.label_mask] = -1

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        return {
            "views": [x[index] for x in self.views],
            "view_mask": self.view_mask[index],
            "labels": self.labels[index],
            "label_mask": self.label_mask[index],
            "sample_id": self.sample_ids[index]
        }