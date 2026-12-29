import numpy as np

from scipy.io import loadmat

from datasets.batch import (
    split_dataset,
    make_view_mask,
    make_label_mask,
    MultiViewDataset
)


def load_cub(cfg):
    """读取 CUB 多视图特征与标签。"""

    data = loadmat(str(cfg.data_path))

    # 将类别编号映射到 0 ~ C-1
    labels = data["gt"].reshape(-1)

    classes, labels = np.unique(
        labels,
        return_inverse=True
    )

    labels = labels.astype(np.int64)

    views = []

    # 遍历 MAT 文件中的所有视图
    for feature in data["X"].flat:

        # 原始矩阵为 [特征维度, 样本数]
        # 转置为 [样本数, 特征维度]
        feature = feature.T.astype(np.float32)

        if feature.shape[0] != len(labels):
            raise ValueError("视图与标签样本数不一致")

        views.append(feature)

    # 检查配置与实际数据是否一致
    actual_dims = tuple(x.shape[1] for x in views)

    if actual_dims != cfg.input_dims:
        raise ValueError(
            f"配置维度 {cfg.input_dims} "
            f"与实际维度 {actual_dims} 不一致"
        )

    if len(classes) != cfg.num_classes:
        raise ValueError("类别数量与配置不一致")

    return views, labels


def build_cub_datasets(cfg):
    """构建训练、验证和测试数据集。"""

    views, labels = load_cub(cfg)

    # 生成数据划分索引
    indices = split_dataset(labels, cfg)

    datasets = {}
    masks = {}

    for i, (name, idx) in enumerate(indices.items()):

        # 为各子集分别生成视图缺失掩码
        view_mask = make_view_mask(
            n=len(idx),
            num_views=cfg.num_views,
            missing_rate=cfg.view_missing_rate,
            missing_views=cfg.missing_views_per_sample,
            seed=cfg.seed + i
        )

        if name == "train":

            # 仅训练集模拟标签缺失
            label_mask = make_label_mask(
                view_mask,
                cfg.label_missing_rate,
                cfg.seed + 3
            )

        else:

            # 验证和测试阶段保留全部真实标签
            label_mask = np.ones(len(idx), dtype=bool)

        datasets[name] = MultiViewDataset(
            views,
            labels,
            idx,
            view_mask,
            label_mask
        )

        # 保留缺失掩码，供记录及后续公平对照
        masks[name + "_view"] = view_mask
        masks[name + "_label"] = label_mask

    return datasets, indices, masks