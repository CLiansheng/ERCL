"""CUB 兼容入口（600 样本、X/gt、特征维×样本数）。"""
from dataclasses import replace
from datasets.mat_dataset import read_mat, build_from_arrays


def load_cub(cfg):
    actual = replace(
        cfg, feature_key=cfg.feature_key or "X",
        label_key=cfg.label_key or "gt",
        feature_layout=("features_first" if cfg.feature_layout == "auto" else cfg.feature_layout)
    )
    views, labels = read_mat(actual)
    if tuple(x.shape[1] for x in views) != cfg.input_dims or len(set(labels)) != cfg.num_classes:
        raise ValueError("CUB 的实际维度或类别数量与配置不一致")
    return views, labels


def build_cub_datasets(cfg):
    views, labels = load_cub(cfg)
    return build_from_arrays(cfg, views, labels)
