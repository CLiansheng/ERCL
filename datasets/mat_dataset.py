"""通用 MATLAB cell 多视图数据，支持 X/fea 与 gt/Y/labels 等键。"""
from pathlib import Path
from dataclasses import replace
import warnings

import numpy as np
from scipy.io import loadmat

from datasets.batch import (
    split_dataset, make_view_mask, make_label_mask, MultiViewDataset
)


def _key(data, explicit, candidates, kind):
    if explicit is not None:
        if explicit not in data:
            raise ValueError(f"找不到指定的{kind}键 {explicit!r}；可用键: {list(data)}")
        return explicit
    found = [k for k in candidates if k in data]
    if len(found) != 1:
        raise ValueError(f"请显式指定{kind}键，可识别候选: {found}")
    return found[0]


def read_mat(cfg):
    """仅载入单标签、样本对齐的多视图特征，不猜测模糊样本轴。"""
    path = Path(cfg.data_path)
    if not path.is_file():
        raise FileNotFoundError(f"数据路径不存在: {path}")
    try:
        data = loadmat(str(path))
    except NotImplementedError as exc:
        raise ValueError("MAT v7.3/HDF5 请先转换成普通 MATLAB cell 文件") from exc
    xkey = _key(data, cfg.feature_key, ("X", "fea", "views", "features"), "特征")
    ykey = _key(data, cfg.label_key, ("gt", "Y", "y", "labels", "label"), "标签")
    raw_labels = np.asarray(data[ykey]).squeeze()
    if raw_labels.ndim != 1 or raw_labels.size < 2 or not np.issubdtype(raw_labels.dtype, np.number) or np.iscomplexobj(raw_labels):
        raise ValueError("仅接受数值型单标签向量，不接受多标签矩阵")
    if not np.isfinite(raw_labels).all() or not np.equal(raw_labels, np.round(raw_labels)).all():
        raise ValueError("标签必须为有限整数")
    classes, labels = np.unique(raw_labels, return_inverse=True)
    labels = labels.astype(np.int64)
    raw = data[xkey]
    cells = list(raw.flat) if raw.dtype == object else [raw]
    views = []
    for i, v in enumerate(cells):
        v = np.asarray(v)
        if v.ndim != 2 or not np.issubdtype(v.dtype, np.number) or np.iscomplexobj(v):
            raise ValueError(f"视图 {i} 不是实数二维矩阵")
        n = len(labels)
        if cfg.feature_layout == "auto":
            first, last = v.shape[0] == n, v.shape[1] == n
            if first == last:
                raise ValueError(f"视图 {i} 样本轴不明确: {v.shape}，请指定布局")
            features = v if first else v.T
        elif cfg.feature_layout == "samples_first":
            features = v
        elif cfg.feature_layout == "features_first":
            features = v.T
        else:
            raise ValueError(f"未知数据布局: {cfg.feature_layout}")
        features = np.ascontiguousarray(features, dtype=np.float32)
        if len(features) != n or features.shape[1] == 0 or not np.isfinite(features).all():
            raise ValueError(f"视图 {i} 样本数错误或含 NaN/Inf")
        views.append(features)
    if len(classes) < 2 or not views:
        raise ValueError("至少需要两个类别和一个视图")
    return views, labels


def infer_config(cfg, views, labels):
    return replace(cfg, input_dims=tuple(x.shape[1] for x in views),
                   num_classes=int(np.unique(labels).size))


def fit_scalers(views, indices, view_mask, mode, std_floor):
    """统计量仅由训练集真实可见视图确定。"""
    stats = {}
    if mode not in {"none", "standard", "l2"} or std_floor <= 0:
        raise ValueError("归一化配置非法")
    for v, features in enumerate(views):
        d = features.shape[1]
        if mode == "standard":
            observed = features[indices[view_mask[:, v]]]
            if len(observed) == 0:
                warnings.warn(f"训练集视图 {v} 不可见，采用恒等变换")
                mu, std = np.zeros(d), np.ones(d)
            else:
                mu = observed.mean(0, dtype=np.float64)
                std = observed.std(0, dtype=np.float64)
                # 常量维避免除零与极小方差放大
                std = np.where(std < std_floor, 1.0, std)
        else:
            mu, std = np.zeros(d), np.ones(d)
        stats[f"mean_{v}"] = mu
        stats[f"std_{v}"] = std
    return stats


def apply_scalers(views, stats, mode, std_floor):
    result = []
    for v, x in enumerate(views):
        if mode == "standard":
            x = ((x.astype(np.float64) - stats[f"mean_{v}"]) / stats[f"std_{v}"]).astype(np.float32)
        elif mode == "l2":
            norm = np.linalg.norm(x.astype(np.float64), axis=1, keepdims=True)
            x = (x / np.maximum(norm, std_floor)).astype(np.float32)
        result.append(x)
    return result


def build_from_arrays(cfg, views, labels, indices=None, masks=None, stats=None):
    dims = tuple(x.shape[1] for x in views)
    if dims != cfg.input_dims or int(np.unique(labels).size) != cfg.num_classes:
        raise ValueError(f"数据实际维度/类别数 {dims}/{np.unique(labels).size} 与配置不一致")
    if indices is None:
        indices = split_dataset(labels, cfg)
    if masks is None:
        masks = {}
        seeds = cfg.seeds()
        for i, (name, idx) in enumerate(indices.items()):
            view_mask = make_view_mask(len(idx), cfg.num_views,
                cfg.view_missing_rate, cfg.missing_views_per_sample,
                seeds["mask"] + i, policy=cfg.mask_policy)
            label_mask = (make_label_mask(view_mask, cfg.label_missing_rate,
                          seeds["label"], policy=cfg.label_policy)
                          if name == "train" else np.ones(len(idx), dtype=bool))
            masks[name+"_view"] = view_mask
            masks[name+"_label"] = label_mask
    combined = np.concatenate([indices[k] for k in ("train","val","test")])
    if len(combined) != len(labels) or not np.array_equal(np.sort(combined), np.arange(len(labels))):
        raise ValueError("数据划分有重叠、遗漏或越界")
    if stats is None:
        stats = fit_scalers(views, indices["train"], masks["train_view"],
                            cfg.normalization, cfg.std_floor)
    datasets = {}
    # 先变换，再在 Dataset 内将缺失位置严格置零
    scaled = apply_scalers(views, stats, cfg.normalization, cfg.std_floor)
    for name, idx in indices.items():
        datasets[name] = MultiViewDataset(
            scaled, labels, idx, masks[name+"_view"], masks[name+"_label"])
    datasets["train"].normalization_stats = stats
    return datasets, indices, masks


def build_mat_datasets(cfg):
    views, labels = read_mat(cfg)
    return build_from_arrays(cfg, views, labels)
