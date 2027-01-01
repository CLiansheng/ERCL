import torch
from collections import defaultdict

from losses.representation import representation_loss
from losses.evidential import evidential_loss
from losses.calibration import cvec_loss, pseudo_cvec_loss
from losses.coupling import (
    select_pseudo_labels,
    coupling_loss,
    build_known_classes
)
from prototypes import refresh_prototypes, semantic_predict
import argparse
import os
import hashlib
import platform
from pathlib import Path
import json
import math
import random
import traceback
import numpy as np

from datetime import datetime
from dataclasses import asdict, replace
from uuid import uuid4

from torch.utils.data import DataLoader, Subset

from config import cfg, Config, make_config
from datasets.cub import build_cub_datasets
from datasets.batch import BalancedBatchSampler
from datasets.mat_dataset import build_from_arrays, infer_config
from datasets.registry import get_dataset
from models.ercl import ERCL

def move_batch(batch, device):
    """将一个批次的数据移动到指定设备。"""
    return {
        "views": [x.to(device) for x in batch["views"]],
        "view_mask": batch["view_mask"].to(device),
        "labels": batch["labels"].to(device),
        "label_mask": batch["label_mask"].to(device),
        "sample_id": batch["sample_id"].to(device)
    }


def train_one_epoch(
    model,
    loader,
    prototype_loader,
    optimizer,
    cfg,
    device,
    epoch,
    diagnostic_truth=None
):
    """完成一轮完整的 ERCL 训练。"""

    model.train()

    # 判断是否进入半监督阶段
    semi_supervised = epoch > cfg.warmup_epochs

    # 每轮使用真实标签刷新类别原型
    bank = None

    if semi_supervised:
        bank = refresh_prototypes(
            model, prototype_loader, device,
            metric=cfg.eprc_prototype_metric
        )

    meters = defaultdict(float)
    denominators = defaultdict(float)
    class_counts = torch.zeros(cfg.num_classes, dtype=torch.long)

    for batch in loader:

        batch = move_batch(batch, device)

        views = batch["views"]
        view_mask = batch["view_mask"]
        labels = batch["labels"]
        label_mask = batch["label_mask"]
        sample_ids = batch["sample_id"]

        batch_size = labels.size(0)

        optimizer.zero_grad(set_to_none=True)

        # 1. 主网络前向传播
        outputs = model(
            views,
            view_mask,
            sample=True
        )

        evidence = outputs["evidence"]
        fusion = outputs["fusion"]
        stats = outputs["stats"]

        # 2. 真实标签证据学习
        evi = evidential_loss(
            evidence,
            labels,
            label_mask
        )

        # E7：仅利用真实标签监督方向分支
        loss_dir = evi["edl"].new_zeros(())

        if cfg.ddel_direction_ce_weight > 0 and evi["labeled_count"] > 0:
            valid = label_mask.bool()
            loss_dir = -evidence["log_pi"][valid].gather(
                1, labels[valid].long().unsqueeze(1)
            ).mean()

        # 3. 反事实视图缺失证据校准
        cal = cvec_loss(
            model,
            outputs,
            labels,
            label_mask,
            view_mask,
            eta=cfg.eta,
            gamma=cfg.gamma,
            vectorized=cfg.vectorized_pairs
        )

        # 4. 初始化 EPRC 相关损失
        pseudo = None
        loss_pseudo = evidence["pi"].new_zeros(())
        loss_sem = evidence["pi"].new_zeros(())
        num_pseudo = 0
        pseudo_weight = sem_weight = 0.0

        # 5. 预热结束后生成伪标签
        if semi_supervised:

            semantic = semantic_predict(
                fusion["mu"],
                labels,
                label_mask,
                sample_ids,
                bank,
                cfg.tau_p,
                logvar=fusion["logvar"],
                metric=cfg.eprc_prototype_metric
            )

            pseudo = select_pseudo_labels(
                evidence,
                semantic,
                label_mask,
                delta=cfg.delta,
                rho=cfg.rho,
                adaptive_fusion=cfg.eprc_adaptive_fusion,
                js_weight=cfg.eprc_js_weight,
                eps=cfg.eps
            )

            coupling = coupling_loss(
                evidence,
                semantic,
                pseudo,
                labels,
                label_mask,
                cfg
            )

            loss_pseudo = coupling["pseudo"]
            loss_sem = coupling["sem"]
            num_pseudo = coupling["num_pseudo"]
            pseudo_weight, sem_weight = coupling["pseudo_weight"], coupling["sem_weight"]
            with torch.no_grad():
                accepted = pseudo["accepted"]
                unlabeled = ~label_mask
                meters["agreement_count"] += (pseudo["agreement"] & unlabeled).sum().item()
                meters["reliability_sum"] += pseudo["r"][accepted].sum().item()
                class_counts += torch.bincount(pseudo["pred"][accepted].cpu(), minlength=cfg.num_classes)
                if diagnostic_truth is not None:
                    # 仅在筛选和损失完成后统计，不参与梯度、阈值或模型选择
                    truth = diagnostic_truth[sample_ids.detach().cpu()].to(device)
                    meters["pseudo_correct"] += (pseudo["pred"][accepted] == truth[accepted]).sum().item()
                    meters["pseudo_checked"] += num_pseudo

        # C3：仅半监督阶段增加伪标签校准
        pseudo_cal = {
            "loss": evidence["u"].new_zeros(()),
            "candidate_count": 0,
            "valid_count": 0,
            "satisfied_count": 0,
        }

        if cfg.cvec_use_pseudo and pseudo is not None:
            pseudo_cal = pseudo_cvec_loss(
                model, outputs, pseudo,
                label_mask, view_mask,
                eta=cfg.eta,
                gamma=cfg.gamma
            )

        # 6. 为 SAC 构建已知类别关系
        known_class = build_known_classes(
            labels,
            label_mask,
            pseudo
        )

        # 7. 基础表征学习损失
        sac_prob = None
        sac_conf = None

        if semi_supervised and getattr(cfg, "sac_soft_negatives", False):
            with torch.no_grad():
                sac_prob = evidence["p"].detach().clone()
                sac_conf = (1.0 - evidence["u"].detach()).reshape(-1)
                sac_conf = sac_conf.clamp(0, 1)

                # 真实标签样本使用真实类别及完整可信度
                labeled = label_mask.bool()
                sac_prob[labeled] = torch.nn.functional.one_hot(
                    labels[labeled].long(),
                    num_classes=cfg.num_classes
                ).to(sac_prob)

                sac_conf[labeled] = 1.0

        rep = representation_loss(
            views,
            view_mask,
            stats,
            model.decoder,
            known_class,
            cfg,
            semi_supervised=semi_supervised,
            class_prob=sac_prob,
            class_conf=sac_conf
        )

        # 8. 汇总全部损失
        loss_rep = rep["total"]

        loss_evi = (
            evi["edl"]
            + cfg.lambda3 * evi["dkl"]
            + cfg.lambda4 * (cal["loss"] + pseudo_cal["loss"])
            + cfg.ddel_direction_ce_weight * loss_dir
        )

        loss_coupling = (
            cfg.lambda5 * loss_pseudo
            + cfg.lambda6 * loss_sem
        )

        loss = loss_rep + loss_evi + loss_coupling

        # 9. 检查损失是否正常
        loss_items = {
            "total": loss,
            "intra": rep["intra"],
            "cross": rep["cross"],
            "sac": rep["sac"],
            "gaussian_kl": rep["gaussian_kl"],
            "edl": evi["edl"],
            "dir_ce": loss_dir,
            "dkl": evi["dkl"],
            "cvec": cal["loss"],
            "cvec_pseudo": pseudo_cal["loss"],
            "pseudo": loss_pseudo,
            "sem": loss_sem
        }

        if not torch.isfinite(
            torch.stack(list(loss_items.values()))
        ).all():
            raise RuntimeError(
                f"Epoch {epoch}: 出现非有限损失"
            )

        # 10. 统一反向传播
        loss.backward()

        # 记录裁剪前范数；legacy 只检查有限性
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=cfg.grad_clip_norm if cfg.grad_clip_norm is not None else float("inf"),
            error_if_nonfinite=True
        )

        optimizer.step()

        # 11. 记录各项损失
        weights = {
            "total": batch_size, "intra": rep["intra_count"],
            "cross": rep["cross_count"], "sac": rep["num_anchors"],
            "gaussian_kl": view_mask.sum().item(), "edl": evi["labeled_count"],
            "dkl": evi["labeled_count"], "cvec": cal["valid_count"],
            "dir_ce": evi["labeled_count"],
            "cvec_pseudo": pseudo_cal["valid_count"],
            "pseudo": pseudo_weight, "sem": sem_weight,
        }
        for name, value in loss_items.items():
            weight = weights[name]
            meters[name] += value.detach().item() * weight
            denominators[name] += weight
        meters["grad_norm_sum"] += grad_norm.item()
        meters["max_grad_norm"] = max(meters["max_grad_norm"], grad_norm.item())
        meters["batches"] += 1
        meters["strength"] += evidence["S"].detach().sum().item()
        meters["uncertainty"] += evidence["u"].detach().sum().item()

        # 记录样本数量与伪标签数量
        meters["num_samples"] += batch_size
        meters["num_labeled"] += label_mask.sum().item()
        meters["num_unlabeled"] += (~label_mask).sum().item()
        meters["num_pseudo"] += num_pseudo

        # 记录 CVEC 校准情况
        meters["cvec_candidates"] += cal["candidate_count"]
        meters["cvec_valid"] += cal["valid_count"]
        meters["cvec_positive"] += cal["positive_count"]
        meters["cvec_negative"] += cal["negative_count"]
        meters["cvec_satisfied"] += cal["satisfied_count"]
        meters["cvec_pseudo_candidates"] += pseudo_cal["candidate_count"]
        meters["cvec_pseudo_valid"] += pseudo_cal["valid_count"]
        meters["cvec_pseudo_satisfied"] += pseudo_cal["satisfied_count"]

        # 记录表征学习有效路径
        meters["intra_count"] += rep["intra_count"]
        meters["cross_count"] += rep["cross_count"]
        meters["num_anchors"] += rep["num_anchors"]

    # 计算本轮平均损失
    n = int(meters["num_samples"])

    if n == 0:
        raise RuntimeError("训练集为空")

    result = {
        name: meters[name] / denominators[name] if denominators[name] else 0.0
        for name in (
            "total", "intra", "cross", "sac",
            "gaussian_kl", "edl", "dkl",
            "cvec", "cvec_pseudo", "pseudo", "sem", "dir_ce"
        )
    }

    # 保存计数型指标
    for name in (
        "num_samples", "num_labeled",
        "num_unlabeled", "num_pseudo",
        "cvec_candidates", "cvec_valid",
        "cvec_positive", "cvec_negative",
        "cvec_satisfied", "intra_count",
        "cvec_pseudo_candidates",
        "cvec_pseudo_valid",
        "cvec_pseudo_satisfied",
        "cross_count", "num_anchors"
    ):
        result[name] = int(meters[name])

    # 伪标签覆盖率
    result["pseudo_coverage"] = (
        meters["num_pseudo"]
        / max(meters["num_unlabeled"], 1)
    )

    # CVEC 排序约束满足率
    result["cvec_satisfaction"] = (
        meters["cvec_satisfied"]
        / meters["cvec_valid"]
        if meters["cvec_valid"] > 0
        else None
    )

    result.update({
        "loss_denominators": dict(denominators),
        "mean_grad_norm": meters["grad_norm_sum"] / meters["batches"],
        "max_grad_norm": meters["max_grad_norm"],
        "mean_S": meters["strength"] / n,
        "mean_u": meters["uncertainty"] / n,
        "agreement_rate": meters["agreement_count"] / max(meters["num_unlabeled"], 1) if semi_supervised else None,
        "mean_pseudo_reliability": meters["reliability_sum"] / meters["num_pseudo"] if meters["num_pseudo"] else None,
        "pseudo_accuracy_diagnostic": meters["pseudo_correct"] / meters["pseudo_checked"] if meters["pseudo_checked"] else None,
        "pseudo_class_counts": class_counts.tolist(),
        "prototype_counts": bank.counts.cpu().tolist() if bank is not None else None,
    })
    return result


@torch.no_grad()
def evaluate(model, loader, device):
    """验证模型的分类表现。"""

    model.eval()

    correct = 0
    total = 0
    uncertainty_sum = 0.0
    complete_correct = complete_total = 0
    incomplete_correct = incomplete_total = 0

    for batch in loader:

        batch = move_batch(batch, device)

        # 验证阶段使用确定性的高斯参数
        outputs = model(
            batch["views"],
            batch["view_mask"],
            sample=False
        )

        evidence = outputs["evidence"]

        # 根据 Dirichlet 期望概率预测类别
        predictions = evidence["p"].argmax(dim=1)

        valid = batch["label_mask"]

        correct += (
            predictions[valid] == batch["labels"][valid]
        ).sum().item()

        total += valid.sum().item()
        complete = batch["view_mask"].all(1) & valid
        incomplete = ~batch["view_mask"].all(1) & valid
        matches = predictions == batch["labels"]
        complete_correct += (matches & complete).sum().item()
        incomplete_correct += (matches & incomplete).sum().item()
        complete_total += complete.sum().item()
        incomplete_total += incomplete.sum().item()

        uncertainty_sum += (
            evidence["u"][valid].sum().item()
        )

    if total == 0:
        raise RuntimeError("评估集没有有效标签")

    return {
        "acc": correct / total,
        "mean_u": uncertainty_sum / total,
        "num_samples": total,
        "complete_acc": complete_correct / complete_total if complete_total else None,
        "incomplete_acc": incomplete_correct / incomplete_total if incomplete_total else None,
        "complete_count": complete_total, "incomplete_count": incomplete_total
    }

def set_seed(seed, strict=False):
    """设置随机种子，提高实验可复现性。"""

    if strict:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(strict)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def check_config(cfg):
    """检查超参数是否已经确定。"""

    required = [
        "lambda3", "lambda4", "lambda5", "lambda6",
        "eta", "gamma", "tau_p", "delta", "rho"
    ]

    for name in required:
        value = getattr(cfg, name)

        if value is None or not math.isfinite(value):
            raise ValueError(f"超参数 {name} 尚未正确设置")

    for i in range(1, 7):
        value = getattr(cfg, f"lambda{i}")

        if not math.isfinite(value) or value < 0:
            raise ValueError(f"lambda{i} 必须为有限非负数")

    if cfg.eta < 0:
        raise ValueError("eta 必须非负")

    if not 0 < cfg.gamma < 1:
        raise ValueError("gamma 必须位于 (0, 1)")

    if cfg.tau_p <= 0 or cfg.tau_z <= 0:
        raise ValueError("温度参数必须大于 0")

    if not 0 <= cfg.delta < 1:
        raise ValueError("delta 必须位于 [0, 1)")

    if not 0 <= cfg.rho <= 1:
        raise ValueError("rho 必须位于 [0, 1]")

    if not 0 <= cfg.warmup_epochs < cfg.max_epochs:
        raise ValueError("预热轮数设置错误")

    if cfg.patience <= 0:
        raise ValueError("早停耐心必须大于 0")


    if not (cfg.num_views >= 1 and cfg.num_classes >= 2 and all(d > 0 for d in cfg.input_dims)):
        raise ValueError("输入维度或类别数错误")
    if not math.isclose(cfg.train_ratio + cfg.val_ratio + cfg.test_ratio, 1.0) or min(
            cfg.train_ratio, cfg.val_ratio, cfg.test_ratio) <= 0:
        raise ValueError("划分比例必须为正且总和为 1")
    for name in ("view_missing_rate", "label_missing_rate"):
        if not 0 <= getattr(cfg, name) <= 1:
            raise ValueError(f"{name} 必须在 [0,1]")
    if cfg.view_missing_rate > 0 and not 1 <= cfg.missing_views_per_sample < cfg.num_views:
        raise ValueError("缺失视图数量非法")
    if min(cfg.batch_size, cfg.hidden_dim, cfg.latent_dim) <= 0 or cfg.num_workers < 0:
        raise ValueError("批大小、网络维度或 worker 数非法")
    if cfg.min_semi_epochs < 0 or not (0 <= cfg.dropout < 1 and 0 <= cfg.output_dropout < 1):
        raise ValueError("训练参数非法")
    if not math.isfinite(cfg.learning_rate) or cfg.learning_rate <= 0 or cfg.eps <= 0:
        raise ValueError("学习率或 eps 非法")
    if cfg.grad_clip_norm is not None and not (math.isfinite(cfg.grad_clip_norm) and cfg.grad_clip_norm > 0):
        raise ValueError("梯度裁剪阈值非法")
    if cfg.logvar_bounds is not None:
        if len(cfg.logvar_bounds) != 2 or not all(map(math.isfinite, cfg.logvar_bounds)) or not -30 <= cfg.logvar_bounds[0] < cfg.logvar_bounds[1] <= 30:
            raise ValueError("logvar 范围非法")
    if cfg.dataset_name in ("", ".", "..") or any(x in cfg.dataset_name for x in "/\\"):
        raise ValueError("数据集名称不能包含路径分隔符")


def save_json(path, data):
    """原子写入 JSON，避免 SSH 断开等情况下出现半截文件。"""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4, default=str, allow_nan=False)
    tmp.replace(path)


def _save_checkpoint(path, checkpoint):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, tmp)
    tmp.replace(path)


def _file_hash(path):
    if not Path(path).is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _config_dict(cfg):
    return json.loads(json.dumps(asdict(cfg), default=str))


def _rng_state(generators):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "loaders": {k: g.get_state() for k, g in generators.items()}}


def _restore_rng(state, generators):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
    for k, g in generators.items():
        g.set_state(state["loaders"][k].cpu())


def _check_arrays(path, arrays):
    with np.load(path, allow_pickle=False) as previous:
        if set(previous.files) != set(arrays) or any(not np.array_equal(previous[k], arrays[k]) for k in arrays):
            raise ValueError(f"恢复失败：{path.name} 与原实验不一致")


def run_training(cfg, dataset_builder, diagnostic_labels=None, resume_dir=None):
    """训练与验证；测试集只保存划分，不参与任何模型选择。"""
    check_config(cfg)
    seeds = cfg.seeds()
    set_seed(seeds["train"], cfg.strict_deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets, indices, masks = dataset_builder(cfg)
    if not datasets["train"].label_mask.any():
        raise ValueError("训练集没有真实标签，无法进行半监督分类")
    truth = None
    if diagnostic_labels is not None:
        # 只保留训练集诊断所需的真值；不加入 Dataset。
        raw = np.asarray(diagnostic_labels)
        truth = torch.full((len(raw),), -1, dtype=torch.long)
        truth[indices["train"]] = torch.as_tensor(raw[indices["train"]], dtype=torch.long)
    stats = getattr(datasets["train"], "normalization_stats", None)
    config_data = _config_dict(cfg)
    data_hash = _file_hash(cfg.data_path)
    if resume_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path(cfg.result_dir) / cfg.dataset_name / f"{timestamp}_seed{cfg.seed}_{uuid4().hex[:8]}"
        run_dir.mkdir(parents=True, exist_ok=False)
        save_json(run_dir / "config.json", config_data)
        np.savez_compressed(run_dir / "indices.npz", **indices)
        np.savez_compressed(run_dir / "masks.npz", **masks)
        if stats is not None:
            np.savez_compressed(run_dir / "normalization.npz", **stats)
        save_json(run_dir / "runtime.json", {
            "python": platform.python_version(), "torch": torch.__version__,
            "numpy": np.__version__, "device": str(device), "data_sha256": data_hash,
            "seeds": seeds, "diagnostic_truth": truth is not None,
            "actual_per": {k: float((~masks[k+"_view"].all(1)).mean()) for k in indices},
            "num_labeled": int(masks["train_label"].sum()),
        })
    else:
        run_dir = Path(resume_dir).resolve()
        saved_config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if config_data != saved_config:
            raise ValueError("恢复训练要求使用相同配置")
        runtime = json.loads((run_dir / "runtime.json").read_text(encoding="utf-8"))
        if runtime["data_sha256"] != data_hash or runtime["device"] != str(device) or runtime["diagnostic_truth"] != (truth is not None):
            raise ValueError("恢复训练的数据、设备类型或诊断设置不一致")
        _check_arrays(run_dir / "indices.npz", indices)
        _check_arrays(run_dir / "masks.npz", masks)
        if stats is not None:
            _check_arrays(run_dir / "normalization.npz", stats)

    generators = {k: torch.Generator().manual_seed(seeds["train"] + offset)
                  for k, offset in (("train", 0), ("prototype", 101), ("val", 102))}
    common = {"num_workers": cfg.num_workers, "pin_memory": cfg.pin_memory and device.type == "cuda"}
    if cfg.balanced_batches:
        sampler = BalancedBatchSampler(datasets["train"].label_mask, cfg.batch_size, generators["train"])
        train_loader = DataLoader(datasets["train"], batch_sampler=sampler, generator=generators["train"], **common)
    else:
        train_loader = DataLoader(datasets["train"], batch_size=cfg.batch_size, shuffle=True,
                                  generator=generators["train"], **common)
    # 原型依然只使用真实标签；legacy 保留原批次划分
    proto_data = datasets["train"]
    if cfg.balanced_batches:
        proto_data = Subset(proto_data, torch.where(proto_data.label_mask)[0].tolist())
    prototype_loader = DataLoader(proto_data, batch_size=cfg.batch_size, shuffle=False,
                                  generator=generators["prototype"], **common)
    val_loader = DataLoader(datasets["val"], batch_size=cfg.batch_size, shuffle=False,
                            generator=generators["val"], **common)
    model = ERCL(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"设备: {device} | 数据集: {cfg.dataset_name} | 视图: {cfg.num_views} | 参数: {num_params:,}")
    print(f"实验目录: {run_dir}")
    best_acc, best_epoch, no_improve, start = -float("inf"), 0, 0, 1
    if resume_dir is not None:
        # 只加载本项目自己生成的可信检查点；禁止加载不明来源的 pickle。
        last = torch.load(run_dir / "latest_model.pth", map_location=device, weights_only=False)
        logs = [json.loads(line) for line in (run_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        if not logs or len(logs) != last["epoch"] or logs[-1]["epoch"] != last["epoch"]:
            raise RuntimeError("日志与断点不一致，请先保留现场检查，未自动覆盖")
        best = torch.load(run_dir / "best_model.pth", map_location="cpu", weights_only=True)
        if best["epoch"] != last["best_epoch"]:
            raise RuntimeError("最佳权重与断点不一致")
        model.load_state_dict(last["model_state_dict"])
        optimizer.load_state_dict(last["optimizer_state_dict"])
        best_acc, best_epoch, no_improve = last["best_val_acc"], last["best_epoch"], last["no_improve"]
        start = last["epoch"] + 1
        _restore_rng(last["rng"], generators)
        if start > cfg.max_epochs or (no_improve >= cfg.patience and start - 1 >= cfg.warmup_epochs + cfg.min_semi_epochs):
            raise ValueError("实验已结束，不需要恢复")
    try:
        for epoch in range(start, cfg.max_epochs + 1):
            train_result = train_one_epoch(model, train_loader, prototype_loader, optimizer,
                                           cfg, device, epoch, truth)
            val_result = evaluate(model, val_loader, device)
            val_acc = val_result["acc"]
            if val_acc > best_acc:
                best_acc, best_epoch, no_improve = val_acc, epoch, 0
                _save_checkpoint(run_dir / "best_model.pth", {
                    "epoch": epoch, "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(), "val_acc": val_acc})
            elif epoch > cfg.warmup_epochs:
                no_improve += 1
            log = {"epoch": epoch, "phase": "warmup" if epoch <= cfg.warmup_epochs else "semi_supervised",
                   "train": train_result, "val": val_result, "best_val_acc": best_acc,
                   "best_epoch": best_epoch, "no_improve": no_improve}
            with (run_dir / "train_log.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(log, ensure_ascii=False, allow_nan=False) + "\n")
            if cfg.save_last:
                _save_checkpoint(run_dir / "latest_model.pth", {
                    "epoch": epoch, "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(), "best_val_acc": best_acc,
                    "best_epoch": best_epoch, "no_improve": no_improve, "rng": _rng_state(generators)})
            print(f"Epoch {epoch:03d} | Loss {train_result['total']:.4f} | Val ACC {val_acc*100:.2f}% | "
                  f"Best {best_acc*100:.2f}% | Pseudo {train_result['num_pseudo']} | "
                  f"Coverage {train_result['pseudo_coverage']*100:.2f}%")
            if epoch > cfg.warmup_epochs and epoch >= cfg.warmup_epochs + cfg.min_semi_epochs and no_improve >= cfg.patience:
                print(f"早停触发，结束于第 {epoch} 轮")
                break
        summary = {"status": "completed", "seed": cfg.seed, "seeds": seeds,
                   "best_epoch": best_epoch, "best_val_acc": best_acc,
                   "finished_epoch": epoch, "num_parameters": num_params, "run_dir": str(run_dir)}
        save_json(run_dir / "summary.json", summary)
    except (Exception, KeyboardInterrupt):
        (run_dir / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    print(f"最佳验证 ACC: {best_acc*100:.2f}% | 最佳轮次: {best_epoch}")
    return summary


def add_config_arguments(parser):
    parser.add_argument("--output-dropout", type=float)
    parser.add_argument("--profile", choices=["optimized", "legacy"], default=None)
    parser.add_argument("--dataset", dest="dataset_name")
    parser.add_argument("--data-path", type=Path)
    parser.add_argument("--result-dir", type=Path)
    parser.add_argument("--per", dest="view_missing_rate", type=float, help="不完整样本占比，例如 0.5")
    for name in ("seed", "split_seed", "mask_seed", "label_seed", "train_seed",
                 "batch_size", "max_epochs", "warmup_epochs", "patience", "min_semi_epochs",
                 "missing_views_per_sample", "num_workers"):
        parser.add_argument("--"+name.replace("_", "-"), type=int)
    for name in ("learning_rate", "label_missing_rate", "delta", "rho", "tau_p", "grad_clip_norm"):
        parser.add_argument("--"+name.replace("_", "-"), type=float)
    for name, choices in (("normalization", ["none","standard","l2"]), ("mask_policy", ["nested","legacy"]),
                          ("label_policy", ["fixed","legacy"]), ("feature_layout", ["auto","samples_first","features_first"]),
                          ("decoder_activation", ["none","leaky_relu"])):
        parser.add_argument("--"+name.replace("_", "-"), choices=choices)
    for name in ("vectorized_pairs", "balanced_batches", "save_last", "strict_deterministic", "pin_memory"):
        parser.add_argument("--"+name.replace("_", "-"), action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--feature-key")
    parser.add_argument("--label-key")
    parser.add_argument("--confirm-train", action="store_true")
    parser.add_argument("--diagnostic-truth", action=argparse.BooleanOptionalAction, default=None, help="仅记录训练集隐藏标签上的伪标签准确率")


def config_from_args(args):
    fields = Config.__dataclass_fields__
    overrides = {k:v for k,v in vars(args).items() if k in fields and v is not None}
    if overrides.get("dataset_name", "CUB").upper() != "CUB" and "data_path" not in overrides:
        raise ValueError("非 CUB 数据集必须显式指定 --data-path")
    return make_config(args.profile or "optimized", **overrides)


def prepare_data(experiment_cfg):
    _, reader = get_dataset(experiment_cfg.dataset_name)
    views, labels = reader(experiment_cfg)
    experiment_cfg = infer_config(experiment_cfg, views, labels)
    def builder(c):
        return build_from_arrays(c, views, labels)
    return experiment_cfg, builder, labels


def main():
    parser = argparse.ArgumentParser()
    add_config_arguments(parser)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if not args.confirm_train:
        parser.error("请在确认实验配置后添加 --confirm-train")
    if args.resume:
        if args.profile is not None or any(k in Config.__dataclass_fields__ and v is not None for k,v in vars(args).items()):
            parser.error("--resume 自动读取原配置，请不要同时覆盖配置")
        values = json.loads((args.resume / "config.json").read_text(encoding="utf-8"))
        for k in ("data_path", "result_dir"):
            values[k] = Path(values[k])
        values["input_dims"] = tuple(values["input_dims"])
        if values["logvar_bounds"] is not None:
            values["logvar_bounds"] = tuple(values["logvar_bounds"])
        experiment_cfg = Config(**values)
        if args.diagnostic_truth is None:
            args.diagnostic_truth = json.loads((args.resume / "runtime.json").read_text(encoding="utf-8"))["diagnostic_truth"]
    else:
        experiment_cfg = config_from_args(args)
    experiment_cfg, builder, labels = prepare_data(experiment_cfg)
    run_training(experiment_cfg, builder, labels if args.diagnostic_truth else None, args.resume)


if __name__ == "__main__":
    main()
