import torch
from collections import defaultdict

from losses.representation import representation_loss
from losses.evidential import evidential_loss
from losses.calibration import cvec_loss
from losses.coupling import (
    select_pseudo_labels,
    coupling_loss,
    build_known_classes
)
from prototypes import refresh_prototypes, semantic_predict
import argparse
import json
import math
import random
import traceback
import numpy as np

from datetime import datetime
from dataclasses import asdict, replace
from uuid import uuid4

from torch.utils.data import DataLoader

from config import cfg
from datasets.cub import build_cub_datasets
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
    epoch
):
    """完成一轮完整的 ERCL 训练。"""

    model.train()

    # 判断是否进入半监督阶段
    semi_supervised = epoch > cfg.warmup_epochs

    # 每轮使用真实标签刷新类别原型
    bank = None

    if semi_supervised:
        bank = refresh_prototypes(
            model, prototype_loader, device
        )

    meters = defaultdict(float)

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

        # 3. 反事实视图缺失证据校准
        cal = cvec_loss(
            model,
            outputs,
            labels,
            label_mask,
            view_mask,
            eta=cfg.eta,
            gamma=cfg.gamma
        )

        # 4. 初始化 EPRC 相关损失
        pseudo = None
        loss_pseudo = evidence["pi"].new_zeros(())
        loss_sem = evidence["pi"].new_zeros(())
        num_pseudo = 0

        # 5. 预热结束后生成伪标签
        if semi_supervised:

            semantic = semantic_predict(
                fusion["mu"],
                labels,
                label_mask,
                sample_ids,
                bank,
                cfg.tau_p
            )

            pseudo = select_pseudo_labels(
                evidence,
                semantic,
                label_mask,
                delta=cfg.delta,
                rho=cfg.rho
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

        # 6. 为 SAC 构建已知类别关系
        known_class = build_known_classes(
            labels,
            label_mask,
            pseudo
        )

        # 7. 基础表征学习损失
        rep = representation_loss(
            views,
            view_mask,
            stats,
            model.decoder,
            known_class,
            cfg
        )

        # 8. 汇总全部损失
        loss_rep = rep["total"]

        loss_evi = (
            evi["edl"]
            + cfg.lambda3 * evi["dkl"]
            + cfg.lambda4 * cal["loss"]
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
            "dkl": evi["dkl"],
            "cvec": cal["loss"],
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

        # 检查梯度是否有限，不实际裁剪梯度
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=float("inf"),
            error_if_nonfinite=True
        )

        optimizer.step()

        # 11. 记录各项损失
        for name, value in loss_items.items():
            meters[name] += value.detach().item() * batch_size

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

        # 记录表征学习有效路径
        meters["intra_count"] += rep["intra_count"]
        meters["cross_count"] += rep["cross_count"]
        meters["num_anchors"] += rep["num_anchors"]

    # 计算本轮平均损失
    n = int(meters["num_samples"])

    if n == 0:
        raise RuntimeError("训练集为空")

    result = {
        name: meters[name] / n
        for name in (
            "total", "intra", "cross", "sac",
            "gaussian_kl", "edl", "dkl",
            "cvec", "pseudo", "sem"
        )
    }

    # 保存计数型指标
    for name in (
        "num_samples", "num_labeled",
        "num_unlabeled", "num_pseudo",
        "cvec_candidates", "cvec_valid",
        "cvec_positive", "cvec_negative",
        "cvec_satisfied", "intra_count",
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

    return result


@torch.no_grad()
def evaluate(model, loader, device):
    """验证模型的分类表现。"""

    model.eval()

    correct = 0
    total = 0
    uncertainty_sum = 0.0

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

        uncertainty_sum += (
            evidence["u"][valid].sum().item()
        )

    if total == 0:
        raise RuntimeError("评估集没有有效标签")

    return {
        "acc": correct / total,
        "mean_u": uncertainty_sum / total,
        "num_samples": total
    }

def set_seed(seed):
    """设置随机种子，提高实验可复现性。"""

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


def save_json(path, data):
    """将实验信息保存为 JSON 文件。"""

    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=4,
            default=str
        )


def run_training(cfg, dataset_builder):
    """执行一次完整的训练与验证实验。"""

    check_config(cfg)
    set_seed(cfg.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # 1. 构建数据集
    datasets, indices, masks = dataset_builder(cfg)

    # 2. 创建独立实验目录，避免覆盖历史结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    run_dir = (
        cfg.result_dir
        / cfg.dataset_name
        / f"{timestamp}_seed{cfg.seed}_{uuid4().hex[:8]}"
    )

    run_dir.mkdir(parents=True, exist_ok=False)

    # 保存实验配置、样本划分与缺失掩码
    save_json(run_dir / "config.json", asdict(cfg))

    np.savez_compressed(
        run_dir / "indices.npz", **indices
    )

    np.savez_compressed(
        run_dir / "masks.npz", **masks
    )

    # 3. 创建训练数据加载器
    train_loader = DataLoader(
        datasets["train"],
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0,
        generator=torch.Generator().manual_seed(cfg.seed)
    )

    # 类别原型刷新使用独立的训练集加载器
    prototype_loader = DataLoader(
        datasets["train"],
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=0,
        generator=torch.Generator().manual_seed(cfg.seed + 101)
    )

    # 验证集不参与训练
    val_loader = DataLoader(
        datasets["val"],
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=0,
        generator=torch.Generator().manual_seed(cfg.seed + 102)
    )

    # 4. 初始化模型和优化器
    model = ERCL(cfg).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay
    )

    num_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print(f"设备: {device}")
    print(f"数据集: {cfg.dataset_name}")
    print(f"视图数量: {cfg.num_views}")
    print(f"类别数量: {cfg.num_classes}")
    print(f"模型参数量: {num_params:,}")
    print(f"实验目录: {run_dir}")

    best_acc = -float("inf")
    best_epoch = 0
    no_improve = 0

    try:
        # 5. 开始 Epoch 循环
        for epoch in range(1, cfg.max_epochs + 1):

            train_result = train_one_epoch(
                model,
                train_loader,
                prototype_loader,
                optimizer,
                cfg,
                device,
                epoch
            )

            # 只使用验证集评估
            val_result = evaluate(
                model,
                val_loader,
                device
            )

            val_acc = val_result["acc"]

            improved = val_acc > best_acc

            # 6. 保存验证 ACC 最佳的模型
            if improved:

                best_acc = val_acc
                best_epoch = epoch
                no_improve = 0

                checkpoint = {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": val_acc
                }

                # 先写临时文件，再替换正式权重
                temp_path = run_dir / "best_model.tmp"

                torch.save(checkpoint, temp_path)

                temp_path.replace(run_dir / "best_model.pth")

            elif epoch > cfg.warmup_epochs:

                # 预热期间不触发早停
                no_improve += 1

            # 7. 保存当前轮日志
            log = {
                "epoch": epoch,
                "phase": (
                    "warmup"
                    if epoch <= cfg.warmup_epochs
                    else "semi_supervised"
                ),
                "train": train_result,
                "val": val_result,
                "best_val_acc": best_acc,
                "best_epoch": best_epoch,
                "no_improve": no_improve
            }

            with open(
                run_dir / "train_log.jsonl",
                "a",
                encoding="utf-8"
            ) as f:
                f.write(
                    json.dumps(log, ensure_ascii=False) + "\n"
                )

            print(
                f"Epoch {epoch:03d} | "
                f"Loss {train_result['total']:.4f} | "
                f"Val ACC {val_acc * 100:.2f}% | "
                f"Best {best_acc * 100:.2f}% | "
                f"Pseudo {train_result['num_pseudo']} | "
                f"Coverage "
                f"{train_result['pseudo_coverage'] * 100:.2f}%"
            )

            # 8. 早停
            if no_improve >= cfg.patience:
                print(f"早停触发，结束于第 {epoch} 轮")
                break

        # 9. 保存实验总结
        summary = {
            "status": "completed",
            "seed": cfg.seed,
            "best_epoch": best_epoch,
            "best_val_acc": best_acc,
            "finished_epoch": epoch,
            "num_parameters": num_params
        }

        save_json(run_dir / "summary.json", summary)

    except Exception:

        # 保留异常信息，方便后续排查
        (run_dir / "failure.txt").write_text(
            traceback.format_exc(),
            encoding="utf-8"
        )

        raise

    print(f"最佳验证 ACC: {best_acc * 100:.2f}%")
    print(f"最佳轮次: {best_epoch}")

    return summary


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        default=cfg.seed
    )

    parser.add_argument(
        "--confirm-train",
        action="store_true"
    )

    args = parser.parse_args()

    # 防止误启动尚未确认的训练
    if not args.confirm_train:
        parser.error("请在确认实验配置后再启动训练")

    experiment_cfg = replace(cfg, seed=args.seed)

    # 数据集注册表，方便后续接入其他数据集
    dataset_builders = {
        "CUB": build_cub_datasets
    }

    if experiment_cfg.dataset_name not in dataset_builders:
        raise ValueError("当前数据集尚未注册")

    builder = dataset_builders[experiment_cfg.dataset_name]

    run_training(experiment_cfg, builder)    