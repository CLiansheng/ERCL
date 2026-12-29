import math
import numpy as np
import torch

from dataclasses import replace
from torch.utils.data import DataLoader

from config import cfg, make_config
from pathlib import Path
from tempfile import TemporaryDirectory
from scipy.io import savemat
from datasets.batch import MultiViewDataset
from datasets.cub import build_cub_datasets

from models.ercl import ERCL

from losses.representation import representation_loss
from losses.evidential import evidential_loss
from losses.calibration import cvec_loss
from losses.coupling import (
    select_pseudo_labels,
    coupling_loss,
    build_known_classes
)

from prototypes import refresh_prototypes, semantic_predict
from train import train_one_epoch, move_batch, set_seed


def test_cub_data(data_cfg):
    """检查真实 CUB 数据的划分和缺失掩码。"""

    datasets, indices, masks = build_cub_datasets(data_cfg)

    expected_sizes = {
        "train": 420,
        "val": 60,
        "test": 120
    }

    for name, size in expected_sizes.items():

        assert len(datasets[name]) == size

        mask = np.asarray(masks[f"{name}_view"])

        assert mask.shape == (size, 2)
        assert np.all(mask.sum(axis=1) >= 1)

        missing = (mask.sum(axis=1) < 2).sum()

        assert missing == size // 2

        print(
            f"[PASS] CUB {name}: "
            f"{size} 个样本，{missing} 个缺视图样本"
        )

    # 验证三个子集不存在重复样本
    all_indices = np.concatenate([
        indices["train"],
        indices["val"],
        indices["test"]
    ])

    assert len(np.unique(all_indices)) == 600

    # 检查训练标签数量
    label_mask = np.asarray(
        masks["train_label"], dtype=bool
    )

    assert label_mask.sum() == 42

    complete = (
        np.asarray(masks["train_view"]).sum(axis=1) == 2
    )

    assert (complete & label_mask).sum() == 21
    assert ((~complete) & label_mask).sum() == 21

    # 检查无标签样本是否隐藏真实类别
    train_dataset = datasets["train"]

    for i in range(len(train_dataset)):

        item = train_dataset[i]

        if not item["label_mask"].item():
            assert item["labels"].item() == -1

    print("[PASS] 数据划分与标签掩码检查通过")


def make_synthetic_data(num_views):
    """构造少量人工多视图数据。"""

    # 临时测试配置，不修改正式实验配置
    test_cfg = replace(
        cfg,
        input_dims=tuple(
            8 + 3 * v for v in range(num_views)
        ),
        num_classes=3,
        hidden_dim=32,
        latent_dim=8,
        dropout=0.0,
        batch_size=12,
        warmup_epochs=1,
        max_epochs=2,
        lambda3=0.1,
        lambda4=1.0,
        lambda5=1.0,
        lambda6=1.0,
        eta=0.0,
        gamma=0.95,
        tau_p=0.5,
        delta=0.0,
        rho=0.5
    )

    n = 12
    rng = np.random.default_rng(23)

    views = [
        rng.normal(size=(n, dim)).astype(np.float32)
        for dim in test_cfg.input_dims
    ]

    labels = np.arange(n, dtype=np.int64) % 3

    # 每个样本至少保留一个视图
    view_mask = np.ones((n, num_views), dtype=bool)

    view_mask[1, 1:] = False
    view_mask[2, 0] = False
    view_mask[3, -1] = False
    view_mask[7, :-1] = False
    view_mask[8, 0] = False
    view_mask[9, -1] = False

    # 前六个样本有标签，每类两个
    label_mask = np.zeros(n, dtype=bool)
    label_mask[:6] = True

    dataset = MultiViewDataset(
        views,
        labels,
        np.arange(n),
        view_mask,
        label_mask
    )

    loader = DataLoader(
        dataset,
        batch_size=n,
        shuffle=False
    )

    return test_cfg, loader


def test_forward(model, batch, test_cfg):
    """检查编码、融合和证据预测。"""

    model.eval()

    with torch.no_grad():

        outputs = model(
            batch["views"],
            batch["view_mask"],
            sample=False
        )

        stats = outputs["stats"]
        fusion = outputs["fusion"]
        evi = outputs["evidence"]

        mask = batch["view_mask"]
        weights = fusion["weights"]

        # 检查输出形状
        assert stats["mu"].shape == (
            12, test_cfg.num_views, test_cfg.latent_dim
        )

        assert evi["p"].shape == (
            12, test_cfg.num_classes
        )

        # 缺失视图的融合权重必须为零
        assert torch.all(weights[~mask] == 0)

        # 可见视图权重之和必须为 1
        assert torch.allclose(
            weights.sum(dim=1),
            torch.ones_like(weights.sum(dim=1)),
            atol=1e-6
        )

        # 单视图样本融合权重必须为 1
        single = mask.sum(dim=1) == 1

        assert torch.allclose(
            weights[single][mask[single]],
            torch.ones_like(
                weights[single][mask[single]]
            )
        )

        # 分类概率必须归一化
        assert torch.allclose(
            evi["p"].sum(dim=1),
            torch.ones_like(evi["p"].sum(dim=1)),
            atol=1e-6
        )

        # 信念度与证据不足度之和为 1
        belief_sum = (
            evi["b"].sum(dim=1)
            + evi["u"].squeeze(-1)
        )

        assert torch.allclose(
            belief_sum,
            torch.ones_like(belief_sum),
            atol=1e-6
        )

        # 验证 Dirichlet 概率关系
        assert torch.allclose(
            evi["p"],
            evi["b"] + evi["u"] / test_cfg.num_classes,
            atol=1e-6
        )

        # 修改缺失视图的数值，预测应保持不变
        modified_views = [
            x.clone() for x in batch["views"]
        ]

        for v in range(test_cfg.num_views):
            modified_views[v][~mask[:, v]] = 9999.0

        modified = model(
            modified_views,
            mask,
            sample=False
        )

        assert torch.allclose(
            evi["p"],
            modified["evidence"]["p"],
            atol=1e-6
        )

    print("[PASS] 编码、融合、证据分类及缺失掩码")


def get_parameter_groups(model, evidence):
    """识别各个模块的参数及两个证据头。"""

    head_params = list(model.evidence.parameters())

    # 根据计算图识别方向头的参数
    direction_grads = torch.autograd.grad(
        evidence["log_pi"].sum(),
        head_params,
        retain_graph=True,
        allow_unused=True
    )

    # 根据计算图识别强度头的参数
    strength_grads = torch.autograd.grad(
        evidence["s"].sum(),
        head_params,
        retain_graph=True,
        allow_unused=True
    )

    direction = [
        p for p, g in zip(head_params, direction_grads)
        if g is not None
    ]

    strength = [
        p for p, g in zip(head_params, strength_grads)
        if g is not None
    ]

    assert len(direction) > 0
    assert len(strength) > 0

    # 两个证据头不应共享自身参数
    assert not (
        set(map(id, direction)) & set(map(id, strength))
    )

    return {
        "encoder": list(model.encoder.parameters()),
        "decoder": list(model.decoder.parameters()),
        "fusion": list(model.fusion.parameters()),
        "direction": direction,
        "strength": strength
    }


def check_gradient(name, loss, groups, expected):
    """检查单项损失实际影响哪些网络模块。"""

    assert loss.requires_grad, f"{name} 没有有效计算图"

    actual = set()

    for group_name, params in groups.items():

        grads = torch.autograd.grad(
            loss,
            params,
            retain_graph=True,
            allow_unused=True
        )

        for grad in grads:

            if grad is not None:

                assert torch.isfinite(grad).all()

                if torch.count_nonzero(grad).item() > 0:
                    actual.add(group_name)

    assert actual == set(expected), (
        f"{name} 梯度分工错误: "
        f"预期 {expected}，实际 {actual}"
    )

    print(f"[PASS] {name}: {', '.join(sorted(actual))}")


def test_losses_and_gradients(
    model, batch, loader, test_cfg, device
):
    """集中测试九项损失及梯度分工。"""

    model.train()

    views = batch["views"]
    mask = batch["view_mask"]
    labels = batch["labels"]
    label_mask = batch["label_mask"]

    # 使用真实标签构建类别原型
    bank = refresh_prototypes(model, loader, device)

    assert bank.valid_classes.all()

    outputs = model(views, mask, sample=True)

    evidence = outputs["evidence"]

    semantic = semantic_predict(
        outputs["fusion"]["mu"],
        labels,
        label_mask,
        batch["sample_id"],
        bank,
        test_cfg.tau_p
    )

    # 人工构造一致的语义预测，
    # 保证测试时存在被接收的伪标签
    forced_semantic = dict(semantic)

    with torch.no_grad():

        pred = evidence["p"].argmax(dim=1)

        h = torch.full_like(
            evidence["pi"],
            0.1 / (test_cfg.num_classes - 1)
        )

        h.scatter_(1, pred.unsqueeze(1), 0.9)

        # 最后一个样本故意制造双轨不一致
        h[-1] = torch.roll(h[-1], shifts=1)

        forced_semantic["h"] = h

    pseudo = select_pseudo_labels(
        evidence,
        forced_semantic,
        label_mask,
        delta=0.0,
        rho=test_cfg.rho
    )

    accepted = pseudo["accepted"]

    # 真标签不能被伪标签覆盖
    assert not accepted[label_mask].any()

    # 不一致样本必须被拒绝
    assert not accepted[-1]

    assert accepted.sum().item() == 5

    # 检查软标签归一化与停止梯度
    q = pseudo["q"][accepted]

    assert torch.allclose(
        q.sum(dim=1),
        torch.ones_like(q.sum(dim=1)),
        atol=1e-6
    )

    assert not pseudo["q"].requires_grad
    assert not pseudo["r"].requires_grad

    print("[PASS] 伪标签筛选、软目标及梯度截断")

    # 计算基础表征损失
    known_class = build_known_classes(
        labels, label_mask, pseudo
    )

    rep = representation_loss(
        views,
        mask,
        outputs["stats"],
        model.decoder,
        known_class,
        test_cfg
    )

    # 计算真实标签证据损失
    evi = evidential_loss(
        evidence, labels, label_mask
    )

    # 计算 CVEC 校准损失
    cal = cvec_loss(
        model,
        outputs,
        labels,
        label_mask,
        mask,
        eta=test_cfg.eta,
        gamma=test_cfg.gamma
    )

    assert cal["valid_count"] > 0

    # 使用真实的语义计算图检查 EPRC 梯度
    coupling = coupling_loss(
        evidence,
        semantic,
        pseudo,
        labels,
        label_mask,
        test_cfg
    )

    # 获取各网络模块的参数
    groups = get_parameter_groups(model, evidence)

    # 基础表征损失
    check_gradient(
        "Intra", rep["intra"], groups,
        ["encoder", "decoder"]
    )

    check_gradient(
        "Cross", rep["cross"], groups,
        ["encoder", "decoder"]
    )

    check_gradient(
        "SAC", rep["sac"], groups,
        ["encoder"]
    )

    check_gradient(
        "Gaussian KL", rep["gaussian_kl"], groups,
        ["encoder"]
    )

    # 真实标签证据学习
    check_gradient(
        "EDL", evi["edl"], groups,
        ["encoder", "fusion", "direction", "strength"]
    )

    check_gradient(
        "Dirichlet KL", evi["dkl"], groups,
        ["encoder", "fusion", "direction", "strength"]
    )

    # CVEC 不应直接更新方向头
    check_gradient(
        "CVEC", cal["loss"], groups,
        ["encoder", "fusion", "strength"]
    )

    # 伪标签不应直接更新强度头
    check_gradient(
        "Pseudo", coupling["pseudo"], groups,
        ["encoder", "fusion", "direction"]
    )

    # 语义损失只更新共享表征
    check_gradient(
        "Semantic", coupling["sem"], groups,
        ["encoder", "fusion"]
    )


def test_training(model, loader, test_cfg, device):
    """检查两个训练阶段是否能够完成参数更新。"""

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=test_cfg.learning_rate
    )

    for epoch in (1, 2):

        before = [
            p.detach().clone()
            for p in model.parameters()
        ]

        result = train_one_epoch(
            model,
            loader,
            loader,
            optimizer,
            test_cfg,
            device,
            epoch
        )

        assert math.isfinite(result["total"])

        # 检查是否真正更新了模型参数
        changed = any(
            not torch.equal(old, new.detach())
            for old, new in zip(
                before, model.parameters()
            )
        )

        assert changed

        if epoch == 1:
            assert result["num_pseudo"] == 0

        print(
            f"[PASS] Epoch {epoch}, "
            f"Loss={result['total']:.4f}, "
            f"Pseudo={result['num_pseudo']}"
        )


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"测试设备: {device}")

    # 测试真实数据加载
    legacy_cfg = make_config("legacy")
    if legacy_cfg.data_path.is_file():
        test_cub_data(legacy_cfg)
    else:
        print("[SKIP] 真实 CUB 文件不存在；以下使用同形状人工 MAT 检查数据读取/划分")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic_cub.mat"
            rng = np.random.default_rng(12)
            cells = np.empty((1, 2), dtype=object)
            for v, dim in enumerate(legacy_cfg.input_dims):
                cells[0, v] = rng.normal(size=(dim, 600)).astype(np.float32)
            savemat(path, {"X": cells, "gt": np.repeat(np.arange(1, 11), 60)})
            test_cub_data(replace(legacy_cfg, data_path=path))

    # 测试不同视图数量
    for num_views in (2, 3, 6):

        print(f"\n===== {num_views} 视图测试 =====")

        set_seed(23)

        test_cfg, loader = make_synthetic_data(num_views)

        model = ERCL(test_cfg).to(device)

        batch = move_batch(next(iter(loader)), device)

        test_forward(model, batch, test_cfg)

        test_losses_and_gradients(
            model,
            batch,
            loader,
            test_cfg,
            device
        )

        test_training(
            model,
            loader,
            test_cfg,
            device
        )

        del model

    print("\n全部 ERCL 功能测试通过！")


if __name__ == "__main__":
    main()