"""新增工程优化回归测试：无需真实数据或 GPU。"""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import numpy as np
from scipy.io import savemat
import torch

from config import make_config
from datasets.batch import make_view_mask, make_label_mask, BalancedBatchSampler
from datasets.mat_dataset import read_mat, infer_config, build_from_arrays, fit_scalers
from models.ercl import ERCL
from losses.representation import reconstruction_loss
from losses.calibration import cvec_loss
from train import run_training, set_seed
from test_ercl import make_synthetic_data, move_batch
import train


def test_masks_and_sampler():
    last = None
    label = None
    for per in (0, .1, .3, .5, .7, .9, 1):
        view = make_view_mask(420, 6, per, 3, 4)
        assert (~view.all(1)).sum() == round(420 * per)
        assert view.any(1).all()
        if last is not None:
            assert not np.any(view & ~last)
        last = view
        current = make_label_mask(view, .9, 7)
        assert current.sum() == 42
        if label is not None:
            np.testing.assert_array_equal(current, label)
        label = current
    for n, count, b in [(420,42,32),(10,0,3),(10,10,3),(10,1,4),(7,5,1),(1,1,32)]:
        mask = torch.arange(n) < count
        batches = list(BalancedBatchSampler(mask,b,torch.Generator().manual_seed(4)))
        assert sorted(i for batch in batches for i in batch) == list(range(n))
        assert all(0 < len(batch) <= b for batch in batches)
        if count >= len(batches):
            assert all(mask[batch].any() for batch in batches)
    print("[PASS] 嵌套掩码、42 个固定标签、任意视图数量与均衡批次边界")


def test_scaler():
    views = [np.array([[1., 4.], [3., 4.], [10000., 4.], [20000., 4.]], dtype=np.float32)]
    stats = fit_scalers(views, np.array([0,1,2]), np.array([[True],[True],[False]]), "standard", 1e-6)
    np.testing.assert_array_equal(stats["mean_0"], [2., 4.])
    np.testing.assert_array_equal(stats["std_0"], [1., 1.])
    print("[PASS] 归一化不使用验证/测试数据或缺失视图")


def same_gradient(a, b, model):
    params = tuple(model.parameters())
    ga = torch.autograd.grad(a, params, retain_graph=True, allow_unused=True)
    gb = torch.autograd.grad(b, params, retain_graph=True, allow_unused=True)
    for p, x, y in zip(params, ga, gb):
        torch.testing.assert_close(torch.zeros_like(p) if x is None else x,
                                   torch.zeros_like(p) if y is None else y, atol=2e-6, rtol=2e-5)


def test_pair_equivalence():
    for n in (2,3,6):
        set_seed(23)
        cfg, loader = make_synthetic_data(n)
        model = ERCL(cfg).eval()
        batch = move_batch(next(iter(loader)), torch.device("cpu"))
        output = model(batch["views"], batch["view_mask"], sample=False)
        args = (batch["views"], batch["view_mask"], output["stats"]["z"], model.decoder)
        a = reconstruction_loss(*args, vectorized=True)
        b = reconstruction_loss(*args, vectorized=False)
        for i in (0,1):
            torch.testing.assert_close(a[i], b[i], atol=1e-6, rtol=1e-5)
            same_gradient(a[i], b[i], model)
        assert a[2] == b[2]
        args = (model, output, batch["labels"], batch["label_mask"], batch["view_mask"], 0., .95)
        a, b = cvec_loss(*args, vectorized=True), cvec_loss(*args, vectorized=False)
        assert {k:v for k,v in a.items() if k != "loss"} == {k:v for k,v in b.items() if k != "loss"}
        torch.testing.assert_close(a["loss"], b["loss"], atol=1e-6, rtol=1e-5)
        if a["loss"].requires_grad and b["loss"].requires_grad:
            same_gradient(a["loss"], b["loss"], model)
        # 每个样本只有一个可见视图时 CVEC 和 cross 必须为 0
        vm = batch["view_mask"].clone()
        vm[:] = False
        vm[:,0] = True
        out = model(batch["views"], vm, sample=False)
        a = cvec_loss(model, out, batch["labels"], batch["label_mask"], vm, 0., .95)
        assert a["valid_count"] == 0 and a["loss"].item() == 0
        _, cross, counts = reconstruction_loss(batch["views"], vm, out["stats"]["z"], model.decoder)
        assert cross.item() == 0 and counts["cross_count"] == 0
    print("[PASS] 2/3/6 视图：向量化与原循环损失、梯度及计数等价；无有效对返回零")


def test_integration():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        rng = np.random.default_rng(4)
        labels = np.repeat(np.arange(3), 40)
        cells = np.empty((1,4), dtype=object)
        for v,d in enumerate((7,8,9,10)):
            cells[0,v] = (rng.normal(size=(120,d)) + labels[:,None]).astype(np.float32)
        path = root / "fake.mat"
        savemat(path, {"fea":cells,"Y":labels})
        base = make_config(dataset_name="SYNTH", data_path=path, result_dir=root,
                           hidden_dim=16, latent_dim=5, batch_size=16,
                           warmup_epochs=1, max_epochs=3, seed=4, min_semi_epochs=0,
                           label_missing_rate=.5, delta=0.)
        views, y = read_mat(base)
        cfg = infer_config(base, views, y)
        assert cfg.input_dims == (7,8,9,10) and cfg.num_classes == 3
        builder = lambda c: build_from_arrays(c, views, y)
        datasets, _, masks = builder(cfg)
        assert (datasets["train"].labels[~datasets["train"].label_mask] == -1).all()
        assert all((x[~datasets["train"].view_mask[:,v]] == 0).all() for v,x in enumerate(datasets["train"].views))
        full = run_training(cfg,builder,y)
        orig = train.train_one_epoch
        def interrupted(*args, **kwargs):
            if args[6] == 2:
                raise RuntimeError("synthetic interruption")
            return orig(*args, **kwargs)
        with patch("train.train_one_epoch", side_effect=interrupted):
            try:
                run_training(cfg,builder,y)
            except RuntimeError as exc:
                assert str(exc) == "synthetic interruption"
            else:
                raise AssertionError("没有模拟中断")
        d = next(p for p in (root/"SYNTH").iterdir() if p != Path(full["run_dir"]))
        resumed = run_training(cfg,builder,y,resume_dir=d)
        assert resumed["best_val_acc"] == full["best_val_acc"] and resumed["best_epoch"] == full["best_epoch"]
        x = torch.load(Path(full["run_dir"])/"latest_model.pth", weights_only=False, map_location="cpu")
        z = torch.load(d/"latest_model.pth", weights_only=False, map_location="cpu")
        for k, value in x["model_state_dict"].items():
            torch.testing.assert_close(value, z["model_state_dict"][k], atol=0, rtol=0)
        lines = [json.loads(v) for v in (d/"train_log.jsonl").read_text().splitlines()]
        assert len(lines) == 3
        assert lines == [json.loads(v) for v in (Path(full["run_dir"])/"train_log.jsonl").read_text().splitlines()]
        assert "test" not in lines[-1] and lines[-1]["train"]["num_labeled"] == masks["train_label"].sum()
        # 两次独立运行不共享目录；报告保留原有验证指标
        assert (d / "summary.json").exists()
    print("[PASS] 四视图 MAT 端到端训练、隐藏标签隔离、断点恢复逐参数与日志完全相同")


if __name__ == "__main__":
    torch.set_num_threads(1)
    test_masks_and_sampler()
    test_scaler()
    test_pair_equivalence()
    test_integration()
    print("全部新增优化回归测试通过！")
