"""串行 PER 对照实验。默认只保留汇总与最小可复现配置，不改已有目录。"""
import argparse
import csv
import json
import statistics
from dataclasses import replace, asdict
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from contextlib import nullcontext

from train import add_config_arguments, config_from_args, prepare_data, check_config, run_training, save_json


def write_csv(path, rows):
    if not rows:
        return
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def aggregate(rows):
    result = []
    for per in sorted({r["PER"] for r in rows}):
        items = [r for r in rows if r["PER"] == per]
        v = [r["Val_ACC"] for r in items]
        result.append({"PER": per, "Runs": len(v), "Mean_Val_ACC": round(statistics.mean(v), 4),
                       "Std_Val_ACC": round(statistics.stdev(v), 4) if len(v) > 1 else "",
                       "Min_Val_ACC": min(v), "Max_Val_ACC": max(v),
                       "Mean_Pseudo_Coverage_percent": round(statistics.mean(r["Coverage_percent"] for r in items),4),
                       "Mean_CVEC": round(statistics.mean(r["Mean_CVEC"] for r in items),4)})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser)
    parser.add_argument("--reference-config", type=Path)
    parser.add_argument("--encoder-depth", type=int)
    parser.add_argument("--encoder-hidden-dim", type=int)
    parser.add_argument("--encoder-activation",
                        choices=["leaky_relu", "relu", "gelu", "silu"])
    parser.add_argument("--encoder-dropout", type=float)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--pers", nargs="+", type=float)
    parser.add_argument("--keep-details", action="store_true", help="保留每轮日志、掩码、权重与断点")
    args = parser.parse_args()

    # 仅跳过明确标记为重复的实验方案
    if args.confirm_train and args.result_dir is not None:
        marker = Path(args.result_dir) / ".skip_duplicate_scheme"

        if marker.is_file():
            print("[SKIP] 重复实验方案:", args.result_dir, flush=True)
            return
    if not args.confirm_train:
        parser.error("请添加 --confirm-train")
    if args.pers is not None and args.view_missing_rate is not None:
        parser.error("--pers 与 --per 不能同时使用")
    if args.reference_config:
        from config import Config

        ref = json.loads(args.reference_config.read_text(encoding="utf-8"))
        raw = dict(ref["base_config"])
        raw["data_path"] = Path(raw["data_path"])
        raw["result_dir"] = Path(raw["result_dir"])
        raw["input_dims"] = tuple(raw["input_dims"])

        if raw["logvar_bounds"] is not None:
            raw["logvar_bounds"] = tuple(raw["logvar_bounds"])

        if not args.result_dir or not args.encoder_depth or not args.encoder_hidden_dim:
            parser.error("请指定结果目录、Encoder 深度和宽度")

        raw.setdefault("encoder_activation", "leaky_relu")
        raw.setdefault("encoder_dropout", None)
        config = Config(**raw)
        config = replace(
            config,
            result_dir=args.result_dir,
            encoder_depth=args.encoder_depth,
            encoder_hidden_dim=args.encoder_hidden_dim
        )
    else:
        config = config_from_args(args)
    encoder_overrides = {
        name: getattr(args, name)
        for name in (
            "encoder_depth",
            "encoder_hidden_dim",
            "encoder_activation",
            "encoder_dropout",
        )
        if getattr(args, name) is not None
    }
    config = replace(config, **encoder_overrides)

    config, builder, labels = prepare_data(config)
    seeds = args.seeds if args.seeds is not None else [config.seed]
    pers = args.pers if args.pers is not None else (
        [args.view_missing_rate] if args.view_missing_rate is not None else [0,.1,.3,.5,.7,.9])
    if len(set(seeds)) != len(seeds) or len(set(pers)) != len(pers):
        parser.error("seed/PER 不应重复")
    for per in pers:
        check_config(replace(config, view_missing_rate=per))
    run_dir = (Path(config.result_dir) / config.dataset_name / "per" /
               f"run_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}")
    run_dir.mkdir(parents=True, exist_ok=False)
    save_json(run_dir/"config.json", {"base_config": asdict(config), "seeds": seeds, "pers": pers,
                                     "diagnostic_truth": bool(args.diagnostic_truth),
                                     "keep_details": args.keep_details})
    print(f"汇总目录: {run_dir}", flush=True)
    rows = []
    for seed in seeds:
        for per in pers:
            # 临时目录只包含本次新增结果，成功/失败后清理由本程序创建的目录。
            ctx = nullcontext(str(run_dir/"details")) if args.keep_details else TemporaryDirectory(prefix="trial_", dir=run_dir)
            with ctx as details:
                c = replace(config, seed=seed, view_missing_rate=per, result_dir=Path(details),
                            save_last=config.save_last if args.keep_details else False)
                print(f"===== Seed {seed} | PER {per*100:g}% =====", flush=True)
                info = run_training(c,builder,labels if args.diagnostic_truth else None)
                trial = Path(info["run_dir"])
                logs = [json.loads(line) for line in (trial/"train_log.jsonl").read_text(encoding="utf-8").splitlines()]
                warm = [r for r in logs if r["phase"] == "warmup"]
                semi = [r for r in logs if r["phase"] == "semi_supervised"]
                tr = [r["train"] for r in semi]
                mean = lambda k: statistics.mean(r[k] for r in tr) if tr else 0.
                diag = [r["pseudo_accuracy_diagnostic"] for r in tr if r["pseudo_accuracy_diagnostic"] is not None]
                rows.append({"Seed":seed,"PER":round(per*100,8),"Val_ACC":round(info["best_val_acc"]*100,4),
                             "Best_Epoch":info["best_epoch"],"Finished_Epoch":info["finished_epoch"],
                             "Warmup_ACC":round(max(r["val"]["acc"] for r in warm)*100,4) if warm else "",
                             "Semi_ACC":round(max(r["val"]["acc"] for r in semi)*100,4) if semi else "",
                             "Labeled_Total":logs[0]["train"]["num_labeled"],
                             "Mean_Pseudo":round(mean("num_pseudo"),4),
                             "Coverage_percent":round(mean("pseudo_coverage")*100,4),
                             "Mean_CVEC":round(mean("cvec_valid"),4),
                             "Mean_Pseudo_ACC_diagnostic":round(statistics.mean(diag)*100,4) if diag else ""})
                write_csv(run_dir/"per_seed.csv", rows)
                write_csv(run_dir/"summary.csv", aggregate(rows))
    print(f"完成 {len(rows)} 次实验，结果: {run_dir/'summary.csv'}")


if __name__ == "__main__":
    main()
