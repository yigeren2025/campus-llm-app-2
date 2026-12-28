#!/usr/bin/env python3
"""同一分层协议下比较 KNN、GaussianNB 与决策树。

用法：
    python scripts/exp_supervised_models.py
    python scripts/exp_supervised_models.py --output-dir reports/experiments/supervised

固定协议：
  - data/texts.csv 900 条；字符 unigram 特征
  - 按类别分层 80/20 留出，seed=2026；180 条测试集保留到最后
  - 720 条训练集内分层 5 折，seed=42
  - KNN k∈{3,5,9}；决策树 max_depth∈{3,6,10}；NB 一组基线
  - 每个配置在 5 折上记录 accuracy、macro-F1、每类 F1 和耗时
  - 每个模型只选验证集 mean macro-F1 最优配置，最后用测试集评一次
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ML_DIR = PROJECT_ROOT / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import data as data_module  # noqa: E402
import metrics as metrics_module  # noqa: E402
import supervised as supervised_module  # noqa: E402

HOLDOUT_RATIO = 0.2
HOLDOUT_SEED = 2026
CV_SPLITS = 5
CV_SEED = 42
KNN_KS = (3, 5, 9)
TREE_DEPTHS = (3, 6, 10)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build_grid() -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = [
        {
            "model": "KNN",
            "config_id": f"knn_k_{k}",
            "k": k,
            "max_depth": None,
        }
        for k in KNN_KS
    ]
    configs += [
        {
            "model": "DecisionTree",
            "config_id": f"tree_depth_{depth}",
            "k": None,
            "max_depth": depth,
        }
        for depth in TREE_DEPTHS
    ]
    configs.append(
        {
            "model": "GaussianNB",
            "config_id": "nb_baseline",
            "k": None,
            "max_depth": None,
        }
    )
    return configs


def make_model(config: dict[str, Any]):
    if config["model"] == "KNN":
        return supervised_module.KNN(k=config["k"])
    if config["model"] == "DecisionTree":
        return supervised_module.DecisionTree(max_depth=config["max_depth"])
    if config["model"] == "GaussianNB":
        return supervised_module.GaussianNB()
    raise ValueError(f"unknown model: {config['model']}")


def per_class_as_names(scores: dict[str, Any], label_names: Sequence[str]) -> dict[str, float]:
    return {
        label_names[int(key)]: value
        for key, value in scores["per_class_f1"].items()
    }


def build_report(data_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    texts = data_module.load_all(str(data_dir))["texts"]
    X, y, _, label_names = data_module.build_text_matrix(texts)
    label_names = list(label_names)
    train_idx, test_idx = data_module.stratified_holdout_indices(
        y, test_ratio=HOLDOUT_RATIO, seed=HOLDOUT_SEED
    )
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    folds = data_module.stratified_kfold_indices(
        y_train, n_splits=CV_SPLITS, seed=CV_SEED
    )
    numeric_labels = list(range(len(label_names)))
    grid = build_grid()

    per_fold: list[dict[str, Any]] = []
    records_by_config: dict[str, list[dict[str, Any]]] = {
        config["config_id"]: [] for config in grid
    }
    for config in grid:
        for fold_index, (fold_train, fold_val) in enumerate(folds):
            X_fold_train, y_fold_train = X_train[fold_train], y_train[fold_train]
            X_fold_val, y_fold_val = X_train[fold_val], y_train[fold_val]
            t0 = time.perf_counter()
            model = make_model(config).fit(X_fold_train, y_fold_train)
            pred = model.predict(X_fold_val)
            elapsed = time.perf_counter() - t0
            scores = metrics_module.classification_metrics(
                y_fold_val, pred, labels=numeric_labels
            )
            per_class = per_class_as_names(scores, label_names)
            record = {
                "model": config["model"],
                "config_id": config["config_id"],
                "k": config["k"],
                "max_depth": config["max_depth"],
                "fold": fold_index,
                "accuracy": scores["accuracy"],
                "macro_f1": scores["macro_f1"],
                **{f"{name}_f1": per_class[name] for name in label_names},
                "sec": round(float(elapsed), 6),
            }
            per_fold.append(record)
            records_by_config[config["config_id"]].append(record)

    summaries: list[dict[str, Any]] = []
    for config in grid:
        records = records_by_config[config["config_id"]]
        accuracies = [float(record["accuracy"]) for record in records]
        macro_f1s = [float(record["macro_f1"]) for record in records]
        seconds = [float(record["sec"]) for record in records]
        mean_accuracy, _ = metrics_module.mean_std(accuracies)
        mean_macro_f1, std_macro_f1 = metrics_module.mean_std(macro_f1s)
        summaries.append(
            {
                "model": config["model"],
                "config_id": config["config_id"],
                "k": config["k"],
                "max_depth": config["max_depth"],
                "mean_accuracy": round(mean_accuracy, 4),
                "mean_macro_f1": round(mean_macro_f1, 4),
                "std_macro_f1": round(std_macro_f1, 6),
                "mean_sec": round(float(np.mean(seconds)), 6),
                **{
                    f"mean_{name}_f1": round(
                        float(np.mean([r[f"{name}_f1"] for r in records])), 4
                    )
                    for name in label_names
                },
            }
        )

    # 每个模型内部排名；NB 只有一个配置，自然为 selected。
    model_order = ("KNN", "DecisionTree", "GaussianNB")
    ranked: list[dict[str, Any]] = []
    for model_name in model_order:
        subset = [item for item in summaries if item["model"] == model_name]
        subset.sort(
            key=lambda item: (
                -item["mean_macro_f1"],
                item["std_macro_f1"],
                item["k"] if item["k"] is not None else 10**9,
                item["max_depth"] if item["max_depth"] is not None else 10**9,
            )
        )
        for rank, item in enumerate(subset, 1):
            item["rank_within_model"] = rank
            item["selected"] = rank == 1
            ranked.append(item)

    selected_by_model = {
        model_name: next(item for item in ranked if item["model"] == model_name and item["selected"])
        for model_name in model_order
    }

    final_test_by_model: dict[str, Any] = {}
    for model_name in model_order:
        config = selected_by_model[model_name]
        model = make_model(config).fit(X_train, y_train)
        pred = model.predict(X_test)
        scores = metrics_module.classification_metrics(
            y_test, pred, labels=numeric_labels
        )
        final_test_by_model[model_name] = {
            "model": model_name,
            "config_id": config["config_id"],
            "k": config["k"],
            "max_depth": config["max_depth"],
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "accuracy": scores["accuracy"],
            "macro_f1": scores["macro_f1"],
            "per_class_f1": per_class_as_names(scores, label_names),
        }

    protocol = {
        "data": {
            "file": "data/texts.csv",
            "n_samples": len(texts),
            "feature": "character unigram bag-of-words",
            "n_features": int(X.shape[1]),
            "label_names": label_names,
            "label_counts": {
                name: int(np.sum(y == i)) for i, name in enumerate(label_names)
            },
        },
        "holdout": {
            "method": "stratified 80/20 holdout",
            "test_ratio": HOLDOUT_RATIO,
            "seed": HOLDOUT_SEED,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
        },
        "cv": {
            "method": "stratified 5-fold on training split",
            "n_splits": CV_SPLITS,
            "seed": CV_SEED,
            "fold_train_sizes": [len(train_fold) for train_fold, _ in folds],
            "fold_val_sizes": [len(val_fold) for _, val_fold in folds],
        },
        "grids": {
            "KNN": {"k": list(KNN_KS)},
            "DecisionTree": {"max_depth": list(TREE_DEPTHS)},
            "GaussianNB": {"configs": 1},
        },
        "selection": {
            "metric": "mean_macro_f1",
            "scope": "per model on the 5 validation folds",
            "test_set_used_for_selection": False,
            "test_evaluated_only_in": "final_test_by_model",
        },
        "timing_scope": "fit + predict per fold",
        "metric_source": "ml/metrics.py:classification_metrics",
        "source_command": "python scripts/exp_supervised_models.py",
    }
    notes = [
        "KNN、决策树、GaussianNB 使用同一 80/20 分层留出和同一训练集内分层 5 折。",
        "每折记录 accuracy、macro_f1、四个类别的 F1 和 fit+predict 耗时。",
        "每个模型内部按验证集 mean macro_f1 选一个配置；测试集只在最终模型评一次。",
        "NB 没有超参数，作为单配置基线。",
        "测试集不参与配置选择；final_test_by_model 每个模型只有一条记录。",
        "报告不含时间戳；指标在固定 seed 下可复现，耗时字段以运行环境为准。",
    ]
    report = {
        "protocol": protocol,
        "grid": grid,
        "n_configs": len(grid),
        "n_fold_fits": len(per_fold),
        "per_fold": per_fold,
        "summary": ranked,
        "selected_by_model": selected_by_model,
        "final_test_by_model": final_test_by_model,
        "notes": notes,
    }
    return report, per_fold, ranked


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# KNN、GaussianNB 与决策树对照",
        "",
        "## 1. 模型选择与最终测试",
        "",
        "| 模型 | 选中配置 | k | 树深度 | 验证 mean Macro-F1 | 测试 Macro-F1 | 测试 Accuracy |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for model_name, item in report["selected_by_model"].items():
        final = report["final_test_by_model"][model_name]
        lines.append(
            f"| {model_name} | {item['config_id']} | {item['k'] or '—'} | "
            f"{item['max_depth'] or '—'} | {item['mean_macro_f1']:.4f} | "
            f"{final['macro_f1']:.4f} | {final['accuracy']:.4f} |"
        )
    lines += [
        "",
        "## 2. 每折日志字段",
        "",
        "- `models_search_folds.csv` 含每个配置 × 5 折的 Accuracy、Macro-F1、四类 F1 和耗时。",
        "- `models_search_summary.csv` 含每个配置的验证均值/标准差、平均耗时、模型内排名和 `selected`。",
        "- `models_search.json` 含协议、完整网格、每折、汇总、选中配置和每模型最终测试。",
        "",
        "## 3. 每类 F1（最终测试）",
        "",
        "| 模型 | abuse | ad | normal | privacy |",
        "|---|---:|---:|---:|---:|",
    ]
    for model_name, final in report["final_test_by_model"].items():
        pc = final["per_class_f1"]
        lines.append(
            f"| {model_name} | {pc['abuse']:.4f} | {pc['ad']:.4f} | "
            f"{pc['normal']:.4f} | {pc['privacy']:.4f} |"
        )
    lines += [
        "",
        "## 4. 复现",
        "",
        "- 命令：`python scripts/exp_supervised_models.py`。",
        "- 留出 seed=2026；训练集内 5 折 seed=42；测试集只在最终模型评一次。",
    ]
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KNN/NB/决策树分层 5 折对照")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="reports/experiments/supervised")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    report, per_fold, summary = build_report(data_dir)

    folds_path = output_dir / "models_search_folds.csv"
    summary_path = output_dir / "models_search_summary.csv"
    json_path = output_dir / "models_search.json"
    write_csv(
        folds_path,
        per_fold,
        [
            "model", "config_id", "k", "max_depth", "fold", "accuracy",
            "macro_f1", "abuse_f1", "ad_f1", "normal_f1", "privacy_f1", "sec",
        ],
    )
    write_csv(
        summary_path,
        summary,
        [
            "model", "config_id", "k", "max_depth", "mean_accuracy",
            "mean_macro_f1", "std_macro_f1", "mean_sec",
            "mean_abuse_f1", "mean_ad_f1", "mean_normal_f1", "mean_privacy_f1",
            "rank_within_model", "selected",
        ],
    )
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    md_path = output_dir / "models_search.md"
    md_path.write_text(render_markdown(report), encoding="utf-8")

    print(
        f"configs={report['n_configs']} folds={report['n_fold_fits']} selected="
        + ", ".join(
            f"{m}:{v['config_id']}" for m, v in report["selected_by_model"].items()
        )
    )
    print(f"folds: {folds_path}")
    print(f"summary: {summary_path}")
    print(f"json: {json_path}")
    print(f"markdown: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
