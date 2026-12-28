#!/usr/bin/env python3
"""分层留出 + 训练集内分层 5 折 + 逻辑回归网格搜索。

用法：
    python scripts/exp_supervised.py
    python scripts/exp_supervised.py --data-dir data --output-dir reports/experiments/supervised

固定协议：
  - 900 条 texts.csv；字符 unigram 特征
  - 按类别分层 80/20 留出，seed=2026；测试集 180 条保留到最后
  - 720 条训练集内做分层 5 折，seed=42
  - 逻辑回归使用 mean 梯度，epochs=400
  - lr 4 个值 × l2 6 个值 = 24 配置，每配置 5 折 = 120 次拟合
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

LRS = (0.05, 0.1, 0.2, 0.5)
L2S = (0.0, 0.001, 0.01, 0.1, 0.5, 1.0)
EPOCHS = 400
HOLDOUT_RATIO = 0.2
HOLDOUT_SEED = 2026
CV_SPLITS = 5
CV_SEED = 42


def label_counts(values: np.ndarray, label_names: Sequence[str]) -> dict[str, int]:
    counts = np.bincount(values.astype(int), minlength=len(label_names))
    return {name: int(count) for name, count in zip(label_names, counts)}


def build_grid() -> list[dict[str, Any]]:
    return [
        {
            "config_id": f"lr_{lr}_l2_{l2}",
            "lr": lr,
            "l2": l2,
            "epochs": EPOCHS,
        }
        for lr in LRS
        for l2 in L2S
    ]


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fieldnames, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def build_report(
    data_dir: Path, output_dir: Path
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    texts = data_module.load_all(str(data_dir))["texts"]
    X, y, vocab, label_names = data_module.build_text_matrix(texts)
    label_names = list(label_names)
    n_samples = len(y)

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
    fold_records_by_config: dict[str, list[dict[str, Any]]] = {
        config["config_id"]: [] for config in grid
    }

    for config in grid:
        for fold_index, (fold_train, fold_val) in enumerate(folds):
            X_fold_train = X_train[fold_train]
            y_fold_train = y_train[fold_train]
            X_fold_val = X_train[fold_val]
            y_fold_val = y_train[fold_val]

            t0 = time.perf_counter()
            model = supervised_module.LogisticRegression(
                lr=config["lr"],
                epochs=config["epochs"],
                l2=config["l2"],
                grad_reduction="mean",
            ).fit(X_fold_train, y_fold_train)
            pred = model.predict(X_fold_val)
            elapsed = time.perf_counter() - t0
            scores = metrics_module.classification_metrics(
                y_fold_val, pred, labels=numeric_labels
            )

            record = {
                "config_id": config["config_id"],
                "lr": config["lr"],
                "l2": config["l2"],
                "epochs": config["epochs"],
                "fold": fold_index,
                "accuracy": scores["accuracy"],
                "macro_f1": scores["macro_f1"],
                "sec": round(float(elapsed), 6),
            }
            per_fold.append(record)
            fold_records_by_config[config["config_id"]].append(record)

    summaries: list[dict[str, Any]] = []
    for config in grid:
        records = fold_records_by_config[config["config_id"]]
        accuracies = [float(record["accuracy"]) for record in records]
        macro_f1s = [float(record["macro_f1"]) for record in records]
        seconds = [float(record["sec"]) for record in records]
        mean_accuracy, _ = metrics_module.mean_std(accuracies)
        mean_macro_f1, std_macro_f1 = metrics_module.mean_std(macro_f1s)
        summaries.append(
            {
                "config_id": config["config_id"],
                "lr": config["lr"],
                "l2": config["l2"],
                "mean_accuracy": mean_accuracy,
                "mean_macro_f1": mean_macro_f1,
                "std_macro_f1": std_macro_f1,
                "mean_sec": float(np.mean(seconds)),
            }
        )

    summaries.sort(
        key=lambda item: (
            -item["mean_macro_f1"],
            item["std_macro_f1"],
            item["lr"],
            item["l2"],
        )
    )
    for rank, item in enumerate(summaries, 1):
        item["rank"] = rank
        item["selected"] = rank == 1

    selected = dict(summaries[0])
    selected["epochs"] = EPOCHS

    # 测试集只在此处使用一次；网格搜索与选参阶段从未访问它。
    final_model = supervised_module.LogisticRegression(
        lr=selected["lr"],
        epochs=selected["epochs"],
        l2=selected["l2"],
        grad_reduction="mean",
    ).fit(X_train, y_train)
    test_pred = final_model.predict(X_test)
    final_scores = metrics_module.classification_metrics(
        y_test, test_pred, labels=numeric_labels
    )

    final_test = {
        "config_id": selected["config_id"],
        "lr": selected["lr"],
        "l2": selected["l2"],
        "epochs": selected["epochs"],
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        "accuracy": final_scores["accuracy"],
        "macro_f1": final_scores["macro_f1"],
    }

    fold_class_counts = [
        label_counts(y_train[val_idx], label_names)
        for _, val_idx in folds
    ]
    protocol = {
        "data": {
            "file": (data_dir / "texts.csv").as_posix(),
            "n_samples": n_samples,
            "feature": "character unigram bag-of-words",
            "n_features": len(vocab),
            "label_names": label_names,
            "label_counts": label_counts(y, label_names),
        },
        "holdout": {
            "method": "stratified 80/20 holdout",
            "test_ratio": HOLDOUT_RATIO,
            "seed": HOLDOUT_SEED,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "train_class_counts": label_counts(y_train, label_names),
            "test_class_counts": label_counts(y_test, label_names),
        },
        "cv": {
            "method": "stratified 5-fold on training split",
            "n_splits": CV_SPLITS,
            "seed": CV_SEED,
            "n_train": len(train_idx),
            "fold_train_size": len(folds[0][0]),
            "fold_val_size": len(folds[0][1]),
            "fold_train_sizes": [len(train_fold) for train_fold, _ in folds],
            "fold_val_sizes": [len(val_fold) for _, val_fold in folds],
            "fold_class_counts": fold_class_counts,
        },
        "model": {
            "name": "LogisticRegression",
            "module": "ml/supervised.py",
            "grad_reduction": "mean",
            "epochs": EPOCHS,
            "final_refit": "refit on all 720 training rows after selection",
        },
        "grid": {"lrs": list(LRS), "l2s": list(L2S), "n_configs": len(grid)},
        "selection": {
            "metric": "mean_macro_f1",
            "order": "mean_macro_f1 desc, std_macro_f1 asc, lr asc, l2 asc",
            "std_method": "population standard deviation (ddof=0) from ml.metrics.mean_std",
            "test_set_used": False,
        },
        "timing_scope": "fit + predict per fold",
        "test_evaluated_only_in": "final_test",
        "source_command": "python scripts/exp_supervised.py",
        "outputs": {
            "folds_csv": (output_dir / "lr_search_folds.csv").as_posix(),
            "summary_csv": (output_dir / "lr_search_summary.csv").as_posix(),
            "json": (output_dir / "lr_search.json").as_posix(),
        },
        "no_timestamp": True,
    }

    def rounded_summary_item(item: dict[str, Any]) -> dict[str, Any]:
        return {
            "rank": item["rank"],
            "config_id": item["config_id"],
            "lr": item["lr"],
            "l2": item["l2"],
            "mean_accuracy": round(float(item["mean_accuracy"]), 6),
            "mean_macro_f1": round(float(item["mean_macro_f1"]), 6),
            "std_macro_f1": round(float(item["std_macro_f1"]), 6),
            "mean_sec": round(float(item["mean_sec"]), 6),
            "selected": bool(item["selected"]),
        }

    summary_rows = [rounded_summary_item(item) for item in summaries]
    selected_row = rounded_summary_item(selected)
    selected_row["epochs"] = selected["epochs"]

    report: dict[str, Any] = {
        "protocol": protocol,
        "grid": grid,
        "n_configs": len(grid),
        "n_fold_fits": len(per_fold),
        "per_fold": per_fold,
        "summary": summary_rows,
        "selected": selected_row,
        "final_test": final_test,
        "notes": [
            "每个配置都在 5 个分层验证折上训练并记录 accuracy、macro_f1 和耗时。",
            "mean_macro_f1 优先决定排名；完全并列时用 std_macro_f1 较小者，再按 lr/l2 升序。",
            "测试集 180 条只在最终模型训练完成后评估一次，未参与网格、排名或提前停止。",
            "耗时字段来自运行环境，指标由固定 seed 与固定网格决定。",
            "最终模型使用选中配置在完整 720 条训练集上重训。",
        ],
    }
    return report, per_fold, summary_rows


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="分层 5 折逻辑回归搜索"
    )
    parser.add_argument("--data-dir", default="data", help="数据目录，默认 data")
    parser.add_argument(
        "--output-dir",
        default="reports/experiments/supervised",
        help="输出目录，默认 reports/experiments/supervised",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    report, per_fold, summary_rows = build_report(data_dir, output_dir)

    folds_path = output_dir / "lr_search_folds.csv"
    summary_path = output_dir / "lr_search_summary.csv"
    json_path = output_dir / "lr_search.json"
    write_csv(
        folds_path,
        per_fold,
        [
            "config_id",
            "lr",
            "l2",
            "epochs",
            "fold",
            "accuracy",
            "macro_f1",
            "sec",
        ],
    )
    write_csv(
        summary_path,
        summary_rows,
        [
            "rank",
            "config_id",
            "lr",
            "l2",
            "mean_accuracy",
            "mean_macro_f1",
            "std_macro_f1",
            "mean_sec",
            "selected",
        ],
    )
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    selected = report["selected"]
    final_test = report["final_test"]
    print(
        "configs={n_configs} folds={n_fold_fits} selected={config_id} "
        "mean_macro_f1={mean_f1} final_test_accuracy={test_acc} "
        "final_test_macro_f1={test_f1}".format(
            n_configs=report["n_configs"],
            n_fold_fits=report["n_fold_fits"],
            config_id=selected["config_id"],
            mean_f1=selected["mean_macro_f1"],
            test_acc=final_test["accuracy"],
            test_f1=final_test["macro_f1"],
        )
    )
    print(f"folds: {folds_path}")
    print(f"summary: {summary_path}")
    print(f"json: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
