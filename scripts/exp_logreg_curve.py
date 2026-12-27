#!/usr/bin/env python3
"""在固定协议下记录逻辑回归的逐轮训练/测试曲线。

用法：
    python scripts/exp_logreg_curve.py
    python scripts/exp_logreg_curve.py --data-dir data --reports-dir reports

输出：
    reports/experiments/logreg_curves.csv
    reports/experiments/logreg_curves.json

只读取 data/texts.csv；使用固定的 unigram 特征、seed=7 划分和 mean 梯度，
不调参、不画图、不修改数据。CSV 为长表：一个 config × epoch 一行。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ML_DIR = PROJECT_ROOT / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import data as data_module  # noqa: E402
from supervised import LogisticRegression  # noqa: E402

REQUIRED_COLUMNS = ("text", "label")
SPLIT_SEED = 7
TEST_RATIO = 0.25
EPOCHS = 200
CONFIG_SPECS = (
    {"lr": 0.05, "l2": 0.001},
    {"lr": 0.5, "l2": 0.001},
    {"lr": 0.5, "l2": 0.01},
    {"lr": 0.5, "l2": 0.1},
)
CSV_COLUMNS = (
    "config_id",
    "lr",
    "l2",
    "epoch",
    "train_loss",
    "test_loss",
    "test_accuracy",
)


class ExperimentError(Exception):
    """输入数据或实验前提不满足分析要求。"""


def clean(value: str | None) -> str:
    return (value or "").strip()


def read_texts(path: Path) -> list[dict[str, str | None]]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = list(reader.fieldnames or [])
            missing = [column for column in REQUIRED_COLUMNS if column not in fieldnames]
            if missing:
                raise ExperimentError(f"texts.csv 缺少必需列: {', '.join(missing)}")
            rows = [dict(row) for row in reader]
    except (OSError, UnicodeError, csv.Error) as exc:
        raise ExperimentError(f"无法读取 {path}: {type(exc).__name__}: {exc}") from exc
    if not rows:
        raise ExperimentError("texts.csv 没有数据行")
    return rows


def mean_cross_entropy(model: LogisticRegression, X: np.ndarray, y: np.ndarray) -> float:
    """平均交叉熵；不包含 L2，用于脚本中 eval_fn 的测试损失。"""
    proba = model.predict_proba(X)
    return float(
        -np.log(
            np.clip(proba[np.arange(len(y)), y], 1e-12, 1.0)
        ).mean()
    )


def config_id_for(lr: float, l2: float) -> str:
    return f"lr_{lr:g}_l2_{l2:g}"


def finite_float(value: Any, digits: int) -> Any:
    number = float(value)
    if math.isfinite(number):
        return round(number, digits)
    return str(number)


def run_curve_experiment(
    texts: list[dict[str, str | None]],
    data_file: str,
    csv_path: Path,
    json_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if len(CONFIG_SPECS) < 4:
        raise ExperimentError("至少需要 4 组 lr/l2 配置")
    if len({config["lr"] for config in CONFIG_SPECS}) < 2:
        raise ExperimentError("至少需要覆盖 2 个 lr")
    if len({config["l2"] for config in CONFIG_SPECS}) < 2:
        raise ExperimentError("至少需要覆盖 2 个 l2")

    X, y, _, labels = data_module.build_text_matrix(texts, bigrams=False)
    n_features = int(X.shape[1])
    train_idx, test_idx = data_module.train_test_split(
        list(range(len(y))), TEST_RATIO, seed=SPLIT_SEED
    )
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    label_counts = Counter(clean(row.get("label")) for row in texts)

    rows: list[dict[str, Any]] = []
    configurations: list[dict[str, Any]] = []
    for config in CONFIG_SPECS:
        lr = float(config["lr"])
        l2 = float(config["l2"])
        config_id = config_id_for(lr, l2)
        model = LogisticRegression(
            lr=lr,
            epochs=EPOCHS,
            l2=l2,
            grad_reduction="mean",
            record_history=True,
        )
        config_rows: list[dict[str, Any]] = []

        def eval_fn(epoch: int, current_model: LogisticRegression) -> None:
            if len(current_model.loss_history_) != epoch + 1:
                raise ExperimentError("损失历史长度与 epoch 不一致")
            test_loss = mean_cross_entropy(current_model, X_test, y_test)
            test_accuracy = float(
                (current_model.predict(X_test) == y_test).mean()
            )
            row = {
                "config_id": config_id,
                "lr": lr,
                "l2": l2,
                "epoch": epoch,
                "train_loss": round(
                    float(current_model.loss_history_[epoch]), 8
                ),
                "test_loss": round(test_loss, 8),
                "test_accuracy": round(test_accuracy, 4),
            }
            config_rows.append(row)

        model.fit(X_train, y_train, eval_fn=eval_fn)
        if len(config_rows) != EPOCHS:
            raise ExperimentError(
                f"{config_id} 的 eval_fn 调用次数不是 {EPOCHS}: {len(config_rows)}"
            )

        rows.extend(config_rows)
        final_row = config_rows[-1]
        finite = all(
            math.isfinite(float(row[column]))
            for row in config_rows
            for column in ("train_loss", "test_loss", "test_accuracy")
        )
        configurations.append(
            {
                "config_id": config_id,
                "lr": lr,
                "l2": l2,
                "epochs": EPOCHS,
                "final_epoch": final_row["epoch"],
                "final_train_loss": finite_float(final_row["train_loss"], 8),
                "final_test_loss": finite_float(final_row["test_loss"], 8),
                "final_test_accuracy": finite_float(
                    final_row["test_accuracy"], 4
                ),
                "finite": finite,
            }
        )

    all_configs_finite = all(config["finite"] for config in configurations)
    report: dict[str, Any] = {
        "data": {
            "file": data_file,
            "n_samples": len(texts),
            "label_order": labels,
            "label_counts": {
                label: label_counts.get(label, 0) for label in labels
            },
        },
        "feature": {
            "name": "unigram",
            "bigrams": False,
            "n_features": n_features,
            "extractor": "ml/data.py:build_text_matrix",
        },
        "split": {
            "method": "random 75/25 train/test",
            "seed": SPLIT_SEED,
            "test_ratio": TEST_RATIO,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
        },
        "model": {
            "class": "LogisticRegression",
            "module": "ml/supervised.py",
            "grad_reduction": "mean",
            "record_history": True,
            "eval_fn": "computes test mean CE and accuracy after each epoch update",
            "loss": {
                "train": "mean cross entropy on train + 0.5 * l2 * ||w||^2",
                "test": "mean cross entropy on test, without L2",
                "timing": "both use the same post-update weights in the same epoch",
            },
        },
        "epochs": EPOCHS,
        "configs": configurations,
        "row_count": len(rows),
        "all_configs_finite": all_configs_finite,
        "source_command": "python scripts/exp_logreg_curve.py",
        "outputs": {
            "csv": csv_path.as_posix(),
            "json": json_path.as_posix(),
            "csv_columns": list(CSV_COLUMNS),
        },
        "notes": [
            (
                "CSV 为长表，每个 config × epoch 一行；"
                "epoch 从 0 开始，共 4 组配置、每组 200 轮，总计 800 行。"
            ),
            (
                "train_loss 来自 LogisticRegression.loss_history_，"
                "按训练集平均交叉熵加 0.5*l2*||w||^2 计算；"
                "test_loss 由 eval_fn 计算，只是测试集平均交叉熵。"
            ),
            (
                "train_loss 与 test_loss 都取自同一轮参数更新后的同一组权重；"
                "eval_fn 在模型更新权重后、且 loss_history_ 追加当前轮损失后调用。"
            ),
            "梯度归约使用第 11 个提交的 mean 实现，不使用 legacy。",
            "固定 seed=7、固定 75/25 划分、固定 unigram 特征；不调参、不画图。",
            "若某组配置出现非有限数值，CSV 保留原始曲线，JSON 保留对应数值并标记 finite=false；不删除或修改配置。",
            "报告不含时间戳；同一数据和代码重复运行应得到相同 CSV/JSON。",
        ],
    }
    return report, rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(CSV_COLUMNS),
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "config_id": row["config_id"],
                    "lr": row["lr"],
                    "l2": row["l2"],
                    "epoch": row["epoch"],
                    "train_loss": f"{row['train_loss']:.8f}",
                    "test_loss": f"{row['test_loss']:.8f}",
                    "test_accuracy": f"{row['test_accuracy']:.4f}",
                }
            )


def write_json(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="记录逻辑回归逐轮训练/测试曲线")
    parser.add_argument("--data-dir", default="data", help="数据目录，默认 data")
    parser.add_argument(
        "--reports-dir", default="reports", help="报告目录，默认 reports"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = Path(args.data_dir)
    reports_dir = Path(args.reports_dir)
    texts_path = data_dir / "texts.csv"
    csv_path = reports_dir / "experiments" / "logreg_curves.csv"
    json_path = reports_dir / "experiments" / "logreg_curves.json"

    try:
        texts = read_texts(texts_path)
        report, rows = run_curve_experiment(
            texts,
            texts_path.as_posix(),
            csv_path,
            json_path,
        )
    except ExperimentError as exc:
        print(f"experiment error: {exc}", file=sys.stderr)
        return 1

    write_csv(csv_path, rows)
    write_json(json_path, report)

    print(
        "logreg curves: configs={configs}, epochs={epochs}, rows={rows}".format(
            configs=len(CONFIG_SPECS),
            epochs=EPOCHS,
            rows=len(rows),
        )
    )
    for config in report["configs"]:
        print(
            f"{config['config_id']}: "
            f"final_train_loss={config['final_train_loss']}, "
            f"final_test_loss={config['final_test_loss']}, "
            f"final_test_accuracy={config['final_test_accuracy']}"
        )
    print(f"csv: {csv_path}")
    print(f"json: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
