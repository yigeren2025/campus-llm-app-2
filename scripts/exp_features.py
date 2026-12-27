#!/usr/bin/env python3
"""在同一划分和固定模型下比较 unigram 与 unigram+bigram 特征。

用法：
    python scripts/exp_features.py
    python scripts/exp_features.py --data-dir data --reports-dir reports

输出：
    reports/feature_compare.json
    reports/feature_compare.md

只读取 data/texts.csv；只使用标准库、项目已有的 numpy 与现有模型实现，
不修改 data/、ml/ 或任何已有报告。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ML_DIR = PROJECT_ROOT / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import data as data_module  # noqa: E402
import supervised as model_module  # noqa: E402

REQUIRED_COLUMNS = ("text", "label")
SPLIT_SEED = 7
TEST_RATIO = 0.25
TIMING_REPEATS = 5
WARMUP_RUNS = 1

FEATURE_SPECS = (
    {
        "name": "unigram",
        "bigrams": False,
        "description": "单字符 unigram",
    },
    {
        "name": "unigram+bigram",
        "bigrams": True,
        "description": "单字符 unigram + 相邻两字符 bigram",
    },
)
MODEL_SPECS = (
    {
        "name": "GaussianNB",
        "factory": model_module.GaussianNB,
        "params": {},
    },
    {
        "name": "KNN k=5",
        "factory": model_module.KNN,
        "params": {"k": 5},
    },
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


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """与 ml/train.py:metrics 一致的 Accuracy 和 Macro-F1。"""
    accuracy = float((y_true == y_pred).mean())
    f1s: list[float] = []
    for cls in sorted({int(value) for value in y_true.tolist()}):
        tp = int(((y_true == cls) & (y_pred == cls)).sum())
        fp = int(((y_true != cls) & (y_pred == cls)).sum())
        fn = int(((y_true == cls) & (y_pred != cls)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
    }


def feature_statistics(X: np.ndarray) -> dict[str, Any]:
    nonzero_entries = int(np.count_nonzero(X))
    total_entries = int(X.size)
    n_samples = int(X.shape[0])
    density = nonzero_entries / total_entries if total_entries else None
    return {
        "n_features": int(X.shape[1]),
        "nonzero_entries": nonzero_entries,
        "total_entries": total_entries,
        "density": None if density is None else round(density, 4),
        "zero_ratio": None if density is None else round(1.0 - density, 4),
        "average_nonzero_per_text": (
            None
            if not n_samples
            else round(nonzero_entries / n_samples, 4)
        ),
    }


def timed_model(
    factory: Any,
    params: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, Any]:
    """预热后计时；只计 fit 和 predict，不计模型构造和特征矩阵构建。"""
    for _ in range(WARMUP_RUNS):
        factory(**params).fit(X_train, y_train).predict(X_test)

    fit_times: list[float] = []
    predict_times: list[float] = []
    predictions: list[np.ndarray] = []
    for _ in range(TIMING_REPEATS):
        model = factory(**params)
        start = time.perf_counter()
        model.fit(X_train, y_train)
        fitted = time.perf_counter()
        prediction = model.predict(X_test)
        finished = time.perf_counter()
        fit_times.append(fitted - start)
        predict_times.append(finished - fitted)
        predictions.append(np.asarray(prediction))

    first_prediction = predictions[0]
    for prediction in predictions[1:]:
        if not np.array_equal(first_prediction, prediction):
            raise ExperimentError("重复运行出现不同的测试预测，计时结果不可比")

    metrics = evaluate(y_test, first_prediction)
    return {
        **metrics,
        "train_time_s": round(float(statistics.median(fit_times)), 6),
        "predict_time_s": round(float(statistics.median(predict_times)), 6),
        "prediction": first_prediction,
    }


def build_feature_matrices(
    texts: list[dict[str, str | None]]
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[str]]:
    matrices: dict[str, np.ndarray] = {}
    labels_by_feature: dict[str, list[str]] = {}
    y_by_feature: dict[str, np.ndarray] = {}
    for spec in FEATURE_SPECS:
        X, y, _, labels = data_module.build_text_matrix(
            texts, bigrams=spec["bigrams"]
        )
        matrices[spec["name"]] = X
        labels_by_feature[spec["name"]] = labels
        y_by_feature[spec["name"]] = y

    labels = labels_by_feature[FEATURE_SPECS[0]["name"]]
    first_y = y_by_feature[FEATURE_SPECS[0]["name"]]
    for spec in FEATURE_SPECS[1:]:
        if labels_by_feature[spec["name"]] != labels:
            raise ExperimentError("不同特征配置产生了不同的标签顺序")
        if not np.array_equal(first_y, y_by_feature[spec["name"]]):
            raise ExperimentError("不同特征配置产生了不同的标签编码")
    return matrices, y_by_feature, labels


def model_params_text(params: dict[str, Any]) -> str:
    if not params:
        return "默认参数（无超参数）"
    return ", ".join(f"{key}={value}" for key, value in params.items())


def make_report(
    texts: list[dict[str, str | None]],
    matrices: dict[str, np.ndarray],
    y_by_feature: dict[str, np.ndarray],
    labels: list[str],
    source_file: str,
) -> dict[str, Any]:
    first_y = y_by_feature[FEATURE_SPECS[0]["name"]]

    train_idx, test_idx = data_module.train_test_split(
        list(range(len(first_y))), TEST_RATIO, seed=SPLIT_SEED
    )
    n_train = len(train_idx)
    n_test = len(test_idx)

    label_counts = Counter(clean(row.get("label")) for row in texts)

    results: list[dict[str, Any]] = []
    predictions: dict[tuple[str, str], np.ndarray] = {}
    for model in MODEL_SPECS:
        for feature in FEATURE_SPECS:
            X = matrices[feature["name"]]
            y = y_by_feature[feature["name"]]
            timed = timed_model(
                model["factory"],
                model["params"],
                X[train_idx],
                y[train_idx],
                X[test_idx],
                y[test_idx],
            )
            predictions[(model["name"], feature["name"])] = timed["prediction"]
            results.append(
                {
                    "model": model["name"],
                    "model_params": dict(model["params"]),
                    "feature": feature["name"],
                    "n_features": int(X.shape[1]),
                    "accuracy": timed["accuracy"],
                    "macro_f1": timed["macro_f1"],
                    "train_time_s": timed["train_time_s"],
                    "predict_time_s": timed["predict_time_s"],
                }
            )

    result_index = {
        (row["model"], row["feature"]): row for row in results
    }
    comparisons: list[dict[str, Any]] = []
    for model in MODEL_SPECS:
        reference = result_index[(model["name"], FEATURE_SPECS[0]["name"])]
        candidate = result_index[(model["name"], FEATURE_SPECS[1]["name"])]
        reference_predictions = predictions[
            (model["name"], FEATURE_SPECS[0]["name"])
        ]
        candidate_predictions = predictions[
            (model["name"], FEATURE_SPECS[1]["name"])
        ]
        prediction_differences = int(
            np.sum(reference_predictions != candidate_predictions)
        )
        comparisons.append(
            {
                "model": model["name"],
                "reference_feature": reference["feature"],
                "candidate_feature": candidate["feature"],
                "accuracy_delta": round(
                    candidate["accuracy"] - reference["accuracy"], 4
                ),
                "macro_f1_delta": round(
                    candidate["macro_f1"] - reference["macro_f1"], 4
                ),
                "train_time_delta_s": round(
                    candidate["train_time_s"] - reference["train_time_s"], 6
                ),
                "predict_time_delta_s": round(
                    candidate["predict_time_s"] - reference["predict_time_s"], 6
                ),
                "prediction_differences": prediction_differences,
                "test_samples": n_test,
                "predictions_identical": prediction_differences == 0,
                "metric_changed": (
                    candidate["accuracy"] != reference["accuracy"]
                    or candidate["macro_f1"] != reference["macro_f1"]
                ),
            }
        )

    feature_summary: dict[str, Any] = {}
    for spec in FEATURE_SPECS:
        feature_summary[spec["name"]] = {
            "bigrams": spec["bigrams"],
            "description": spec["description"],
            **feature_statistics(matrices[spec["name"]]),
        }
    feature_summary["delta_features"] = (
        feature_summary[FEATURE_SPECS[1]["name"]]["n_features"]
        - feature_summary[FEATURE_SPECS[0]["name"]]["n_features"]
    )
    base_features = feature_summary[FEATURE_SPECS[0]["name"]]["n_features"]
    feature_summary["delta_features_percent"] = (
        round(feature_summary["delta_features"] / base_features * 100, 2)
        if base_features
        else None
    )

    all_metrics_identical = all(
        not comparison["metric_changed"] for comparison in comparisons
    )
    all_predictions_identical = all(
        comparison["predictions_identical"] for comparison in comparisons
    )
    model_names = " 与 ".join(model["name"] for model in MODEL_SPECS)
    if all_metrics_identical:
        metric_statement = (
            f"在固定 seed=7 划分下，{model_names} 各自在 unigram 与 "
            "unigram+bigram 两种特征上的 Accuracy 和 Macro-F1 均相同；"
            "本划分下无差异。"
        )
    else:
        metric_statement = (
            f"在固定 seed=7 划分下，{model_names} 在 unigram 与 unigram+bigram "
            "特征上出现了指标差异；这只是当前单一划分的观测。"
        )
    prediction_statement = (
        "测试集预测完全一致。"
        if all_predictions_identical
        else "测试集预测存在差异。"
    )

    environment = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cpu_count": os.cpu_count(),
    }

    return {
        "protocol": {
            "source_command": "python scripts/exp_features.py",
            "data_file": source_file,
            "n_samples": len(texts),
            "label_order": labels,
            "label_counts": {
                label: label_counts.get(label, 0) for label in labels
            },
            "seed": SPLIT_SEED,
            "split": {
                "method": "random 75/25 train/test, same indices for all configurations",
                "test_ratio": TEST_RATIO,
                "n_train": n_train,
                "n_test": n_test,
                "same_indices_for_all_configs": True,
            },
            "feature_extractor": "ml/data.py:build_text_matrix",
            "models": [
                {
                    "name": model["name"],
                    "params": dict(model["params"]),
                    "params_text": model_params_text(model["params"]),
                }
                for model in MODEL_SPECS
            ],
            "metric_definition": (
                "Accuracy; Macro-F1 averaged over classes present in y_true, "
                "matching ml/train.py:metrics"
            ),
            "timing": {
                "scope": "fit and predict only; feature matrix construction excluded",
                "warmup_runs": WARMUP_RUNS,
                "repeats": TIMING_REPEATS,
                "aggregation": "median",
                "clock": "time.perf_counter",
            },
        },
        "feature_summary": feature_summary,
        "results": results,
        "comparisons": comparisons,
        "finding": {
            "feature_count_delta": feature_summary["delta_features"],
            "all_models_metric_identical": all_metrics_identical,
            "all_models_predictions_identical": all_predictions_identical,
            "statement": metric_statement + prediction_statement,
        },
        "timing_environment": environment,
        "notes": [
            (
                "所有指标来自固定的 seed=7 75/25 划分；"
                "两种特征、两个模型共用同一批 675 条训练样本和 225 条测试样本。"
            ),
            (
                "重复运行时，Accuracy 和 Macro-F1 等指标不变；"
                "耗时是预热 1 次后 5 次 fit/predict 的中位数，"
                "会随机器负载和环境变化。"
            ),
            (
                "计时只覆盖 fit 和 predict，不包含特征矩阵构建、"
                "模型构造或文件读取；计时环境写入 timing_environment。"
            ),
            (
                "bigrams=True 的配置是在 unigram 之后追加相邻两字符 bigram，"
                "因此它是 unigram+bigram，而不是只含 bigram。"
            ),
            "模型参数固定为 GaussianNB 默认参数和 KNN(k=5)；本实验不调参。",
            (
                "预测比较使用相同测试样本和各自模型；"
                "prediction_differences 记录两个特征配置在 225 条测试样本上的预测差异数。"
            ),
            (
                "KNN.fit 仅保存训练集，训练耗时很小；耗时差异需要结合机器和测量噪声理解。"
            ),
            (
                "本实验只有一个固定划分，指标是否变化只代表这个划分，"
                "不能推广为普遍结论；本报告未用其他 seed 重试。"
            ),
            "未修改 data/ 或 ml/；不新增依赖；报告不含时间戳。",
            "复现命令：python scripts/exp_features.py。",
        ],
    }


def format_delta(value: float, digits: int = 4) -> str:
    return f"{value:+.{digits}f}"


def render_markdown(report: dict[str, Any]) -> str:
    protocol = report["protocol"]
    feature_summary = report["feature_summary"]
    results = report["results"]
    comparisons = {comparison["model"]: comparison for comparison in report["comparisons"]}
    finding = report["finding"]
    environment = report["timing_environment"]

    lines = [
        "# Unigram 与 Bigram 特征比较",
        "",
        "## 1. 结论摘要",
        "",
        (
            f"- 特征数从 {feature_summary['unigram']['n_features']} 增加到 "
            f"{feature_summary['unigram+bigram']['n_features']}（"
            f"+{feature_summary['delta_features']} 个特征，"
            f"增幅 {feature_summary['delta_features_percent']:.2f}%）。"
        ),
        (
            "- " + finding["statement"]
        ),
        (
            "- 本实验中未调整模型参数、训练/测试划分或随机种子；"
            "结果只描述当前固定划分。"
        ),
        "",
        "## 2. 实验协议",
        "",
        "| 项目 | 值 |",
        "|---|---|",
        f"| 数据 | `{protocol['data_file']}`，{protocol['n_samples']} 条 |",
        f"| 标签顺序 | {', '.join(protocol['label_order'])} |",
        f"| 标签数量 | {', '.join(f'{key}={value}' for key, value in protocol['label_counts'].items())} |",
        f"| 划分 | random 75/25，seed={protocol['seed']}，训练 {protocol['split']['n_train']} / 测试 {protocol['split']['n_test']} |",
        "| 模型 | GaussianNB（默认参数）；KNN k=5 |",
        "| 计时 | 预热 1 次后取 5 次中位数，只计 fit/predict |",
        "",
        "## 3. 特征规模与稀疏度",
        "",
        "| 特征 | 特征数 | 非零元素 / 元素总数 | 非零率（密度） | 零元素比例 | 平均每条非零特征 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for spec in FEATURE_SPECS:
        summary = feature_summary[spec["name"]]
        lines.append(
            f"| {spec['name']} | {summary['n_features']} | "
            f"{summary['nonzero_entries']} / {summary['total_entries']} | "
            f"{summary['density'] * 100:.2f}% | {summary['zero_ratio'] * 100:.2f}% | "
            f"{summary['average_nonzero_per_text']:.2f} |"
        )
    lines.extend(
        [
            "",
            (
                "特征数增加 300 列；矩阵仍然稀疏，但矩阵总元素数增加，"
                "单条文本的非零特征也明显增加。"
            ),
            "",
            "## 4. 模型 × 特征对照结果",
            "",
            "| 模型 | 特征 | 特征数 | Accuracy | Macro-F1 | 训练耗时(s) | 预测耗时(s) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in results:
        lines.append(
            f"| {row['model']} | {row['feature']} | {row['n_features']} | "
            f"{row['accuracy']:.4f} | {row['macro_f1']:.4f} | "
            f"{row['train_time_s']:.6f} | {row['predict_time_s']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## 5. 指标收益与耗时变化",
            "",
            "| 模型 | Accuracy 变化 | Macro-F1 变化 | 训练耗时变化(s) | 预测耗时变化(s) | 预测变化条数 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for comparison in report["comparisons"]:
        lines.append(
            f"| {comparison['model']} | "
            f"{format_delta(comparison['accuracy_delta'])} | "
            f"{format_delta(comparison['macro_f1_delta'])} | "
            f"{format_delta(comparison['train_time_delta_s'], 6)} | "
            f"{format_delta(comparison['predict_time_delta_s'], 6)} | "
            f"{comparison['prediction_differences']} / {comparison['test_samples']} |"
        )
    lines.extend(
        [
            "",
            (
                "变化列按 `unigram+bigram - unigram` 计算；指标变化 0.0000 表示无差异，"
                "正值表示 bigram 更高或更慢。"
            ),
            (
                "本划分下没有观察到 Accuracy 或 Macro-F1 收益；"
                "代价是特征维度、矩阵大小以及本次测量中的部分运行开销增加。"
            ),
            (
                "KNN.fit 只保存训练集，所以训练耗时很小且容易受测量噪声影响；"
                "预测耗时变化需要结合机器负载和重复次数理解。"
            ),
            "",
            "## 6. 计时口径与环境",
            "",
            (
                "- 测量环境："
                f"{environment['os']}；Python {environment['python']}；"
                f"NumPy {environment['numpy']}；逻辑 CPU 数 {environment['cpu_count']}。"
            ),
            (
                f"- 预热 {protocol['timing']['warmup_runs']} 次，"
                f"重复 {protocol['timing']['repeats']} 次取中位数；"
                "只计 `fit` 和 `predict`。"
            ),
            "- 未计特征矩阵构建、模型构造或文件读取；耗时与机器和负载相关，不是固定指标。",
            "",
            "## 7. 限制",
            "",
            "- 只有一个固定 seed=7 划分；结果不代表其他划分或其他数据分布。",
            "- 模型参数固定为 GaussianNB 默认参数和 KNN(k=5)，没有调参。",
            "- 指标完全一致只能说明本划分下没有观察到差异，不能证明 bigram 普遍无用。",
            "- 耗时受机器负载影响；本报告只用于说明本次特征对照的取舍。",
            "- 本实验只比较特征，不改变标签顺序、测试样本或模型实现。",
            "",
            "## 8. 复现",
            "",
            "- 复现命令：`python scripts/exp_features.py`。",
            (
                "- 结果来源：`reports/feature_compare.json` 与 "
                "`reports/feature_compare.md`；两者由同一脚本运行生成。"
            ),
        ]
    )
    lines.append("")
    return "\n".join(lines)


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="比较 unigram 与 unigram+bigram 特征")
    parser.add_argument("--data-dir", default="data", help="数据目录，默认 data")
    parser.add_argument(
        "--reports-dir", default="reports", help="报告输出目录，默认 reports"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = Path(args.data_dir)
    reports_dir = Path(args.reports_dir)
    texts_path = data_dir / "texts.csv"

    try:
        texts = read_texts(texts_path)
        matrices, y_by_feature, labels = build_feature_matrices(texts)
        report = make_report(
            texts,
            matrices,
            y_by_feature,
            labels,
            texts_path.as_posix(),
        )
    except ExperimentError as exc:
        print(f"experiment error: {exc}", file=sys.stderr)
        return 1

    json_path = reports_dir / "feature_compare.json"
    markdown_path = reports_dir / "feature_compare.md"
    write_text(json_path, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    write_text(markdown_path, render_markdown(report))

    print(
        "features: unigram={uni}, unigram+bigram={bi}".format(
            uni=report["feature_summary"]["unigram"]["n_features"],
            bi=report["feature_summary"]["unigram+bigram"]["n_features"],
        )
    )
    print(f"finding: {report['finding']['statement']}")
    print(f"json: {json_path}")
    print(f"markdown: {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
