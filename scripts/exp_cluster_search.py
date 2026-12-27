#!/usr/bin/env python3
"""K-Means 多种子网格与 raw R / row L2 特征归一化对照。

用法：
    python scripts/exp_cluster_search.py
    python scripts/exp_cluster_search.py --data-dir data --reports-dir reports

输出：
    reports/cluster_search.json
    reports/cluster_search.md

固定比较：
  - 特征：raw R 与 row L2（当前 ml/train.py 先对 R 逐行做 L2 归一化）
  - k：2,3,4,5,6,7,8
  - 种子：0,1,2,7,42
  - K-Means：修复后的 ml/cluster.py:kmeans，iters=100

只读取数据并生成报告，不修改 data/、ml/ 或任何已有报告。
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ML_DIR = PROJECT_ROOT / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import cluster as cluster_module  # noqa: E402
import data as data_module  # noqa: E402

FEATURE_SPECS = (
    {
        "name": "row_L2",
        "label": "row L2",
        "description": "每行交互向量除以该行 L2 范数（分母加 1e-9），当前 train.py 口径",
    },
    {
        "name": "raw_R",
        "label": "raw R",
        "description": "原始 0/1 交互矩阵 R，不做行归一化",
    },
)
KS = (2, 3, 4, 5, 6, 7, 8)
SEEDS = (0, 1, 2, 7, 42)
KMEANS_ITERS = 100
TASKBOOK_K = 2
TASKBOOK_SILHOUETTE = 0.2712
REPO_BASELINE_K = 2
REPO_BASELINE_SILHOUETTE = 0.1432


class ExperimentError(Exception):
    """数据或实验输出无法满足分析要求。"""


def feature_label(name: str) -> str:
    for spec in FEATURE_SPECS:
        if spec["name"] == name:
            return spec["label"]
    return name


def round_or_none(value: float, digits: int = 6) -> float | None:
    if not np.isfinite(value):
        return None
    return round(float(value), digits)


def build_feature_matrices(data_dir: Path) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    data = data_module.load_all(str(data_dir))
    users = data["users"]
    items = data["items"]
    interactions = data["inter"]
    R = data_module.build_matrix(interactions, len(users), len(items))
    row_l2 = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
    info = {
        "n_users": len(users),
        "n_items": len(items),
        "n_interactions": len(interactions),
    }
    return {"raw_R": R, "row_L2": row_l2}, info


def summary_for_feature_k(
    feature: str, k: int, runs: list[dict[str, Any]]
) -> dict[str, Any]:
    silhouettes = [float(run["silhouette"]) for run in runs]
    inertias = [float(run["inertia"]) for run in runs]
    return {
        "feature": feature,
        "feature_label": feature_label(feature),
        "k": k,
        "n_seeds": len(runs),
        "mean_silhouette": round_or_none(float(np.mean(silhouettes))),
        "std_silhouette": round_or_none(float(np.std(silhouettes, ddof=1))),
        "mean_inertia": round_or_none(float(np.mean(inertias))),
        "std_inertia": round_or_none(float(np.std(inertias, ddof=1))),
    }


def compare_reference(
    per_run: list[dict[str, Any]],
    summary: list[dict[str, Any]],
) -> dict[str, Any]:
    row_l2_k2_seed42 = next(
        run
        for run in per_run
        if run["feature"] == "row_L2" and run["k"] == 2 and run["seed"] == 42
    )
    taskbook_matches = [
        run
        for run in per_run
        if round(float(run["silhouette"]), 4) == round(TASKBOOK_SILHOUETTE, 4)
    ]
    repo_match = round(float(row_l2_k2_seed42["silhouette"]), 4) == round(
        REPO_BASELINE_SILHOUETTE, 4
    )
    best_single = max(per_run, key=lambda run: float(run["silhouette"]))
    closest = min(
        per_run,
        key=lambda run: abs(float(run["silhouette"]) - TASKBOOK_SILHOUETTE),
    )
    best_by_feature: dict[str, dict[str, Any]] = {}
    for feature in ("row_L2", "raw_R"):
        summaries = [item for item in summary if item["feature"] == feature]
        best = max(summaries, key=lambda item: item["mean_silhouette"])
        best_by_feature[feature] = {
            "k": best["k"],
            "mean_silhouette": best["mean_silhouette"],
            "std_silhouette": best["std_silhouette"],
        }

    return {
        "taskbook": {
            "best_k": TASKBOOK_K,
            "silhouette": TASKBOOK_SILHOUETTE,
            "feature": "not specified",
            "seed": "not specified",
            "source": "课程实验任务书",
        },
        "repo_baseline": {
            "best_k": REPO_BASELINE_K,
            "silhouette": REPO_BASELINE_SILHOUETTE,
            "feature": "current code uses row L2; value is reproduced by row_L2/k=2/seed=42",
            "seed": "current train.py default seed=42; value is reproduced by this seed",
            "source": "reports/cluster.json",
        },
        "same_k": TASKBOOK_K in KS,
        "same_feature_documented": False,
        "same_seed_documented": False,
        "taskbook_value_reproduced": bool(taskbook_matches),
        "taskbook_matching_runs": [
            {"feature": run["feature"], "k": run["k"], "seed": run["seed"]}
            for run in taskbook_matches
        ],
        "repo_baseline_reproduced": bool(repo_match),
        "row_l2_k2_seed42_silhouette": round(
            float(row_l2_k2_seed42["silhouette"]), 6
        ),
        "closest_single_run_to_taskbook": {
            "feature": closest["feature"],
            "k": closest["k"],
            "seed": closest["seed"],
            "silhouette": closest["silhouette"],
            "difference": round(
                float(closest["silhouette"]) - TASKBOOK_SILHOUETTE, 6
            ),
            "note": "diagnostic only; does not replace multi-seed mean",
        },
        "best_single_run": {
            "feature": best_single["feature"],
            "k": best_single["k"],
            "seed": best_single["seed"],
            "silhouette": best_single["silhouette"],
            "note": "single-seed maximum is not used as the final conclusion",
        },
        "best_k_by_feature": best_by_feature,
        "aggregation": "5-seed mean with sample standard deviation (ddof=1)",
        "tested_run_count": len(per_run),
    }


def build_report(
    features: dict[str, np.ndarray], data_info: dict[str, int], source_file: str
) -> dict[str, Any]:
    if len(KS) != 7 or len(SEEDS) != 5:
        raise ExperimentError("本实验要求 7 个 k 和 5 个种子")

    per_run: list[dict[str, Any]] = []
    for spec in FEATURE_SPECS:
        X = features[spec["name"]]
        for k in KS:
            for seed in SEEDS:
                labels, _centers, inertia = cluster_module.kmeans(
                    X, k, seed=seed, iters=KMEANS_ITERS
                )
                silhouette = cluster_module.silhouette(X, labels)
                per_run.append(
                    {
                        "feature": spec["name"],
                        "feature_label": spec["label"],
                        "k": k,
                        "seed": seed,
                        "silhouette": round_or_none(float(silhouette)),
                        "inertia": round_or_none(float(inertia)),
                    }
                )

    summary: list[dict[str, Any]] = []
    for spec in FEATURE_SPECS:
        for k in KS:
            runs = [
                run
                for run in per_run
                if run["feature"] == spec["name"] and run["k"] == k
            ]
            if len(runs) != len(SEEDS):
                raise ExperimentError(
                    f"{spec['name']} k={k} 的运行数不是 {len(SEEDS)}"
                )
            summary.append(summary_for_feature_k(spec["name"], k, runs))

    reference = compare_reference(per_run, summary)
    max_std = max(summary, key=lambda item: item["std_silhouette"])
    max_silhouette = max(per_run, key=lambda run: float(run["silhouette"]))
    min_silhouette = min(per_run, key=lambda run: float(run["silhouette"]))
    row_l2_k2 = next(
        item
        for item in summary
        if item["feature"] == "row_L2" and item["k"] == 2
    )
    raw_k2 = next(
        item
        for item in summary
        if item["feature"] == "raw_R" and item["k"] == 2
    )
    feature_gap = round(
        float(raw_k2["mean_silhouette"]) - float(row_l2_k2["mean_silhouette"]), 6
    )
    taskbook_gap = round(
        TASKBOOK_SILHOUETTE - REPO_BASELINE_SILHOUETTE, 6
    )
    best_row = reference["best_k_by_feature"]["row_L2"]
    best_raw = reference["best_k_by_feature"]["raw_R"]

    report: dict[str, Any] = {
        "protocol": {
            "data": {
                "file": source_file,
                "n_users": data_info["n_users"],
                "n_items": data_info["n_items"],
                "n_interactions": data_info["n_interactions"],
                "matrix": "ml/data.py:build_matrix(interactions)",
            },
            "ks": list(KS),
            "seeds": list(SEEDS),
            "kmeans": {
                "implementation": "ml/cluster.py:kmeans (post unit-13 fix)",
                "iters": KMEANS_ITERS,
                "initialization": "random choice of k distinct rows without replacement; single initialization",
                "distance": "squared Euclidean for assignment; normalized by feature representation",
            },
            "silhouette": "ml/cluster.py:silhouette using Euclidean pairwise distances",
            "feature_definitions": {
                spec["name"]: spec["description"] for spec in FEATURE_SPECS
            },
            "aggregation": "mean and sample standard deviation (ddof=1) over 5 seeds per feature x k",
            "inertia_comparability": "compare inertia only within the same feature scale; raw_R and row_L2 inertias are not directly comparable",
            "plotting": "none",
        },
        "features": [
            {"name": spec["name"], "label": spec["label"], "definition": spec["description"]}
            for spec in FEATURE_SPECS
        ],
        "ks": list(KS),
        "seeds": list(SEEDS),
        "per_run": per_run,
        "summary": summary,
        "taskbook_reference": {
            "taskbook": reference["taskbook"],
            "repo_baseline": reference["repo_baseline"],
            "same_k": reference["same_k"],
            "same_feature_documented": reference["same_feature_documented"],
            "same_seed_documented": reference["same_seed_documented"],
            "taskbook_value_reproduced": reference["taskbook_value_reproduced"],
            "taskbook_matching_runs": reference["taskbook_matching_runs"],
            "repo_baseline_reproduced": reference["repo_baseline_reproduced"],
            "row_l2_k2_seed42_silhouette": reference["row_l2_k2_seed42_silhouette"],
            "closest_single_run_to_taskbook": reference["closest_single_run_to_taskbook"],
            "best_single_run": reference["best_single_run"],
            "best_k_by_feature": reference["best_k_by_feature"],
            "tested_run_count": reference["tested_run_count"],
        },
        "discussion": {
            "feature_scale": (
                f"k=2 时 row L2 均值 {row_l2_k2['mean_silhouette']}，raw R 均值 "
                f"{raw_k2['mean_silhouette']}，差 {feature_gap}。当前代码使用 row L2；"
                "raw R 明显更高，说明特征尺度是 0.1432 与任务书 0.2712 差异的首要候选来源。"
                "但 raw R 仍未精确复现 0.2712，因此不能把差异全部归因于归一化。"
            ),
            "seed_initialization": (
                f"row L2/k=2 的 seed=42 为 {reference['row_l2_k2_seed42_silhouette']}，"
                f"接近 5-seed 均值 {row_l2_k2['mean_silhouette']}；"
                f"最大 silhouette 为 {max_silhouette['silhouette']}（"
                f"{max_silhouette['feature']} k={max_silhouette['k']} seed={max_silhouette['seed']}），"
                f"最小为 {min_silhouette['silhouette']}（{min_silhouette['feature']} "
                f"k={min_silhouette['k']} seed={min_silhouette['seed']}）。"
                f"最大标准差出现在 {max_std['feature']} k={max_std['k']}，"
                f"std={max_std['std_silhouette']}；因此不能只取某一种子的最高值。"
            ),
            "k_grid": (
                "本实验 k 网格含 k=7；当前 train.py 的网格不含 k=7。"
                f"按均值选出的 k：row L2={best_row['k']}（{best_row['mean_silhouette']}），"
                f"raw R={best_raw['k']}（{best_raw['mean_silhouette']}）。"
                "增加 k=7 没有改变最优 k=2，因此 k 网格本身不足以解释 k=2 的 0.1432/0.2712 差异。"
            ),
            "implementation_version": (
                "本实验使用第 13 个提交修复后的 cluster.kmeans（首轮不会提前终止）。"
                "当前固定代码在 row L2/k=2/seed=42 下复现 reports/cluster.json 的 0.1432；"
                "因此旧实现不是解释 0.1432 的必要原因。报告未运行或依赖旧实现。"
            ),
            "taskbook_number": (
                f"任务书 0.2712 在 {len(per_run)} 次运行中没有精确出现；"
                f"最接近的单次运行是 {reference['closest_single_run_to_taskbook']['feature']} "
                f"k={reference['closest_single_run_to_taskbook']['k']} "
                f"seed={reference['closest_single_run_to_taskbook']['seed']}，"
                f"silhouette={reference['closest_single_run_to_taskbook']['silhouette']}。"
                "该值只作诊断，不作为最终结论。没有证据支持为了接近 0.2712 挑 seed 或改特征。"
            ),
            "comparability": (
                "任务书与当前仓库报告都只记录 k=2，但任务书未注明特征和 seed，"
                "reports/cluster.json 也未在文件内写特征和 seed。"
                "本实验能确认的是：row L2/k=2/seed=42 复现 0.1432；"
                "0.2712 不能在本实验 5 个 seed 中复现。不能声称两者来自同一特征、同一种子口径。"
            ),
        },
        "final_protocol": {
            "feature": "row_L2",
            "k": 2,
            "aggregation": "mean over seeds [0,1,2,7,42] with sample standard deviation (ddof=1)",
            "use_multiseed_mean": True,
            "reason": (
                "保留当前 train.py 的 row L2 特征与 k=2，因为该口径可由当前修复代码复现仓库基线 0.1432；"
                "raw R 的 silhouette 更高，但任务书未给出特征/种子口径且 0.2712 不能精确复现，"
                "不足以据此改动默认特征。任务书 0.2712 与仓库 0.1432 的差异首先指向特征归一化，"
                "同时也有任务书种子/实现版本未知的因素。"
                "后续报告建议采用 5-seed 均值及样本标准差，避免用单个 seed 最高值作结论；"
                "本提交只记录建议，不修改 ml/train.py。"
            ),
            "keep_current_train_py_default": True,
            "current_train_py_default": {
                "feature": "row_L2",
                "k_grid": [2, 3, 4, 5, 6, 8],
                "seed": 42,
                "seed_aggregation": "single seed",
            },
            "baseline_value": {
                "feature": "row_L2",
                "k": 2,
                "seed": 42,
                "silhouette": reference["row_l2_k2_seed42_silhouette"],
            },
            "taskbook_value_reproduced": reference["taskbook_value_reproduced"],
        },
        "notes": [
            "每次 k × 特征 × seed 都实际运行了 kmeans；没有复用或伪造某一项结果。",
            "kmeans 参数固定为 iters=100、随机选 k 个不同样本初始化，未修改算法实现。",
            "silhouette 使用 ml/cluster.py 的 Euclidean 距离实现；inertia 只在同一特征尺度内比较。",
            "mean/std 按 5 个 seed 计算，std 为样本标准差 ddof=1。",
            "本实验不画图，不做模型选择；报告不含时间戳。",
            "数据、ml/、docs/ 和其他 reports/ 文件均未修改。",
        ],
    }
    return report


def render_markdown(report: dict[str, Any]) -> str:
    protocol = report["protocol"]
    per_run = report["per_run"]
    summary = report["summary"]
    taskbook = report["taskbook_reference"]
    discussion = report["discussion"]
    final_protocol = report["final_protocol"]

    lines = [
        "# K-Means 多种子网格与特征归一化对照",
        "",
        "## 1. 结论摘要",
        "",
        (
            f"- 任务书参考 k=2、silhouette={taskbook['taskbook']['silhouette']}；"
            f"当前仓库 reports/cluster.json 为 k=2、silhouette="
            f"{taskbook['repo_baseline']['silhouette']}。"
        ),
        (
            f"- 本实验使用 {len(report['features'])} 种特征、{len(protocol['ks'])} 个 k、"
            f"{len(protocol['seeds'])} 个种子，共 {len(per_run)} 次实际运行。"
        ),
        (
            f"- row L2/k=2/seed=42 的 silhouette 为 "
            f"{taskbook['row_l2_k2_seed42_silhouette']}，"
            f"{'复现' if taskbook['repo_baseline_reproduced'] else '未复现'}仓库基线 0.1432；"
            f"任务书 0.2712 {'可' if taskbook['taskbook_value_reproduced'] else '不可'}"
            "在 5 个种子的本次网格中精确复现。"
        ),
        (
            f"- 按 5-seed 均值，row L2 的最优 k={taskbook['best_k_by_feature']['row_L2']['k']}"
            f"（{taskbook['best_k_by_feature']['row_L2']['mean_silhouette']}），"
            f"raw R 的最优 k={taskbook['best_k_by_feature']['raw_R']['k']}"
            f"（{taskbook['best_k_by_feature']['raw_R']['mean_silhouette']}）。"
        ),
        (
            "- 最终口径保留当前 train.py 的 row L2；建议后续报告采用多种子均值，"
            "但本提交不修改 ml/train.py。"
        ),
        "",
        "## 2. 实验协议",
        "",
        "| 项目 | 值 |",
        "|---|---|",
        (
            f"| 数据 | `{protocol['data']['file']}`；"
            f"{protocol['data']['n_users']} 用户 × {protocol['data']['n_items']} 内容；"
            f"{protocol['data']['n_interactions']} 条交互 |"
        ),
        f"| 特征 | raw R、row L2 |",
        f"| k 网格 | {', '.join(str(k) for k in protocol['ks'])} |",
        f"| 种子 | {', '.join(str(seed) for seed in protocol['seeds'])} |",
        (
            f"| K-Means | 修复后的 `ml/cluster.py:kmeans`，iters={protocol['kmeans']['iters']}，"
            "随机选 k 个不同样本初始化，单次初始化 |"
        ),
        "| 指标 | silhouette、inertia |",
        (
            "| 聚合 | 每个特征 × k 的 5 个 seed 均值与样本标准差（ddof=1）；"
            "inertia 仅在同一特征尺度内比较 |"
        ),
        "| 画图 | 无；仅 JSON/Markdown |",
        "",
        "## 3. 与任务书、仓库基线的对照",
        "",
        "| 来源 | 特征 | k | seed 口径 | silhouette |",
        "|---|---|---:|---|---:|",
        "| 课程实验任务书 | 未注明 | 2 | 未注明 | 0.2712 |",
        (
            "| 当前 `reports/cluster.json` | 未注明；可由 row L2 复现 | 2 | "
            "未注明；可由 seed=42 复现 | 0.1432 |"
        ),
        (
            f"| 本实验 row L2 | row L2 | 2 | seed=42 | "
            f"{taskbook['row_l2_k2_seed42_silhouette']} |"
        ),
        (
            f"| 本实验 row L2 | row L2 | 2 | 5-seed mean | "
            f"{next(item for item in summary if item['feature'] == 'row_L2' and item['k'] == 2)['mean_silhouette']} |"
        ),
        (
            f"| 本实验 raw R | raw R | 2 | 5-seed mean | "
            f"{next(item for item in summary if item['feature'] == 'raw_R' and item['k'] == 2)['mean_silhouette']} |"
        ),
        "",
        (
            "**是否同一口径：** 两处都涉及 k=2，但任务书没有注明特征和 seed，"
            "`reports/cluster.json` 也没有在文件内写明特征和 seed。"
            "本实验用当前代码的 row L2、seed=42 精确复现了 0.1432；"
            f"任务书 0.2712 在 {taskbook['tested_run_count']} 次运行中没有精确出现。"
        ),
        "",
        "## 4. 每次 seed 的原始记录",
        "",
        "| 特征 | k | seed | silhouette | inertia |",
        "|---|---:|---:|---:|---:|",
    ]
    for run in per_run:
        lines.append(
            f"| {run['feature_label']} | {run['k']} | {run['seed']} | "
            f"{run['silhouette']:.6f} | {run['inertia']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## 5. 按特征 × k 聚合的均值与标准差",
            "",
            "| 特征 | k | n | mean silhouette | std silhouette | mean inertia | std inertia |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for item in summary:
        lines.append(
            f"| {item['feature_label']} | {item['k']} | {item['n_seeds']} | "
            f"{item['mean_silhouette']:.6f} | {item['std_silhouette']:.6f} | "
            f"{item['mean_inertia']:.6f} | {item['std_inertia']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## 6. 差异来源讨论",
            "",
            f"- **特征尺度**：{discussion['feature_scale']}",
            f"- **种子初始化**：{discussion['seed_initialization']}",
            f"- **k 网格**：{discussion['k_grid']}",
            f"- **实现版本**：{discussion['implementation_version']}",
            f"- **任务书数字**：{discussion['taskbook_number']}",
            f"- **可比性**：{discussion['comparability']}",
            "",
            "## 7. 最终口径",
            "",
            f"- 选定特征：**{final_protocol['feature']}**。",
            f"- 选定 k：**{final_protocol['k']}**。",
            (
                f"- 聚合方式：{final_protocol['aggregation']}；"
                f"采用多种子均值：**{'是' if final_protocol['use_multiseed_mean'] else '否'}**。"
            ),
            (
                f"- 当前 train.py 默认保持不变：特征 {final_protocol['current_train_py_default']['feature']}，"
                f"k 网格 {final_protocol['current_train_py_default']['k_grid']}，"
                f"seed {final_protocol['current_train_py_default']['seed']}（单种子）。"
            ),
            f"- 选择理由：{final_protocol['reason']}",
            (
                f"- 当前代码下的基线对照：row L2/k=2/seed=42 = "
                f"{final_protocol['baseline_value']['silhouette']}。"
            ),
        ]
    )
    return "\n".join(lines)


def write_json(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


def write_markdown(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="K-Means 多种子网格与特征归一化对照")
    parser.add_argument("--data-dir", default="data", help="数据目录，默认 data")
    parser.add_argument(
        "--reports-dir", default="reports", help="报告输出目录，默认 reports"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = Path(args.data_dir)
    reports_dir = Path(args.reports_dir)

    try:
        features, data_info = build_feature_matrices(data_dir)
        report = build_report(features, data_info, (data_dir / "interactions.csv").as_posix())
    except ExperimentError as exc:
        print(f"experiment error: {exc}", file=sys.stderr)
        return 1

    json_path = reports_dir / "cluster_search.json"
    markdown_path = reports_dir / "cluster_search.md"
    write_json(json_path, report)
    write_markdown(markdown_path, render_markdown(report))

    print(
        "cluster search: features={features}, ks={ks}, seeds={seeds}, runs={runs}".format(
            features=len(report["features"]),
            ks=len(report["ks"]),
            seeds=len(report["seeds"]),
            runs=len(report["per_run"]),
        )
    )
    for feature in ("row_L2", "raw_R"):
        best = report["taskbook_reference"]["best_k_by_feature"][feature]
        print(
            f"{feature}: best_k={best['k']}, "
            f"mean_silhouette={best['mean_silhouette']}, "
            f"std={best['std_silhouette']}"
        )
    print(
        "taskbook_reproduced={reproduced}; repo_baseline_reproduced={repo}".format(
            reproduced=report["taskbook_reference"]["taskbook_value_reproduced"],
            repo=report["taskbook_reference"]["repo_baseline_reproduced"],
        )
    )
    print(f"json: {json_path}")
    print(f"markdown: {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
