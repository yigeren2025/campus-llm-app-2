#!/usr/bin/env python3
"""同一协议下比较 SocialMF 的 normalize_social=False/True。

用法：
    python scripts/exp_socialmf_norm.py
    python scripts/exp_socialmf_norm.py --data-dir data --reports-dir reports

输出：
    reports/socialmf_normalize.json
    reports/socialmf_normalize.md

固定协议与 reports/recommend.json 一致：按用户 8:2 留出（seed=42），
使用同一 Rtr/Rte 和 W；两组只切换 normalize_social。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ML_DIR = PROJECT_ROOT / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import data as data_module  # noqa: E402
import recommend as recommend_module  # noqa: E402

SEED = 42
TEST_RATIO = 0.2
COLD_MIN_INTER = 3
MODEL_PARAMS = {
    "k": 16,
    "epochs": 40,
    "lr": 0.01,
    "lam": 0.05,
    "alpha": 0.6,
    "seed": SEED,
    "social_factor": 2.0,
}
METRIC_NAMES = ("p@10", "r@10", "cold_p@10", "cold_users")


class ExperimentError(Exception):
    """输入或基线不满足本单元要求。"""


def leave_out(R: np.ndarray, ratio: float = TEST_RATIO, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """与 ml/train.py:_leave_out 一致的按用户 8:2 留出。"""
    rng = np.random.default_rng(seed)
    Rtr = np.zeros_like(R)
    Rte = np.zeros_like(R)
    for i in range(R.shape[0]):
        idx = np.where(R[i] > 0)[0]
        if len(idx) < 2:
            Rtr[i, idx] = R[i, idx]
            continue
        rng.shuffle(idx)
        cut = max(1, int(len(idx) * ratio))
        Rte[i, idx[:cut]] = 1.0
        Rtr[i, idx[cut:]] = 1.0
    return Rtr, Rte


def build_social_matrix(social_rows: list[dict[str, str]], n_users: int) -> np.ndarray:
    W = np.zeros((n_users, n_users), dtype=np.float32)
    for a, b, weight in data_module.social_edges(social_rows, n_users):
        W[a, b] = W[b, a] = weight
    return W


def metrics_for(Rtr: np.ndarray, Rte: np.ndarray, S: np.ndarray) -> dict[str, Any]:
    p10 = recommend_module.precision_at_k(Rtr, Rte, S, 10)
    r10 = recommend_module.recall_at_k(Rtr, Rte, S, 10)
    cold_p10, cold_users = recommend_module.cold_start_users(Rtr, Rte, S, 10, COLD_MIN_INTER)
    return {
        "p@10": round(float(p10), 4),
        "r@10": round(float(r10), 4),
        "cold_p@10": round(float(cold_p10), 4),
        "cold_users": int(cold_users),
    }


def read_baseline_socialmf() -> dict[str, Any]:
    path = PROJECT_ROOT / "reports" / "recommend.json"
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        socialmf = report["socialmf"]
    except (OSError, ValueError, KeyError) as exc:
        raise ExperimentError(f"无法读取基线 reports/recommend.json: {exc}") from exc
    return {
        "source": "reports/recommend.json",
        "socialmf": {
            "p@10": socialmf["p@10"],
            "r@10": socialmf["r@10"],
            "cold_p@10": socialmf["cold_p@10"],
            "cold_users": socialmf["cold_users"],
        },
    }


def diff_metrics(false_metrics: dict[str, Any], true_metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "p@10": round(float(true_metrics["p@10"]) - float(false_metrics["p@10"]), 4),
        "r@10": round(float(true_metrics["r@10"]) - float(false_metrics["r@10"]), 4),
        "cold_p@10": round(
            float(true_metrics["cold_p@10"]) - float(false_metrics["cold_p@10"]), 4
        ),
        "cold_users": int(true_metrics["cold_users"]) - int(false_metrics["cold_users"]),
    }


def build_report(data_dir: Path) -> dict[str, Any]:
    data = data_module.load_all(str(data_dir))
    n_users, n_items = len(data["users"]), len(data["items"])
    R = data_module.build_matrix(data["inter"], n_users, n_items)
    Rtr, Rte = leave_out(R)
    W = build_social_matrix(data["social"], n_users)
    baseline = read_baseline_socialmf()

    results: dict[str, dict[str, Any]] = {}
    for flag in (False, True):
        model = recommend_module.SocialMF(
            **MODEL_PARAMS,
            normalize_social=flag,
        ).fit(Rtr, W)
        results[str(flag).lower()] = metrics_for(Rtr, Rte, model.score(Rtr))

    false_metrics = results["false"]
    true_metrics = results["true"]
    baseline_matches = all(
        false_metrics[name] == baseline["socialmf"][name] for name in METRIC_NAMES
    )

    delta = diff_metrics(false_metrics, true_metrics)
    true_cold_delta = delta["cold_p@10"]

    if all(delta[name] == 0 for name in ("p@10", "r@10", "cold_p@10")):
        comparison = "本固定划分和固定参数下，False 与 True 的推荐指标没有观察到差异。"
    else:
        comparison = (
            "本固定划分和固定参数下，True 组相对 False 组："
            f"P@10 {delta['p@10']:+.4f}，R@10 {delta['r@10']:+.4f}，"
            f"冷启动 P@10 {delta['cold_p@10']:+.4f}。"
        )
    if true_cold_delta < 0:
        cold_note = (
            "True 组的冷启动 P@10 低于 False 组；社交度归一化只改变社交步长，"
            "不补充冷启动用户的交互信息，因此不能单独解决冷启动。"
        )
    else:
        cold_note = (
            "社交度归一化只改变社交步长，不补充交互信息；"
            "即使冷启动指标不降，也不能把它理解为已经解决冷启动。"
        )

    params = {
        **MODEL_PARAMS,
        "normalize_social": "False / True（两组唯一差异）",
    }
    report: dict[str, Any] = {
        "protocol": {
            "data": {
                "directory": data_dir.as_posix(),
                "n_users": n_users,
                "n_items": n_items,
                "n_interactions": len(data["inter"]),
                "n_social_edges": len(data["social"]),
                "matrix": "ml/data.py:build_matrix(interactions)",
                "social_matrix": "ml/data.py:social_edges(social) -> symmetric W",
            },
            "split": {
                "method": "per-user 8:2 holdout",
                "seed": SEED,
                "test_ratio": TEST_RATIO,
                "n_train_interactions": int(Rtr.sum()),
                "n_test_interactions": int(Rte.sum()),
                "same_Rtr_Rte_for_both_groups": True,
            },
            "metrics": list(METRIC_NAMES),
            "cold_start_definition": f"训练集交互数 < {COLD_MIN_INTER}",
            "model": "SocialMF",
            "source_command": "python scripts/exp_socialmf_norm.py",
            "plotting": "none",
            "tuning": "none",
        },
        "socialmf_params": params,
        "normalize_social_false": {
            "normalize_social": False,
            **false_metrics,
        },
        "normalize_social_true": {
            "normalize_social": True,
            **true_metrics,
        },
        "delta": {
            "definition": "normalize_social=True minus normalize_social=False",
            **delta,
        },
        "baseline_check": {
            **baseline,
            "observed_false": false_metrics,
            "matches_unit15_recommend": baseline_matches,
            "checked_metrics": list(METRIC_NAMES),
        },
        "parameter_meaning": {
            "normalize_social": (
                "布尔开关；False 保持第 15 个提交的社交更新公式，"
                "True 时在社交差分上除以 D_i+1e-9。"
            ),
            "D_i": "W.sum(axis=1)，用户 i 的加权社交度。",
            "effect": (
                "社交差分 sum_j W_ij(P_i-P_j) 再除 D_i 后步长更不受邻居数量线性放大；"
                "不是把 W 归一化为概率，不是修改 alpha，也不会改变交互项、正则项、"
                "初始化或训练轮数。"
            ),
            "zero_degree": "D_i=0 时不更新社交项。",
        },
        "notes": [
            comparison,
            cold_note,
            "两组使用同一 Rtr/Rte、W、模型参数和随机种子，唯一差异是 normalize_social。",
            "False 组与第 15 个提交的 reports/recommend.json 中 socialmf 指标核对。",
            "本结果只代表当前固定划分和固定参数，不调参、不画图，也不作为普遍结论。",
            "默认仍为 normalize_social=False；本单元不改变默认训练配置。",
            "报告不含时间戳。",
        ],
        "comparison": comparison,
        "cold_start_note": cold_note,
    }
    return report


def render_markdown(report: dict[str, Any]) -> str:
    false_metrics = report["normalize_social_false"]
    true_metrics = report["normalize_social_true"]
    delta = report["delta"]
    baseline = report["baseline_check"]

    lines = [
        "# SocialMF 社交度归一化对照",
        "",
        "## 1. 两组结果",
        "",
        "| normalize_social | P@10 | R@10 | 冷启动 P@10 | 冷启动用户数 |",
        "|---|---:|---:|---:|---:|",
        (
            f"| False | {false_metrics['p@10']:.4f} | {false_metrics['r@10']:.4f} | "
            f"{false_metrics['cold_p@10']:.4f} | {false_metrics['cold_users']} |"
        ),
        (
            f"| True | {true_metrics['p@10']:.4f} | {true_metrics['r@10']:.4f} | "
            f"{true_metrics['cold_p@10']:.4f} | {true_metrics['cold_users']} |"
        ),
        (
            f"| True - False | {delta['p@10']:+.4f} | {delta['r@10']:+.4f} | "
            f"{delta['cold_p@10']:+.4f} | {delta['cold_users']:+d} |"
        ),
        "",
        report["comparison"],
        "",
        "## 2. 协议",
        "",
        "| 项目 | 值 |",
        "|---|---|",
        (
            f"| 数据 | {report['protocol']['data']['n_users']} 用户 × "
            f"{report['protocol']['data']['n_items']} 内容；"
            f"{report['protocol']['data']['n_interactions']} 条交互；"
            f"{report['protocol']['data']['n_social_edges']} 条社交边 |"
        ),
        (
            f"| 划分 | 按用户 8:2 留出，seed={report['protocol']['split']['seed']}；"
            f"训练交互 {report['protocol']['split']['n_train_interactions']}，"
            f"测试交互 {report['protocol']['split']['n_test_interactions']} |"
        ),
        (
            "| 模型参数 | k={k}，epochs={epochs}，lr={lr}，lam={lam}，"
            "alpha={alpha}，seed={seed}，social_factor={social_factor} |".format(
                **{key: report["socialmf_params"][key] for key in MODEL_PARAMS}
            )
        ),
        "| 冷启动定义 | 训练集交互数 < 3 |",
        "| 指标 | P@10、R@10、冷启动 P@10、冷启动用户数 |",
        "| 调参 / 画图 | 不调参；不画图 |",
        "",
        "## 3. 基线核对",
        "",
        (
            f"- 来源：`{baseline['source']}` 中 socialmf 指标。\n"
            f"- 基线 P@10={baseline['socialmf']['p@10']}，"
            f"R@10={baseline['socialmf']['r@10']}，"
            f"冷启动 P@10={baseline['socialmf']['cold_p@10']}，"
            f"冷启动用户数={baseline['socialmf']['cold_users']}。\n"
            f"- False 组与基线一致：**{'是' if baseline['matches_unit15_recommend'] else '否'}**。"
        ),
        "",
        "## 4. 参数含义",
        "",
        f"- `normalize_social`：{report['parameter_meaning']['normalize_social']}",
        f"- `D_i`：{report['parameter_meaning']['D_i']}",
        f"- 数学作用：{report['parameter_meaning']['effect']}",
        f"- 零度用户：{report['parameter_meaning']['zero_degree']}",
        "",
        "## 5. 结论与限制",
        "",
        f"- {report['cold_start_note']}",
        "- 两组只差 `normalize_social`，其余数据、划分、W、参数和 seed 完全相同。",
        "- 默认仍保持 `normalize_social=False`，未改变默认训练配置。",
        "- 结果只代表当前固定 8:2 划分和固定参数，不能外推为普遍结论。",
        "",
        "## 6. 复现",
        "",
        "- 复现命令：`python scripts/exp_socialmf_norm.py`。",
        "- 来源命令、数据和协议见 `reports/socialmf_normalize.json`。",
    ]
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
    parser = argparse.ArgumentParser(description="比较 SocialMF 社交度归一化开关")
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
        report = build_report(data_dir)
    except ExperimentError as exc:
        print(f"experiment error: {exc}", file=sys.stderr)
        return 1

    json_path = reports_dir / "socialmf_normalize.json"
    markdown_path = reports_dir / "socialmf_normalize.md"
    write_json(json_path, report)
    write_markdown(markdown_path, render_markdown(report))

    print(
        "socialmf normalize: false={false_p10}/{false_cold}, "
        "true={true_p10}/{true_cold}, delta={p10_delta}/{cold_delta}".format(
            false_p10=report["normalize_social_false"]["p@10"],
            false_cold=report["normalize_social_false"]["cold_p@10"],
            true_p10=report["normalize_social_true"]["p@10"],
            true_cold=report["normalize_social_true"]["cold_p@10"],
            p10_delta=report["delta"]["p@10"],
            cold_delta=report["delta"]["cold_p@10"],
        )
    )
    print(
        "baseline_matches={matches}".format(
            matches=report["baseline_check"]["matches_unit15_recommend"]
        )
    )
    print(f"json: {json_path}")
    print(f"markdown: {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
