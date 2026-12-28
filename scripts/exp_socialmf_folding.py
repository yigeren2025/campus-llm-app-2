#!/usr/bin/env python3
"""对照 SocialMF 冷启动 folding-in：同一协议下 folding_in=False/True。

用法：
    python scripts/exp_socialmf_folding.py
    python scripts/exp_socialmf_folding.py --data-dir data --reports-dir reports

输出：
    reports/socialmf_folding.json
    reports/socialmf_folding.md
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
    "normalize_social": False,
}


class ExperimentError(Exception):
    """输入或基线不满足本单元要求。"""


def leave_out(R: np.ndarray, ratio: float = TEST_RATIO, seed: int = SEED):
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


def subset_retrieval_metrics(
    Rtr: np.ndarray, Rte: np.ndarray, S: np.ndarray, indices: np.ndarray,
    k: int = 10,
) -> tuple[float, float]:
    """对指定用户子集计算 P@K 与 R@K；候选池排除训练集已交互物品。"""
    hit = 0.0
    total = 0.0
    for i in indices:
        cand = [j for j in np.argsort(S[i])[::-1] if Rtr[i, j] == 0][:k]
        hit += float(Rte[i, cand].sum())
        total += float(Rte[i].sum())
    if len(indices) == 0:
        return 0.0, 0.0
    precision = hit / (len(indices) * k)
    recall = hit / total if total else 0.0
    return float(precision), float(recall)


def metrics_for(Rtr: np.ndarray, Rte: np.ndarray, S: np.ndarray) -> dict[str, Any]:
    cold = np.where((Rtr > 0).sum(axis=1) < COLD_MIN_INTER)[0]
    warm = np.setdiff1d(np.arange(Rtr.shape[0]), cold)
    warm_p, warm_r = subset_retrieval_metrics(Rtr, Rte, S, warm)
    cold_p, cold_r = subset_retrieval_metrics(Rtr, Rte, S, cold)
    return {
        "p@10": round(float(recommend_module.precision_at_k(Rtr, Rte, S, 10)), 4),
        "r@10": round(float(recommend_module.recall_at_k(Rtr, Rte, S, 10)), 4),
        "warm_p@10": round(warm_p, 4),
        "warm_r@10": round(warm_r, 4),
        "cold_p@10": round(cold_p, 4),
        "cold_r@10": round(cold_r, 4),
        "warm_users": int(len(warm)),
        "cold_users": int(len(cold)),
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
    keys = (
        "p@10", "r@10", "warm_p@10", "warm_r@10",
        "cold_p@10", "cold_r@10", "cold_users",
    )
    delta: dict[str, Any] = {}
    for key in keys:
        if key == "cold_users":
            delta[key] = int(true_metrics[key]) - int(false_metrics[key])
        else:
            delta[key] = round(float(true_metrics[key]) - float(false_metrics[key]), 4)
    return delta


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
            folding_in=flag,
            cold_min_inter=COLD_MIN_INTER,
        ).fit(Rtr, W)
        results[str(flag).lower()] = metrics_for(Rtr, Rte, model.score(Rtr))

    false_metrics = results["false"]
    true_metrics = results["true"]
    baseline_matches = all(
        false_metrics[name] == baseline["socialmf"][name]
        for name in ("p@10", "r@10", "cold_p@10", "cold_users")
    )

    delta = diff_metrics(false_metrics, true_metrics)
    if all(delta[name] == 0 for name in ("p@10", "r@10", "cold_p@10", "warm_p@10")):
        comparison = "本固定划分和固定参数下，folding_in 与关闭时没有观察到推荐指标差异。"
    else:
        comparison = (
            "本固定划分和固定参数下，folding_in=True 相对 False："
            f"整体 P@10 {delta['p@10']:+.4f}，整体 R@10 {delta['r@10']:+.4f}，"
            f"普通用户 P@10 {delta['warm_p@10']:+.4f}，"
            f"冷启动 P@10 {delta['cold_p@10']:+.4f}。"
        )

    cold_note = (
        "冷启动用户由训练集交互数 < 3 判定；folding-in 只改这些用户的最终 P_i，"
        "不改变交互项、社交正则、初始化或训练轮数。训练集交互少的用户仍可能存在"
        "互动信息不足的问题，folding-in 只是用邻居向量补充，不等价于增加交互数据。"
    )

    params = {
        **MODEL_PARAMS,
        "folding_in": "False / True（两组唯一差异）",
        "cold_min_inter": COLD_MIN_INTER,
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
            "cold_start_definition": f"训练集交互数 < {COLD_MIN_INTER}",
            "warm_definition": f"训练集交互数 >= {COLD_MIN_INTER}",
            "metrics": [
                "p@10", "r@10", "warm_p@10", "warm_r@10",
                "cold_p@10", "cold_r@10", "warm_users", "cold_users",
            ],
            "model": "SocialMF",
            "source_command": "python scripts/exp_socialmf_folding.py",
            "plotting": "none",
            "tuning": "none",
        },
        "socialmf_params": params,
        "folding_in_false": {"folding_in": False, **false_metrics},
        "folding_in_true": {"folding_in": True, **true_metrics},
        "delta": {
            "definition": "folding_in=True minus folding_in=False",
            **delta,
        },
        "baseline_check": {
            **baseline,
            "observed_false": false_metrics,
            "matches_unit15_recommend": baseline_matches,
            "checked_metrics": ["p@10", "r@10", "cold_p@10", "cold_users"],
        },
        "parameter_meaning": {
            "folding_in": (
                "训练结束后，对训练集交互数 < cold_min_inter 的用户，用其社交邻居"
                "最终隐向量的加权平均替换 P_i。"
            ),
            "cold_min_inter": "冷启动判定阈值，默认 3；只看训练集 Rtr 的交互数。",
            "neighbor_average": "P_i = sum_j W_ij P_j / (D_i + 1e-9)，D_i=W.sum(axis=1)。",
            "scope": "只影响冷启动用户的最终 P_i；普通用户、Q、交互项和训练轮数不变。",
        },
        "notes": [
            comparison,
            cold_note,
            "两组使用同一 Rtr/Rte、W、模型参数和随机种子，唯一差异是 folding_in。",
            "False 组与第 15 个提交的 reports/recommend.json 中 socialmf 指标核对。",
            "本结果只代表当前固定划分和固定参数，不调参、不画图，也不作为普遍结论。",
            "默认仍为 folding_in=False；本单元不改变默认训练配置。",
            "报告不含时间戳。",
        ],
        "comparison": comparison,
        "cold_start_note": cold_note,
    }
    return report


def render_markdown(report: dict[str, Any]) -> str:
    false_metrics = report["folding_in_false"]
    true_metrics = report["folding_in_true"]
    delta = report["delta"]
    baseline = report["baseline_check"]
    params = report["socialmf_params"]

    lines = [
        "# SocialMF 冷启动 folding-in 对照",
        "",
        "## 1. 两组结果",
        "",
        "| folding_in | 整体 P@10 | 整体 R@10 | 普通用户 P@10 | 普通用户 R@10 | 冷启动 P@10 | 冷启动 R@10 | 冷启动用户数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| False | {false_metrics['p@10']:.4f} | {false_metrics['r@10']:.4f} | "
            f"{false_metrics['warm_p@10']:.4f} | {false_metrics['warm_r@10']:.4f} | "
            f"{false_metrics['cold_p@10']:.4f} | {false_metrics['cold_r@10']:.4f} | "
            f"{false_metrics['cold_users']} |"
        ),
        (
            f"| True | {true_metrics['p@10']:.4f} | {true_metrics['r@10']:.4f} | "
            f"{true_metrics['warm_p@10']:.4f} | {true_metrics['warm_r@10']:.4f} | "
            f"{true_metrics['cold_p@10']:.4f} | {true_metrics['cold_r@10']:.4f} | "
            f"{true_metrics['cold_users']} |"
        ),
        (
            f"| True - False | {delta['p@10']:+.4f} | {delta['r@10']:+.4f} | "
            f"{delta['warm_p@10']:+.4f} | {delta['warm_r@10']:+.4f} | "
            f"{delta['cold_p@10']:+.4f} | {delta['cold_r@10']:+.4f} | "
            f"{delta['cold_users']:+d} |"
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
            "alpha={alpha}，seed={seed}，social_factor={social_factor}，"
            "normalize_social={normalize_social}，cold_min_inter={cold_min_inter} |".format(**params)
        ),
        "| 冷启动定义 | 训练集交互数 < 3；普通用户为训练集交互数 >= 3 |",
        "| 指标 | 整体/普通用户/冷启动用户的 P@10、R@10，及用户数 |",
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
        "## 4. folding-in 机制",
        "",
        f"- `folding_in`：{report['parameter_meaning']['folding_in']}",
        f"- `cold_min_inter`：{report['parameter_meaning']['cold_min_inter']}",
        f"- 邻居加权平均：{report['parameter_meaning']['neighbor_average']}",
        f"- 作用范围：{report['parameter_meaning']['scope']}",
        "",
        "## 5. 结论与限制",
        "",
        f"- {report['cold_start_note']}",
        "- 两组只差 `folding_in`，其余数据、划分、W、参数和 seed 完全相同。",
        "- 默认仍保持 `folding_in=False`，未改变默认训练配置。",
        "- 结果只代表当前固定 8:2 划分和固定参数，不能外推为普遍结论。",
        "",
        "## 6. 复现",
        "",
        "- 复现命令：`python scripts/exp_socialmf_folding.py`。",
        "- 来源命令、数据和协议见 `reports/socialmf_folding.json`。",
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
    parser = argparse.ArgumentParser(description="比较 SocialMF 冷启动 folding-in")
    parser.add_argument("--data-dir", default="data", help="数据目录，默认 data")
    parser.add_argument("--reports-dir", default="reports", help="报告输出目录，默认 reports")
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

    json_path = reports_dir / "socialmf_folding.json"
    markdown_path = reports_dir / "socialmf_folding.md"
    write_json(json_path, report)
    write_markdown(markdown_path, render_markdown(report))

    print(
        "socialmf folding: false={false_p10}/{false_cold}, "
        "true={true_p10}/{true_cold}, delta={p10_delta}/{cold_delta}".format(
            false_p10=report["folding_in_false"]["p@10"],
            false_cold=report["folding_in_false"]["cold_p@10"],
            true_p10=report["folding_in_true"]["p@10"],
            true_cold=report["folding_in_true"]["cold_p@10"],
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
