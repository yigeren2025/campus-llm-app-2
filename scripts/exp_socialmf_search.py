#!/usr/bin/env python3
"""搜索 SocialMF 的 alpha、隐向量维度 k 与 normalize_social 开关。

固定协议复用第 25 个提交：
  - 按用户 8:2 留出 seed=42；训练 4320、测试 970
  - 候选池为训练集未交互物品；冷启动定义训练交互 <3
  - 固定 epochs=40、lr=0.01、lam=0.05、seed=42、social_factor=2.0
  - folding_in=False；只搜索 alpha、k、normalize_social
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
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
ML_DIR = PROJECT_ROOT / "ml"
for directory in (SCRIPTS_DIR, ML_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from exp_recommend import build_protocol, build_social_matrix  # noqa: E402
import data as data_module  # noqa: E402
import recommend as recommend_module  # noqa: E402

ALPHAS = (0.0, 0.1, 0.3, 0.6, 1.0, 1.5)
KS = (8, 16, 32)
NORMALIZE_OPTIONS = (False, True)
FIXED = {
    "epochs": 40,
    "lr": 0.01,
    "lam": 0.05,
    "seed": 42,
    "social_factor": 2.0,
    "folding_in": False,
}
TOPK = 10


def build_grid() -> list[dict[str, Any]]:
    return [
        {
            "config_id": f"a{alpha}_k{k}_n{int(normalize)}",
            "alpha": alpha,
            "k": k,
            "normalize_social": normalize,
        }
        for alpha in ALPHAS
        for k in KS
        for normalize in NORMALIZE_OPTIONS
    ]


def social_dispersion(P: np.ndarray, W: np.ndarray) -> float:
    """边上的加权平均平方距离，用于观察社交项是否把隐向量压平。"""
    edges = np.argwhere(np.triu(W, 1) > 0)
    if len(edges) == 0:
        return 0.0
    weights = W[edges[:, 0], edges[:, 1]].astype(np.float64)
    diffs = P[edges[:, 0]] - P[edges[:, 1]]
    return float((weights * (diffs ** 2).sum(axis=1)).sum() / weights.sum())


def evaluate_config(
    config: dict[str, Any], Rtr: np.ndarray, Rte: np.ndarray, W: np.ndarray
) -> dict[str, Any]:
    model = recommend_module.SocialMF(
        k=config["k"],
        alpha=config["alpha"],
        normalize_social=config["normalize_social"],
        **FIXED,
    )
    t0 = time.perf_counter()
    model.fit(Rtr, W)
    S = model.score(Rtr)
    elapsed = time.perf_counter() - t0
    p10 = recommend_module.precision_at_k(Rtr, Rte, S, TOPK)
    r10 = recommend_module.recall_at_k(Rtr, Rte, S, TOPK)
    cold_p10, cold_users = recommend_module.cold_start_users(
        Rtr, Rte, S, TOPK, 3
    )
    return {
        "config_id": config["config_id"],
        "alpha": config["alpha"],
        "k": config["k"],
        "normalize_social": config["normalize_social"],
        "p@10": round(float(p10), 4),
        "r@10": round(float(r10), 4),
        "cold_p@10": round(float(cold_p10), 4),
        "cold_users": int(cold_users),
        "social_dispersion": round(social_dispersion(model.P_, W), 6),
        "mean_p_norm": round(float(np.linalg.norm(model.P_, axis=1).mean()), 6),
        "sec": round(float(elapsed), 6),
    }


def build_report(data_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    protocol, _, Rtr, Rte = build_protocol(data_dir)
    data = data_module.load_all(str(data_dir))
    W = build_social_matrix(data["social"], protocol["data"]["n_users"])
    grid = build_grid()
    results = [evaluate_config(config, Rtr, Rte, W) for config in grid]

    by_p10 = sorted(results, key=lambda row: (-row["p@10"], -row["cold_p@10"], row["alpha"], row["k"], row["normalize_social"]))
    by_cold = sorted(results, key=lambda row: (-row["cold_p@10"], -row["p@10"], row["alpha"], row["k"], row["normalize_social"]))
    for rank, row in enumerate(by_p10, 1):
        row["rank_p10"] = rank
    for rank, row in enumerate(by_cold, 1):
        row["rank_cold"] = rank

    alpha_summary = []
    for alpha in ALPHAS:
        rows = [row for row in results if row["alpha"] == alpha]
        alpha_summary.append(
            {
                "alpha": alpha,
                "mean_p10": round(float(np.mean([row["p@10"] for row in rows])), 4),
                "mean_r10": round(float(np.mean([row["r@10"] for row in rows])), 4),
                "mean_cold_p10": round(float(np.mean([row["cold_p@10"] for row in rows])), 4),
                "mean_social_dispersion": round(float(np.mean([row["social_dispersion"] for row in rows])), 6),
                "mean_p_norm": round(float(np.mean([row["mean_p_norm"] for row in rows])), 6),
            }
        )

    report = {
        "protocol": {
            **protocol,
            "fixed_socialmf": {
                **FIXED,
                "normalize_social": "False / True",
            },
            "search": {"alphas": list(ALPHAS), "ks": list(KS), "normalize_social": list(NORMALIZE_OPTIONS)},
            "evaluation_scope": "固定第 25 个提交的 8:2 holdout 上做诊断性网格；测试集不参与训练，网格结果仅用于观察 alpha/k/normalize 的作用。",
            "n_configs": len(results),
            "source_command": "python scripts/exp_socialmf_search.py",
        },
        "grid": grid,
        "results": results,
        "best_by_p10": by_p10[0],
        "best_by_cold": by_cold[0],
        "alpha_summary": alpha_summary,
        "over_smoothing": {
            "social_dispersion_definition": "sum_edges W_ij * ||P_i-P_j||^2 / sum_edges W_ij",
            "low_alpha_note": "alpha=0 时没有社交平滑项；随 alpha 增大，社交差分被放大，隐向量会向邻居均值收缩。",
            "observed": "高 alpha 下若 social_dispersion 持续下降、同时 P@10 下降，即可能是过平滑。",
        },
        "notes": [
            "固定 epochs=40、lr=0.01、lam=0.05、seed=42、social_factor=2.0；不搜索这些参数。",
            "normalize_social 只在 alpha>0 时可能改变轨迹；alpha=0 时两组数值应相同。",
            "搜索结果是固定 holdout 的诊断，不把它当作 K 折验证或跨数据集结论。",
            "测试交互不参与模型训练或候选生成；搜索仅用于观察 alpha/k/normalize 的作用。",
            "social_dispersion 是加权社交项的平均平方距离，用于观察过平滑；不是 accuracy 指标。",
            "报告不含时间戳；指标由固定 seed 决定，耗时随环境变化。",
        ],
        "source_files": [
            "reports/experiments/recommend/protocol.json",
            "reports/experiments/recommend/compare.json",
        ],
    }
    return report, results


def render_markdown(report: dict[str, Any]) -> str:
    best = report["best_by_p10"]
    cold = report["best_by_cold"]
    lines = [
        "# SocialMF 超参数搜索：alpha、k 与 normalize_social",
        "",
        "## 1. 网格与最佳结果",
        "",
        f"- 配置数：{report['protocol']['n_configs']}（alpha 6 × k 3 × normalize 2）。",
        f"- 固定：epochs=40、lr=0.01、lam=0.05、seed=42、social_factor=2.0、folding_in=False。",
        f"- 最佳 P@10：`{best['config_id']}`，P@10={best['p@10']}，冷启动 P@10={best['cold_p@10']}。",
        f"- 最佳冷启动 P@10：`{cold['config_id']}`，冷启动 P@10={cold['cold_p@10']}，P@10={cold['p@10']}。",
        "",
        "## 2. alpha 汇总",
        "",
        "| alpha | 平均 P@10 | 平均 R@10 | 平均冷启动 P@10 | 平均 social_dispersion | 平均 ||P|| |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["alpha_summary"]:
        lines.append(
            f"| {row['alpha']} | {row['mean_p10']:.4f} | {row['mean_r10']:.4f} | "
            f"{row['mean_cold_p10']:.4f} | {row['mean_social_dispersion']:.6f} | "
            f"{row['mean_p_norm']:.6f} |"
        )
    lines += [
        "",
        "## 3. normalize_social 与 k 的对比",
        "",
        "| alpha | k | normalize | P@10 | R@10 | 冷启动 P@10 | social_dispersion |",
        "|---:|---:|---|---:|---:|---:|---:|",
    ]
    for row in sorted(report["results"], key=lambda r: (r["alpha"], r["k"], r["normalize_social"])):
        lines.append(
            f"| {row['alpha']} | {row['k']} | {row['normalize_social']} | "
            f"{row['p@10']:.4f} | {row['r@10']:.4f} | {row['cold_p@10']:.4f} | "
            f"{row['social_dispersion']:.6f} |"
        )
    lines += [
        "",
        "## 4. 过平滑解释",
        "",
        "- 社交项把相连用户的隐向量往一起拉；alpha 越大，平滑约束越强，`social_dispersion` 表示边上的加权平均平方距离。",
        "- 如果 alpha 增大时 dispersion 下降、同时整体/冷启动 P@10 下降，说明社交平滑压低了向量差异，可能是过平滑；如果指标不降，说明当前强度仍在可用范围。",
        "- `normalize_social` 只改变社交步长是否除以度；它不增加交互信息，也不改变 k。alpha=0 时两条路径应一致。",
        "- 搜索结果来自固定 holdout 的诊断网格；最终是否采用某配置需要结合 #29/#30 的改进和说明，不把测试集当训练信息。",
        "",
        "## 5. 复现",
        "",
        "- 命令：`python scripts/exp_socialmf_search.py`。",
        "- 来源：protocol.json、compare.json；固定参数与网格见 JSON。",
    ]
    return "\n".join(lines)


def write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SocialMF alpha/k/normalize 搜索")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="reports/experiments/recommend")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    report, results = build_report(data_dir)
    write_json(output_dir / "socialmf_search.json", report)
    write_csv(
        output_dir / "socialmf_search.csv",
        results,
        [
            "config_id", "alpha", "k", "normalize_social", "p@10", "r@10",
            "cold_p@10", "cold_users", "social_dispersion", "mean_p_norm",
            "sec", "rank_p10", "rank_cold",
        ],
    )
    (output_dir / "socialmf_search.md").write_text(
        render_markdown(report), encoding="utf-8"
    )
    best = report["best_by_p10"]
    print(
        f"configs={report['protocol']['n_configs']} best_p10={best['config_id']} "
        f"p@10={best['p@10']} cold={report['best_by_cold']['cold_p@10']}"
    )
    print(f"json: {output_dir / 'socialmf_search.json'}")
    print(f"csv: {output_dir / 'socialmf_search.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
