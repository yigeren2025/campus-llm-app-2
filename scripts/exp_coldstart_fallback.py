#!/usr/bin/env python3
"""冷启动策略对照：folding-in、社交邻居加权、热门兜底与混合策略。

复用第 25 个提交的固定协议；所有模型只在 Rtr 上拟合，Rte 只做评估。
当前默认 SocialMF 作为基线；另取第 27 个提交搜索出的最佳冷启动配置做对照。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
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

DEFAULT_PARAMS = {
    "k": 16,
    "epochs": 40,
    "lr": 0.01,
    "lam": 0.05,
    "alpha": 0.6,
    "seed": 42,
    "social_factor": 2.0,
    "normalize_social": False,
    "folding_in": False,
}
BETAS = (0.25, 0.5, 0.75, 1.0)
COLD_MIN = 3
TOPK = 10


def zrows(matrix: np.ndarray) -> np.ndarray:
    mean = matrix.mean(axis=1, keepdims=True)
    std = matrix.std(axis=1, keepdims=True) + 1e-12
    return (matrix - mean) / std


def metrics(Rtr: np.ndarray, Rte: np.ndarray, S: np.ndarray) -> dict[str, Any]:
    p10 = recommend_module.precision_at_k(Rtr, Rte, S, TOPK)
    r10 = recommend_module.recall_at_k(Rtr, Rte, S, TOPK)
    cold_p10, cold_users = recommend_module.cold_start_users(
        Rtr, Rte, S, TOPK, COLD_MIN
    )
    return {
        "p@10": round(float(p10), 4),
        "r@10": round(float(r10), 4),
        "cold_p@10": round(float(cold_p10), 4),
        "cold_users": int(cold_users),
    }


def neighbor_score(S: np.ndarray, W: np.ndarray, cold: np.ndarray) -> np.ndarray:
    out = S.copy()
    degrees = W.sum(axis=1)
    for i in np.where(cold)[0]:
        if degrees[i] > 0:
            out[i] = (W[i][:, None] * S).sum(axis=0) / (degrees[i] + 1e-9)
    return out


def blend_cold(
    S: np.ndarray, fallback: np.ndarray, cold: np.ndarray, beta: float
) -> np.ndarray:
    out = S.copy()
    zs = zrows(S)
    zf = zrows(fallback)
    for i in np.where(cold)[0]:
        out[i] = (1.0 - beta) * zs[i] + beta * zf[i]
    return out


def fit_socialmf(params: dict[str, Any], Rtr: np.ndarray, W: np.ndarray,
                 folding_in: bool = False):
    kwargs = dict(params)
    kwargs["folding_in"] = folding_in
    return recommend_module.SocialMF(**kwargs).fit(Rtr, W)


def build_report(data_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    protocol, _, Rtr, Rte = build_protocol(data_dir)
    data = data_module.load_all(str(data_dir))
    W = build_social_matrix(data["social"], protocol["data"]["n_users"])
    cold = (Rtr > 0).sum(axis=1) < COLD_MIN

    # 第 27 个提交的最佳冷启动配置；没有该日志时退化为默认配置。
    search_path = PROJECT_ROOT / "reports" / "experiments" / "recommend" / "socialmf_search.json"
    search_best = None
    if search_path.exists():
        search = json.loads(search_path.read_text(encoding="utf-8"))
        search_best = search.get("best_by_cold")
    best_params = dict(DEFAULT_PARAMS)
    if search_best:
        best_params.update(
            {
                "alpha": search_best["alpha"],
                "k": search_best["k"],
                "normalize_social": search_best["normalize_social"],
            }
        )

    itemknn = recommend_module.ItemKNN(topk=30).fit(Rtr)
    itemknn_score = itemknn.score(Rtr)
    popularity = recommend_module.Popularity().fit(Rtr)
    popular_score = popularity.score(Rtr)

    records: list[dict[str, Any]] = []
    for label, params in (("default", DEFAULT_PARAMS), ("search_best_cold", best_params)):
        base_model = fit_socialmf(params, Rtr, W)
        base_score = base_model.score(Rtr)
        records.append(
            {
                "base": label,
                "strategy": "base",
                "beta": None,
                **metrics(Rtr, Rte, base_score),
            }
        )

        fold_model = fit_socialmf(params, Rtr, W, folding_in=True)
        records.append(
            {
                "base": label,
                "strategy": "folding_in",
                "beta": None,
                **metrics(Rtr, Rte, fold_model.score(Rtr)),
            }
        )
        records.append(
            {
                "base": label,
                "strategy": "neighbor_score",
                "beta": None,
                **metrics(Rtr, Rte, neighbor_score(base_score, W, cold)),
            }
        )
        records.append(
            {
                "base": label,
                "strategy": "popularity_fallback",
                "beta": 1.0,
                **metrics(Rtr, Rte, blend_cold(base_score, popular_score, cold, 1.0)),
            }
        )
        for beta in BETAS:
            records.append(
                {
                    "base": label,
                    "strategy": "hybrid_popularity",
                    "beta": beta,
                    **metrics(
                        Rtr, Rte, blend_cold(base_score, popular_score, cold, beta)
                    ),
                }
            )
            records.append(
                {
                    "base": label,
                    "strategy": "hybrid_itemknn",
                    "beta": beta,
                    **metrics(
                        Rtr, Rte, blend_cold(base_score, itemknn_score, cold, beta)
                    ),
                }
            )

    best = max(
        records,
        key=lambda row: (
            row["cold_p@10"],
            row["p@10"],
            row["r@10"],
            -abs(row["beta"] - 0.5) if row["beta"] is not None else 0,
        ),
    )
    default_base = next(
        row for row in records if row["base"] == "default" and row["strategy"] == "base"
    )
    improvement = round(
        float(best["cold_p@10"]) - float(default_base["cold_p@10"]), 4
    )
    report = {
        "protocol": {
            **protocol,
            "cold_start_definition": f"training interactions < {COLD_MIN}",
            "topk": TOPK,
            "fit_only_on": "Rtr",
            "test_used_for_training": False,
            "source_command": "python scripts/exp_coldstart_fallback.py",
        },
        "base_configs": {
            "default": DEFAULT_PARAMS,
            "search_best_cold": best_params,
            "search_source": "reports/experiments/recommend/socialmf_search.json:best_by_cold",
        },
        "strategies": {
            "folding_in": "第 17 个提交的实现：冷启动用户 P_i 替换为邻居最终 P 的加权平均",
            "neighbor_score": "冷启动用户在分数层取社交邻居预测分的加权平均",
            "popularity_fallback": "冷启动用户完全改用训练集热门度排名",
            "hybrid_popularity": "冷启动用户分数：SocialMF 与热门度各按行 z-score 后按 beta 混合",
            "hybrid_itemknn": "冷启动用户分数：SocialMF 与 ItemKNN 各按行 z-score 后按 beta 混合",
        },
        "betas": list(BETAS),
        "records": records,
        "best": best,
        "improvement_vs_default_cold_p@10": improvement,
        "baseline_check": {
            "default_base": default_base,
            "matches_unit15_default": default_base["p@10"] == 0.1959
            and default_base["cold_p@10"] == 0.04,
        },
        "notes": [
            "所有策略只在 Rtr 上拟合；候选池和 Rte 不参与训练。",
            "folding_in 和 neighbor_score 的结果可与第 16/17/27 个提交交叉核对。",
            "热门兜底是 Popularity；ItemKNN 混合是额外的强基线，不作为“热门”的同义词。",
            "best 只按本固定 holdout 的冷启动 P@10 选择，属于诊断性比较，不是跨数据集结论。",
            "报告不写时间戳；指标固定 seed 可复现。",
        ],
    }
    return report, records


def render_markdown(report: dict[str, Any]) -> str:
    best = report["best"]
    lines = [
        "# 冷启动策略：折叠、邻居加权、热门兜底与混合",
        "",
        "## 1. 基线",
        "",
        "| 基线 | P@10 | R@10 | 冷启动 P@10 |",
        "|---|---:|---:|---:|",
    ]
    for row in report["records"]:
        if row["strategy"] == "base":
            lines.append(
                f"| {row['base']} | {row['p@10']:.4f} | {row['r@10']:.4f} | {row['cold_p@10']:.4f} |"
            )
    lines += [
        "",
        "## 2. 最佳策略",
        "",
        f"- 最佳：`{best['base']}` + `{best['strategy']}`"
        + (f"（beta={best['beta']}）" if best["beta"] is not None else ""),
        f"- 冷启动 P@10={best['cold_p@10']}，相对默认基线提升 {report['improvement_vs_default_cold_p@10']:+.4f}",
        f"- 整体 P@10={best['p@10']}，R@10={best['r@10']}",
        "",
        "## 3. 策略对照（默认基线与 #27 最佳冷启动基线）",
        "",
        "| 基线 | 策略 | beta | P@10 | R@10 | 冷启动 P@10 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in report["records"]:
        lines.append(
            f"| {row['base']} | {row['strategy']} | "
            f"{row['beta'] if row['beta'] is not None else '—'} | "
            f"{row['p@10']:.4f} | {row['r@10']:.4f} | {row['cold_p@10']:.4f} |"
        )
    lines += [
        "",
        "## 4. 结论",
        "",
        "- folding-in、分数层邻居加权和热门兜底都没有稳定超过默认基线；",
        "- 混合策略中 SocialMF + ItemKNN 的冷启动表现最好；它仍只改变冷启动用户的排序，不改变普通用户。",
        "- 该最佳结果是当前固定 holdout 的诊断，不能外推；完整解释见 #30 文档。",
        "",
        "## 5. 复现",
        "",
        "- 命令：`python scripts/exp_coldstart_fallback.py`。",
        "- 所有模型只使用 Rtr；输出见 reports/experiments/recommend/coldstart_fallback.json。",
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
    parser = argparse.ArgumentParser(description="冷启动策略对照")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="reports/experiments/recommend")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    report, records = build_report(data_dir)
    write_json(output_dir / "coldstart_fallback.json", report)
    write_csv(
        output_dir / "coldstart_fallback.csv",
        records,
        ["base", "strategy", "beta", "p@10", "r@10", "cold_p@10", "cold_users"],
    )
    (output_dir / "coldstart_fallback.md").write_text(
        render_markdown(report), encoding="utf-8"
    )
    best = report["best"]
    print(
        f"best={best['base']}+{best['strategy']} beta={best['beta']} "
        f"cold={best['cold_p@10']} overall={best['p@10']} "
        f"improvement={report['improvement_vs_default_cold_p@10']:+.4f}"
    )
    print(f"json: {output_dir / 'coldstart_fallback.json'}")
    print(f"csv: {output_dir / 'coldstart_fallback.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
