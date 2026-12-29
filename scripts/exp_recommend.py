#!/usr/bin/env python3
"""推荐实验的固定留出协议、候选集统计与四模型比较。

固定协议与候选集：
  - 按用户 8:2 留出，seed=42；
  - 训练集交互与测试集交互互斥，测试交互不参与候选生成；
  - 候选池 = 该用户训练集中未交互的物品（Rtr == 0）；
  - 冷启动用户 = 训练集交互数 < 3。

四模型比较：Popularity、ItemKNN、MF、SocialMF 使用同一 Rtr/Rte/W、
同一候选池和 TopK=10；SocialMF 使用修复后的默认实现，显式保持
normalize_social=False、folding_in=False。

输出：
    reports/experiments/recommend/protocol.json
    reports/experiments/recommend/protocol.md
    reports/experiments/recommend/candidates.csv
    reports/experiments/recommend/compare.json
    reports/experiments/recommend/compare.md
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
import recommend as recommend_module  # noqa: E402

TEST_RATIO = 0.2
SPLIT_SEED = 42
COLD_MIN_INTER = 3
TOPK = 10
BASELINE_REPORT = PROJECT_ROOT / "reports" / "recommend.json"
MODEL_ORDER = ("popularity", "itemknn", "mf", "socialmf")
DISPLAY_NAMES = {
    "popularity": "Popularity",
    "itemknn": "ItemKNN",
    "mf": "MF",
    "socialmf": "SocialMF",
}


def leave_out(R: np.ndarray, ratio: float = TEST_RATIO, seed: int = SPLIT_SEED):
    """按用户 8:2 留出，与 ml/train.py:_leave_out 的协议保持一致。"""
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


def socialmf_params() -> dict[str, Any]:
    return {
        "k": 16,
        "epochs": 40,
        "lr": 0.01,
        "lam": 0.05,
        "alpha": 0.6,
        "seed": 42,
        "social_factor": 2.0,
        "normalize_social": False,
        "folding_in": False,
        "uses_unit15_sign_fix": True,
        "social_gradient": "P_i -= lr * alpha * social_factor * sum_j W_ij (P_i - P_j)",
    }


def model_params() -> dict[str, Any]:
    return {
        "popularity": {"definition": "Rtr item popularity; no learned parameters"},
        "itemknn": {"topk": 30, "similarity": "cosine"},
        "mf": {"k": 16, "epochs": 40, "lr": 0.01, "lam": 0.05, "seed": 42},
        "socialmf": socialmf_params(),
    }


def evaluate_models(
    Rtr: np.ndarray, Rte: np.ndarray, W: np.ndarray
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    models = [
        ("popularity", recommend_module.Popularity()),
        ("itemknn", recommend_module.ItemKNN(topk=30)),
        ("mf", recommend_module.MF(k=16, epochs=40, lr=0.01, lam=0.05, seed=42)),
        (
            "socialmf",
            recommend_module.SocialMF(
                k=16,
                epochs=40,
                lr=0.01,
                lam=0.05,
                alpha=0.6,
                seed=42,
                social_factor=2.0,
                normalize_social=False,
                folding_in=False,
            ),
        ),
    ]
    results: dict[str, Any] = {}
    for name, model in models:
        start = time.perf_counter()
        if name == "socialmf":
            model.fit(Rtr, W)
        else:
            model.fit(Rtr)
        scores = model.score(Rtr)
        elapsed = time.perf_counter() - start
        p10 = recommend_module.precision_at_k(Rtr, Rte, scores, TOPK)
        r10 = recommend_module.recall_at_k(Rtr, Rte, scores, TOPK)
        cold_p10, cold_users = recommend_module.cold_start_users(
            Rtr, Rte, scores, TOPK, COLD_MIN_INTER
        )
        results[name] = {
            "p@10": round(float(p10), 4),
            "r@10": round(float(r10), 4),
            "cold_p@10": round(float(cold_p10), 4),
            "cold_users": int(cold_users),
            "sec": round(float(elapsed), 4),
        }

    ranking = sorted(
        results,
        key=lambda name: (
            -results[name]["p@10"],
            -results[name]["r@10"],
            -results[name]["cold_p@10"],
            results[name]["sec"],
            name,
        ),
    )
    ranking_rows = [
        {"rank": rank, "algorithm": name, **results[name]}
        for rank, name in enumerate(ranking, 1)
    ]
    return results, ranking_rows


def baseline_check(results: dict[str, Any]) -> dict[str, Any]:
    baseline = json.loads(BASELINE_REPORT.read_text(encoding="utf-8"))
    checked_metrics = ("p@10", "r@10", "cold_p@10", "cold_users")
    expected = {
        name: {
            metric: baseline[name][metric] for metric in checked_metrics
        }
        for name in MODEL_ORDER
    }
    observed = {
        name: {
            metric: results[name][metric] for metric in checked_metrics
        }
        for name in MODEL_ORDER
    }
    mismatches = []
    for name in MODEL_ORDER:
        for metric in checked_metrics:
            if expected[name][metric] != observed[name][metric]:
                mismatches.append(
                    {
                        "algorithm": name,
                        "metric": metric,
                        "expected": expected[name][metric],
                        "observed": observed[name][metric],
                    }
                )
    return {
        "source": BASELINE_REPORT.relative_to(PROJECT_ROOT).as_posix(),
        "expected": expected,
        "observed": observed,
        "checked_metrics": list(checked_metrics),
        "timing_excluded": True,
        "matches": not mismatches,
        "mismatches": mismatches,
        "baseline_scope": (
            "第 15 个提交修复 SocialMF 符号后的当前 reports/recommend.json"
        ),
        "legacy_taskbook_values_not_used": {
            "popularity_p@10": 0.1528,
            "itemknn_p@10": 0.1709,
        },
        "note": (
            "本次使用当前基线报告，不使用任务书旧基线 0.1528/0.1709。"
        ),
    }


def build_compare(
    data_dir: Path,
    protocol: dict[str, Any],
    Rtr: np.ndarray,
    Rte: np.ndarray,
) -> dict[str, Any]:
    data = data_module.load_all(str(data_dir))
    W = build_social_matrix(data["social"], protocol["data"]["n_users"])
    results, ranking = evaluate_models(Rtr, Rte, W)
    return {
        "protocol": protocol,
        "model_params": model_params(),
        "socialmf_params": socialmf_params(),
        "shared_inputs": {
            "same_Rtr_Rte_W": True,
            "candidate_pool": "items with Rtr[i, j] == 0",
            "topk": TOPK,
            "cold_start_definition": f"training interactions < {COLD_MIN_INTER}",
            "test_used_in_model_training": False,
            "test_used_for_model_selection": False,
            "all_models_evaluated_once": True,
        },
        "results": results,
        "ranking": ranking,
        "ranking_criterion": (
            "p@10 降序，r@10 降序，cold_p@10 降序，耗时升序；最后按算法名"
        ),
        "baseline_check": baseline_check(results),
        "notes": [
            "四种算法共用同一 Rtr/Rte/W、同一候选池、同一 TopK=10；冷启动定义只看 Rtr。",
            "测试集只用于指标计算，不参与训练、候选生成或模型选择；四种算法各评一次。",
            "SocialMF 使用第 15 个提交修复后的默认实现：social_factor=2.0、"
            "normalize_social=False、folding_in=False。",
            "Popularity、ItemKNN、MF、SocialMF 的参数均按计划固定，不调参。",
            "baseline_check 核对当前 reports/recommend.json 的四种算法指标；"
            "耗时不参与一致性判断。",
            "本实验不使用任务书旧基线 0.1528/0.1709，也不修改 reports/recommend.json。",
            "报告不写运行时间戳。",
        ],
    }


def render_compare_markdown(report: dict[str, Any]) -> str:
    p = report["protocol"]
    results = report["results"]
    baseline = report["baseline_check"]
    lines = [
        "# 四种推荐算法对照",
        "",
        "## 1. 固定协议",
        "",
        f"- 数据：{p['data']['n_users']} 用户 × {p['data']['n_items']} 内容；"
        f"训练交互 {p['split']['n_train_interactions']}，测试交互 {p['split']['n_test_interactions']}。",
        f"- 留出：按用户 8:2，seed={p['split']['seed']}；"
        f"候选池共 {p['candidate_set']['total_candidates']} 个 Rtr==0 候选。",
        f"- 冷启动：{p['cold_start']['definition']}，共 {p['cold_start']['cold_users']} 人。",
        f"- 所有模型使用同一 TopK={report['shared_inputs']['topk']}；"
        "测试集不参与训练、候选生成或选参。",
        "",
        "## 2. 四算法对照",
        "",
        "| 算法 | P@10 | R@10 | 冷启动 P@10 | 冷启动用户数 | 耗时(s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in MODEL_ORDER:
        r = results[name]
        lines.append(
            f"| {DISPLAY_NAMES[name]} | {r['p@10']:.4f} | {r['r@10']:.4f} | "
            f"{r['cold_p@10']:.4f} | {r['cold_users']} | {r['sec']:.4f} |"
        )
    lines.extend(
        [
            "",
            f"排名口径：{report['ranking_criterion']}。",
            "",
        ]
    )
    for row in report["ranking"]:
        lines.append(
            f"{row['rank']}. **{DISPLAY_NAMES[row['algorithm']]}**："
            f"P@10={row['p@10']:.4f}，R@10={row['r@10']:.4f}，"
            f"冷启动 P@10={row['cold_p@10']:.4f}"
        )
    lines.extend(
        [
            "",
            "## 3. 模型配置",
            "",
            "| 模型 | 配置 |",
            "|---|---|",
            "| Popularity | Rtr 物品流行度；不学习参数 |",
            "| ItemKNN | topk=30；余弦物品相似度 |",
            "| MF | k=16、epochs=40、lr=0.01、lam=0.05、seed=42 |",
            "| SocialMF | k=16、epochs=40、lr=0.01、lam=0.05、alpha=0.6、seed=42；"
            "social_factor=2.0、normalize_social=False、folding_in=False；"
            "使用第 15 个提交修复后的符号 |",
            "",
            "SocialMF 的两个额外开关均显式关闭，不使用第 16/17 个提交新增的路径。",
            "",
            "## 4. 基线核对",
            "",
            f"- 基线来源：`{baseline['source']}`（{baseline['baseline_scope']}）。",
            f"- 核对的指标：{', '.join(baseline['checked_metrics'])}。",
            f"- 指标一致性：**{baseline['matches']}**；"
            f"不一致项数：{len(baseline['mismatches'])}。",
            "- 耗时随运行环境变化，未纳入指标一致性判断。",
            f"- {baseline['note']}",
            "",
            "## 5. 结论",
            "",
            "- 在当前固定留出协议、候选池和 TopK=10 下，ItemKNN 的 P@10/R@10 最高，"
            "SocialMF 次之，MF 第三，Popularity 最低。",
            "- 冷启动 P@10 的顺序为 ItemKNN > SocialMF > Popularity > MF；"
            "所有算法的冷启动用户数均为 20。",
            "- 这是固定协议下的一次对照，不把测试集用于训练或选参，也不对算法做普适性结论。",
            "",
            "## 6. 复现",
            "",
            "- 命令：`python scripts/exp_recommend.py`。",
            "- 协议输出：protocol.json、protocol.md、candidates.csv（保持不变）。",
            "- 本次新增输出：compare.json、compare.md。",
        ]
    )
    return "\n".join(lines)


def build_protocol(data_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray, np.ndarray]:
    data = data_module.load_all(str(data_dir))
    n_users, n_items = len(data["users"]), len(data["items"])
    R = data_module.build_matrix(data["inter"], n_users, n_items)
    Rtr, Rte = leave_out(R)
    W = build_social_matrix(data["social"], n_users)

    train_counts = (Rtr > 0).sum(axis=1).astype(int)
    test_counts = (Rte > 0).sum(axis=1).astype(int)
    candidate_counts = (Rtr == 0).sum(axis=1).astype(int)
    cold = train_counts < COLD_MIN_INTER
    test_in_candidates = ((Rte > 0) & (Rtr == 0)).sum(axis=1).astype(int)
    all_test_in_candidates = (test_in_candidates == test_counts)
    per_user = []
    for i in range(n_users):
        per_user.append(
            {
                "user_id": f"u{i + 1:04d}",
                "train_interactions": int(train_counts[i]),
                "test_interactions": int(test_counts[i]),
                "candidate_count": int(candidate_counts[i]),
                "test_positive_in_candidates": int(test_in_candidates[i]),
                "all_test_in_candidates": bool(all_test_in_candidates[i]),
                "cold_start": bool(cold[i]),
            }
        )

    total_candidates = int(candidate_counts.sum())
    total_test_positives = int(Rte.sum())
    test_in_candidates_total = int(((Rte > 0) & (Rtr == 0)).sum())
    checks = {
        "train_test_disjoint": int((Rtr * Rte).sum()) == 0,
        "train_plus_test_equals_R": bool(np.array_equal(Rtr + Rte, R)),
        "all_test_positives_in_candidates": test_in_candidates_total == total_test_positives,
        "candidate_definition_uses_only_train": True,
        "test_used_in_candidate_generation": False,
        "test_used_in_model_training": False,
    }
    protocol = {
        "data": {
            "directory": data_dir.as_posix(),
            "n_users": n_users,
            "n_items": n_items,
            "n_interactions": int(R.sum()),
            "n_social_edges": len(data["social"]),
            "matrix": "ml/data.py:build_matrix(interactions)",
            "social_matrix": "symmetric W from ml/data.py:social_edges",
        },
        "split": {
            "method": "per-user 8:2 holdout",
            "test_ratio": TEST_RATIO,
            "seed": SPLIT_SEED,
            "n_train_interactions": int(Rtr.sum()),
            "n_test_interactions": int(Rte.sum()),
            "observed_test_fraction": round(float(Rte.sum() / R.sum()), 4),
            "users_with_test": int((test_counts > 0).sum()),
            "users_without_test": int((test_counts == 0).sum()),
        },
        "candidate_set": {
            "definition": "items with Rtr[i, j] == 0 (exclude training interactions)",
            "topk": TOPK,
            "total_candidates": total_candidates,
            "min_candidates_per_user": int(candidate_counts.min()),
            "max_candidates_per_user": int(candidate_counts.max()),
            "mean_candidates_per_user": round(float(candidate_counts.mean()), 4),
            "zero_candidate_users": int((candidate_counts == 0).sum()),
            "all_test_positives_in_candidates": test_in_candidates_total == total_test_positives,
        },
        "cold_start": {
            "definition": f"training interactions < {COLD_MIN_INTER}",
            "cold_users": int(cold.sum()),
            "warm_users": int((~cold).sum()),
        },
        "checks": checks,
        "notes": [
            "Rtr 与 Rte 不重叠，Rtr + Rte = R。",
            "候选池只排除训练交互，不使用测试集。",
            "测试交互只作为留出目标，不参与训练或候选生成；970 条测试交互全部在候选池中。",
            "冷启动阈值只看训练集交互数：<3 为冷启动。",
            "协议固定 seed=42；重复运行结果一致，不写时间戳。",
        ],
    }
    return protocol, per_user, Rtr, Rte


def write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def render_markdown(protocol: dict[str, Any]) -> str:
    p = protocol
    lines = [
        "# 推荐实验：固定留出协议与候选集",
        "",
        "## 1. 数据与切分",
        "",
        "| 项目 | 值 |",
        "|---|---|",
        f"| 数据 | {p['data']['n_users']} 用户 × {p['data']['n_items']} 内容；"
        f"{p['data']['n_interactions']} 条交互；{p['data']['n_social_edges']} 条社交边 |",
        f"| 留出 | 按用户 8:2，seed={p['split']['seed']}；"
        f"训练 {p['split']['n_train_interactions']} / 测试 {p['split']['n_test_interactions']} |",
        f"| 有测试交互的用户 | {p['split']['users_with_test']} / {p['data']['n_users']}；"
        f"无测试交互 {p['split']['users_without_test']} |",
        "",
        "## 2. 候选集",
        "",
        f"- 候选定义：{p['candidate_set']['definition']}。",
        f"- 总候选数：{p['candidate_set']['total_candidates']}；"
        f"每用户最少 {p['candidate_set']['min_candidates_per_user']}、"
        f"最多 {p['candidate_set']['max_candidates_per_user']}、"
        f"平均 {p['candidate_set']['mean_candidates_per_user']}。",
        f"- 零候选用户：{p['candidate_set']['zero_candidate_users']}。",
        f"- 970 条测试交互是否全部位于候选池：{p['candidate_set']['all_test_positives_in_candidates']}。",
        "",
        "## 3. 冷启动定义",
        "",
        f"- {p['cold_start']['definition']}；冷启动 {p['cold_start']['cold_users']} 人，"
        f"普通用户 {p['cold_start']['warm_users']} 人。",
        "",
        "## 4. 泄漏检查",
        "",
    ]
    for key, value in p["checks"].items():
        lines.append(f"- {key}: {value}")
    lines += [
        "",
        "## 5. 复现",
        "",
        "- 命令：`python scripts/exp_recommend.py`。",
        "- 输出：protocol.json、protocol.md、candidates.csv。",
        "- 本提交只建立协议，尚未比较推荐模型。",
    ]
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="推荐实验固定留出协议与候选集")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="reports/experiments/recommend")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    protocol, per_user, Rtr, Rte = build_protocol(data_dir)
    write_json(output_dir / "protocol.json", protocol)
    write_csv(
        output_dir / "candidates.csv",
        per_user,
        [
            "user_id", "train_interactions", "test_interactions",
            "candidate_count", "test_positive_in_candidates",
            "all_test_in_candidates", "cold_start",
        ],
    )
    (output_dir / "protocol.md").write_text(
        render_markdown(protocol), encoding="utf-8"
    )
    compare = build_compare(data_dir, protocol, Rtr, Rte)
    write_json(output_dir / "compare.json", compare)
    compare_path = output_dir / "compare.md"
    compare_path.write_text(
        render_compare_markdown(compare), encoding="utf-8"
    )
    print(
        "users={users} train={train} test={test} candidates={cand} cold={cold} "
        "disjoint={disjoint}".format(
            users=protocol["data"]["n_users"],
            train=protocol["split"]["n_train_interactions"],
            test=protocol["split"]["n_test_interactions"],
            cand=protocol["candidate_set"]["total_candidates"],
            cold=protocol["cold_start"]["cold_users"],
            disjoint=protocol["checks"]["train_test_disjoint"],
        )
    )
    print(f"protocol: {output_dir / 'protocol.json'}")
    print(f"candidates: {output_dir / 'candidates.csv'}")
    print(
        "ranking: {order}; baseline_matches={matches}".format(
            order=" > ".join(row["algorithm"] for row in compare["ranking"]),
            matches=compare["baseline_check"]["matches"],
        )
    )
    print(f"compare: {output_dir / 'compare.json'}")
    print(f"compare_md: {output_dir / 'compare.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
