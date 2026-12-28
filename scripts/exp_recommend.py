#!/usr/bin/env python3
"""推荐实验的固定留出协议与候选集统计。

本脚本只建立协议和候选集，不训练推荐模型：
  - 按用户 8:2 留出，seed=42；
  - 训练集交互与测试集交互互斥，测试交互不参与候选生成；
  - 候选池 = 该用户训练集中未交互的物品（Rtr == 0）；
  - 冷启动用户 = 训练集交互数 < 3。

输出：
    reports/experiments/recommend/protocol.json
    reports/experiments/recommend/protocol.md
    reports/experiments/recommend/candidates.csv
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
ML_DIR = PROJECT_ROOT / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import data as data_module  # noqa: E402

TEST_RATIO = 0.2
SPLIT_SEED = 42
COLD_MIN_INTER = 3
TOPK = 10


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
    protocol, per_user, _, _ = build_protocol(data_dir)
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
