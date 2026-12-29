#!/usr/bin/env python3
"""复现 SocialMF 旧符号的冷启动 P@10=0.01，并分解冷启动瓶颈。

旧实现从 Git 历史 e1d7734:ml/recommend.py 取出，在独立模块中加载；
当前 ml/recommend.py 不修改。两者都使用第 25 个提交的 Rtr/Rte/W 和
8:2 留出协议，只比较固定参数下的结果。

输出：
    reports/experiments/recommend/socialmf_baseline.json
    reports/experiments/recommend/socialmf_baseline.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ML_DIR = PROJECT_ROOT / "ml"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (ML_DIR, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import data as data_module  # noqa: E402
import exp_recommend as protocol_module  # noqa: E402
import recommend as current_recommend  # noqa: E402

LEGACY_COMMIT = "e1d7734"
LEGACY_PATH = "ml/recommend.py"
LEGACY_REPORT_PATH = "reports/recommend.json"
CURRENT_REPORT_PATH = PROJECT_ROOT / "reports" / "recommend.json"
COMPARE_PATH = PROJECT_ROOT / "reports" / "experiments" / "recommend" / "compare.json"
NORMALIZE_PATH = PROJECT_ROOT / "reports" / "socialmf_normalize.json"
FOLDING_PATH = PROJECT_ROOT / "reports" / "socialmf_folding.json"
SEARCH_PATH = PROJECT_ROOT / "reports" / "experiments" / "recommend" / "socialmf_search.json"
COLD_MIN_INTER = 3
TOPK = 10
SOCIAL_MF_K = 16
SOCIAL_MF_EPOCHS = 40
SOCIAL_MF_LR = 0.01
SOCIAL_MF_LAM = 0.05
SOCIAL_MF_ALPHA = 0.6
SOCIAL_MF_SEED = 42


def git_output(args: Sequence[str], text: bool = False) -> str | bytes:
    return subprocess.check_output(
        ["git", "-C", str(PROJECT_ROOT), *args],
        text=text,
    )


def load_legacy_module() -> tuple[types.ModuleType, dict[str, Any]]:
    source_bytes = git_output(["show", f"{LEGACY_COMMIT}:{LEGACY_PATH}"])
    source_text = source_bytes.decode("utf-8")
    commit_full = git_output(["rev-parse", LEGACY_COMMIT], text=True).strip()
    blob_sha1 = git_output(
        ["rev-parse", f"{LEGACY_COMMIT}:{LEGACY_PATH}"], text=True
    ).strip()
    module = types.ModuleType("legacy_recommend_e1d7734")
    module.__file__ = f"<git:{LEGACY_COMMIT}:{LEGACY_PATH}>"
    exec(compile(source_text, module.__file__, "exec"), module.__dict__)
    info = {
        "commit": LEGACY_COMMIT,
        "commit_full": commit_full,
        "path": LEGACY_PATH,
        "git_blob_sha1": blob_sha1,
        "sha256": hashlib.sha256(source_bytes).hexdigest(),
        "bytes": len(source_bytes),
        "method": (
            "git show e1d7734:ml/recommend.py 后在独立 ModuleType 中加载；"
            "未修改当前 ml/recommend.py，也未用当前 SocialMF 冒充旧类"
        ),
        "old_social_update": "P_i += lr * alpha * diff",
        "current_social_update": "P_i -= lr * alpha * social_factor * diff",
        "old_has_social_factor": False,
        "old_has_normalize_social": False,
        "old_has_folding_in": False,
        "current_social_factor": 2.0,
        "note": (
            "旧源码没有 social_factor；旧/新差异包含符号反转和当前显式系数 2.0，"
            "本复现严格使用旧源码与当前默认实现。"
        ),
    }
    return module, info


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def social_dispersion(P: np.ndarray, W: np.ndarray) -> float:
    """unit27 同口径：边上加权平均平方距离。"""
    sq = ((P[:, None, :] - P[None, :, :]) ** 2).sum(axis=2)
    denom = float(W.sum())
    return float((W * sq).sum() / denom) if denom else 0.0


def cold_recall_at_k(
    R_train: np.ndarray,
    R_test: np.ndarray,
    S: np.ndarray,
    k: int = TOPK,
    min_inter: int = COLD_MIN_INTER,
) -> float:
    cold = np.where((R_train > 0).sum(axis=1) < min_inter)[0]
    if len(cold) == 0:
        return 0.0
    hit = 0.0
    for i in cold:
        cand = [
            j
            for j in np.argsort(S[i])[::-1]
            if R_train[i, j] == 0
        ][:k]
        hit += sum(R_test[i, j] for j in cand)
    total = float(R_test[cold].sum())
    return float(hit / total) if total else 0.0


def cold_interaction_stats(Rtr: np.ndarray) -> dict[str, Any]:
    counts = (Rtr > 0).sum(axis=1).astype(int)
    cold = counts < COLD_MIN_INTER
    warm = ~cold
    return {
        "cold_users": int(cold.sum()),
        "warm_users": int(warm.sum()),
        "cold_min": int(counts[cold].min()),
        "cold_max": int(counts[cold].max()),
        "cold_mean": round(float(counts[cold].mean()), 4),
        "cold_total": int(counts[cold].sum()),
        "cold_distribution": {
            str(value): int((counts[cold] == value).sum())
            for value in range(COLD_MIN_INTER)
        },
        "warm_mean": round(float(counts[warm].mean()), 4),
        "warm_total": int(counts[warm].sum()),
        "overall_mean": round(float(counts.mean()), 4),
        "warm_minus_cold_mean": round(float(counts[warm].mean() - counts[cold].mean()), 4),
        "warm_to_cold_mean_ratio": round(
            float(counts[warm].mean() / counts[cold].mean()), 4
        ),
    }


def neighbor_randomness_stats(
    P: np.ndarray, P0: np.ndarray, W: np.ndarray, cold_mask: np.ndarray
) -> dict[str, Any]:
    D = W.sum(axis=1)
    valid = cold_mask & (D > 0)
    P_cold = P[valid]
    neighbor_mean = (W[valid] @ P) / D[valid, None]
    dist_to_neighbor = np.linalg.norm(P_cold - neighbor_mean, axis=1)
    dist_to_init = np.linalg.norm(P_cold - P0[valid], axis=1)
    ratio = dist_to_neighbor / (dist_to_init + 1e-12)
    cosine = np.sum(P_cold * neighbor_mean, axis=1) / (
        np.linalg.norm(P_cold, axis=1) * np.linalg.norm(neighbor_mean, axis=1)
        + 1e-12
    )
    return {
        "cold_users": int(cold_mask.sum()),
        "cold_users_with_social_degree": int(valid.sum()),
        "cold_users_without_social_degree": int((cold_mask & (D == 0)).sum()),
        "mean_social_degree_cold": round(float(D[cold_mask].mean()), 4),
        "mean_social_degree_warm": round(float(D[~cold_mask].mean()), 4),
        "mean_neighbor_mean_distance": round(float(dist_to_neighbor.mean()), 6),
        "mean_init_distance": round(float(dist_to_init.mean()), 6),
        "mean_distance_ratio": round(float(ratio.mean()), 6),
        "mean_cosine_to_neighbor_mean": round(float(cosine.mean()), 6),
        "note": (
            "距离按 P_i 的欧氏范数计算；neighbor_mean 为 W_i 权重下邻居最终 P 的均值。"
            "distance_ratio 小于 1 表示最终 P_i 更接近邻居均值而不是随机初始化。"
        ),
    }


def run_socialmf(
    model: Any,
    Rtr: np.ndarray,
    Rte: np.ndarray,
    W: np.ndarray,
    P0: np.ndarray,
    cold_mask: np.ndarray,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model.fit(Rtr, W)
    scores = model.score(Rtr)
    elapsed = time.perf_counter() - t0
    cold_p10, cold_users = current_recommend.cold_start_users(
        Rtr, Rte, scores, TOPK, COLD_MIN_INTER
    )
    metrics = {
        "p@10": round(float(current_recommend.precision_at_k(Rtr, Rte, scores, TOPK)), 4),
        "r@10": round(float(current_recommend.recall_at_k(Rtr, Rte, scores, TOPK)), 4),
        "cold_p@10": round(float(cold_p10), 4),
        "cold_r@10": round(float(cold_recall_at_k(Rtr, Rte, scores, TOPK)), 4),
        "cold_users": int(cold_users),
        "warm_users": int((Rtr > 0).sum(axis=1).__ge__(COLD_MIN_INTER).sum()),
    }
    stats = {
        "metrics": metrics,
        "social_dispersion": round(social_dispersion(model.P_, W), 6),
        "mean_p_norm": round(float(np.linalg.norm(model.P_, axis=1).mean()), 6),
        "neighbor_diagnostics": neighbor_randomness_stats(
            model.P_, P0, W, cold_mask
        ),
        "fit_score_sec": round(float(elapsed), 4),
    }
    return stats


def basic_metrics(model: Any, Rtr: np.ndarray, Rte: np.ndarray) -> dict[str, Any]:
    scores = model.score(Rtr)
    cold_p10, cold_users = current_recommend.cold_start_users(
        Rtr, Rte, scores, TOPK, COLD_MIN_INTER
    )
    return {
        "p@10": round(float(current_recommend.precision_at_k(Rtr, Rte, scores, TOPK)), 4),
        "r@10": round(float(current_recommend.recall_at_k(Rtr, Rte, scores, TOPK)), 4),
        "cold_p@10": round(float(cold_p10), 4),
        "cold_users": int(cold_users),
    }


def current_report_values() -> dict[str, Any]:
    report = load_json(CURRENT_REPORT_PATH)
    return {
        "source": "reports/recommend.json",
        "socialmf": {
            key: report["socialmf"][key]
            for key in ("p@10", "r@10", "cold_p@10", "cold_users")
        },
        "mf": {
            key: report["mf"][key]
            for key in ("p@10", "r@10", "cold_p@10", "cold_users")
        },
    }


def legacy_report_values() -> dict[str, Any]:
    report = json.loads(
        git_output(["show", f"{LEGACY_COMMIT}:{LEGACY_REPORT_PATH}"]).decode("utf-8")
    )
    return {
        "source": f"{LEGACY_COMMIT}:{LEGACY_REPORT_PATH}",
        "socialmf": {
            key: report["socialmf"][key]
            for key in ("p@10", "r@10", "cold_p@10", "cold_users", "sec")
        },
        "mf": {
            key: report["mf"][key]
            for key in ("p@10", "r@10", "cold_p@10", "cold_users")
        },
    }


def build_report(data_dir: Path) -> dict[str, Any]:
    protocol, _rows, Rtr, Rte = protocol_module.build_protocol(data_dir)
    data = data_module.load_all(str(data_dir))
    W = protocol_module.build_social_matrix(data["social"], protocol["data"]["n_users"])
    P0 = np.random.default_rng(SOCIAL_MF_SEED).normal(
        0, 0.1, (protocol["data"]["n_users"], SOCIAL_MF_K)
    )
    cold_mask = (Rtr > 0).sum(axis=1) < COLD_MIN_INTER
    legacy_module, legacy_info = load_legacy_module()

    legacy_model = legacy_module.SocialMF(
        k=SOCIAL_MF_K,
        epochs=SOCIAL_MF_EPOCHS,
        lr=SOCIAL_MF_LR,
        lam=SOCIAL_MF_LAM,
        alpha=SOCIAL_MF_ALPHA,
        seed=SOCIAL_MF_SEED,
    )
    current_model = current_recommend.SocialMF(
        k=SOCIAL_MF_K,
        epochs=SOCIAL_MF_EPOCHS,
        lr=SOCIAL_MF_LR,
        lam=SOCIAL_MF_LAM,
        alpha=SOCIAL_MF_ALPHA,
        seed=SOCIAL_MF_SEED,
        social_factor=2.0,
        normalize_social=False,
        folding_in=False,
    )
    legacy_run = run_socialmf(legacy_model, Rtr, Rte, W, P0, cold_mask)
    current_run = run_socialmf(current_model, Rtr, Rte, W, P0, cold_mask)

    legacy_report = legacy_report_values()
    current_report = current_report_values()
    legacy_socialmf_15 = legacy_module.SocialMF(
        k=SOCIAL_MF_K,
        epochs=15,
        lr=SOCIAL_MF_LR,
        lam=SOCIAL_MF_LAM,
        alpha=SOCIAL_MF_ALPHA,
        seed=SOCIAL_MF_SEED,
    ).fit(Rtr, W)
    mf_15 = current_recommend.MF(
        k=16, epochs=15, lr=0.01, lam=0.05, seed=42
    ).fit(Rtr)
    mf = load_json(COMPARE_PATH)["results"]["mf"]
    normalize_report = load_json(NORMALIZE_PATH)
    folding_report = load_json(FOLDING_PATH)
    search_report = load_json(SEARCH_PATH)

    legacy_metrics = legacy_run["metrics"]
    current_metrics = current_run["metrics"]
    legacy_report_metrics = legacy_report["socialmf"]
    current_report_metrics = current_report["socialmf"]
    historical_same = all(
        legacy_metrics[key] == legacy_report_metrics[key]
        for key in ("p@10", "r@10", "cold_p@10", "cold_users")
    )
    current_same = all(
        current_metrics[key] == current_report_metrics[key]
        for key in ("p@10", "r@10", "cold_p@10", "cold_users")
    )

    decomposition = {
        "cold_start_interactions": cold_interaction_stats(Rtr),
        "neighbor_vector_randomness": {
            "legacy": legacy_run["neighbor_diagnostics"],
            "current": current_run["neighbor_diagnostics"],
            "social_degree_cold": round(float((W.sum(axis=1))[cold_mask].mean()), 4),
            "social_degree_warm": round(
                float((W.sum(axis=1))[~cold_mask].mean()), 4
            ),
            "note": (
                "20 个冷启动用户都有社交邻居（无零度用户），但自身训练交互仅 0—2 条；"
                "当前源码的 P 会被社交项拉向邻居均值，旧符号则把 P 推离邻居均值。"
                "距离比和余弦只说明向量被社交项改动的方向/幅度，不等于邻居偏好可靠。"
            ),
        },
        "sign_effect": {
            "legacy": {
                **legacy_metrics,
                "social_dispersion": legacy_run["social_dispersion"],
                "mean_p_norm": legacy_run["mean_p_norm"],
            },
            "current": {
                **current_metrics,
                "social_dispersion": current_run["social_dispersion"],
                "mean_p_norm": current_run["mean_p_norm"],
            },
            "delta_current_minus_legacy": {
                "p@10": round(current_metrics["p@10"] - legacy_metrics["p@10"], 4),
                "r@10": round(current_metrics["r@10"] - legacy_metrics["r@10"], 4),
                "cold_p@10": round(
                    current_metrics["cold_p@10"] - legacy_metrics["cold_p@10"], 4
                ),
                "cold_r@10": round(
                    current_metrics["cold_r@10"] - legacy_metrics["cold_r@10"], 4
                ),
                "social_dispersion": round(
                    current_run["social_dispersion"] - legacy_run["social_dispersion"],
                    6,
                ),
            },
            "initial_social_dispersion": round(social_dispersion(P0, W), 6),
            "note": (
                "旧源码是 P_i += lr*alpha*diff 且没有 social_factor；当前默认是 "
                "P_i -= lr*alpha*social_factor*diff，social_factor=2.0。"
                "因此这里的旧/新差异同时包含符号反转和显式 2.0 系数；"
                "没有把旧代码悄悄改成减号。"
            ),
        },
        "social_information_boundary": {
            "mf_no_social": {
                "p@10": mf["p@10"],
                "r@10": mf["r@10"],
                "cold_p@10": mf["cold_p@10"],
                "cold_users": mf["cold_users"],
            },
            "legacy_socialmf": {
                "p@10": legacy_metrics["p@10"],
                "r@10": legacy_metrics["r@10"],
                "cold_p@10": legacy_metrics["cold_p@10"],
            },
            "current_socialmf": {
                "p@10": current_metrics["p@10"],
                "r@10": current_metrics["r@10"],
                "cold_p@10": current_metrics["cold_p@10"],
            },
            "current_minus_mf_cold_p@10": round(
                current_metrics["cold_p@10"] - mf["cold_p@10"], 4
            ),
            "legacy_minus_mf_cold_p@10": round(
                legacy_metrics["cold_p@10"] - mf["cold_p@10"], 4
            ),
            "note": (
                "MF 无社交项时冷启动 P@10=0.02，当前 SocialMF 为 0.04，旧符号为 0.01。"
                "社交项只混合邻居隐向量、不新增交互；0.01 不能靠加社交正则解决，"
                "修复符号只把冷启动从 0.01 提到 0.04，仍不是可用水平的证明。"
            ),
        },
        "normalize_and_folding": {
            "current_default": {
                "p@10": current_metrics["p@10"],
                "r@10": current_metrics["r@10"],
                "cold_p@10": current_metrics["cold_p@10"],
            },
            "normalize_social_true": normalize_report["normalize_social_true"],
            "normalize_social_false": normalize_report["normalize_social_false"],
            "folding_in_true": folding_report["folding_in_true"],
            "folding_in_false": folding_report["folding_in_false"],
            "normalize_delta_cold": normalize_report["delta"]["cold_p@10"],
            "folding_delta_cold": folding_report["delta"]["cold_p@10"],
            "note": (
                "normalize_social=True 的冷启动 P@10=0.02，低于默认 0.04；"
                "folding_in=True 为 0.035，也低于 0.04。"
                "两者都没有优于修复后的默认实现；折叠只补邻居向量，"
                "度归一化只改步长，都不增加冷启动用户的交互信息。"
            ),
        },
        "search_unit27": {
            "best_by_p10": search_report["best_by_p10"],
            "best_by_cold": search_report["best_by_cold"],
            "note": (
                "第 27 个提交的最佳冷启动 P@10 是 a0.3_k32_n0 的 0.045，"
                "只比默认 0.04 高 0.005；最佳整体 P@10 为 a0.6_k32_n0 的 0.2037，"
                "冷启动仍为 0.04。alpha/k 搜索没有提供突破。"
            ),
        },
    }

    report = {
        "protocol": protocol,
        "legacy_source": legacy_info,
        "historical_reference": {
            "legacy_report": legacy_report,
            "current_report": current_report,
            "legacy_report_vs_run": {
                "historical_metrics": legacy_report_metrics,
                "current_protocol_rerun": legacy_metrics,
                "matches": historical_same,
                "cold_p@10_matches": (
                    legacy_metrics["cold_p@10"]
                    == legacy_report_metrics["cold_p@10"]
                ),
                "note": (
                    "历史报告与当前协议重跑分别列出；当前协议重跑值以 runs.legacy 为准，"
                    "不把历史报告的总体 P@10/R@10 直接替换为重跑值。"
                ),
            },
            "current_report_vs_run": {
                "report_metrics": current_report_metrics,
                "run_metrics": current_metrics,
                "matches": current_same,
            },
            "historical_epoch_diagnostic": {
                "note": (
                    "历史报告没有记录 epochs。旧 SocialMF 与未改动的 MF 在 15 个 epoch 下"
                    "同时复现历史报告的 0.1569/0.5175 与 0.1659/0.5474；"
                    "在 #25 的 40 epoch 口径下，旧 SocialMF 的整体值是 0.1422/0.4691。"
                    "因此历史报告与当前协议重跑的整体差异主要对应 15 vs 40 epoch，"
                    "不是本次旧源码加载错误；两者的冷启动 P@10 都是 0.01。"
                ),
                "legacy_socialmf_epochs_15": {
                    **basic_metrics(legacy_socialmf_15, Rtr, Rte),
                },
                "mf_epochs_15": basic_metrics(mf_15, Rtr, Rte),
                "historical_report_socialmf": {
                    key: legacy_report_metrics[key]
                    for key in ("p@10", "r@10", "cold_p@10")
                },
                "historical_report_mf": {
                    key: legacy_report["mf"][key]
                    for key in ("p@10", "r@10", "cold_p@10")
                },
                "current_report_mf": {
                    key: current_report["mf"][key]
                    for key in ("p@10", "r@10", "cold_p@10")
                },
                "current_protocol_legacy_40": {
                    key: legacy_metrics[key]
                    for key in ("p@10", "r@10", "cold_p@10")
                },
            },
        },
        "runs": {
            "legacy": {
                "version": "legacy_e1d7734",
                "source": "git e1d7734:ml/recommend.py",
                "social_update": "P_i += lr * alpha * diff",
                "params": {
                    "k": SOCIAL_MF_K,
                    "epochs": SOCIAL_MF_EPOCHS,
                    "lr": SOCIAL_MF_LR,
                    "lam": SOCIAL_MF_LAM,
                    "alpha": SOCIAL_MF_ALPHA,
                    "seed": SOCIAL_MF_SEED,
                    "social_factor": None,
                    "normalize_social": None,
                    "folding_in": None,
                },
                **legacy_run,
            },
            "current": {
                "version": "current_unit15_default",
                "source": "ml/recommend.py",
                "social_update": "P_i -= lr * alpha * social_factor * diff",
                "params": {
                    "k": SOCIAL_MF_K,
                    "epochs": SOCIAL_MF_EPOCHS,
                    "lr": SOCIAL_MF_LR,
                    "lam": SOCIAL_MF_LAM,
                    "alpha": SOCIAL_MF_ALPHA,
                    "seed": SOCIAL_MF_SEED,
                    "social_factor": 2.0,
                    "normalize_social": False,
                    "folding_in": False,
                },
                **current_run,
            },
        },
        "decomposition": decomposition,
        "conclusion": {
            "legacy_0.01_reproduced": legacy_metrics["cold_p@10"] == 0.01,
            "current_0.04_matches_baseline": current_same
            and current_metrics["cold_p@10"] == 0.04,
            "legacy_current_protocol_p@10": legacy_metrics["p@10"],
            "historical_reported_p@10": legacy_report_metrics["p@10"],
            "current_protocol_p@10": current_metrics["p@10"],
            "cold_start_still_weak": current_metrics["cold_p@10"] == 0.04,
            "not_solved": True,
            "next_step_reserved_for": "#29",
            "summary": (
                "旧符号在 #25 协议下复现冷启动 P@10=0.01；修复后的默认实现为 0.04。"
                "冷启动用户只有 0—2 条训练交互，社交项只做 L-P 平滑，不新增交互；"
                "旧符号把邻居推远，当前修复把冷启动拉回一部分，但 MF 无社交时也只有 0.02。"
                "normalize_social=True=0.02、folding_in=True=0.035 都没有优于 0.04，"
                "#27 的最佳冷启动 0.045 也只是有限改善，0.04 不是已解决冷启动。"
            ),
        },
        "reproduction": {
            "command": "python scripts/exp_socialmf_baseline.py",
            "legacy_source_command": "git show e1d7734:ml/recommend.py",
            "legacy_report_command": "git show e1d7734:reports/recommend.json",
            "current_report": "reports/recommend.json",
        },
        "notes": [
            "旧实现从 Git 历史 e1d7734:ml/recommend.py 动态加载，当前 ml/recommend.py 未被修改。",
            "旧模型没有 normalize_social/folding_in，也没有显式 social_factor；旧符号是加号。",
            "两次重跑共用第 25 个提交的 Rtr/Rte/W、候选池、TopK=10 和冷启动定义。",
            "测试集只用于固定评估，不参与旧/新模型选择；没有调参。",
            "历史报告与当前协议重跑分开记录；历史总体 .1569/.5175 不能替代本次重跑值。",
            "历史报告整体指标与 15 epoch 的旧 SocialMF/MF 同时吻合；#25 协议按计划使用 40 epoch，"
            "因此旧代码重跑的整体值是 .1422/.4691，冷启动 .01 在两者均复现。",
            "第 27 个提交的搜索仅在固定 holdout 上诊断，不是 K 折或跨数据集结论。",
            "本提交不实现第 29 个提交的邻居折叠加权/热门兜底等改进。",
            "报告不写运行时间戳。",
        ],
    }
    return report


def render_markdown(report: dict[str, Any]) -> str:
    runs = report["runs"]
    legacy = runs["legacy"]
    current = runs["current"]
    legacy_metrics = legacy["metrics"]
    current_metrics = current["metrics"]
    historical = report["historical_reference"]
    decomposition = report["decomposition"]
    conclusion = report["conclusion"]
    lines = [
        "# SocialMF 旧符号冷启动复现与原因分解",
        "",
        "## 1. 旧实现来源",
        "",
        f"- 来源 commit：`{report['legacy_source']['commit']}`（完整 `{report['legacy_source']['commit_full']}`）。",
        f"- 路径：`{report['legacy_source']['path']}`；Git blob SHA1：`{report['legacy_source']['git_blob_sha1']}`。",
        f"- 文件 SHA256：`{report['legacy_source']['sha256']}`。",
        f"- 加载方式：{report['legacy_source']['method']}。",
        f"- 旧社交更新：`{report['legacy_source']['old_social_update']}`；"
        f"当前默认：`{report['legacy_source']['current_social_update']}`。",
        f"- {report['legacy_source']['note']}",
        "",
        "## 2. 复现表",
        "",
        "| 版本 | 来源 | P@10 | R@10 | 冷启动 P@10 | 冷启动 R@10 | 社交 dispersion |",
        "|---|---|---:|---:|---:|---:|---:|",
        (
            f"| 历史旧报告 | `{historical['legacy_report']['source']}` | "
            f"{historical['legacy_report']['socialmf']['p@10']} | "
            f"{historical['legacy_report']['socialmf']['r@10']} | "
            f"{historical['legacy_report']['socialmf']['cold_p@10']} | — | — |"
        ),
        (
            f"| 旧代码当前协议重跑 | git e1d7734 | {legacy_metrics['p@10']:.4f} | "
            f"{legacy_metrics['r@10']:.4f} | {legacy_metrics['cold_p@10']:.4f} | "
            f"{legacy_metrics['cold_r@10']:.4f} | {legacy['social_dispersion']:.6f} |"
        ),
        (
            f"| 当前修复重跑 | ml/recommend.py | {current_metrics['p@10']:.4f} | "
            f"{current_metrics['r@10']:.4f} | {current_metrics['cold_p@10']:.4f} | "
            f"{current_metrics['cold_r@10']:.4f} | {current['social_dispersion']:.6f} |"
        ),
        (
            f"| 当前报告 | `{historical['current_report']['source']}` | "
            f"{historical['current_report']['socialmf']['p@10']} | "
            f"{historical['current_report']['socialmf']['r@10']} | "
            f"{historical['current_report']['socialmf']['cold_p@10']} | — | — |"
        ),
        "",
        (
            f"历史报告 vs 当前协议旧代码重跑的指标一致："
            f"**{historical['legacy_report_vs_run']['matches']}**"
            f"（冷启动 P@10 仍一致）。"
            "历史报告的总体 0.1569/0.5175 与当前协议重跑分开保留，"
            "不把历史数字替代重跑结果。"
        ),
        (
            f"当前报告 vs 当前修复重跑一致："
            f"**{historical['current_report_vs_run']['matches']}**；"
            f"当前冷启动 P@10={current_metrics['cold_p@10']:.4f}。"
        ),
        "",
        "历史报告中的旧 SocialMF：P@10=0.1569、R@10=0.5175、冷启动 P@10=0.01。"
        "本次当前协议旧代码重跑：P@10="
        f"{legacy_metrics['p@10']:.4f}、R@10={legacy_metrics['r@10']:.4f}、"
        f"冷启动 P@10={legacy_metrics['cold_p@10']:.4f}。",
        "",
        "### 2.1 历史报告与 40 epoch 重跑为何不同",
        "",
        "历史报告没有记录 epochs。下面的诊断显示，历史报告整体 0.1569/0.5175 "
        "对应旧 SocialMF 的 15 epoch 结果；同一历史报告中的 MF 0.1659/0.5474 "
        "也由 MF 的 15 epoch 复现。当前第 25 个协议重跑使用 40 epoch，"
        "旧 SocialMF 得到 0.1422/0.4691，当前修复得到 0.1959/0.6464。"
        "两个 epoch 下旧 SocialMF 的冷启动 P@10 都是 0.01。",
        "",
        "| 诊断 | P@10 | R@10 | 冷启动 P@10 |",
        "|---|---:|---:|---:|",
        (
            f"| 历史报告旧 SocialMF | {historical['legacy_report']['socialmf']['p@10']} | "
            f"{historical['legacy_report']['socialmf']['r@10']} | "
            f"{historical['legacy_report']['socialmf']['cold_p@10']} |"
        ),
        (
            f"| 旧 SocialMF，15 epoch | "
            f"{historical['historical_epoch_diagnostic']['legacy_socialmf_epochs_15']['p@10']} | "
            f"{historical['historical_epoch_diagnostic']['legacy_socialmf_epochs_15']['r@10']} | "
            f"{historical['historical_epoch_diagnostic']['legacy_socialmf_epochs_15']['cold_p@10']} |"
        ),
        (
            f"| 旧 SocialMF，40 epoch（#25 协议） | "
            f"{historical['historical_epoch_diagnostic']['current_protocol_legacy_40']['p@10']} | "
            f"{historical['historical_epoch_diagnostic']['current_protocol_legacy_40']['r@10']} | "
            f"{historical['historical_epoch_diagnostic']['current_protocol_legacy_40']['cold_p@10']} |"
        ),
        (
            f"| 历史报告 MF | {historical['historical_epoch_diagnostic']['historical_report_mf']['p@10']} | "
            f"{historical['historical_epoch_diagnostic']['historical_report_mf']['r@10']} | "
            f"{historical['historical_epoch_diagnostic']['historical_report_mf']['cold_p@10']} |"
        ),
        (
            f"| MF，15 epoch | {historical['historical_epoch_diagnostic']['mf_epochs_15']['p@10']} | "
            f"{historical['historical_epoch_diagnostic']['mf_epochs_15']['r@10']} | "
            f"{historical['historical_epoch_diagnostic']['mf_epochs_15']['cold_p@10']} |"
        ),
        (
            f"| 当前报告 MF（40 epoch） | "
            f"{historical['historical_epoch_diagnostic']['current_report_mf']['p@10']} | "
            f"{historical['historical_epoch_diagnostic']['current_report_mf']['r@10']} | "
            f"{historical['historical_epoch_diagnostic']['current_report_mf']['cold_p@10']} |"
        ),
        "",
        "因此，历史报告与当前协议重跑的整体差异主要是历史报告使用了 15 个 epoch、"
        "本次按计划使用 40 个 epoch；旧源码加载并未改变旧符号，且 0.01 冷启动在两种 "
        "epoch 下都能复现。报告保留历史值和重跑值，不把两者合并。",
        "",
        "## 3. 原因分解",
        "",
        "### 3.1 冷启动用户的训练交互量",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| 冷启动用户 | {decomposition['cold_start_interactions']['cold_users']} |",
        (
            f"| 冷启动交互 0/1/2 分布 | "
            f"{decomposition['cold_start_interactions']['cold_distribution']} |"
        ),
        f"| 冷启动均值 | {decomposition['cold_start_interactions']['cold_mean']} |",
        f"| 普通用户均值 | {decomposition['cold_start_interactions']['warm_mean']} |",
        f"| 均值差（普通-冷启动） | {decomposition['cold_start_interactions']['warm_minus_cold_mean']} |",
        f"| 均值比（普通/冷启动） | {decomposition['cold_start_interactions']['warm_to_cold_mean_ratio']} |",
        "",
        (
            "冷启动用户 20 人，训练交互只有 0—2 条、均值 1.45；普通用户均值 "
            f"{decomposition['cold_start_interactions']['warm_mean']}，冷启动只有普通用户约 "
            f"1/{decomposition['cold_start_interactions']['warm_to_cold_mean_ratio']} 的交互量。"
        ),
        "",
        "### 3.2 邻居向量与随机初始化",
        "",
        "| 版本 | 最终 P 到邻居均值距离 | 到随机初始化距离 | 距离比 | 余弦 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in (("旧符号", legacy), ("当前修复", current)):
        n = row["neighbor_diagnostics"]
        lines.append(
            f"| {name} | {n['mean_neighbor_mean_distance']:.6f} | "
            f"{n['mean_init_distance']:.6f} | {n['mean_distance_ratio']:.6f} | "
            f"{n['mean_cosine_to_neighbor_mean']:.6f} |"
        )
    lines.extend(
        [
            "",
            (
                "20 个冷启动用户都有社交邻居（平均度 "
                f"{decomposition['neighbor_vector_randomness']['social_degree_cold']}），"
                "但其自身只有 0—2 条交互。当前修复下 P 更接近邻居均值；"
                "旧符号下 P 更偏离邻居均值。距离/余弦只说明向量被社交项拉近或推远，"
                "不能证明邻居向量是可靠偏好；冷启动任务仍缺少自身交互信息。"
            ),
            "",
            "### 3.3 旧/新符号与社交项平滑",
            "",
            "| 版本 | P@10 | R@10 | 冷启动 P@10 | 冷启动 R@10 | mean ||P|| | social dispersion |",
            "|---|---:|---:|---:|---:|---:|---:|",
            (
                f"| 旧符号 | {legacy_metrics['p@10']:.4f} | {legacy_metrics['r@10']:.4f} | "
                f"{legacy_metrics['cold_p@10']:.4f} | {legacy_metrics['cold_r@10']:.4f} | "
                f"{legacy['mean_p_norm']:.6f} | {legacy['social_dispersion']:.6f} |"
            ),
            (
                f"| 当前修复 | {current_metrics['p@10']:.4f} | {current_metrics['r@10']:.4f} | "
                f"{current_metrics['cold_p@10']:.4f} | {current_metrics['cold_r@10']:.4f} | "
                f"{current['mean_p_norm']:.6f} | {current['social_dispersion']:.6f} |"
            ),
            "",
            (
                f"修复后相对旧符号：整体 P@10 提升 "
                f"{decomposition['sign_effect']['delta_current_minus_legacy']['p@10']:+.4f}，"
                f"R@10 提升 {decomposition['sign_effect']['delta_current_minus_legacy']['r@10']:+.4f}，"
                f"冷启动 P@10 提升 {decomposition['sign_effect']['delta_current_minus_legacy']['cold_p@10']:+.4f}，"
                f"冷启动 R@10 提升 {decomposition['sign_effect']['delta_current_minus_legacy']['cold_r@10']:+.4f}。"
            ),
            (
                f"初始社交 dispersion 为 {decomposition['sign_effect']['initial_social_dispersion']:.6f}；"
                f"旧符号为 {legacy['social_dispersion']:.6f}，当前修复为 {current['social_dispersion']:.6f}。"
                "旧符号把邻居推远，当前修复把邻居拉近；dispersion 的变化与符号方向一致。"
                "注意旧源码没有 social_factor，当前默认显式使用 social_factor=2.0，"
                "因此旧/新是完整实现差异，不是单独只改了一个负号。"
            ),
            "",
            "### 3.4 社交项的信息边界",
            "",
            (
                f"- MF（无社交项）：整体 P@10={decomposition['social_information_boundary']['mf_no_social']['p@10']}，"
                f"R@10={decomposition['social_information_boundary']['mf_no_social']['r@10']}，"
                f"冷启动 P@10={decomposition['social_information_boundary']['mf_no_social']['cold_p@10']}。"
            ),
            (
                f"- 当前 SocialMF：冷启动 P@10={decomposition['social_information_boundary']['current_socialmf']['cold_p@10']}；"
                f"旧符号 SocialMF：冷启动 P@10={decomposition['social_information_boundary']['legacy_socialmf']['cold_p@10']}。"
            ),
            (
                f"- 当前 SocialMF 相对 MF 的冷启动提升："
                f"{decomposition['social_information_boundary']['current_minus_mf_cold_p@10']:+.4f}；"
                f"旧符号相对 MF：{decomposition['social_information_boundary']['legacy_minus_mf_cold_p@10']:+.4f}。"
            ),
            "- 社交项只做邻居隐向量的 L-P 平滑，不能新增冷启动用户的交互信号；0.01 也不是靠加社交正则解决的。",
            "",
            "### 3.5 normalize、folding-in 与第 27 个提交的搜索",
            "",
            "| 方案 | 整体 P@10 | 整体 R@10 | 冷启动 P@10 |",
            "|---|---:|---:|---:|",
            (
                f"| 当前默认 | {current_metrics['p@10']:.4f} | {current_metrics['r@10']:.4f} | "
                f"{current_metrics['cold_p@10']:.4f} |"
            ),
            (
                f"| normalize_social=True | {decomposition['normalize_and_folding']['normalize_social_true']['p@10']} | "
                f"{decomposition['normalize_and_folding']['normalize_social_true']['r@10']} | "
                f"{decomposition['normalize_and_folding']['normalize_social_true']['cold_p@10']} |"
            ),
            (
                f"| folding_in=True | {decomposition['normalize_and_folding']['folding_in_true']['p@10']} | "
                f"{decomposition['normalize_and_folding']['folding_in_true']['r@10']} | "
                f"{decomposition['normalize_and_folding']['folding_in_true']['cold_p@10']} |"
            ),
            (
                f"| 第 27 个搜索最佳冷启动 | "
                f"{decomposition['search_unit27']['best_by_cold']['p@10']} | "
                f"{decomposition['search_unit27']['best_by_cold']['r@10']} | "
                f"{decomposition['search_unit27']['best_by_cold']['cold_p@10']} |"
            ),
            "",
            (
                "normalize_social=True 的冷启动 0.02 低于当前默认 0.04，"
                "folding_in=True 的 0.035 也低于 0.04；第 27 个提交最佳冷启动 0.045，"
                "只比 0.04 高 0.005，属于有限改善。它们都没有突破冷交互信息不足的瓶颈。"
            ),
            "",
            "## 4. 结论",
            "",
            conclusion["summary"],
            "",
            "旧基线 0.01 可由历史实现复现；修复后默认是 0.04。"
            "0.04 不是冷启动已解决：低交互、随机初始化和社交项只平滑共同限制了它，"
            "normalize、folding-in 和现有 alpha/k 搜索都没有提供突破。第 29 个提交的改进留待下一单元。",
            "",
            "## 5. 0.01/0.04 如何得到",
            "",
            "```bash",
            "# 旧实现：从历史提交取出并通过脚本在隔离模块运行",
            "git show e1d7734:ml/recommend.py",
            "git show e1d7734:reports/recommend.json",
            "python scripts/exp_socialmf_baseline.py",
            "```",
            "",
            "脚本中：旧实现读取 `e1d7734:ml/recommend.py`，用旧 SocialMF 在 #25 的 "
            "`Rtr/Rte/W` 上以 k=16/epochs=40/lr=0.01/lam=0.05/alpha=0.6/seed=42 重跑；"
            "当前实现使用 `ml/recommend.py` 的 SocialMF，显式关闭 normalize_social 与 folding_in。"
            "两个版本都只评估一次，测试集不参与选参。",
            "",
            "来源：protocol.json、compare.json、socialmf_search.json、"
            "reports/socialmf_normalize.json、reports/socialmf_folding.json、reports/recommend.json；"
            "旧报告与旧源码来自 e1d7734。",
        ]
    )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="复现 SocialMF 旧符号冷启动 P@10=0.01 并分解原因"
    )
    parser.add_argument("--data-dir", default="data")
    parser.add_argument(
        "--output-dir", default="reports/experiments/recommend"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    report = build_report(data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "socialmf_baseline.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (output_dir / "socialmf_baseline.md").write_text(
        render_markdown(report), encoding="utf-8", newline="\n"
    )
    print(
        "legacy={legacy_p}/{legacy_cold} current={current_p}/{current_cold} "
        "legacy_report_matches={legacy_match} current_report_matches={current_match}".format(
            legacy_p=report["runs"]["legacy"]["metrics"]["p@10"],
            legacy_cold=report["runs"]["legacy"]["metrics"]["cold_p@10"],
            current_p=report["runs"]["current"]["metrics"]["p@10"],
            current_cold=report["runs"]["current"]["metrics"]["cold_p@10"],
            legacy_match=report["historical_reference"]["legacy_report_vs_run"]["matches"],
            current_match=report["historical_reference"]["current_report_vs_run"]["matches"],
        )
    )
    print(f"json: {output_dir / 'socialmf_baseline.json'}")
    print(f"markdown: {output_dir / 'socialmf_baseline.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
