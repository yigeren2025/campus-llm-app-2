#!/usr/bin/env python3
"""汇总逻辑回归与 KNN/NB/决策树的完整搜索日志。

用法：
    python scripts/exp_supervised_summary.py

只读：
  - reports/experiments/supervised/lr_search_summary.csv
  - reports/experiments/supervised/models_search_summary.csv
  - reports/experiments/supervised/lr_search.json
  - reports/experiments/supervised/models_search.json

输出：
  - reports/experiments/supervised/summary.csv
  - reports/experiments/supervised/summary.json
  - reports/experiments/supervised/summary.md

不重新训练模型、不修改上游日志、不使用测试集重新选参。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SEARCH_DIR = PROJECT_ROOT / "reports" / "experiments" / "supervised"
LR_SUMMARY = SEARCH_DIR / "lr_search_summary.csv"
MODELS_SUMMARY = SEARCH_DIR / "models_search_summary.csv"
LR_JSON = SEARCH_DIR / "lr_search.json"
MODELS_JSON = SEARCH_DIR / "models_search.json"
VALIDATION_TOP_PRECISION = 4
TOP_GROUP_VALUE = 0.9152
LOW_SCORE_THRESHOLD = 0.80


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def as_float(value: str) -> float:
    return float(value)


def as_bool(value: str) -> bool:
    return value.strip().lower() in {"true", "1", "yes"}


def optional_int(value: str) -> int | None:
    return int(value) if value.strip() else None


def fmt_optional(value: float | None, digits: int) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def lr_params(row: dict[str, str]) -> tuple[dict[str, Any], str]:
    params = {"lr": as_float(row["lr"]), "l2": as_float(row["l2"])}
    text = f"lr={params['lr']};l2={params['l2']}"
    return params, text


def model_params(row: dict[str, str]) -> tuple[dict[str, Any], str]:
    params: dict[str, Any] = {}
    pieces = []
    if row["k"].strip():
        params["k"] = int(row["k"])
        pieces.append(f"k={params['k']}")
    if row["max_depth"].strip():
        params["max_depth"] = int(row["max_depth"])
        pieces.append(f"max_depth={params['max_depth']}")
    return params, (";".join(pieces) if pieces else "none")


def base_candidate(
    *,
    source_path: Path,
    source_row: int,
    model: str,
    config_id: str,
    params: dict[str, Any],
    params_text: str,
    lr: float | None,
    l2: float | None,
    k: int | None,
    max_depth: int | None,
    mean_accuracy: float,
    mean_macro_f1: float,
    std_macro_f1: float,
    mean_sec: float,
    selected_for_model: bool,
    test_accuracy: float | None,
    test_macro_f1: float | None,
    test_source_path: Path | None,
    test_source_location: str | None,
) -> dict[str, Any]:
    return {
        "source_file": display_path(source_path),
        "source_row": source_row,
        "model": model,
        "config_id": config_id,
        "params": params,
        "params_text": params_text,
        "lr": lr,
        "l2": l2,
        "k": k,
        "max_depth": max_depth,
        "mean_accuracy": mean_accuracy,
        "mean_macro_f1": mean_macro_f1,
        "std_macro_f1": std_macro_f1,
        "mean_sec": mean_sec,
        "validation_rank": None,
        "validation_best": False,
        "selected_for_model": selected_for_model,
        "test_accuracy": test_accuracy,
        "test_macro_f1": test_macro_f1,
        "test_source_file": display_path(test_source_path) if test_source_path else None,
        "test_source_path": test_source_location,
    }


def build_candidates() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    lr_rows = read_csv(LR_SUMMARY)
    model_rows = read_csv(MODELS_SUMMARY)
    lr_report = read_json(LR_JSON)
    models_report = read_json(MODELS_JSON)
    lr_final = lr_report["final_test"]
    model_final = models_report["final_test_by_model"]

    candidates: list[dict[str, Any]] = []
    for source_row, row in enumerate(lr_rows, 1):
        selected = as_bool(row["selected"])
        test_accuracy = None
        test_macro_f1 = None
        test_location = None
        if selected and lr_final.get("config_id") == row["config_id"]:
            test_accuracy = float(lr_final["accuracy"])
            test_macro_f1 = float(lr_final["macro_f1"])
            test_location = "final_test"
        params, params_text = lr_params(row)
        candidates.append(
            base_candidate(
                source_path=LR_SUMMARY,
                source_row=source_row,
                model="LogisticRegression",
                config_id=row["config_id"],
                params=params,
                params_text=params_text,
                lr=as_float(row["lr"]),
                l2=as_float(row["l2"]),
                k=None,
                max_depth=None,
                mean_accuracy=as_float(row["mean_accuracy"]),
                mean_macro_f1=as_float(row["mean_macro_f1"]),
                std_macro_f1=as_float(row["std_macro_f1"]),
                mean_sec=as_float(row["mean_sec"]),
                selected_for_model=selected,
                test_accuracy=test_accuracy,
                test_macro_f1=test_macro_f1,
                test_source_path=LR_JSON if test_location else None,
                test_source_location=test_location,
            )
        )

    for source_row, row in enumerate(model_rows, 1):
        selected = as_bool(row["selected"])
        test_accuracy = None
        test_macro_f1 = None
        test_location = None
        final = model_final.get(row["model"])
        if selected and final is not None and final.get("config_id") == row["config_id"]:
            test_accuracy = float(final["accuracy"])
            test_macro_f1 = float(final["macro_f1"])
            test_location = f"final_test_by_model.{row['model']}"
        params, params_text = model_params(row)
        candidates.append(
            base_candidate(
                source_path=MODELS_SUMMARY,
                source_row=source_row,
                model=row["model"],
                config_id=row["config_id"],
                params=params,
                params_text=params_text,
                lr=None,
                l2=None,
                k=optional_int(row["k"]),
                max_depth=optional_int(row["max_depth"]),
                mean_accuracy=as_float(row["mean_accuracy"]),
                mean_macro_f1=as_float(row["mean_macro_f1"]),
                std_macro_f1=as_float(row["std_macro_f1"]),
                mean_sec=as_float(row["mean_sec"]),
                selected_for_model=selected,
                test_accuracy=test_accuracy,
                test_macro_f1=test_macro_f1,
                test_source_path=MODELS_JSON if test_location else None,
                test_source_location=test_location,
            )
        )

    candidates.sort(
        key=lambda item: (
            -item["mean_macro_f1"],
            item["std_macro_f1"],
            item["mean_sec"],
            item["model"],
            item["config_id"],
        )
    )
    for rank, candidate in enumerate(candidates, 1):
        candidate["validation_rank"] = rank

    top_value = round(max(c["mean_macro_f1"] for c in candidates), VALIDATION_TOP_PRECISION)
    top_members = [
        c for c in candidates
        if round(c["mean_macro_f1"], VALIDATION_TOP_PRECISION) == top_value
    ]
    for candidate in candidates:
        candidate["validation_best"] = candidate in top_members

    sources = []
    for path, rows, role in (
        (LR_SUMMARY, lr_rows, "LogisticRegression validation summary"),
        (MODELS_SUMMARY, model_rows, "KNN/DecisionTree/GaussianNB validation summary"),
    ):
        lines = path.read_text(encoding="utf-8").splitlines()
        sources.append(
            {
                "file": display_path(path),
                "rows": len(rows),
                "line_count": len(lines),
                "role": role,
            }
        )

    lr_lines = LR_JSON.read_text(encoding="utf-8").splitlines()
    models_lines = MODELS_JSON.read_text(encoding="utf-8").splitlines()
    test_sources = [
        {
            "file": display_path(LR_JSON),
            "path": "final_test",
            "records": 1,
            "line_count": len(lr_lines),
            "role": "LogisticRegression final test metrics",
        },
        {
            "file": display_path(MODELS_JSON),
            "path": "final_test_by_model",
            "records": len(model_final),
            "line_count": len(models_lines),
            "role": "KNN/DecisionTree/GaussianNB final test metrics",
        },
    ]

    return candidates, {
        "top_value": top_value,
        "top_members": top_members,
        "sources": sources,
        "test_sources": test_sources,
        "lr_report": lr_report,
        "models_report": models_report,
    }


def build_selection_reason(
    candidates: list[dict[str, Any]], top_members: list[dict[str, Any]], recommended: dict[str, Any]
) -> str:
    lr_top = [c for c in top_members if c["model"] == "LogisticRegression"]
    selected_lr = next(c for c in candidates if c["model"] == "LogisticRegression" and c["selected_for_model"])
    selected_dt = next(c for c in candidates if c["model"] == "DecisionTree" and c["selected_for_model"])
    selected_knn = next(c for c in candidates if c["model"] == "KNN" and c["selected_for_model"])
    lr_raw_top = max(c["mean_macro_f1"] for c in lr_top)
    raw_gap = lr_raw_top - recommended["mean_macro_f1"]
    test_macro = recommended["test_macro_f1"]
    best_test = max(
        c["test_macro_f1"] for c in candidates if c["test_macro_f1"] is not None
    )
    return (
        f"GaussianNB（{recommended['config_id']}）在计划采用的 {VALIDATION_TOP_PRECISION} 位小数口径下"
        f"与 LR 最高组同处验证 mean Macro-F1={TOP_GROUP_VALUE:.4f}（LR 上游原始值 "
        f"{lr_raw_top:.5f}，NB {recommended['mean_macro_f1']:.4f}，差 {raw_gap:.5f}），"
        f"因此它不是唯一最高分；本表保留上游原始值并按原始值排序。"
        f"推荐依据是它在最高组中耗时最低：NB mean_sec={recommended['mean_sec']}，"
        f"LR 选中配置={selected_lr['mean_sec']}，DecisionTree={selected_dt['mean_sec']}；"
        f"NB 无超参数且实现最简单。"
        f"LR 的 24 组中有 {len(lr_top)} 组处在同一 {TOP_GROUP_VALUE:.4f} 最高组，"
        "网格无法给出唯一优势。"
        f"测试集不是选参依据；已报告的最终测试仅作事后对照：NB test macro-F1={test_macro}、"
        f"accuracy={recommended['test_accuracy']}，不低于 KNN 的 {selected_knn['test_macro_f1']}，"
        f"并与 LR/DecisionTree 的 {best_test} 持平。"
    )


def build_report() -> dict[str, Any]:
    candidates, meta = build_candidates()
    top_members = meta["top_members"]
    top_value = meta["top_value"]
    lr_report = meta["lr_report"]
    models_report = meta["models_report"]

    recommended = min(
        top_members,
        key=lambda c: (c["mean_sec"], c["model"], c["config_id"]),
    )
    reason = build_selection_reason(candidates, top_members, recommended)

    per_model_selected: dict[str, Any] = {}
    for candidate in candidates:
        if candidate["selected_for_model"]:
            per_model_selected[candidate["model"]] = candidate

    protocol = {
        "scope": "aggregate existing supervised search logs; no retraining",
        "data": models_report["protocol"]["data"],
        "holdout": models_report["protocol"]["holdout"],
        "cv": models_report["protocol"]["cv"],
        "candidate_counts": {
            "LogisticRegression": sum(c["model"] == "LogisticRegression" for c in candidates),
            "KNN": sum(c["model"] == "KNN" for c in candidates),
            "DecisionTree": sum(c["model"] == "DecisionTree" for c in candidates),
            "GaussianNB": sum(c["model"] == "GaussianNB" for c in candidates),
            "total": len(candidates),
        },
        "ranking": {
            "order": "mean_macro_f1 desc, std_macro_f1 asc, mean_sec asc, model/config_id",
            "value_source": "upstream summary values (no recomputation)",
            "validation_top_group_precision": VALIDATION_TOP_PRECISION,
            "validation_top_group_value": top_value,
            "test_metrics_used_for_ranking": False,
        },
        "test_metric_policy": (
            "only selected_for_model configs with an upstream final test are filled; "
            "no test set is re-evaluated"
        ),
        "recommendation_rule": (
            "within the validation top group (4-decimal reporting precision), "
            "choose the lowest mean_sec; test metrics are not used"
        ),
        "source_command": "python scripts/exp_supervised_summary.py",
        "no_timestamp": True,
        "upstream_models": models_report["protocol"]["grids"],
    }

    report: dict[str, Any] = {
        "protocol": protocol,
        "sources": meta["sources"],
        "test_sources": meta["test_sources"],
        "total_candidates": len(candidates),
        "per_model_selected": per_model_selected,
        "validation_top_group": {
            "value": top_value,
            "precision": VALIDATION_TOP_PRECISION,
            "member_count": len(top_members),
            "members": [c["config_id"] for c in top_members],
            "models": list(dict.fromkeys(c["model"] for c in top_members)),
            "raw_min": min(c["mean_macro_f1"] for c in top_members),
            "raw_max": max(c["mean_macro_f1"] for c in top_members),
            "note": (
                "上游 LR 的 mean_macro_f1 为 0.91524，NB 为 0.9152；两者按 4 位小数均显示为 "
                "0.9152。候选表保留原始值并按原始值排序；validation_best 使用该 4 位分组。"
            ),
        },
        "recommended": recommended,
        "recommended_model": recommended["model"],
        "selection_reason": reason,
        "all_candidates": candidates,
        "notes": [
            "汇总只读取上游日志，不重新训练模型、不重新计算上游指标。",
            "31 个候选全部保留，包含 LR l2=1.0、DecisionTree depth=3 等低分组合。",
            "source_row 为对应 CSV 的数据行号（1-based，不含表头）；每个指标均可按下标回查。",
            "测试指标只在上游已有且该配置为模型内 selected 时填写；其余为空，没有重跑测试集。",
            "validation_rank 使用上游原始 mean_macro_f1；validation_best 使用计划中的 4 位小数最高组口径。",
            "NB 与 LR 最高组同处 0.9152 的并列是在 4 位小数报告口径下；原始差异见候选行。",
            "推荐 NB 不以测试集为选参依据；完整讨论留给第 24 个提交。",
            "本报告不写入运行时间戳。",
        ],
    }
    return report


def render_markdown(report: dict[str, Any]) -> str:
    candidates = report["all_candidates"]
    recommended = report["recommended"]
    top_group = report["validation_top_group"]
    lines = [
        "# 有监督模型搜索汇总",
        "",
        "## 1. 31 个候选完整排行榜",
        "",
        "排名按上游原始验证 mean Macro-F1 降序；完全并列时按 std、耗时升序。",
        "",
        "| rank | model | config_id | mean_acc | mean_macro_f1 | std_macro_f1 | mean_sec | 最高组 | 模型内选中 | test_macro_f1 | test_acc |",
        "|---:|---|---|---:|---:|---:|---:|---|---|---:|---:|",
    ]
    for c in candidates:
        lines.append(
            f"| {c['validation_rank']} | {c['model']} | {c['config_id']} | "
            f"{c['mean_accuracy']:.5f} | {c['mean_macro_f1']:.5f} | "
            f"{c['std_macro_f1']:.6f} | {c['mean_sec']:.6f} | "
            f"{'yes' if c['validation_best'] else ''} | "
            f"{'yes' if c['selected_for_model'] else ''} | "
            f"{fmt_optional(c['test_macro_f1'], 4)} | "
            f"{fmt_optional(c['test_accuracy'], 4)} |"
        )

    low = [c for c in candidates if c["mean_macro_f1"] < LOW_SCORE_THRESHOLD]
    lines.extend(
        [
            "",
            "## 2. 低分组合保留",
            "",
            f"`mean_macro_f1 < {LOW_SCORE_THRESHOLD}` 的 {len(low)} 个配置仍全部在完整表中：",
            "",
        ]
    )
    for c in low:
        lines.append(
            f"- `{c['config_id']}`（{c['model']}，mean_macro_f1={c['mean_macro_f1']:.5f}）"
        )
    lines.extend(
        [
            "",
            "## 3. 推荐结论",
            "",
            (
                f"验证最高组（按 4 位小数展示口径）为 **{top_group['value']:.4f}**，"
                f"共 {top_group['member_count']} 个配置，包含 LR 多个配置与 GaussianNB。"
            ),
            (
                f"上游原始值 LR 最高组为 {top_group['raw_max']:.5f}，NB 为 "
                f"{recommended['mean_macro_f1']:.4f}；本表不隐藏这个精度差异，"
                "并按原始值决定 validation_rank。"
            ),
            "",
            f"**推荐模型：{recommended['model']}（{recommended['config_id']}）**。",
            "",
            report["selection_reason"],
            "",
            "**未选唯一最高分的原因**：验证最高组在计划 4 位小数口径下为 0.9152，"
            "共 17 个配置（LR 16 组 + NB），NB 不是唯一最高；它在最高组中 mean_sec 最低、"
            "无超参数，且已报告测试不差于 KNN、并与 LR/DecisionTree 持平。"
            "完整论证留给第 24 个提交。",
            "",
            "## 4. 复现与来源",
            "",
            "- 复现命令：`python scripts/exp_supervised_summary.py`。",
            "- 来源 CSV：" + "、".join(f"`{s['file']}`" for s in report["sources"]) + "。",
            "- 所有指标直接取上游汇总；没有重新训练，也没有重跑测试集。",
            "- 测试指标只填写上游已有且模型内选中的配置；缺失处为空。",
        ]
    )
    return "\n".join(lines)


def write_csv(path: Path, candidates: list[dict[str, Any]]) -> None:
    fields = [
        "source_file",
        "source_row",
        "model",
        "config_id",
        "params",
        "lr",
        "l2",
        "k",
        "max_depth",
        "mean_accuracy",
        "mean_macro_f1",
        "std_macro_f1",
        "mean_sec",
        "validation_rank",
        "validation_best",
        "selected_for_model",
        "test_accuracy",
        "test_macro_f1",
        "test_source_file",
        "test_source_path",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for c in candidates:
            writer.writerow(
                {
                    "source_file": c["source_file"],
                    "source_row": c["source_row"],
                    "model": c["model"],
                    "config_id": c["config_id"],
                    "params": c["params_text"],
                    "lr": "" if c["lr"] is None else c["lr"],
                    "l2": "" if c["l2"] is None else c["l2"],
                    "k": "" if c["k"] is None else c["k"],
                    "max_depth": "" if c["max_depth"] is None else c["max_depth"],
                    "mean_accuracy": c["mean_accuracy"],
                    "mean_macro_f1": c["mean_macro_f1"],
                    "std_macro_f1": c["std_macro_f1"],
                    "mean_sec": c["mean_sec"],
                    "validation_rank": c["validation_rank"],
                    "validation_best": c["validation_best"],
                    "selected_for_model": c["selected_for_model"],
                    "test_accuracy": "" if c["test_accuracy"] is None else c["test_accuracy"],
                    "test_macro_f1": "" if c["test_macro_f1"] is None else c["test_macro_f1"],
                    "test_source_file": c["test_source_file"] or "",
                    "test_source_path": c["test_source_path"] or "",
                }
            )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="汇总有监督模型搜索日志")
    parser.add_argument(
        "--search-dir",
        default="reports/experiments/supervised",
        help="已有日志目录",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    search_dir = Path(args.search_dir)
    if search_dir.resolve() != SEARCH_DIR.resolve():
        # 默认路径是仓库内已提交日志；允许显式换目录时只读也不改写源码中的默认常量。
        global LR_SUMMARY, MODELS_SUMMARY, LR_JSON, MODELS_JSON
        LR_SUMMARY = search_dir / "lr_search_summary.csv"
        MODELS_SUMMARY = search_dir / "models_search_summary.csv"
        LR_JSON = search_dir / "lr_search.json"
        MODELS_JSON = search_dir / "models_search.json"

    report = build_report()
    summary_csv = search_dir / "summary.csv"
    summary_json = search_dir / "summary.json"
    summary_md = search_dir / "summary.md"
    write_csv(summary_csv, report["all_candidates"])
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    summary_md.write_text(
        render_markdown(report) + "\n", encoding="utf-8", newline="\n"
    )

    print(
        "candidates={n} top_group={top} recommended={model}:{config} "
        "test_macro={test} mean_sec={sec}".format(
            n=report["total_candidates"],
            top=report["validation_top_group"]["value"],
            model=report["recommended_model"],
            config=report["recommended"]["config_id"],
            test=report["recommended"]["test_macro_f1"],
            sec=report["recommended"]["mean_sec"],
        )
    )
    print(f"csv: {summary_csv}")
    print(f"json: {summary_json}")
    print(f"md: {summary_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
