#!/usr/bin/env python3
"""量化 texts.csv 中第二标注组的噪声与标注一致性边界。

用法：
    python scripts/exp_label_noise.py
    python scripts/exp_label_noise.py --data-dir data --reports-dir reports

输出：
    reports/label_noise.json
    reports/label_noise.md

脚本只读 data/texts.csv，只使用标准库，不修改数据。报告不包含时间戳或
随机过程；同一份数据重复运行会得到一致内容。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

LABELS = ("normal", "ad", "abuse", "privacy")
SOURCES = ("groupA", "groupB")
REQUIRED_COLUMNS = ("label", "label_source")
DESIGN_RATIO = 0.08


class AnalysisError(Exception):
    """输入数据不满足分析前提。"""


def clean(value: str | None) -> str:
    return (value or "").strip()


def read_texts(path: Path) -> list[dict[str, str | None]]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = list(reader.fieldnames or [])
            missing = [column for column in REQUIRED_COLUMNS if column not in fieldnames]
            if missing:
                raise AnalysisError(f"texts.csv 缺少必需列: {', '.join(missing)}")
            rows = [dict(row) for row in reader]
    except (OSError, UnicodeError, csv.Error) as exc:
        raise AnalysisError(f"无法读取 {path}: {type(exc).__name__}: {exc}") from exc

    bad_labels = sorted(
        {
            clean(row.get("label"))
            for row in rows
            if clean(row.get("label")) not in LABELS
        }
    )
    bad_sources = sorted(
        {
            clean(row.get("label_source"))
            for row in rows
            if clean(row.get("label_source")) not in SOURCES
        }
    )
    if bad_labels:
        raise AnalysisError(
            "texts.csv 存在未知标签: " + ", ".join(repr(value) for value in bad_labels)
        )
    if bad_sources:
        raise AnalysisError(
            "texts.csv 存在未知 label_source: "
            + ", ".join(repr(value) for value in bad_sources)
        )
    return rows


def ratio_value(count: int, total: int) -> float | None:
    if total <= 0:
        return None
    return round(count / total, 4)


def percent_value(count: int, total: int) -> str | None:
    if total <= 0:
        return None
    return f"{count / total * 100:.2f}%"


def count_label_source(rows: list[dict[str, str | None]]) -> Counter[tuple[str, str]]:
    counts: Counter[tuple[str, str]] = Counter()
    for row in rows:
        counts[(clean(row.get("label_source")), clean(row.get("label")))] += 1
    return counts


def build_report(
    rows: list[dict[str, str | None]], source_file: str
) -> dict[str, Any]:
    if not rows:
        raise AnalysisError("texts.csv 没有数据行")

    counts = count_label_source(rows)
    total = len(rows)
    crosstab_counts = {
        source: {label: counts[(source, label)] for label in LABELS}
        for source in SOURCES
    }
    row_totals = {
        source: sum(crosstab_counts[source][label] for label in LABELS)
        for source in SOURCES
    }
    column_totals = {
        label: sum(crosstab_counts[source][label] for source in SOURCES)
        for label in LABELS
    }
    grand_total = sum(row_totals.values())
    totals_verified = (
        grand_total == total
        and sum(column_totals.values()) == total
        and all(
            row_totals[source] == sum(crosstab_counts[source].values())
            for source in SOURCES
        )
    )

    group_a = row_totals["groupA"]
    group_b = row_totals["groupB"]
    label_counts = {label: column_totals[label] for label in LABELS}

    group_b_ratio = ratio_value(group_b, total)
    group_b_percent = percent_value(group_b, total)
    group_a_ratio = ratio_value(group_a, total)
    group_a_percent = percent_value(group_a, total)

    nominal_design_count = round(DESIGN_RATIO * total, 2)
    delta_count = round(group_b - nominal_design_count, 2)
    delta_percentage_points = (
        round((group_b / total - DESIGN_RATIO) * 100, 2) if total else None
    )

    group_b_by_label: dict[str, dict[str, Any]] = {}
    for label in LABELS:
        label_total = column_totals[label]
        group_b_count = crosstab_counts["groupB"][label]
        group_b_by_label[label] = {
            "label_total": label_total,
            "groupB_count": group_b_count,
            "groupB_ratio": ratio_value(group_b_count, label_total),
            "groupB_percent": percent_value(group_b_count, label_total),
        }

    ceiling_ratio = ratio_value(group_a, total)
    ceiling_percent = percent_value(group_a, total)

    report: dict[str, Any] = {
        "summary": {
            "source_file": source_file,
            "total_texts": total,
            "label_counts": label_counts,
            "groupA_count": group_a,
            "groupB_count": group_b,
            "groupB_ratio": group_b_ratio,
            "groupB_percent": group_b_percent,
            "performance_ceiling_ratio": ceiling_ratio,
            "performance_ceiling_percent": ceiling_percent,
            "cohen_kappa_computable": False,
        },
        "group_counts": {
            "groupA": group_a,
            "groupB": group_b,
            "total": total,
            "groupA_ratio": group_a_ratio,
            "groupA_percent": group_a_percent,
            "groupB_ratio": group_b_ratio,
            "groupB_percent": group_b_percent,
        },
        "crosstab": {
            "labels": list(LABELS),
            "sources": list(SOURCES),
            "counts": crosstab_counts,
            "row_totals": row_totals,
            "column_totals": column_totals,
            "grand_total": grand_total,
            "totals_verified": totals_verified,
        },
        "noise_estimate": {
            "definition": (
                f"label_source=groupB 是生成器按约 {DESIGN_RATIO:.0%} 注入的噪声子集："
                "文本模板来自另一类别，label 仍保留原标签；它不是人工二次标注。"
            ),
            "observed_groupB_count": group_b,
            "observed_groupB_ratio": group_b_ratio,
            "observed_groupB_percent": group_b_percent,
            "design_ratio": DESIGN_RATIO,
            "design_percent": f"{DESIGN_RATIO * 100:.2f}%",
            "injection_check": {
                "sample_size": total,
                "nominal_count": nominal_design_count,
                "observed_count": group_b,
                "delta_count": delta_count,
                "delta_percentage_points": delta_percentage_points,
                "explanation": (
                    f"生成器逐条以 {DESIGN_RATIO:.0%} 概率注入 groupB；"
                    f"{nominal_design_count:.2f} 是 {total}×{DESIGN_RATIO:.0%} 的名义数量，"
                    f"{group_b} 是本次抽样的实际数量，{group_b_percent} 是观测比例。"
                    f"不能把 {group_b} 说成 {nominal_design_count:.0f}，"
                    f"也不能把观测比例 {group_b_percent} 改写成设计比例 {DESIGN_RATIO:.0%}。"
                ),
            },
            "by_label": group_b_by_label,
        },
        "performance_ceiling": {
            "kind": "construction_level_theoretical_upper_bound",
            "consistent_labels": group_a,
            "conflicting_labels": group_b,
            "formula": f"{group_a} / {total}",
            "ratio": ceiling_ratio,
            "percent": ceiling_percent,
            "assumption": (
                "把 groupA 视为与文本一致的标签，把 groupB 视为与文本冲突的标签；"
                "理想分类器按文本真实语义预测，而不是记忆给定标签。"
            ),
            "is_measured_model_accuracy": False,
        },
        "annotation_agreement": {
            "cohen_kappa": None,
            "computable": False,
            "reason": (
                "每条 text_id 只有一个 label；数据中不存在同一文本的两次独立标注。"
                "groupB 是第二标注组诱导的噪声子集，不是另一份逐条标注，"
                "因此不能直接计算 Cohen's kappa 等需要成对标注的一致性指标。"
            ),
            "alternative_reported": (
                "本报告改为报告 groupB 注入比例、按标签拆分和构造层面的性能上限。"
            ),
        },
        "impact": {
            "on_supervised_metrics": (
                f"若模型主要按文本语义学习，{group_b} 条标签冲突会压低准确率与 Macro-F1；"
                "噪声也可能使少数类 F1 下降，具体幅度需结合模型实验确认。"
            ),
            "clean_subset": (
                f"groupA {group_a} 条可用于估计干净子集的对照表现；但它只是当前数据的来源分组，"
                "不能替代独立测试集。"
            ),
            "memorization_and_cleaning": (
                f"模型可能记住 {group_b} 条噪声标签，使训练集或全量评测指标偏高；"
                "若按 label_source 过滤后再报告，应说明这是使用了生成器来源信息，"
                "并同时给出全量结果。"
            ),
        },
        "limitations": [
            "groupB 不是人工二次标注，而是生成器注入的噪声子集，不能把它当作两位标注者的独立标注。",
            "每条 text_id 只有一个 label，无法计算 Cohen's kappa、Krippendorff's alpha 等要求成对标注的一致性系数。",
            (
                f"设计的 {DESIGN_RATIO:.0%} 是逐条独立概率；{group_b}/{total} 是抽样观测，"
                f"{nominal_design_count:.2f} 只是设计比例下的名义数量，不是必须精确命中的目标。"
            ),
            (
                "各标签的 groupB 数量只有 "
                f"{min(item['groupB_count'] for item in group_b_by_label.values())}—"
                f"{max(item['groupB_count'] for item in group_b_by_label.values())} 条，"
                "按类比例的抽样波动较大，不能过度解释类别间的噪声差异。"
            ),
            (
                f"{ceiling_percent} 是构造层面的理论上限，假设 groupA 标签一致、"
                "groupB 标签冲突且模型按文本真实语义预测；不是任何模型的实测值。"
            ),
            "texts.csv 没有保存 groupB 文本对应的真实模板类别，只能依据生成逻辑和 label_source 认定其属于冲突噪声。",
            "本报告未运行可选参考模型，未做模型选择或调参；所有结论均为统计分析和构造层面的推断。",
            "数据全部为合成数据，结论只适用于当前生成器设计，不能直接外推到真实校园标注数据。",
        ],
        "notes": [
            "所有统计由 scripts/exp_label_noise.py 从 data/texts.csv 的 label 与 label_source 直接汇总，没有手工填写计数。",
            "报告不含时间戳、随机数或本机环境信息；重复运行时报告内容保持稳定。",
            (
                f"{DESIGN_RATIO:.0%} 是 scripts/gen_data.py 中的设计参数；"
                f"实际比例按实际 groupB 条数除以 {total} 计算。"
            ),
            (
                "性能上限按 groupA 条数除以总条数计算，"
                f"即 {group_a}/{total}；百分比保留两位小数。"
            ),
            "本分析不训练模型、不选择参数、不修改标签或删除样本，也没有计算任何未经数据支持的一致性系数。",
            "复现命令：python scripts/exp_label_noise.py。",
        ],
    }
    return report


def format_percent_points(value: float | None) -> str:
    if value is None:
        return "N/A"
    sign = "+" if value > 0 else ""
    return f"{sign}{value:.2f} pp"


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    group_counts = report["group_counts"]
    crosstab = report["crosstab"]
    noise = report["noise_estimate"]
    ceiling = report["performance_ceiling"]

    lines = [
        "# 第二标注组噪声与标注一致性分析",
        "",
        f"- 数据源：`{summary['source_file']}`",
        "- 复现命令：`python scripts/exp_label_noise.py`",
        "- 口径：只读统计；不训练模型、不修改数据；不计算 Cohen's kappa。",
        "",
        "## 1. 结论摘要",
        "",
        (
            f"- 共 {summary['total_texts']} 条文本；groupA="
            f"{summary['groupA_count']}，groupB={summary['groupB_count']}，"
            f"groupB 实际占 {summary['groupB_percent']}。"
        ),
        (
            f"- 设计注入比例为 {noise['design_percent']}（"
            f"{noise['injection_check']['sample_size']} 条的名义数量 "
            f"{noise['injection_check']['nominal_count']:.2f} 条），"
            f"实际为 {summary['groupB_count']} 条（{summary['groupB_percent']}）。"
        ),
        (
            "- 若把 groupB 视为与文本不一致的标签，构造层面的标签一致率上限约为 "
            f"**{summary['performance_ceiling_percent']}**（"
            f"{ceiling['formula']}）；"
            "这是理论值，不是模型实测值。"
        ),
        (
            "- 每条文本只有一个 `label`，没有同一文本的两次独立标注，"
            "**不能直接计算 Cohen's kappa**，因此本报告不给出 kappa 数值。"
        ),
        "",
        "## 2. groupA/groupB 计数",
        "",
        "| 来源 | 数量 | 占比 |",
        "|---|---:|---:|",
        f"| groupA | {group_counts['groupA']} | {group_counts['groupA_percent']} |",
        f"| groupB | {group_counts['groupB']} | {group_counts['groupB_percent']} |",
        f"| 合计 | {group_counts['total']} | 100.00% |",
        "",
        "## 3. 2×4 交叉表：label_source × label",
        "",
        "| label_source | normal | ad | abuse | privacy | 行和 |",
        "|---|---:|---:|---:|---:|---:|",
        (
            "| groupA | "
            + " | ".join(str(crosstab["counts"]["groupA"][label]) for label in LABELS)
            + f" | {crosstab['row_totals']['groupA']} |"
        ),
        (
            "| groupB | "
            + " | ".join(str(crosstab["counts"]["groupB"][label]) for label in LABELS)
            + f" | {crosstab['row_totals']['groupB']} |"
        ),
        (
            "| 列和 | "
            + " | ".join(str(crosstab["column_totals"][label]) for label in LABELS)
            + f" | {crosstab['grand_total']} |"
        ),
        "",
        (
            f"- 行和：groupA={crosstab['row_totals']['groupA']}，"
            f"groupB={crosstab['row_totals']['groupB']}，合计={crosstab['grand_total']}。"
        ),
        (
            f"- 列和："
            + "，".join(
                f"{label}={crosstab['column_totals'][label]}" for label in LABELS
            )
            + f"，合计={crosstab['grand_total']}。"
        ),
        (
            f"- 合计校验：{'通过' if crosstab['totals_verified'] else '未通过'}；"
            f"行和、列和与 {crosstab['grand_total']} 条总数一致。"
        )
        if crosstab["totals_verified"]
        else "- 合计校验：未通过，请检查交叉表。",
        "",
    ]
    lines.extend(
        [
            "## 4. 每类标签的 groupB 占比",
            "",
            "| 标签 | total | groupA | groupB | groupB 占该标签 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for label in LABELS:
        label_total = crosstab["column_totals"][label]
        group_b_count = crosstab["counts"]["groupB"][label]
        group_a_count = crosstab["counts"]["groupA"][label]
        group_b_percent = noise["by_label"][label]["groupB_percent"]
        lines.append(
            f"| {label} | {label_total} | {group_a_count} | "
            f"{group_b_count} | {group_b_percent} |"
        )
    lines.extend(
        [
            (
                "| 合计 | "
                f"{crosstab['grand_total']} | {crosstab['row_totals']['groupA']} | "
                f"{crosstab['row_totals']['groupB']} | "
                f"{summary['groupB_percent']} |"
            ),
            "",
            f"## 5. {noise['design_percent']} 注入检查：设计比例 vs 实际抽样",
            "",
            "| 项目 | 值 |",
            "|---|---:|",
            f"| 设计比例 | {noise['design_percent']} |",
            f"| 样本量 | {noise['injection_check']['sample_size']} |",
            (
                f"| 设计比例下名义条数（{noise['injection_check']['sample_size']}×"
                f"{noise['design_percent']}） | "
                f"{noise['injection_check']['nominal_count']:.2f} |"
            ),
            f"| 实际 groupB 条数 | {noise['injection_check']['observed_count']} |",
            f"| 实际抽样比例 | {noise['observed_groupB_percent']} |",
            (
                "| 实际与名义的差 | "
                f"{noise['injection_check']['delta_count']:+.2f} 条 / "
                f"{format_percent_points(noise['injection_check']['delta_percentage_points'])} |"
            ),
            "",
            noise["injection_check"]["explanation"],
            "",
            f"## 6. 性能上限：约 {ceiling['percent']}",
            "",
            "| 项目 | 值 |",
            "|---|---:|",
            (
                "| 一致标签数（groupA） | "
                f"{ceiling['consistent_labels']} |"
            ),
            (
                "| 冲突标签数（groupB） | "
                f"{ceiling['conflicting_labels']} |"
            ),
            f"| 总条数 | {summary['total_texts']} |",
            f"| 计算式 | {ceiling['formula']} |",
            f"| 理论上限 | {ceiling['percent']} |",
            "| 性质 | 构造层面的理论上限，不是模型实测值 |",
            "",
            (
                f"计算依据：如果 groupA 的 {ceiling['consistent_labels']} 条标签与文本一致，"
                f"而 groupB 的 {ceiling['conflicting_labels']} 条标签与文本冲突，"
                "那么按文本真实语义分类的理想分类器最多只能匹配 "
                f"{ceiling['consistent_labels']} 条标签，即 {ceiling['formula']}="
                f"{ceiling['percent']}。这里的“理想分类器”不记忆噪声标签；因此该数字"
                "不是任何已训练模型的准确率，也不代表模型在训练集上不能记住 groupB。"
            ),
            "",
            "## 7. 为什么不能直接计算 Cohen's kappa",
            "",
            (
                "**本数据不能直接计算 Cohen's kappa。** 数据中每条 `text_id` 只有一个 "
                "`label`；不存在同一文本的两次独立标注。`label_source` 只表示该条来自 "
                "groupA 还是被注入噪声的 groupB，并不是两位标注者对同一文本给出的两列标签。"
                "因此，kappa 所需的成对标注矩阵不存在，本报告不伪造一致性系数。"
            ),
            "",
            (
                "本报告能直接量化的是：groupB 噪声子集占比、按标签拆分的 groupB 比例，"
                "以及在该噪声构造下的理论上限；不能把 "
                f"{summary['groupB_percent']} 直接解释为 Cohen's kappa "
                "或人工标注者之间的一致性。"
            ),
            "",
            "## 8. 影响讨论",
            "",
            f"- {report['impact']['on_supervised_metrics']}",
            f"- {report['impact']['clean_subset']}",
            f"- {report['impact']['memorization_and_cleaning']}",
            "",
            "## 9. 局限",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in report["limitations"])
    lines.extend(
        [
            "",
            "## 10. 计算口径与复现",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in report["notes"])
    lines.append("")
    return "\n".join(lines)


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="分析第二标注组噪声与标注一致性边界")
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
        rows = read_texts(texts_path)
        report = build_report(rows, texts_path.as_posix())
    except AnalysisError as exc:
        print(f"analysis error: {exc}", file=sys.stderr)
        return 1

    json_path = reports_dir / "label_noise.json"
    markdown_path = reports_dir / "label_noise.md"
    write_text(json_path, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    write_text(markdown_path, render_markdown(report))

    print(
        "label noise: groupB={groupB}/{total} ({percent}), "
        "ceiling={ceiling}, kappa=not_computable".format(
            groupB=report["summary"]["groupB_count"],
            total=report["summary"]["total_texts"],
            percent=report["summary"]["groupB_percent"],
            ceiling=report["summary"]["performance_ceiling_percent"],
        )
    )
    print(f"json: {json_path}")
    print(f"markdown: {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
