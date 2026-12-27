#!/usr/bin/env python3
"""只读检查校园社群数据集的规模、结构、主键、噪声和情境对齐。

用法：
    python scripts/check_data.py
    python scripts/check_data.py --data-dir data --reports-dir reports

默认读取 data/ 下的六个 CSV，并写入：
    reports/data_audit.json
    reports/data_audit.md

脚本只使用标准库，不修改 data/；同一份输入重复运行应得到一致的报告。
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

TEXT_LABELS = ("normal", "ad", "abuse", "privacy")
LABEL_SOURCES = ("groupA", "groupB")

EXPECTED_ROW_COUNTS = {
    "users": 320,
    "items": 60,
    "interactions": 5290,
    "texts": 900,
    "social": 971,
    "context": 5290,
}
EXPECTED_LABEL_COUNTS = {
    "normal": 400,
    "ad": 190,
    "abuse": 170,
    "privacy": 140,
}

# groupB 的设计比例约为 8%；这里只给抽样波动区间，不把条数写死。
GROUP_B_RATIO_RANGE = (0.06, 0.10)
# is_noise 的设计比例约为 5%；同样按比例区间检查。
IS_NOISE_RATIO_RANGE = (0.04, 0.06)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    filename: str
    columns: tuple[str, ...]


DATASETS = (
    DatasetSpec(
        "users",
        "users.csv",
        ("user_id", "age", "dept", "device", "group_id", "signup_day"),
    ),
    DatasetSpec(
        "items",
        "items.csv",
        ("item_id", "title", "category", "owner_id", "created_ts"),
    ),
    DatasetSpec(
        "interactions",
        "interactions.csv",
        (
            "user_id",
            "item_id",
            "ts",
            "hour",
            "device",
            "action",
            "dwell_sec",
            "is_noise",
        ),
    ),
    DatasetSpec(
        "texts",
        "texts.csv",
        ("text_id", "text", "label", "label_source"),
    ),
    DatasetSpec(
        "social",
        "social.csv",
        ("src", "dst", "weight"),
    ),
    DatasetSpec(
        "context",
        "context.csv",
        ("user_id", "item_id", "hour", "device", "is_evening"),
    ),
)
DATASET_BY_NAME = {spec.name: spec for spec in DATASETS}


@dataclass
class LoadedDataset:
    spec: DatasetSpec
    fieldnames: list[str]
    rows: list[dict[str, str | None]]
    error: str | None


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str | None]], str | None]:
    """读取 CSV；解析失败时返回错误信息而不是抛出异常。"""
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = list(reader.fieldnames or [])
            if not fieldnames:
                return [], [], "文件缺少表头"
            rows = [dict(row) for row in reader]
        return fieldnames, rows, None
    except (OSError, UnicodeError, csv.Error) as exc:
        return [], [], f"{type(exc).__name__}: {exc}"


def load_datasets(data_dir: Path) -> dict[str, LoadedDataset]:
    loaded: dict[str, LoadedDataset] = {}
    for spec in DATASETS:
        fieldnames, rows, error = read_csv(data_dir / spec.filename)
        loaded[spec.name] = LoadedDataset(spec, fieldnames, rows, error)
    return loaded


def clean(value: str | None) -> str:
    return (value or "").strip()


def is_missing(value: str | None) -> bool:
    return clean(value) == ""


def count_values(
    rows: list[dict[str, str | None]], column: str
) -> Counter[str]:
    counts: Counter[str] = Counter()
    for row in rows:
        counts[clean(row.get(column))] += 1
    return counts


def normalize_hour(value: str | None) -> int | None:
    try:
        return int(clean(value))
    except ValueError:
        return None


def parse_weight(value: str | None) -> float | None:
    try:
        return float(clean(value))
    except ValueError:
        return None


def ratio_payload(count: int, total: int) -> dict[str, Any]:
    if total <= 0:
        return {"count": count, "total": total, "ratio": None, "percent": None}
    ratio = count / total
    return {
        "count": count,
        "total": total,
        "ratio": round(ratio, 4),
        "percent": f"{ratio * 100:.2f}%",
    }


def in_ratio_range(ratio: float, bounds: tuple[float, float]) -> bool:
    low, high = bounds
    return low <= ratio <= high


def add_check(
    checks: list[dict[str, Any]],
    *,
    name: str,
    title: str,
    category: str,
    passed: bool,
    expected: Any,
    actual: Any,
    detail: str = "",
) -> None:
    checks.append(
        {
            "name": name,
            "title": title,
            "category": category,
            "hard": True,
            "passed": bool(passed),
            "expected": expected,
            "actual": actual,
            "detail": detail,
        }
    )


def file_error_detail(info: LoadedDataset) -> str:
    return f"文件不可读: {info.error}"


def check_files_and_sizes(
    loaded: dict[str, LoadedDataset], checks: list[dict[str, Any]]
) -> None:
    unreadable = [
        f"{info.spec.filename}: {info.error}"
        for info in loaded.values()
        if info.error is not None
    ]
    readable = [
        info.spec.filename for info in loaded.values() if info.error is None
    ]
    add_check(
        checks,
        name="files_readable",
        title="六个 CSV 文件可读",
        category="文件与规模",
        passed=not unreadable,
        expected=[spec.filename for spec in DATASETS],
        actual={"readable": readable, "unreadable": unreadable},
        detail="；".join(unreadable),
    )

    actual_counts = {
        name: (None if info.error else len(info.rows))
        for name, info in loaded.items()
    }
    mismatches = [
        f"{name}: 预期 {EXPECTED_ROW_COUNTS[name]}，实际 {actual_counts[name]}"
        for name in EXPECTED_ROW_COUNTS
        if actual_counts.get(name) != EXPECTED_ROW_COUNTS[name]
    ]
    add_check(
        checks,
        name="row_counts",
        title="六个数据集行数",
        category="文件与规模",
        passed=not mismatches,
        expected=dict(EXPECTED_ROW_COUNTS),
        actual=actual_counts,
        detail="；".join(mismatches),
    )


def check_columns_and_values(
    loaded: dict[str, LoadedDataset], checks: list[dict[str, Any]]
) -> None:
    for spec in DATASETS:
        info = loaded[spec.name]
        missing = [column for column in spec.columns if column not in info.fieldnames]
        present = [column for column in spec.columns if column in info.fieldnames]
        if info.error:
            passed = False
            detail = file_error_detail(info)
        else:
            passed = not missing
            detail = f"缺少必需列: {', '.join(missing)}" if missing else ""
        add_check(
            checks,
            name=f"{spec.name}_required_columns",
            title=f"{spec.filename} 必需列齐全",
            category="字段与缺失",
            passed=passed,
            expected=list(spec.columns),
            actual={"present_columns": present, "missing_columns": missing},
            detail=detail,
        )

    for spec in DATASETS:
        info = loaded[spec.name]
        if info.error:
            add_check(
                checks,
                name=f"{spec.name}_no_missing_values",
                title=f"{spec.filename} 必需列无空值",
                category="字段与缺失",
                passed=False,
                expected=0,
                actual=None,
                detail=file_error_detail(info),
            )
            continue

        missing_columns = [
            column for column in spec.columns if column not in info.fieldnames
        ]
        by_column: list[dict[str, Any]] = []
        empty_total = 0
        for column in spec.columns:
            if column not in info.fieldnames:
                continue
            empty_cells = sum(1 for row in info.rows if is_missing(row.get(column)))
            if empty_cells:
                empty_total += empty_cells
                by_column.append({"column": column, "empty_cells": empty_cells})

        passed = not missing_columns and empty_total == 0
        details = []
        if missing_columns:
            details.append(f"缺少列: {', '.join(missing_columns)}")
        if by_column:
            details.append(
                "空值: "
                + "；".join(
                    f"{item['column']}={item['empty_cells']}" for item in by_column
                )
            )
        add_check(
            checks,
            name=f"{spec.name}_no_missing_values",
            title=f"{spec.filename} 必需列无空值",
            category="字段与缺失",
            passed=passed,
            expected=0,
            actual={
                "empty_cells": empty_total,
                "missing_columns": missing_columns,
                "by_column": by_column,
            },
            detail="；".join(details),
        )

    def check_allowed_values(
        name: str,
        title: str,
        info: LoadedDataset,
        column: str,
        allowed: Sequence[str],
    ) -> None:
        if info.error:
            add_check(
                checks,
                name=name,
                title=title,
                category="字段与缺失",
                passed=False,
                expected=list(allowed),
                actual=None,
                detail=file_error_detail(info),
            )
            return

        counts = count_values(info.rows, column)
        invalid_values = sorted(value for value in counts if value not in allowed)
        invalid_rows = sum(counts[value] for value in invalid_values)
        add_check(
            checks,
            name=name,
            title=title,
            category="字段与缺失",
            passed=not invalid_values,
            expected=list(allowed),
            actual={
                "invalid_rows": invalid_rows,
                "invalid_values": invalid_values,
            },
            detail=(
                f"非法取值: {', '.join(repr(value) for value in invalid_values)}"
                if invalid_values
                else ""
            ),
        )

    check_allowed_values(
        "texts_labels_valid",
        "texts.label 取值合法",
        loaded["texts"],
        "label",
        TEXT_LABELS,
    )
    check_allowed_values(
        "texts_label_sources_valid",
        "texts.label_source 取值合法",
        loaded["texts"],
        "label_source",
        LABEL_SOURCES,
    )
    check_allowed_values(
        "interactions_is_noise_valid",
        "interactions.is_noise 取值合法",
        loaded["interactions"],
        "is_noise",
        ("0", "1"),
    )
    check_allowed_values(
        "context_is_evening_valid",
        "context.is_evening 取值合法",
        loaded["context"],
        "is_evening",
        ("0", "1"),
    )


def duplicate_statistics(
    rows: list[dict[str, str | None]],
    key_function: Callable[[dict[str, str | None]], Any],
) -> tuple[int, list[Any]]:
    seen = set()
    duplicate_keys: set[Any] = set()
    duplicate_rows = 0
    for row in rows:
        key = key_function(row)
        if key in seen:
            duplicate_rows += 1
            duplicate_keys.add(key)
        else:
            seen.add(key)
    return duplicate_rows, sorted(duplicate_keys, key=str)


def key_display(key: Any) -> str:
    if isinstance(key, tuple):
        return " / ".join(str(part) for part in key)
    return str(key)


def add_duplicate_check(
    checks: list[dict[str, Any]],
    *,
    name: str,
    title: str,
    info: LoadedDataset,
    key_function: Callable[[dict[str, str | None]], Any],
) -> None:
    if info.error:
        add_check(
            checks,
            name=name,
            title=title,
            category="主键与重复",
            passed=False,
            expected=0,
            actual=None,
            detail=file_error_detail(info),
        )
        return

    duplicate_rows, duplicate_keys = duplicate_statistics(info.rows, key_function)
    examples = [key_display(key) for key in duplicate_keys[:5]]
    add_check(
        checks,
        name=name,
        title=title,
        category="主键与重复",
        passed=duplicate_rows == 0,
        expected=0,
        actual={
            "duplicate_rows": duplicate_rows,
            "distinct_duplicate_keys": len(duplicate_keys),
        },
        detail=(
            f"重复键示例: {', '.join(examples)}" if duplicate_rows else ""
        ),
    )


def check_primary_keys(
    loaded: dict[str, LoadedDataset], checks: list[dict[str, Any]]
) -> None:
    add_duplicate_check(
        checks,
        name="users_user_id_unique",
        title="users.user_id 唯一",
        info=loaded["users"],
        key_function=lambda row: clean(row.get("user_id")),
    )
    add_duplicate_check(
        checks,
        name="items_item_id_unique",
        title="items.item_id 唯一",
        info=loaded["items"],
        key_function=lambda row: clean(row.get("item_id")),
    )
    add_duplicate_check(
        checks,
        name="texts_text_id_unique",
        title="texts.text_id 唯一",
        info=loaded["texts"],
        key_function=lambda row: clean(row.get("text_id")),
    )
    add_duplicate_check(
        checks,
        name="interactions_user_item_unique",
        title="interactions (user_id, item_id) 不重复",
        info=loaded["interactions"],
        key_function=lambda row: (clean(row.get("user_id")), clean(row.get("item_id"))),
    )
    add_duplicate_check(
        checks,
        name="context_user_item_unique",
        title="context (user_id, item_id) 不重复",
        info=loaded["context"],
        key_function=lambda row: (clean(row.get("user_id")), clean(row.get("item_id"))),
    )
    add_duplicate_check(
        checks,
        name="social_undirected_unique",
        title="social 无向边不重复",
        info=loaded["social"],
        key_function=lambda row: tuple(
            sorted((clean(row.get("src")), clean(row.get("dst"))))
        ),
    )

    info = loaded["social"]
    if info.error:
        add_check(
            checks,
            name="social_no_self_loops",
            title="social 无自环",
            category="主键与重复",
            passed=False,
            expected=0,
            actual=None,
            detail=file_error_detail(info),
        )
        return

    examples = []
    self_loop_rows = 0
    for row in info.rows:
        src = clean(row.get("src"))
        dst = clean(row.get("dst"))
        if src and dst and src == dst:
            self_loop_rows += 1
            if len(examples) < 5:
                examples.append(src)
    add_check(
        checks,
        name="social_no_self_loops",
        title="social 无自环",
        category="主键与重复",
        passed=self_loop_rows == 0,
        expected=0,
        actual=self_loop_rows,
        detail=f"自环示例: {', '.join(examples)}" if self_loop_rows else "",
    )


def check_labels(loaded: dict[str, LoadedDataset], checks: list[dict[str, Any]]) -> None:
    info = loaded["texts"]
    if info.error:
        add_check(
            checks,
            name="texts_label_distribution",
            title="texts 四类标签分布",
            category="标签分布",
            passed=False,
            expected=dict(EXPECTED_LABEL_COUNTS),
            actual=None,
            detail=file_error_detail(info),
        )
        add_check(
            checks,
            name="texts_group_b_ratio",
            title="texts groupB 占比（第二标注组）",
            category="标注噪声",
            passed=False,
            expected=f"约 8%（允许 {GROUP_B_RATIO_RANGE[0]:.0%}—{GROUP_B_RATIO_RANGE[1]:.0%}）",
            actual=None,
            detail=file_error_detail(info),
        )
        return

    label_counts = count_values(info.rows, "label")
    known_counts = {label: label_counts.get(label, 0) for label in TEXT_LABELS}
    unknown = {
        value: label_counts[value]
        for value in sorted(label_counts)
        if value not in TEXT_LABELS
    }
    actual_counts: dict[str, Any] = dict(known_counts)
    if unknown:
        actual_counts["other"] = sum(unknown.values())

    label_detail = ""
    if unknown:
        label_detail = "存在未知标签: " + ", ".join(
            f"{value!r}={count}" for value, count in unknown.items()
        )
    elif known_counts != EXPECTED_LABEL_COUNTS:
        label_detail = "标签计数与预期不一致"

    add_check(
        checks,
        name="texts_label_distribution",
        title="texts 四类标签分布",
        category="标签分布",
        passed=not unknown and known_counts == EXPECTED_LABEL_COUNTS,
        expected=dict(EXPECTED_LABEL_COUNTS),
        actual=actual_counts,
        detail=label_detail,
    )

    source_counts = count_values(info.rows, "label_source")
    total = len(info.rows)
    group_b = source_counts.get("groupB", 0)
    ratio = group_b / total if total else 0.0
    ratio_in_range = total > 0 and in_ratio_range(ratio, GROUP_B_RATIO_RANGE)
    ratio_info = ratio_payload(group_b, total)
    add_check(
        checks,
        name="texts_group_b_ratio",
        title="texts groupB 占比（第二标注组）",
        category="标注噪声",
        passed=ratio_in_range,
        expected=f"约 8%（允许 {GROUP_B_RATIO_RANGE[0]:.0%}—{GROUP_B_RATIO_RANGE[1]:.0%}）",
        actual={
            "groupA": source_counts.get("groupA", 0),
            "groupB": group_b,
            "total": total,
            "ratio": ratio_info["ratio"],
            "percent": ratio_info["percent"],
        },
        detail=(
            f"groupB 实际为 {group_b}/{total}"
            f"（{ratio_info['percent']}），不在允许区间内"
            if not ratio_in_range
            else ""
        ),
    )


def check_noise(loaded: dict[str, LoadedDataset], checks: list[dict[str, Any]]) -> None:
    info = loaded["interactions"]
    if info.error:
        add_check(
            checks,
            name="interactions_is_noise_ratio",
            title="interactions.is_noise=1 占比",
            category="误点噪声",
            passed=False,
            expected=f"约 5%（允许 {IS_NOISE_RATIO_RANGE[0]:.0%}—{IS_NOISE_RATIO_RANGE[1]:.0%}）",
            actual=None,
            detail=file_error_detail(info),
        )
        return

    noise_count = sum(1 for row in info.rows if clean(row.get("is_noise")) == "1")
    total = len(info.rows)
    ratio = noise_count / total if total else 0.0
    ratio_in_range = total > 0 and in_ratio_range(ratio, IS_NOISE_RATIO_RANGE)
    ratio_info = ratio_payload(noise_count, total)
    add_check(
        checks,
        name="interactions_is_noise_ratio",
        title="interactions.is_noise=1 占比",
        category="误点噪声",
        passed=ratio_in_range,
        expected=f"约 5%（允许 {IS_NOISE_RATIO_RANGE[0]:.0%}—{IS_NOISE_RATIO_RANGE[1]:.0%}）",
        actual={
            "count": noise_count,
            "total": total,
            "ratio": ratio_info["ratio"],
            "percent": ratio_info["percent"],
        },
        detail=(
            f"is_noise=1 实际为 {noise_count}/{total}"
            f"（{ratio_info['percent']}），不在允许区间内"
            if not ratio_in_range
            else ""
        ),
    )


def check_social(loaded: dict[str, LoadedDataset], checks: list[dict[str, Any]]) -> None:
    info = loaded["social"]

    add_check(
        checks,
        name="social_edge_count",
        title="social 边数",
        category="社交数据",
        passed=info.error is None and len(info.rows) == EXPECTED_ROW_COUNTS["social"],
        expected=EXPECTED_ROW_COUNTS["social"],
        actual=None if info.error else len(info.rows),
        detail=file_error_detail(info) if info.error else "",
    )

    users = loaded["users"]
    if info.error or users.error:
        detail = (
            file_error_detail(info) if info.error else file_error_detail(users)
        )
        add_check(
            checks,
            name="social_endpoints_exist",
            title="social 的 src/dst 均存在于 users",
            category="社交数据",
            passed=False,
            expected=0,
            actual=None,
            detail=detail,
        )
    else:
        user_ids = {clean(row.get("user_id")) for row in users.rows}
        unknown_endpoints = set()
        unknown_rows = 0
        for row in info.rows:
            src = clean(row.get("src"))
            dst = clean(row.get("dst"))
            if src not in user_ids or dst not in user_ids:
                unknown_rows += 1
                if src not in user_ids:
                    unknown_endpoints.add(src)
                if dst not in user_ids:
                    unknown_endpoints.add(dst)
        examples = sorted(unknown_endpoints)[:5]
        add_check(
            checks,
            name="social_endpoints_exist",
            title="social 的 src/dst 均存在于 users",
            category="社交数据",
            passed=unknown_rows == 0,
            expected=0,
            actual={
                "unknown_rows": unknown_rows,
                "unknown_endpoint_count": len(unknown_endpoints),
            },
            detail=(
                f"未知端点示例: {', '.join(examples)}" if unknown_rows else ""
            ),
        )

    if info.error:
        add_check(
            checks,
            name="social_weight_range",
            title="social.weight 合法范围 0—1",
            category="社交数据",
            passed=False,
            expected="weight 可解析且 0 <= weight <= 1",
            actual=None,
            detail=file_error_detail(info),
        )
        return

    weights: list[float] = []
    invalid_numeric = 0
    out_of_range = 0
    for row in info.rows:
        weight = parse_weight(row.get("weight"))
        if weight is None:
            invalid_numeric += 1
            continue
        weights.append(weight)
        if not 0.0 <= weight <= 1.0:
            out_of_range += 1
    weight_min = round(min(weights), 6) if weights else None
    weight_max = round(max(weights), 6) if weights else None
    add_check(
        checks,
        name="social_weight_range",
        title="social.weight 合法范围 0—1",
        category="社交数据",
        passed=invalid_numeric == 0 and out_of_range == 0,
        expected="weight 可解析且 0 <= weight <= 1",
        actual={
            "parsed": len(weights),
            "invalid_numeric": invalid_numeric,
            "out_of_range": out_of_range,
            "min": weight_min,
            "max": weight_max,
        },
        detail=(
            f"非数值 {invalid_numeric} 个，越界 {out_of_range} 个"
            if invalid_numeric or out_of_range
            else ""
        ),
    )


def check_context(loaded: dict[str, LoadedDataset], checks: list[dict[str, Any]]) -> None:
    interactions = loaded["interactions"]
    context = loaded["context"]

    actual_counts = {
        "interactions": None if interactions.error else len(interactions.rows),
        "context": None if context.error else len(context.rows),
    }
    add_check(
        checks,
        name="context_row_count_matches_interactions",
        title="context 与 interactions 行数相同",
        category="情境对齐",
        passed=(
            interactions.error is None
            and context.error is None
            and actual_counts["interactions"] == actual_counts["context"]
        ),
        expected="len(context) == len(interactions)",
        actual=actual_counts,
        detail=(
            file_error_detail(interactions)
            if interactions.error
            else (
                file_error_detail(context)
                if context.error
                else (
                    f"interactions={actual_counts['interactions']}，"
                    f"context={actual_counts['context']}"
                    if actual_counts["interactions"] != actual_counts["context"]
                    else ""
                )
            )
        ),
    )

    if interactions.error or context.error:
        detail = (
            file_error_detail(interactions)
            if interactions.error
            else file_error_detail(context)
        )
        add_check(
            checks,
            name="context_row_alignment",
            title="context 与 interactions 的 user_id/item_id/hour/device 逐行一致",
            category="情境对齐",
            passed=False,
            expected=0,
            actual=None,
            detail=detail,
        )
        add_check(
            checks,
            name="context_evening_rule",
            title="context.is_evening == (hour >= 18)",
            category="情境对齐",
            passed=False,
            expected=0,
            actual=None,
            detail=detail,
        )
        return

    fields = ("user_id", "item_id", "hour", "device")
    compared_rows = min(len(interactions.rows), len(context.rows))
    mismatch_rows = 0
    first_mismatch: dict[str, Any] | None = None
    for index in range(compared_rows):
        left = interactions.rows[index]
        right = context.rows[index]
        for field in fields:
            if field == "hour":
                left_value: Any = normalize_hour(left.get(field))
                right_value: Any = normalize_hour(right.get(field))
            else:
                left_value = clean(left.get(field))
                right_value = clean(right.get(field))
            if left_value != right_value:
                mismatch_rows += 1
                if first_mismatch is None:
                    first_mismatch = {
                        "row": index + 1,
                        "field": field,
                        "interactions": left_value,
                        "context": right_value,
                    }
                break

    lengths_match = len(interactions.rows) == len(context.rows)
    alignment_detail = ""
    if not lengths_match:
        alignment_detail = (
            f"行数不同: interactions={len(interactions.rows)}，"
            f"context={len(context.rows)}"
        )
    elif first_mismatch is not None:
        alignment_detail = (
            f"第 {first_mismatch['row']} 行 {first_mismatch['field']} 不一致: "
            f"interactions={first_mismatch['interactions']!r}，"
            f"context={first_mismatch['context']!r}"
        )
    add_check(
        checks,
        name="context_row_alignment",
        title="context 与 interactions 的 user_id/item_id/hour/device 逐行一致",
        category="情境对齐",
        passed=lengths_match and mismatch_rows == 0,
        expected=0,
        actual={
            "compared_rows": compared_rows,
            "mismatched_rows": mismatch_rows,
            "first_mismatch": first_mismatch,
        },
        detail=alignment_detail,
    )

    evening_violations = 0
    first_evening_violation: dict[str, Any] | None = None
    for index, row in enumerate(context.rows, start=1):
        hour = normalize_hour(row.get("hour"))
        evening_value = normalize_hour(row.get("is_evening"))
        if hour is None or evening_value not in (0, 1):
            violated = True
        else:
            violated = evening_value != int(hour >= 18)
        if violated:
            evening_violations += 1
            if first_evening_violation is None:
                first_evening_violation = {
                    "row": index,
                    "hour": hour,
                    "is_evening": evening_value,
                }
    add_check(
        checks,
        name="context_evening_rule",
        title="context.is_evening == (hour >= 18)",
        category="情境对齐",
        passed=evening_violations == 0,
        expected=0,
        actual={
            "violations": evening_violations,
            "first_violation": first_evening_violation,
        },
        detail=(
            f"首个不满足行: 第 {first_evening_violation['row']} 行"
            if first_evening_violation is not None
            else ""
        ),
    )


def build_summary(
    loaded: dict[str, LoadedDataset], checks: list[dict[str, Any]]
) -> dict[str, Any]:
    row_counts = {
        name: (None if info.error else len(info.rows))
        for name, info in loaded.items()
    }
    files_readable = sum(1 for info in loaded.values() if info.error is None)

    label_counts = None
    label_source_counts = None
    group_b_ratio = None
    texts = loaded["texts"]
    if texts.error is None:
        counts = count_values(texts.rows, "label")
        label_counts = {
            label: counts.get(label, 0) for label in TEXT_LABELS
        }
        sources = count_values(texts.rows, "label_source")
        label_source_counts = {
            source: sources.get(source, 0) for source in LABEL_SOURCES
        }
        group_b_ratio = ratio_payload(
            sources.get("groupB", 0), len(texts.rows)
        )

    noise_ratio = None
    interactions = loaded["interactions"]
    if interactions.error is None:
        noise_count = sum(
            1
            for row in interactions.rows
            if clean(row.get("is_noise")) == "1"
        )
        noise_ratio = ratio_payload(noise_count, len(interactions.rows))

    context_evening = None
    context = loaded["context"]
    if context.error is None:
        evening_count = sum(
            1
            for row in context.rows
            if clean(row.get("is_evening")) == "1"
        )
        context_evening = ratio_payload(evening_count, len(context.rows))

    social = loaded["social"]
    social_weight = None
    if social.error is None:
        weights = [
            weight
            for weight in (parse_weight(row.get("weight")) for row in social.rows)
            if weight is not None
        ]
        social_weight = {
            "min": round(min(weights), 6) if weights else None,
            "max": round(max(weights), 6) if weights else None,
        }

    passed_count = sum(1 for check in checks if check["passed"])
    return {
        "checks_total": len(checks),
        "checks_passed": passed_count,
        "checks_failed": len(checks) - passed_count,
        "files_readable": files_readable,
        "row_counts": row_counts,
        "text_label_counts": label_counts,
        "label_source_counts": label_source_counts,
        "group_b_ratio": group_b_ratio,
        "is_noise_ratio": noise_ratio,
        "context_evening": context_evening,
        "social_edge_count": None if social.error else len(social.rows),
        "social_weight": social_weight,
    }


def format_value(value: Any) -> str:
    if value is None:
        text = "N/A"
    elif isinstance(value, bool):
        text = "true" if value else "false"
    elif isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    else:
        text = str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def format_ratio(value: dict[str, Any] | None) -> str:
    if value is None:
        return "N/A"
    return f"{value['count']}/{value['total']}（{value['percent']}）"


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    overall = report["overall_passed"]
    failed = [check for check in report["checks"] if not check["passed"]]

    conclusion = "PASS" if overall else "FAIL"
    conclusion_detail = (
        f"全部 {summary['checks_total']} 项检查通过"
        if overall
        else f"{summary['checks_passed']}/{summary['checks_total']} 项通过，"
        f"{summary['checks_failed']} 项失败"
    )

    lines = [
        "# 数据质量审计报告",
        "",
        f"**总体结论：{conclusion}**（{conclusion_detail}）",
        "",
        "- 审计脚本：`scripts/check_data.py`",
        "- 所有检查项均为硬检查；任一失败时仍写出本报告，脚本以非 0 退出码结束。",
        "- 可重复性：报告不包含时间戳、随机数或本机环境信息；同一输入重复运行结果应一致。",
        "",
        "## 数据摘要",
        "",
        f"- 可读 CSV：{summary['files_readable']}/{len(DATASETS)}",
    ]
    if summary["row_counts"] is not None:
        lines.append(
            "- 行数："
            + "，".join(
                f"{name}={summary['row_counts'][name]}"
                for name in EXPECTED_ROW_COUNTS
            )
        )
    if summary["text_label_counts"] is not None:
        lines.append(
            "- 文本标签："
            + "，".join(
                f"{label}={summary['text_label_counts'][label]}"
                for label in TEXT_LABELS
            )
        )
    if summary["label_source_counts"] is not None:
        lines.append(
            "- label_source："
            + "，".join(
                f"{source}={summary['label_source_counts'][source]}"
                for source in LABEL_SOURCES
            )
            + f"；groupB 占比={format_ratio(summary['group_b_ratio'])}"
        )
    if summary["is_noise_ratio"] is not None:
        lines.append(
            f"- is_noise=1：{format_ratio(summary['is_noise_ratio'])}"
        )
    if summary["context_evening"] is not None:
        lines.append(
            "- context.is_evening=1："
            f"{format_ratio(summary['context_evening'])}"
        )
    if summary["social_edge_count"] is not None:
        social_weight = summary["social_weight"]
        lines.append(
            f"- social：边数={summary['social_edge_count']}，"
            f"weight范围={social_weight['min']}—{social_weight['max']}"
        )

    lines.extend(
        [
            "",
            "## 检查明细",
            "",
            "| # | 类别 | 检查项 | 结果 | 预期 | 实际 | 说明 |",
            "|---:|---|---|---|---|---|---|",
        ]
    )
    for index, check in enumerate(report["checks"], start=1):
        title = f"{check['title']} (`{check['name']}`)"
        lines.append(
            "| {index} | {category} | {title} | {result} | {expected} | {actual} | {detail} |".format(
                index=index,
                category=format_value(check["category"]),
                title=format_value(title),
                result="PASS" if check["passed"] else "FAIL",
                expected=format_value(check["expected"]),
                actual=format_value(check["actual"]),
                detail=format_value(check["detail"]) if check["detail"] else "—",
            )
        )

    lines.extend(["", "## 失败项", ""])
    if not failed:
        lines.append("无。")
    else:
        for check in failed:
            detail = check["detail"] or "实际值与预期不一致"
            lines.append(f"- `{check['name']}`（{check['title']}）：{detail}")

    lines.append("")
    return "\n".join(lines)


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="只读数据质量审计")
    parser.add_argument("--data-dir", default="data", help="数据目录，默认 data")
    parser.add_argument(
        "--reports-dir", default="reports", help="报告输出目录，默认 reports"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = Path(args.data_dir)
    reports_dir = Path(args.reports_dir)

    loaded = load_datasets(data_dir)
    checks: list[dict[str, Any]] = []
    check_files_and_sizes(loaded, checks)
    check_columns_and_values(loaded, checks)
    check_primary_keys(loaded, checks)
    check_labels(loaded, checks)
    check_noise(loaded, checks)
    check_social(loaded, checks)
    check_context(loaded, checks)

    failed_checks = [check for check in checks if check["hard"] and not check["passed"]]
    overall_passed = not failed_checks
    summary = build_summary(loaded, checks)
    report = {
        "overall_passed": overall_passed,
        "summary": summary,
        "checks": checks,
    }

    json_path = reports_dir / "data_audit.json"
    markdown_path = reports_dir / "data_audit.md"
    write_text(
        json_path,
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
    )
    write_text(markdown_path, render_markdown(report))

    print(
        "data audit: {status} ({passed}/{total} checks passed)".format(
            status="PASS" if overall_passed else "FAIL",
            passed=summary["checks_passed"],
            total=summary["checks_total"],
        )
    )
    print(f"json: {json_path}")
    print(f"markdown: {markdown_path}")
    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
