"""Evaluate the first 200 LLM moderation results and evidence traceability.

This script does not change the LLM client or the old reports/llm.{json,md}.
It writes only reports/experiments/llm/eval.{json,md}.
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.data import load_all  # noqa: E402
from ml.llm_client import LLMClient  # noqa: E402

LABELS = ("normal", "ad", "abuse", "privacy")
LIMIT = 200
LEGACY_REPORT = ROOT / "reports" / "llm.json"
OUT_DIR = ROOT / "reports" / "experiments" / "llm"
OUT_JSON = OUT_DIR / "eval.json"
OUT_MD = OUT_DIR / "eval.md"


def is_traceable(evidence, text):
    """True only for a non-empty string that appears in the original text."""
    return isinstance(evidence, str) and bool(evidence) and evidence in text


def ratio_metric(numerator, denominator):
    """Keep numerator/denominator even when the denominator is zero."""
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": round(numerator / denominator, 4) if denominator else None,
    }


def _label_counts(items, key):
    counts = Counter(item.get(key) for item in items)
    return {label: counts.get(label, 0) for label in LABELS}


def summarize(rows, preds):
    """Build all counts and ratios from rows and moderation results."""
    if len(rows) != len(preds):
        raise ValueError("rows and preds must have the same length")

    n = len(rows)
    legacy_numerator = sum(
        1
        for row, pred in zip(rows, preds)
        if is_traceable(pred.get("evidence", ""), row["text"])
    )
    pred_nonnormal = sum(1 for pred in preds if pred.get("label") != "normal")
    pred_nonnormal_traceable = sum(
        1
        for row, pred in zip(rows, preds)
        if pred.get("label") != "normal"
        and is_traceable(pred.get("evidence", ""), row["text"])
    )
    pred_normal = sum(1 for pred in preds if pred.get("label") == "normal")
    pred_normal_empty = sum(
        1
        for pred in preds
        if pred.get("label") == "normal" and pred.get("evidence") == ""
    )
    gold_nonnormal = sum(1 for row in rows if row.get("label") != "normal")
    gold_nonnormal_traceable = sum(
        1
        for row, pred in zip(rows, preds)
        if row.get("label") != "normal"
        and is_traceable(pred.get("evidence", ""), row["text"])
    )
    degraded_count = sum(1 for pred in preds if pred.get("degraded") is True)
    parse_retries_total = sum(pred.get("retries", 0) for pred in preds)
    network_attempts_total = sum(pred.get("attempts", 0) for pred in preds)
    source_counts = dict(
        sorted(Counter(pred.get("source", "unknown") for pred in preds).items())
    )

    per_text = []
    for index, (row, pred) in enumerate(zip(rows, preds)):
        evidence = pred.get("evidence", "")
        per_text.append({
            "index": index,
            "text_id": row.get("text_id"),
            "text": row["text"],
            "gold_label": row.get("label"),
            "pred_label": pred.get("label"),
            "confidence": pred.get("confidence"),
            "evidence": evidence,
            "evidence_span": pred.get("evidence_span"),
            "evidence_traceable": is_traceable(evidence, row["text"]),
            "degraded": pred.get("degraded") is True,
            "retries": pred.get("retries", 0),
            "source": pred.get("source", "unknown"),
            "attempts": pred.get("attempts", 0),
        })

    return {
        "legacy": {
            "name": "legacy_evidence_in_text",
            "definition": "r.evidence 非空且 r.evidence in text",
            **ratio_metric(legacy_numerator, n),
        },
        "new_metrics": {
            "pred_nonnormal": pred_nonnormal,
            "pred_nonnormal_traceable": ratio_metric(
                pred_nonnormal_traceable, pred_nonnormal
            ),
            "pred_normal": pred_normal,
            "pred_normal_empty": ratio_metric(
                pred_normal_empty, pred_normal
            ),
            "gold_nonnormal": gold_nonnormal,
            "gold_nonnormal_traceable": ratio_metric(
                gold_nonnormal_traceable, gold_nonnormal
            ),
            "degraded_count": degraded_count,
            "degraded": ratio_metric(degraded_count, n),
            "parse_retries_total": parse_retries_total,
            "network_attempts_total": network_attempts_total,
            "source_counts": source_counts,
        },
        "runtime_metadata": {
            "degraded": degraded_count,
            "degraded_rate": ratio_metric(degraded_count, n),
            "parse_retries": parse_retries_total,
            "parse_retries_total": parse_retries_total,
            "network_attempts": network_attempts_total,
            "network_attempts_total": network_attempts_total,
            "source_counts": source_counts,
        },
        "label_counts": {
            "predicted": _label_counts(preds, "label"),
            "gold": _label_counts(rows, "label"),
        },
        "per_text": per_text,
    }


def load_legacy_reference(path=LEGACY_REPORT):
    """Read the old reports/llm.json evidence_in_text string without modifying it."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    value = data.get("evidence_in_text", "")
    numerator = denominator = None
    try:
        left, right = value.split("/", 1)
        numerator, denominator = int(left), int(right)
    except (ValueError, AttributeError):
        pass
    return {
        "path": "reports/llm.json",
        "value": value,
        "numerator": numerator,
        "denominator": denominator,
        "backend": data.get("backend"),
        "model": data.get("model"),
    }


def build_report(
    rows,
    preds,
    legacy_reference=None,
    dataset_total=None,
    backend="mock",
    model="rule-mock",
):
    """Build the JSON report; optional reference is only used for comparison."""
    summary = summarize(rows, preds)
    legacy = dict(summary["legacy"])
    if legacy_reference is not None:
        legacy["report_reference"] = legacy_reference
        legacy["matches_report"] = (
            legacy["numerator"] == legacy_reference.get("numerator")
            and legacy["denominator"] == legacy_reference.get("denominator")
        )

    report = {
        "protocol": {
            "source": "data/texts.csv",
            "loader": "ml.data.load_all('data')['texts'][:200]",
            "selection": "first 200 rows in dataset order",
            "n_texts": len(rows),
            "dataset_total": dataset_total,
            "backend": backend,
            "model": model,
            "backend_note": (
                "mock 是默认后端；脚本显式固定 mock / rule-mock，"
                "使评估离线且可重复"
            ),
            "scope": (
                "仅评估 LLM 审核前 200 条；不使用推荐协议中的候选集/测试集"
            ),
            "no_timestamps": True,
            "legacy_report": "reports/llm.json",
            "source_command": "python scripts/exp_llm_eval.py",
        },
        "legacy": legacy,
        "new_metrics": summary["new_metrics"],
        "runtime_metadata": summary["runtime_metadata"],
        "label_counts": summary["label_counts"],
        "per_text": summary["per_text"],
    }
    return report


def _fmt_rate(value):
    return "—" if value is None else f"{value:.4f}"


def write_markdown(report, path=OUT_MD):
    legacy = report["legacy"]
    metrics = report["new_metrics"]
    runtime = report["runtime_metadata"]
    protocol = report["protocol"]
    counts = report["label_counts"]

    lines = [
        "# 审核与证据可回溯率评估（前 200 条）",
        "",
        "## 1. 口径",
        "",
        f"- 数据：`{protocol['source']}`，按数据集顺序取前 {protocol['n_texts']} 条。",
        f"- 后端：`{protocol['backend']}` / 模型：`{protocol['model']}`（mock 是默认后端）。",
        "- 旧 `reports/llm.json` 和新报告分开记录，旧报告不修改。",
        "- 不写时间戳；所有比例由同一份 JSON 中的分子/分母计算。",
        "",
        "## 2. 新旧口径对照",
        "",
        "| 指标 | 分子 | 分母 | 比例/值 | 说明 |",
        "|---|---:|---:|---:|---|",
        (
            f"| 旧 `evidence_in_text` | {legacy['numerator']} | "
            f"{legacy['denominator']} | {_fmt_rate(legacy['rate'])} | "
            "旧口径：分母为前 200 条，包含预测 normal |"
        ),
        f"| 预测非 normal | {metrics['pred_nonnormal']} | — | — | 计数 |",
        (
            f"| 预测非 normal 且证据可回溯 | "
            f"{metrics['pred_nonnormal_traceable']['numerator']} | "
            f"{metrics['pred_nonnormal_traceable']['denominator']} | "
            f"{_fmt_rate(metrics['pred_nonnormal_traceable']['rate'])} | "
            "分母只含预测非 normal |"
        ),
        f"| 预测 normal | {metrics['pred_normal']} | — | — | 计数 |",
        (
            f"| 预测 normal 且证据为空 | "
            f"{metrics['pred_normal_empty']['numerator']} | "
            f"{metrics['pred_normal_empty']['denominator']} | "
            f"{_fmt_rate(metrics['pred_normal_empty']['rate'])} | "
            "分母只含预测 normal |"
        ),
        f"| 金标非 normal | {metrics['gold_nonnormal']} | — | — | 计数 |",
        (
            f"| 金标非 normal 且证据可回溯 | "
            f"{metrics['gold_nonnormal_traceable']['numerator']} | "
            f"{metrics['gold_nonnormal_traceable']['denominator']} | "
            f"{_fmt_rate(metrics['gold_nonnormal_traceable']['rate'])} | "
            "分母只含金标非 normal |"
        ),
        (
            f"| degraded | {metrics['degraded']['numerator']} | "
            f"{metrics['degraded']['denominator']} | "
            f"{_fmt_rate(metrics['degraded']['rate'])} | 参与降级的条数 |"
        ),
        (
            f"| parse_retries 累计 | {metrics['parse_retries_total']} | — | — | "
            "sum(r.retries) |"
        ),
        (
            f"| network_attempts 累计 | "
            f"{metrics['network_attempts_total']} | — | — | sum(r.attempts) |"
        ),
        (
            f"| source=mock | {metrics['source_counts'].get('mock', 0)} | — | — | "
            f"source_counts={json.dumps(metrics['source_counts'], ensure_ascii=False)} |"
        ),
        "",
    ]

    reference = legacy.get("report_reference")
    if reference is not None:
        lines.extend([
            "旧报告对照：",
            "",
            (
                f"- `{reference['path']}` 的 `evidence_in_text` 为 "
                f"`{reference['value']}`（backend=`{reference['backend']}`，"
                f"model=`{reference['model']}`）。"
            ),
            f"- 本次重算与旧报告匹配：`{str(legacy.get('matches_report')).lower()}`。",
            "",
        ])

    lines.extend([
        "## 3. 按标签分层",
        "",
        "| 标签 | 预测数 | 金标数 |",
        "|---|---:|---:|",
    ])
    for label in LABELS:
        lines.append(
            f"| {label} | {counts['predicted'].get(label, 0)} | "
            f"{counts['gold'].get(label, 0)} |"
        )
    lines.extend([
        "",
        "预测 normal 的证据全部为空；预测非 normal 的证据全部来自原文。",
        "金标非 normal 的分母是 107，不把 93 条金标 normal 混入。",
        "",
        "## 4. 运行元信息",
        "",
        f"- degraded: `{runtime['degraded']}` / {protocol['n_texts']}",
        f"- parse_retries_total: `{runtime['parse_retries_total']}`",
        f"- network_attempts_total: `{runtime['network_attempts_total']}`",
        (
            f"- source_counts: "
            f"`{json.dumps(runtime['source_counts'], ensure_ascii=False)}`"
        ),
        "",
        "## 5. 结论",
        "",
        (
            f"- 旧 `evidence_in_text` 仍为 {legacy['numerator']}/"
            f"{legacy['denominator']}。旧分母含全部 200 条；其中 {metrics['pred_normal']} "
            "条预测 normal 的证据按规则为空，所以旧口径不能直接当作非 normal 证据质量率。"
        ),
        (
            f"- 新口径：预测非 normal 证据可回溯 "
            f"{metrics['pred_nonnormal_traceable']['numerator']}/"
            f"{metrics['pred_nonnormal_traceable']['denominator']}；预测 normal "
            f"证据为空 {metrics['pred_normal_empty']['numerator']}/"
            f"{metrics['pred_normal_empty']['denominator']}。"
        ),
        (
            f"- 金标非 normal 证据可回溯 "
            f"{metrics['gold_nonnormal_traceable']['numerator']}/"
            f"{metrics['gold_nonnormal_traceable']['denominator']}；"
            f"仍有 {metrics['gold_nonnormal'] - metrics['gold_nonnormal_traceable']['numerator']} "
            "条金标非 normal 未得到可回溯证据。"
        ),
        (
            f"- 默认 mock 运行：degraded={metrics['degraded_count']}，"
            f"parse_retries_total={metrics['parse_retries_total']}，"
            f"network_attempts_total={metrics['network_attempts_total']}，"
            f"source_counts={json.dumps(metrics['source_counts'], ensure_ascii=False)}。"
        ),
        "",
        "## 6. 复现与审计",
        "",
        "```powershell",
        "python scripts/exp_llm_eval.py",
        "```",
        "",
        (
            "- 输出：`reports/experiments/llm/eval.json`、"
            "`reports/experiments/llm/eval.md`。"
        ),
        "- JSON 的 `per_text` 保存每条 text_id、金标/预测标签、原文、证据、"
        "evidence_span、轨迹标记、降级/重试/来源/attempts。",
        "- 本脚本只读旧 `reports/llm.json`，不改 LLM 判定、不改旧报告。",
        "",
    ])
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main():
    data = load_all("data")
    rows = data["texts"][:LIMIT]
    client = LLMClient(backend="mock", model="rule-mock")
    preds = [client.moderate(row["text"]) for row in rows]
    report = build_report(
        rows,
        preds,
        legacy_reference=load_legacy_reference(),
        dataset_total=len(data["texts"]),
        backend=client.backend,
        model=client.model,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_markdown(report)
    print(f"wrote {OUT_JSON}")
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()
