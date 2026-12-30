"""Build the recommendation API latency benchmark and phase breakdown.

The official API table uses FastAPI TestClient with the in-process app. The
legacy reference is a separate Python direct path, so its numbers are never
mixed with the API P95 table. Only this script and reports are written.
"""
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

# Keep this benchmark offline and deterministic for the LLM explanations.
os.environ["LLM_BACKEND"] = "mock"
os.environ.pop("LLM_BASE_URL", None)
os.environ.pop("LLM_MODEL", None)
os.environ.pop("LLM_API_KEY", None)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app.main as API  # noqa: E402
import fastapi  # noqa: E402
import starlette  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

COUNTS = (1, 10, 100)
REPEATS = {1: 30, 10: 30, 100: 20}
K = 10
WARMUP_USERS = 100
MIN_CANDIDATES = 10
OUT_DIR = ROOT / "reports" / "experiments" / "perf"
OUT_JSON = OUT_DIR / "benchmark.json"
OUT_MD = OUT_DIR / "benchmark.md"


def machine_info():
    return {
        "os": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "numpy": np.__version__,
        "fastapi": fastapi.__version__,
        "starlette": starlette.__version__,
        "cpu_count": os.cpu_count(),
    }


def percentile_summary(values):
    raw = [round(float(value), 4) for value in values]
    arr = np.asarray(raw, dtype=float)
    return {
        "n": len(raw),
        "p50": round(float(np.percentile(arr, 50)), 4) if len(arr) else None,
        "p95": round(float(np.percentile(arr, 95)), 4) if len(arr) else None,
        "p99": round(float(np.percentile(arr, 99)), 4) if len(arr) else None,
        "raw_ms": raw,
    }


def select_benchmark_users(rows, R, limit=100, min_candidates=MIN_CANDIDATES):
    """First `limit` users in users.csv order with enough non-interacted items."""
    selected = []
    for index, row in enumerate(rows):
        if int((R[index] == 0).sum()) >= min_candidates:
            selected.append(row["user_id"])
            if len(selected) == limit:
                break
    return selected


def _legacy_reason(item):
    return f"与你关注方向相近的《{item['category']}》内容"


def legacy_batch(users, k=K, collect_phases=False):
    """Pre-unit-37 reference: score(R), rebuild items map, explain every hit."""
    results = {}
    score_ms = items_ms = sort_ms = explain_ms = 0.0
    total_start = time.perf_counter() if collect_phases else None

    for uid in users:
        i = int(uid[1:]) - 1
        if collect_phases:
            t0 = time.perf_counter()
            S = API.ENGINE["rec"].score(API.R)
            score_ms += (time.perf_counter() - t0) * 1000.0
        else:
            S = API.ENGINE["rec"].score(API.R)

        if collect_phases:
            t0 = time.perf_counter()
            items = {it["item_id"]: it for it in API.DATA["items"]}
            items_ms += (time.perf_counter() - t0) * 1000.0
        else:
            items = {it["item_id"]: it for it in API.DATA["items"]}

        if collect_phases:
            t0 = time.perf_counter()
            cand = [j for j in np.argsort(S[i])[::-1] if API.R[i, j] == 0][:k]
            sort_ms += (time.perf_counter() - t0) * 1000.0
        else:
            cand = [j for j in np.argsort(S[i])[::-1] if API.R[i, j] == 0][:k]

        out = []
        for j in cand:
            it = items[f"i{j + 1:04d}"]
            reason = _legacy_reason(it)
            if collect_phases:
                t0 = time.perf_counter()
                text = API.ENGINE["llm"].explain(uid, it["title"], reason)
                explain_ms += (time.perf_counter() - t0) * 1000.0
            else:
                text = API.ENGINE["llm"].explain(uid, it["title"], reason)
            out.append({
                "item_id": it["item_id"],
                "title": it["title"],
                "category": it["category"],
                "score": round(float(S[i, j]), 4),
                "reason": text,
            })
        results[uid] = out

    if not collect_phases:
        return {"k": k, "results": results}, None

    total_ms = (time.perf_counter() - total_start) * 1000.0
    overhead_ms = total_ms - score_ms - items_ms - sort_ms - explain_ms
    phases = {
        "scoring_before_ms": round(score_ms, 4),
        "items_map_before_ms": round(items_ms, 4),
        "sorting_ms": round(sort_ms, 4),
        "explain_ms": round(explain_ms, 4),
        "batch_overhead_ms": round(overhead_ms, 4),
        "direct_total_ms": round(total_ms, 4),
    }
    return {"k": k, "results": results}, phases


def current_batch_with_phases(users, k=K):
    """Instrument the current path without touching app/main.py."""
    results = {}
    sorting_ms = explain_ms = 0.0
    start = time.perf_counter()
    engine = API.ENGINE

    for uid in users:
        ck = f"{uid}:{k}"
        if ck in engine["cache"]:
            results[uid] = engine["cache"][ck]
            continue
        i = int(uid[1:]) - 1
        S = engine["scores"]
        t0 = time.perf_counter()
        cand = [j for j in np.argsort(S[i])[::-1] if API.R[i, j] == 0][:k]
        sorting_ms += (time.perf_counter() - t0) * 1000.0
        out = []
        for j in cand:
            it = engine["items"][f"i{j + 1:04d}"]
            reason = _legacy_reason(it)
            ekey = (uid, it["item_id"], reason)
            if ekey not in engine["explain_cache"]:
                t0 = time.perf_counter()
                engine["explain_cache"][ekey] = engine["llm"].explain(
                    uid, it["title"], reason
                )
                explain_ms += (time.perf_counter() - t0) * 1000.0
            out.append({
                "item_id": it["item_id"],
                "title": it["title"],
                "category": it["category"],
                "score": round(float(S[i, j]), 4),
                "reason": engine["explain_cache"][ekey],
            })
        engine["cache"][ck] = out
        results[uid] = out

    direct_ms = (time.perf_counter() - start) * 1000.0
    payload = {"k": k, "results": results}
    t0 = time.perf_counter()
    body = JSONResponse(payload).body
    serialization_ms = (time.perf_counter() - t0) * 1000.0
    overhead_ms = direct_ms - sorting_ms - explain_ms
    phases = {
        "sorting_ms": round(sorting_ms, 4),
        "explain_ms": round(explain_ms, 4),
        "serialization_ms": round(serialization_ms, 4),
        "batch_overhead_ms": round(overhead_ms, 4),
        "direct_total_ms": round(direct_ms, 4),
        "direct_plus_serialization_ms": round(direct_ms + serialization_ms, 4),
        "payload_bytes": len(body),
    }
    return payload, phases


def measure_startup_phases():
    t0 = time.perf_counter()
    data = API.D.load_all(os.path.join(API.BASE, "data"))
    n_u, n_i = len(data["users"]), len(data["items"])
    R = API.D.build_matrix(data["inter"], n_u, n_i)
    W = np.zeros((n_u, n_u), dtype=np.float32)
    for a, b, w in API.D.social_edges(data["social"], n_u):
        W[a, b] = W[b, a] = w
    data_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    rec = API.RC.ItemKNN(topk=30).fit(R)
    fit_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    rec.score(R)
    score_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "data_load_ms": round(data_ms, 4),
        "model_fit_ms": round(fit_ms, 4),
        "score_precompute_ms": round(score_ms, 4),
        "app_startup_warm_sec": API.ENGINE.get("warm_sec"),
        "note": (
            "Startup probes are separate from request latency; data_load includes "
            "data/texts/users/items/interactions/social and R/W construction."
        ),
    }


def run_warmup(client, users):
    before = API.ENGINE["llm"].calls
    t0 = time.perf_counter()
    response = client.post(
        "/api/recommend_batch", json={"user_ids": users, "k": K}
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "description": "one unrecorded 100-user batch before measurements",
        "users": len(users),
        "k": K,
        "repeats": 1,
        "recorded": False,
        "cache_state": "warm",
        "duration_ms": round(elapsed_ms, 4),
        "llm_calls": API.ENGINE["llm"].calls - before,
        "status_code": response.status_code,
    }


def run_api_cases(client, selected):
    cases = {}
    for count in COUNTS:
        users = selected[:count]
        cold_raw, warm_raw = [], []
        cold_calls, warm_calls = [], []
        for _ in range(REPEATS[count]):
            clear_response = client.post("/api/cache/clear")
            if clear_response.status_code != 200:
                raise RuntimeError("cache clear failed")

            before = API.ENGINE["llm"].calls
            t0 = time.perf_counter()
            response = client.post(
                "/api/recommend_batch", json={"user_ids": users, "k": K}
            )
            cold_raw.append((time.perf_counter() - t0) * 1000.0)
            if response.status_code != 200:
                raise RuntimeError(f"cold batch failed: {response.text}")
            cold_calls.append(API.ENGINE["llm"].calls - before)
            if cold_calls[-1] != count * K:
                raise RuntimeError(
                    f"cold explain calls expected {count * K}, got {cold_calls[-1]}"
                )

            before = API.ENGINE["llm"].calls
            t0 = time.perf_counter()
            response = client.post(
                "/api/recommend_batch", json={"user_ids": users, "k": K}
            )
            warm_raw.append((time.perf_counter() - t0) * 1000.0)
            if response.status_code != 200:
                raise RuntimeError(f"warm batch failed: {response.text}")
            warm_calls.append(API.ENGINE["llm"].calls - before)
            if warm_calls[-1] != 0:
                raise RuntimeError(
                    f"warm explain calls expected 0, got {warm_calls[-1]}"
                )

        cases[str(count)] = {
            "users": count,
            "k": K,
            "repeats": REPEATS[count],
            "cold": {
                **percentile_summary(cold_raw),
                "llm_calls": cold_calls,
                "expected_llm_calls": count * K,
                "cache_cleared_before_batch": True,
            },
            "warm": {
                **percentile_summary(warm_raw),
                "llm_calls": warm_calls,
                "cache_state": "same batch immediately after cold",
            },
        }
    return cases


def run_before_after(client, selected):
    cases = {}
    for count in COUNTS:
        users = selected[:count]
        legacy_raw, cold_raw, warm_raw = [], [], []
        for _ in range(REPEATS[count]):
            t0 = time.perf_counter()
            legacy_batch(users, K, collect_phases=False)
            legacy_raw.append((time.perf_counter() - t0) * 1000.0)

            clear_response = client.post("/api/cache/clear")
            if clear_response.status_code != 200:
                raise RuntimeError("cache clear failed")

            t0 = time.perf_counter()
            API.recommend_batch({"user_ids": users, "k": K})
            cold_raw.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            API.recommend_batch({"user_ids": users, "k": K})
            warm_raw.append((time.perf_counter() - t0) * 1000.0)

        legacy = percentile_summary(legacy_raw)
        current_cold = percentile_summary(cold_raw)
        current_warm = percentile_summary(warm_raw)
        cases[str(count)] = {
            "users": count,
            "k": K,
            "repeats": REPEATS[count],
            "legacy": legacy,
            "current_cold": current_cold,
            "current_warm": current_warm,
            "speedup_p95_cold": (
                round(legacy["p95"] / current_cold["p95"], 4)
                if current_cold["p95"] else None
            ),
            "speedup_p95_warm": (
                round(legacy["p95"] / current_warm["p95"], 4)
                if current_warm["p95"] else None
            ),
        }
    return {
        "layer": "Python direct function (no HTTP/TestClient)",
        "legacy_cache": "none; every call rebuilds score and items and explains each hit",
        "current_cache": "result and explain caches; cold clears, warm is immediate",
        "same_sample": True,
        "same_k": True,
        "same_mock_llm": True,
        "api_p95_is_separate": True,
        "cases": cases,
    }


def _summarize_phase_runs(runs, total_key, share_keys):
    keys = sorted(set().union(*(run.keys() for run in runs)))
    summary = {"samples": len(runs)}
    for key in keys:
        values = [run[key] for run in runs]
        if key == "payload_bytes":
            summary[key] = int(np.median(values))
        else:
            summary[key] = round(float(np.median(values)), 4)
    total = summary.get(total_key)
    summary["shares"] = {
        key.replace("_ms", ""): (
            round(summary[key] / total, 4) if total else None
        )
        for key in share_keys
    }
    return summary


def run_phase_probes(client, selected):
    current = {}
    legacy = {}
    current_share_keys = [
        "sorting_ms",
        "explain_ms",
        "serialization_ms",
        "batch_overhead_ms",
    ]
    legacy_share_keys = [
        "scoring_before_ms",
        "items_map_before_ms",
        "sorting_ms",
        "explain_ms",
        "batch_overhead_ms",
    ]
    for count in COUNTS:
        users = selected[:count]
        cold_runs, warm_runs = [], []
        for _ in range(REPEATS[count]):
            clear_response = client.post("/api/cache/clear")
            if clear_response.status_code != 200:
                raise RuntimeError("cache clear failed")
            _, cold_phases = current_batch_with_phases(users, K)
            _, warm_phases = current_batch_with_phases(users, K)
            cold_runs.append(cold_phases)
            warm_runs.append(warm_phases)
        current[str(count)] = {
            "samples": REPEATS[count],
            "cold": _summarize_phase_runs(
                cold_runs,
                "direct_plus_serialization_ms",
                current_share_keys,
            ),
            "warm": _summarize_phase_runs(
                warm_runs,
                "direct_plus_serialization_ms",
                current_share_keys,
            ),
        }

        legacy_runs = []
        for _ in range(REPEATS[count]):
            _, phases = legacy_batch(users, K, collect_phases=True)
            legacy_runs.append(phases)
        legacy[str(count)] = {
            "samples": REPEATS[count],
            "no_cache": _summarize_phase_runs(
                legacy_runs,
                "direct_total_ms",
                legacy_share_keys,
            ),
        }
    return {"current": current, "legacy": legacy}


def build_report(
    selected,
    eligible_count,
    startup_phases,
    warmup,
    cases,
    before_after,
    phase_probes,
):
    return {
        "protocol": {
            "source_command": "python scripts/exp_perf_benchmark.py",
            "data_source": "data/users.csv, data/texts.csv, data/items.csv, "
                           "data/interactions.csv, data/social.csv",
            "sample_selection": (
                "first 100 users in data/users.csv order with >=10 "
                "un-interacted candidates; first 1 and first 10 are prefixes"
            ),
            "k": K,
            "counts": list(COUNTS),
            "repeats": {str(count): REPEATS[count] for count in COUNTS},
            "warmup_users": WARMUP_USERS,
            "cold_procedure": (
                "POST /api/cache/clear, then POST /api/recommend_batch; "
                "clear request is not timed"
            ),
            "warm_procedure": (
                "immediately POST the same /api/recommend_batch again "
                "with caches populated"
            ),
            "cache_clear_route": "/api/cache/clear",
            "batch_route": "/api/recommend_batch",
            "llm_backend": "mock",
            "llm_model": "rule-mock",
            "network_used": False,
            "official_api_layer": "FastAPI TestClient (in-process, no network)",
            "legacy_layer": "Python direct legacy reference (no HTTP)",
            "percentile_method": (
                "numpy.percentile linear interpolation on the same raw samples"
            ),
            "startup_excluded_from_request_latency": True,
            "no_timestamps": True,
        },
        "machine": machine_info(),
        "sample": {
            "source": "data/users.csv",
            "eligible_count": eligible_count,
            "selected_count": len(selected),
            "k": K,
            "users": selected,
            "users_1": selected[:1],
            "users_10": selected[:10],
        },
        "warmup": warmup,
        "cases": cases,
        "phases": {
            "startup": startup_phases,
            **phase_probes,
        },
        "before_after": before_after,
        "notes": [
            "所有案例使用同一台机器、同一用户顺序、k=10、默认 mock/rule-mock。",
            "FastAPI TestClient 表是当前接口的正式基准；legacy 参考路径是独立 Python 直调层，两者不混成同一个 P95。",
            "before/after 的 current 使用 app.main.recommend_batch 直接 Python 调用，不走 HTTP，因此与 legacy 同层；API 正式表单独列出。",
            "冷缓存每次先 POST /api/cache/clear；热缓存紧接同 batch 再发一次。",
            "startup 的 data_load/model_fit/score_precompute 只列在 startup，不加入单次推荐 P95。",
            "serialization 用 JSONResponse 序列化同一 batch payload 测量；API 总耗时还包含 TestClient/ASGI 传输开销，因此不等于 direct+serialization。",
            "batch_overhead 是直接批处理耗时减去已单独计时的阶段后的残差，包含循环、缓存键检查、字典/结果组装等。",
            "phase 表是重复采样后的中位数；cases 的 P50/P95/P99 来自各自完整 raw_ms。",
            "小样本 P95 受进程噪声影响；1 用户 warm 的 P95 可能高于 cold，"
            "判断缓存收益时同时看 P50、100 用户样本和逐次 LLM 调用数。",
            "mock LLM 在冷缓存下每用户 10 次 explain；热缓存命中不调用 LLM。",
            "耗时受机器和进程状态影响，只用于同机同进程比较；禁止跨机器拼接。",
            "本提交只新增基准脚本、报告和测试，未修改 app/main.py 或第 37 个提交的缓存逻辑。",
        ],
    }


def _fmt_ms(value):
    return f"{value:.4f}"


def _fmt_share(value):
    return "—" if value is None else f"{value * 100:.1f}%"


def _phase_cell(phases, key):
    return f"{_fmt_ms(phases[key])} ({_fmt_share(phases['shares'].get(key[:-3]))})"


def write_markdown(report, path=OUT_MD):
    cases = report["cases"]
    current = report["phases"]["current"]
    legacy = report["phases"]["legacy"]
    startup = report["phases"]["startup"]
    before_after = report["before_after"]["cases"]
    protocol = report["protocol"]
    machine = report["machine"]
    sample = report["sample"]
    current100 = current["100"]["cold"]
    legacy100 = legacy["100"]["no_cache"]
    api100 = cases["100"]

    lines = [
        "# 推荐接口 P95 性能基准与耗时分解",
        "",
        "## 1. 口径",
        "",
        f"- 样本：`{sample['source']}` 原顺序中前 {sample['selected_count']} 个有 "
        f">={MIN_CANDIDATES} 个未交互候选的用户；1/10 用户为前 1/前 10。",
        f"- 参数：`k={protocol['k']}`，LLM=`{protocol['llm_backend']}`/"
        f"`{protocol['llm_model']}`，不联网。",
        f"- 重复：1 用户 {protocol['repeats']['1']} 次，10 用户 "
        f"{protocol['repeats']['10']} 次，100 用户 {protocol['repeats']['100']} 次。",
        f"- 预热：先跑一遍不落表的 {WARMUP_USERS} 用户 batch；"
        "之后每次 cold 先清缓存。",
        f"- 正式 API 层：{protocol['official_api_layer']}；legacy 参考层："
        f"{protocol['legacy_layer']}。",
        "- 冷缓存：每次先 `POST /api/cache/clear`（清结果缓存和解释缓存），"
        "再发 batch；热缓存：同一 batch 紧接再发一次。",
        "- startup 的 data_load/model_fit/score_precompute 单列，不计入单次推荐 P95。",
        "",
        "机器：",
        "",
        f"- OS：`{machine['os']}`",
        f"- Python：`{machine['python']}`",
        f"- NumPy：`{machine['numpy']}`",
        f"- CPU 数：`{machine['cpu_count']}`",
        "",
        "完整 100 个用户列表在 `benchmark.json` 的 `sample.users`，"
        "1/10 用户样本是其前缀。",
        "",
        "## 2. 正式 API 基准（P50/P95/P99，ms）",
        "",
        "| 用户数 | 缓存 | 样本数 | P50 | P95 | P99 |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for count in COUNTS:
        case = cases[str(count)]
        for cache in ("cold", "warm"):
            result = case[cache]
            lines.append(
                f"| {count} | {cache} | {result['n']} | "
                f"{_fmt_ms(result['p50'])} | {_fmt_ms(result['p95'])} | "
                f"{_fmt_ms(result['p99'])} |"
            )
    lines.extend([
        "",
        "`cases` 保留每次 latency（`raw_ms`）。冷缓存每批的 LLM explain 调用数应为 "
        "`用户数 × 10`，热缓存应为 0；`benchmark.json` 中逐次记录。",
        "",
        "## 3. 启动阶段（一次，单独列出）",
        "",
        "| 阶段 | 耗时 ms |",
        "|---|---:|",
        f"| data_load | {_fmt_ms(startup['data_load_ms'])} |",
        f"| model_fit | {_fmt_ms(startup['model_fit_ms'])} |",
        f"| score_precompute | {_fmt_ms(startup['score_precompute_ms'])} |",
        "",
        f"启动后 `ENGINE['warm_sec']`：`{startup['app_startup_warm_sec']}` 秒；"
        "该项不加入请求 P95。",
        "",
        "## 4. 请求阶段分解（中位数，括号内为占比）",
        "",
        "### 4.1 当前路径（current）",
        "",
        "| 用户数 | 缓存 | sorting | explain | serialization | batch_overhead | total+ser |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ])
    for count in COUNTS:
        for cache in ("cold", "warm"):
            p = current[str(count)][cache]
            lines.append(
                f"| {count} | {cache} | "
                f"{_phase_cell(p, 'sorting_ms')} | "
                f"{_phase_cell(p, 'explain_ms')} | "
                f"{_phase_cell(p, 'serialization_ms')} | "
                f"{_phase_cell(p, 'batch_overhead_ms')} | "
                f"{_fmt_ms(p['direct_plus_serialization_ms'])} |"
            )
    lines.extend([
        "",
        "占比的分母是 `direct_plus_serialization_ms`；"
        "`serialization` 用同一 payload 的 JSONResponse 编码测量。",
        "",
        "### 4.2 legacy 参考路径（无缓存）",
        "",
        "| 用户数 | scoring_before | items_map | sorting | explain | batch_overhead | total |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for count in COUNTS:
        p = legacy[str(count)]["no_cache"]
        lines.append(
            f"| {count} | "
            f"{_phase_cell(p, 'scoring_before_ms')} | "
            f"{_phase_cell(p, 'items_map_before_ms')} | "
            f"{_phase_cell(p, 'sorting_ms')} | "
            f"{_phase_cell(p, 'explain_ms')} | "
            f"{_phase_cell(p, 'batch_overhead_ms')} | "
            f"{_fmt_ms(p['direct_total_ms'])} |"
        )
    lines.extend([
        "",
        "legacy 每次请求重新 `score(R)`、重建 `items` 映射、对每个候选调用 "
        "`explain`，没有结果缓存或解释缓存。",
        "",
        "## 5. Before / After 对照（同一 Python 直调层）",
        "",
        "| 用户数 | legacy P95 | current cold P95 | current warm P95 | cold speedup | warm speedup |",
        "|---:|---:|---:|---:|---:|---:|",
    ])
    for count in COUNTS:
        case = before_after[str(count)]
        lines.append(
            f"| {count} | {_fmt_ms(case['legacy']['p95'])} | "
            f"{_fmt_ms(case['current_cold']['p95'])} | "
            f"{_fmt_ms(case['current_warm']['p95'])} | "
            f"{case['speedup_p95_cold']}x | {case['speedup_p95_warm']}x |"
        )
    lines.extend([
        "",
        "这张 before/after 表不是 TestClient 的 HTTP 结果：legacy 与 current 都在 "
        "Python 直调层；`app.main.recommend_batch` 直接调用，未经过 HTTP 序列化。"
        "正式 API 表在第 2 节，两个层级的 P95 不混用。",
        "",
        "## 6. 结论",
        "",
        "- 正式 API 基准使用 FastAPI TestClient；P95 来自完整重复样本，不是单次请求。",
        (
            "- 当前路径的 100 用户冷启动成本较分散：sorting、explain、serialization、"
            "batch_overhead 分别约 "
            f"{current100['shares']['sorting'] * 100:.1f}%/"
            f"{current100['shares']['explain'] * 100:.1f}%/"
            f"{current100['shares']['serialization'] * 100:.1f}%/"
            f"{current100['shares']['batch_overhead'] * 100:.1f}%；"
            "热缓存命中后 sorting/explain 为 0，direct+serialization 几乎全是序列化。"
        ),
        "- legacy 参考路径在每次请求里重复 score、重建 items 并逐候选 explain；"
        f"100 用户时 scoring_before 约占 "
        f"{legacy100['shares']['scoring_before'] * 100:.1f}%，是旧路径的主要成本。",
        "- 当前路径把 score 预计算移到 startup，并复用结果/解释缓存；"
        f"正式 API 100 用户的 cold/warm P95 为 {_fmt_ms(api100['cold']['p95'])}/"
        f"{_fmt_ms(api100['warm']['p95'])} ms；payload 约 "
        f"{current100['payload_bytes']} 字节，序列化和 ASGI 传输仍有成本。",
        "- 小样本 P95 受进程噪声影响；1 用户 warm 的 P95 可能高于 cold，"
        "判断缓存收益时同时看 P50、100 用户样本和逐次 LLM 调用数。",
        "- 具体 phase 占比见第 4 节；batch_overhead 是未单独计时的循环、缓存键检查、"
        "结果组装等残差，不把它误读为某个单一 API 调用。",
        "- 本轮没改 app/main.py 或第 37 个提交的缓存/预计算逻辑；mock、无网络、无时间戳。",
        "",
        "## 7. 复现",
        "",
        "```powershell",
        "python scripts/exp_perf_benchmark.py",
        "```",
        "",
        "- 输出：`reports/experiments/perf/benchmark.json`、"
        "`reports/experiments/perf/benchmark.md`。",
        "- JSON 保留 cases 和 before_after 的 raw_ms、P50/P95/P99、样本数、"
        "warmup、机器信息、阶段中位数与占比、full user list。",
        "- 本报告不含时间戳；raw latency 会随机器/进程状态变化，必须在同机重新测量。",
        "",
    ])
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main():
    if API.ENGINE["llm"].backend != "mock" or API.ENGINE["llm"].model != "rule-mock":
        raise RuntimeError("benchmark must use mock/rule-mock")

    eligible = []
    for index, row in enumerate(API.DATA["users"]):
        if int((API.R[index] == 0).sum()) >= MIN_CANDIDATES:
            eligible.append(row["user_id"])
    selected = select_benchmark_users(API.DATA["users"], API.R)
    if len(selected) != 100:
        raise RuntimeError(f"expected 100 users, got {len(selected)}")

    startup_phases = measure_startup_phases()
    with TestClient(API.app) as client:
        startup_phases["app_startup_warm_sec"] = API.ENGINE.get("warm_sec")
        warmup = run_warmup(client, selected[:WARMUP_USERS])
        if warmup["status_code"] != 200:
            raise RuntimeError("warmup failed")
        if warmup["llm_calls"] != WARMUP_USERS * K:
            raise RuntimeError("warmup did not fill the explain cache as expected")
        cases = run_api_cases(client, selected)
        before_after = run_before_after(client, selected)
        phase_probes = run_phase_probes(client, selected)

    report = build_report(
        selected,
        len(eligible),
        startup_phases,
        warmup,
        cases,
        before_after,
        phase_probes,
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
