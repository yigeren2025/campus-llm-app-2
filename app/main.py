"""校园社群大模型推荐与审核平台后端。

启动: python app/main.py  ->  http://127.0.0.1:8000
页面: 登录 / 发布 / 推荐流 / 审核反馈
"""
import json
import os
import sys
import time

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
sys.path.insert(0, os.path.dirname(__file__))

import data as D  # noqa: E402
import llm_client  # noqa: E402
import recommend as RC  # noqa: E402

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA = D.load_all(os.path.join(BASE, "data"))
N_U, N_I = len(DATA["users"]), len(DATA["items"])
R = D.build_matrix(DATA["inter"], N_U, N_I)
W = np.zeros((N_U, N_U), dtype=np.float32)
for a, b, w in D.social_edges(DATA["social"], N_U):
    W[a, b] = W[b, a] = w

app = FastAPI(title="Campus Rec & Moderation")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "app", "static")), name="static")
ENGINE = {
    "rec": None,
    "scores": None,
    "items": {},
    "user_ids": set(),
    "llm": llm_client.LLMClient(),
    "cache": {},
    "explain_cache": {},
    "audit": [],
}


@app.on_event("startup")
def _warm():
    """拟合 ItemKNN 并预计算全部用户-内容分数；请求阶段不再重复 score(R)。"""
    t0 = time.time()
    ENGINE["rec"] = RC.ItemKNN(topk=30).fit(R)
    ENGINE["scores"] = ENGINE["rec"].score(R)
    ENGINE["items"] = {it["item_id"]: it for it in DATA["items"]}
    ENGINE["user_ids"] = {u["user_id"] for u in DATA["users"]}
    ENGINE["warm_sec"] = round(time.time() - t0, 2)


def _clear_recommendation_cache():
    """推荐缓存只依赖静态 DATA/R、已拟合模型与当前 LLM；清空即可强制重算。"""
    ENGINE["cache"].clear()
    ENGINE["explain_cache"].clear()


def _recommend_for_user(user_id: str, k: int):
    if user_id not in ENGINE["user_ids"]:
        raise HTTPException(404, "user not found")
    ck = f"{user_id}:{k}"
    if ck in ENGINE["cache"]:
        return ENGINE["cache"][ck]
    i = int(user_id[1:]) - 1
    S = ENGINE["scores"]
    # 过滤掉该用户已经交互过的内容, 只保留未读候选
    cand = [j for j in np.argsort(S[i])[::-1] if R[i, j] == 0][:k]
    out = []
    for j in cand:
        it = ENGINE["items"][f"i{j + 1:04d}"]
        reason = f"与你关注方向相近的《{it['category']}》内容"
        ekey = (user_id, it["item_id"], reason)
        if ekey not in ENGINE["explain_cache"]:
            ENGINE["explain_cache"][ekey] = ENGINE["llm"].explain(
                user_id, it["title"], reason
            )
        out.append({
            "item_id": it["item_id"],
            "title": it["title"],
            "category": it["category"],
            "score": round(float(S[i, j]), 4),
            "reason": ENGINE["explain_cache"][ekey],
        })
    ENGINE["cache"][ck] = out
    return out


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(BASE, "app", "static", "index.html"), encoding="utf-8") as f:
        return f.read()


@app.post("/api/login")
def login(body: dict):
    uid = body.get("user_id", "")
    if uid not in ENGINE["user_ids"]:
        raise HTTPException(404, "user not found")
    return {"user_id": uid, "name": f"用户{uid[1:]}"}


@app.post("/api/publish")
def publish(body: dict):
    """发布内容: 先过审核, 通过后才进入推荐池。"""
    text = (body.get("text") or "").strip()
    if len(text) < 4:
        raise HTTPException(400, "text too short")
    res = ENGINE["llm"].moderate(text)
    ENGINE["audit"].append({"text": text, **res})
    return {"audit": res, "published": res["label"] == "normal"}


@app.get("/api/recommend")
def recommend(user_id: str, k: int = 10):
    """给指定用户返回 Top-K 推荐, 并附可核验的理由。"""
    return JSONResponse(_recommend_for_user(user_id, k))


@app.post("/api/recommend_batch")
def recommend_batch(body: dict):
    """一次请求多个用户；每个用户的结果与单用户接口完全一致。"""
    user_ids = body.get("user_ids")
    if not isinstance(user_ids, list) or any(
        not isinstance(uid, str) for uid in user_ids
    ):
        raise HTTPException(400, "user_ids must be a list of strings")
    try:
        k = int(body.get("k", 10))
    except (TypeError, ValueError):
        raise HTTPException(400, "k must be an integer")
    results = {uid: _recommend_for_user(uid, k) for uid in user_ids}
    return {"k": k, "results": results}


@app.post("/api/cache/clear")
def clear_cache():
    """清空推荐结果缓存与解释缓存；供基准测试和缓存失效使用。"""
    _clear_recommendation_cache()
    return {
        "cleared": True,
        "cache_size": len(ENGINE["cache"]),
        "explain_cache_size": len(ENGINE["explain_cache"]),
    }


@app.get("/api/audit")
def audit(limit: int = 20):
    return ENGINE["audit"][-limit:]


@app.get("/api/stats")
def stats():
    return {"users": N_U, "items": N_I, "interactions": len(DATA["inter"]),
            "llm_backend": ENGINE["llm"].backend, "llm_model": ENGINE["llm"].model,
            "warm_sec": ENGINE.get("warm_sec"), "cache_size": len(ENGINE["cache"]),
            "explain_cache_size": len(ENGINE["explain_cache"]),
            "scores_ready": ENGINE["scores"] is not None}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
