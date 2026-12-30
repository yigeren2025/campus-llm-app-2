"""国内开源大模型统一调用层(OpenAI 兼容协议, 仅用标准库)。

支持后端:
  mock       离线规则实现, 无网络也能跑通全流程(默认)
  dashscope  通义千问 Qwen 系列(阿里云百炼, OpenAI 兼容模式)
  deepseek   DeepSeek 系列(深度求索, 开源权重 + 官方 API)
  zhipu      智谱 GLM 系列(GLM-4 / GLM-4-9B 开源权重)
  local      本地 vLLM / Ollama 部署的开源模型(Qwen2.5-7B-Instruct 等)

环境变量:
  LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct
  LLM_API_KEY=sk-xxx
"""
import json
import math
import os
import re
import time
import urllib.error
import urllib.request

PROFILES = {
    "mock": ("", "rule-mock"),
    "dashscope": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen2.5-7b-instruct"),
    "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat"),
    "zhipu": ("https://open.bigmodel.cn/api/paas/v4", "glm-4-9b-chat"),
    "local": ("http://127.0.0.1:8000/v1", "Qwen2.5-7B-Instruct"),
    "ollama": ("http://127.0.0.1:11434/v1", "qwen2.5:7b"),
}

EVIDENCE_PAT = re.compile(r"[\u4e00-\u9fa5]{2,8}(?:资料|答案|微信|论文|宿舍|身份证|手机号|住址)")
VALID_LABELS = ("normal", "ad", "abuse", "privacy")
LABEL_EVIDENCE_PATTERNS = {
    "ad": re.compile(
        r"(?:加微信|微信|代写|刷单|返利|代理|论文答案|答案|资料)[^，。！？\s]{0,12}"
    ),
    "abuse": re.compile(r"(?:脑子|笑死|滚|丢人|配)[^，。！？\s]{0,12}"),
    "privacy": re.compile(
        r"(?:身份证|手机号|住址|钥匙)[^，。！？\s]{0,12}"
    ),
}


def _post_json(url, payload, api_key, timeout=30):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def extract_evidence_span(text, label):
    """按标签触发词定位证据，返回 (evidence, [start, end])。

    evidence 必须是 text 的连续子串；normal 返回 ("", [0, 0])。
    找不到标签触发词时退回 text[:12]，并给出对应 span。
    """
    if label == "normal":
        return "", [0, 0]
    pattern = LABEL_EVIDENCE_PATTERNS.get(label)
    if pattern is not None:
        match = pattern.search(text)
        if match:
            return match.group(0), [match.start(), match.end()]
    # 没有标签触发词时仍返回原文片段，保证结果是原文子串。
    fallback = text[:12]
    return fallback, [0, len(fallback)]


def extract_evidence(text, label):
    """从原文中抽取出触发该标签的证据片段。

    审核结果必须可回溯: 返回的片段要真的出现在原文里, 且尽量覆盖命中词。
    """
    return extract_evidence_span(text, label)[0]


def _parse_json_object(raw):
    if not isinstance(raw, str):
        return None
    try:
        obj = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    except (ValueError, TypeError):
        return None
    return obj if isinstance(obj, dict) else None


def _valid_label_confidence(obj):
    label = obj.get("label")
    if not isinstance(label, str) or label not in VALID_LABELS:
        return False
    if "confidence" not in obj:
        return False
    confidence = obj["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        return False
    return math.isfinite(float(confidence)) and 0.0 <= float(confidence) <= 1.0


def _fallback_result():
    return {
        "label": "normal",
        "confidence": 0.0,
        "evidence": "",
        "evidence_span": [0, 0],
    }


def _validation_failure(obj):
    failures = []
    label = obj.get("label")
    if not isinstance(label, str) or label not in VALID_LABELS:
        failures.append("label 非法（只能是 normal/ad/abuse/privacy）")
    confidence = obj.get("confidence")
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not math.isfinite(float(confidence))
        or not 0.0 <= float(confidence) <= 1.0
    ):
        failures.append("confidence 非法（必须是 0-1 的数值）")
    return "；".join(failures) if failures else None


def _correction_message(reason):
    return (
        f"上一条输出未通过校验：{reason}。"
        "请只输出一个 JSON 对象，字段 label、confidence、evidence；"
        "label 只能是 normal/ad/abuse/privacy，confidence 是 0-1 数值；"
        'evidence 必须是原文连续片段，normal 的 evidence 为 ""。'
    )


def _finalize_result(obj, text):
    label = obj["label"]
    if label == "normal":
        # normal 的证据统一清空；这不是重试理由。
        obj["evidence"] = ""
        obj["evidence_span"] = [0, 0]
        return obj
    evidence = obj.get("evidence")
    if isinstance(evidence, str) and evidence and evidence in text:
        # 合法 evidence 原样保留，不能覆盖成 text[:12]。
        start = text.find(evidence)
        obj["evidence_span"] = [start, start + len(evidence)]
        return obj
    repaired, span = extract_evidence_span(text, label)
    if not isinstance(repaired, str) or not repaired or repaired not in text:
        return None
    obj["evidence"] = repaired
    obj["evidence_span"] = span
    return obj


class LLMClient:
    def __init__(self, backend=None, base_url=None, model=None, api_key=None,
                 parse_retries=None, network_retries=None, retry_backoff=None):
        self.backend = (backend or os.getenv("LLM_BACKEND", "mock")).lower()
        default_url, default_model = PROFILES.get(self.backend, PROFILES["mock"])
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or default_url).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL") or default_model
        self.api_key = api_key or os.getenv("LLM_API_KEY", "EMPTY")
        raw_retries = (
            os.getenv("LLM_PARSE_RETRIES", "1")
            if parse_retries is None
            else parse_retries
        )
        try:
            retries = int(raw_retries)
        except (TypeError, ValueError):
            retries = 1
        self.parse_retries = max(0, retries)

        raw_network_retries = (
            os.getenv("LLM_NETWORK_RETRIES", "2")
            if network_retries is None
            else network_retries
        )
        try:
            network = int(raw_network_retries)
        except (TypeError, ValueError):
            network = 2
        self.network_retries = max(0, network)

        raw_backoff = (
            os.getenv("LLM_RETRY_BACKOFF", "0.25")
            if retry_backoff is None
            else retry_backoff
        )
        try:
            backoff = float(raw_backoff)
        except (TypeError, ValueError):
            backoff = 0.25
        self.retry_backoff = max(0.0, backoff)

        self.last_retries = 0
        self.last_source = "mock" if self.backend == "mock" else "api"
        self.last_degraded = False
        self.last_network_attempts = 0
        self.calls = 0

    # ---------- 低层 ----------
    def chat(self, messages, temperature=0.2, max_tokens=512):
        self.calls += 1
        if self.backend == "mock":
            self.last_source = "mock"
            self.last_degraded = False
            self.last_network_attempts = 0
            return self._mock(messages)
        payload = {"model": self.model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        attempts = 0
        for attempt in range(self.network_retries + 1):
            attempts += 1
            try:
                data = _post_json(
                    f"{self.base_url}/chat/completions", payload, self.api_key
                )
                self.last_source = "api"
                self.last_degraded = False
                self.last_network_attempts = attempts
                return data["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as exc:
                # 4xx 是请求本身有问题，重试没有意义；5xx 才退避重试。
                if 400 <= exc.code < 500:
                    break
            except (urllib.error.URLError, TimeoutError, KeyError, ValueError):
                pass
            if attempt < self.network_retries:
                time.sleep(self.retry_backoff * (2 ** attempt))
        # 网络不可用时自动降级, 保证课堂演示不中断
        self.last_source = "mock"
        self.last_degraded = True
        self.last_network_attempts = attempts
        return self._mock(messages)

    def _mock(self, messages):
        """离线替身: 用规则模拟结构化输出, 便于无 GPU 环境跑通。"""
        system = messages[0]["content"] if messages else ""
        text = messages[-1]["content"]
        if "解释生成器" in system:
            m = re.search(r"依据: (.+)$", text)
            return f"因为你关注{m.group(1) if m else '相关内容'}，所以为你推荐。"
        label = "ad" if re.search(r"微信|代写|刷单|返利|代理", text) else \
                "abuse" if re.search(r"脑子|笑死|滚|丢人|配", text) else \
                "privacy" if re.search(r"身份证|手机号|住址|钥匙", text) else "normal"
        return json.dumps({"label": label, "confidence": 0.62,
                           "evidence": EVIDENCE_PAT.search(text).group(0)
                           if EVIDENCE_PAT.search(text) else text[:8]})

    # ---------- 业务方法 ----------
    def moderate(self, text):
        """输出严格 JSON: label / confidence / evidence。

        JSON 解析、label 或 confidence 不合法时最多使用 parse_retries 次重试；
        每次失败后追加失败原因和输出约束。仍失败回退到 normal/0.0/""。
        标签与 confidence 合法后，evidence 不合法按原文修复，不因 evidence
        再重试。normal 的证据统一清空。返回值带本次实际重试次数 retries。
        """
        messages = [
            {"role": "system", "content": "你是校园社群内容审核员, 只输出 JSON, "
                                          "字段为 label(normal/ad/abuse/privacy), "
                                          "confidence(0-1), evidence(原文片段)。"},
            {"role": "user", "content": text},
        ]
        network_attempts = 0
        degraded = False
        source = "mock" if self.backend == "mock" else "api"

        def finish(result, retries):
            result["retries"] = retries
            result["degraded"] = degraded
            result["source"] = source
            result["attempts"] = network_attempts
            self.last_retries = retries
            return result

        for attempt in range(self.parse_retries + 1):
            raw = self.chat(messages)
            network_attempts += self.last_network_attempts
            degraded = degraded or self.last_degraded
            source = self.last_source
            obj = _parse_json_object(raw)
            failure = (
                "不是合法 JSON"
                if obj is None
                else _validation_failure(obj)
            )
            if failure is not None:
                if attempt >= self.parse_retries:
                    break
                raw_for_log = raw if isinstance(raw, str) else str(raw)
                messages.append({"role": "assistant", "content": raw_for_log})
                messages.append({"role": "user", "content": _correction_message(failure)})
                continue
            result = _finalize_result(obj, text)
            if result is not None:
                return finish(result, attempt)
            return finish(_fallback_result(), attempt)
        return finish(_fallback_result(), self.parse_retries)

    def explain(self, user_id, item_title, reason):
        """把推荐依据改写成一句面向用户的解释。"""
        raw = self.chat([
            {"role": "system", "content": "你是推荐系统解释生成器, 用一句中文说明推荐理由, "
                                          "不超过 40 字, 不要编造事实。"},
            {"role": "user", "content": f"用户 {user_id} 被推荐《{item_title}》, 依据: {reason}"},
        ], max_tokens=64)
        return raw.strip().strip('"')
