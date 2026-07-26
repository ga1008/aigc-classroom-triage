"""四平台统一 chat 封装(DeepSeek / 火山引擎 / 通义千问 / 智谱)。

硅基流动已于 2026-07-23 永久弃用(账号停用)。

- 密钥从 lanshare .env 加载(见 config/ENV.md),本项目目录不落盘任何密钥;
- 各平台均为 OpenAI 兼容的 chat/completions 接口,仅 base_url 与鉴权头不同;
- chat() 返回完整记录 dict(含 provider/model/temperature/usage/ts),可直接写 JSONL。
"""

from __future__ import annotations

import os
import time
from datetime import datetime
from typing import Any

import requests
from dotenv import load_dotenv

ENV_PATH = os.getenv("AIGC_ENV_FILE", ".env")  # 指向含四平台 API key 的 .env
# override=True:Windows 用户环境变量里可能残留过期 key(2026-07-23 实测 shadow 掉 .env),以 .env 为准
load_dotenv(ENV_PATH, override=True)

REQUEST_TIMEOUT_SECONDS = 300
MAX_RETRIES = 3
RETRY_BASE_DELAY_SECONDS = 5

# 国内平台 API 必须直连:本机代理出口 IP 会被 DeepSeek 等拒绝(2026-07-23 实测 401)
_session = requests.Session()
_session.trust_env = False

PROVIDERS: dict[str, dict[str, str | None]] = {
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "key_env": "DEEPSEEK_API_KEY",
        "model_env": "DEEPSEEK_MODEL_STANDARD",
        "default_model": "deepseek-chat",
    },
    "volcengine": {
        "base_url": "https://ark.cn-beijing.volces.com/api/v3",
        "key_env": "ARK_API_KEY",
        "model_env": "VOLCENGINE_MODEL_STANDARD",
        "default_model": None,  # 火山必须用 .env 里配置的接入点/模型名
    },
    "qianwen": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "key_env": "QIANWEN_API_KEY",
        "model_env": "QIANWEN_MODEL_STANDARD",  # .env 未配则用 default_model
        "default_model": "qwen-plus",
    },
    "zhipu": {
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "key_env": "ZHIPU_API_KEY",
        "model_env": "ZHIPU_MODEL_STANDARD",
        "default_model": "glm-4-plus",
    },
}


class ProviderError(RuntimeError):
    """所有重试耗尽后抛出。"""


def resolve_model(provider: str) -> str:
    cfg = PROVIDERS[provider]
    model = os.getenv(cfg["model_env"] or "") or cfg["default_model"]
    if not model:
        raise ProviderError(f"{provider}: 模型名未配置(.env 缺 {cfg['model_env']})")
    return model


def chat(
    provider: str,
    messages: list[dict[str, str]],
    temperature: float | None = None,
    max_tokens: int | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """单次 chat 调用,返回可直接落盘 JSONL 的完整记录。

    temperature=None 表示不传该参数(平台默认),记录中存 null。
    """
    if provider not in PROVIDERS:
        raise ValueError(f"未知平台: {provider},可选 {sorted(PROVIDERS)}")
    cfg = PROVIDERS[provider]
    api_key = os.getenv(cfg["key_env"] or "")
    if not api_key:
        raise ProviderError(f"{provider}: 环境变量 {cfg['key_env']} 未设置,检查 {ENV_PATH}")

    resolved_model = model or resolve_model(provider)
    payload: dict[str, Any] = {"model": resolved_model, "messages": messages, "stream": False}
    if temperature is not None:
        payload["temperature"] = temperature
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens

    url = f"{cfg['base_url']}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        started = time.monotonic()
        try:
            resp = _session.post(url, json=payload, headers=headers, timeout=REQUEST_TIMEOUT_SECONDS)
            if resp.status_code == 429 or resp.status_code >= 500:
                raise ProviderError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            resp.raise_for_status()
            data = resp.json()
            choice = data["choices"][0]
            return {
                "provider": provider,
                "model": data.get("model", resolved_model),
                "temperature": temperature,
                "max_tokens": max_tokens,
                "messages": messages,
                "response": choice["message"]["content"],
                "finish_reason": choice.get("finish_reason"),
                "usage": data.get("usage"),
                "latency_s": round(time.monotonic() - started, 2),
                "ts": datetime.now().isoformat(timespec="seconds"),
            }
        except (requests.RequestException, ProviderError, KeyError, ValueError) as exc:
            last_error = exc
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BASE_DELAY_SECONDS * 2 ** (attempt - 1))
    raise ProviderError(f"{provider} 调用失败(重试 {MAX_RETRIES} 次): {last_error}")


EMBED_MODEL = "embedding-3"  # 智谱;硅基流动弃用后 embedding 统一走智谱(见 config/ENV.md)
EMBED_BATCH = 10


def embed(texts: list[str], max_chars: int = 3000) -> list[list[float]]:
    """批量文本向量化(智谱 embedding-3)。超长文本截断到 max_chars。"""
    api_key = os.getenv("ZHIPU_API_KEY")
    if not api_key:
        raise ProviderError(f"ZHIPU_API_KEY 未设置,检查 {ENV_PATH}")
    url = "https://open.bigmodel.cn/api/paas/v4/embeddings"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    out: list[list[float]] = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = [t[:max_chars] for t in texts[i:i + EMBED_BATCH]]
        payload = {"model": EMBED_MODEL, "input": batch}
        last_error: Exception | None = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                resp = _session.post(url, json=payload, headers=headers,
                                     timeout=REQUEST_TIMEOUT_SECONDS)
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise ProviderError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                resp.raise_for_status()
                data = resp.json()["data"]
                out.extend(e["embedding"] for e in sorted(data, key=lambda e: e["index"]))
                last_error = None
                break
            except (requests.RequestException, ProviderError, KeyError, ValueError) as exc:
                last_error = exc
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_BASE_DELAY_SECONDS * 2 ** (attempt - 1))
        if last_error is not None:
            raise ProviderError(f"zhipu-embed 批次 {i} 失败(重试 {MAX_RETRIES} 次): {last_error}")
    return out
