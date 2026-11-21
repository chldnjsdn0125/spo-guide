"""Gemini(google-genai) 래퍼 + 로컬 폴백 임베딩.

- 모든 호출은 asyncio 기반(client.aio) + 타임아웃 + 429/5xx 지수 백오프 재시도
- 실패 시 예외를 올리지 않고 None 을 반환 → 에이전트가 규칙 기반 폴백으로 전환
- 키가 없거나 무료 쿼터 소진 시에도 시연이 끊기지 않도록 해시 임베딩(local-hash) 제공
"""
from __future__ import annotations

import asyncio
import contextvars
import hashlib
import logging
import math
import re
import zlib
from collections import OrderedDict
from typing import Awaitable, Callable, TypeVar

from pydantic import BaseModel

from .config import settings

log = logging.getLogger("spo.llm")

try:
    from google import genai
    from google.genai import errors as genai_errors
    from google.genai import types
except ImportError:  # pragma: no cover
    genai = None

T = TypeVar("T", bound=BaseModel)

LOCAL_BACKEND = "local-hash"
# 빠른 1차 응답(fast pass): 이 요청 안에서는 Gemini 를 부르지 않고 규칙·로컬 임베딩만 사용
OFFLINE = contextvars.ContextVar("spo_offline", default=False)
LOCAL_DIM = 768
RETRYABLE = {429, 500, 502, 503, 504}


# ─────────────────────────── 로컬 해시 임베딩 ───────────────────────────
def _features(text: str) -> list[str]:
    """어절 + 문자 2·3-gram. 한국어 조사 변화('주차장이/주차장')에 강하다."""
    words = re.findall(r"[0-9a-z가-힣]+", text.lower())
    feats: list[str] = []
    for w in words:
        feats.append("w:" + w)
        if len(w) == 1:
            feats.append("c1:" + w)
        for n in (2, 3):
            feats.extend(f"c{n}:" + w[i:i + n] for i in range(len(w) - n + 1))
    return feats


def hash_embed(text: str, dim: int = LOCAL_DIM) -> list[float]:
    counts: dict[str, int] = {}
    for f in _features(text):
        counts[f] = counts.get(f, 0) + 1
    vec = [0.0] * dim
    for f, c in counts.items():
        h = zlib.crc32(f.encode())  # 프로세스 간 안정적인 해시
        vec[h % dim] += (1.0 if (h >> 16) & 1 else -1.0) * (1 + math.log(c))
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


# ─────────────────────────── Gemini 클라이언트 ───────────────────────────
class GeminiClient:
    def __init__(self) -> None:
        self.enabled = bool(settings.gemini_api_key) and genai is not None
        self._client = genai.Client(api_key=settings.gemini_api_key) if self.enabled else None
        self._sem = asyncio.Semaphore(4)
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._cache_max = 2048

    @property
    def embed_backend(self) -> str:
        return f"gemini-{settings.embed_model}-{settings.embed_dim}"

    async def _call(self, factory: Callable[[], Awaitable], retries: int, max_wait: float = 4.0):
        """429/5xx 재시도. 429 응답이 알려 주는 대기 시간(retry in Ns)을 따르되 max_wait 을 넘으면 포기.
        - 실시간 질의: max_wait 작게 → 오래 기다리지 않고 호출자가 로컬로 폴백
        - 대량 적재(ingest): max_wait 크게 → 분당 쿼터가 풀릴 때까지 기다렸다가 이어서 적재"""
        delay = 1.0
        for attempt in range(retries + 1):
            try:
                async with self._sem:
                    return await asyncio.wait_for(factory(), timeout=settings.llm_timeout)
            except genai_errors.APIError as e:
                code = getattr(e, "code", None)
                if code in RETRYABLE and attempt < retries:
                    m = re.search(r"retry in ([\d.]+)s|retryDelay'?:\s*'(\d+)s", str(e))
                    wait = max(delay, float(m.group(1) or m.group(2)) + 1) if m else delay
                    if wait > max_wait:
                        raise
                    log.warning("Gemini %s → %.0fs 후 재시도 (%d/%d)", code, wait, attempt + 1, retries)
                    await asyncio.sleep(wait)
                    delay *= 2
                    continue
                raise

    # ---------- Embedding ----------
    async def embed(self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT",
                    retries: int = 2, max_wait: float = 4.0) -> list[list[float]]:
        """texts → 벡터. 실패 시 예외를 올린다(백엔드 혼용 방지 위해 호출자가 폴백 결정)."""
        if not self.enabled:
            raise RuntimeError("GEMINI_API_KEY 미설정")
        keys = [hashlib.sha1(f"{task_type}|{t}".encode()).hexdigest() for t in texts]
        out: list[list[float] | None] = [self._cache.get(k) for k in keys]
        missing = [i for i, v in enumerate(out) if v is None]
        for s in range(0, len(missing), 100):  # API 배치 한도 100
            idx = missing[s:s + 100]
            resp = await self._call(lambda idx=idx: self._client.aio.models.embed_content(
                model=settings.embed_model,
                contents=[texts[i] for i in idx],
                config=types.EmbedContentConfig(task_type=task_type,
                                                output_dimensionality=settings.embed_dim),
            ), retries, max_wait)
            for i, emb in zip(idx, resp.embeddings):
                out[i] = list(emb.values)
                self._cache[keys[i]] = out[i]
                if len(self._cache) > self._cache_max:
                    self._cache.popitem(last=False)
        return out  # type: ignore[return-value]

    # ---------- Generation ----------
    @staticmethod
    def _gen_config(model: str, system: str | None, temperature: float,
                    schema: type[BaseModel] | None, thinking: str | int | None):
        cfg: dict = {"temperature": temperature}
        if system:
            cfg["system_instruction"] = system
        if schema is not None:
            cfg["response_mime_type"] = "application/json"
            cfg["response_schema"] = schema
        if thinking:
            if "2.5" in model:  # 2.5 계열: 토큰 예산 (숫자로 지정된 경우만)
                if str(thinking).lstrip("-").isdigit():
                    cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=int(thinking))
            elif not str(thinking).lstrip("-").isdigit():  # 3 계열: 수준
                cfg["thinking_config"] = types.ThinkingConfig(thinking_level=str(thinking))
        return types.GenerateContentConfig(**cfg)

    async def stream_text(self, messages: list[dict], *, model: str, temperature: float = 0.3,
                          thinking: str | None = None):
        """챗봇 폴백용 스트리밍. messages 는 OpenAI 형식(system/user/assistant)."""
        system = "\n".join(m["content"] for m in messages if m["role"] == "system") or None
        contents = [types.Content(role="model" if m["role"] == "assistant" else "user",
                                  parts=[types.Part(text=m["content"])]) for m in messages if m["role"] != "system"]
        cfg = self._gen_config(model, system, temperature, None, thinking)
        stream = await asyncio.wait_for(self._client.aio.models.generate_content_stream(
            model=model, contents=contents, config=cfg), timeout=settings.llm_timeout)
        async for chunk in stream:
            if chunk.text:
                yield chunk.text

    async def generate_json(self, prompt: str, schema: type[T], *, model: str,
                            thinking: str | int | None = None, system: str | None = None,
                            temperature: float = 0.2, retries: int = 1) -> T | None:
        """모델을 명시해서 호출. 어떤 모델을 쓸지는 app/router.py 가 결정한다."""
        if not self.enabled:
            return None
        try:
            resp = await self._call(lambda: self._client.aio.models.generate_content(
                model=model, contents=prompt,
                config=self._gen_config(model, system, temperature, schema, thinking),
            ), retries)
            if isinstance(resp.parsed, schema):
                return resp.parsed
            return schema.model_validate_json(resp.text or "{}")
        except Exception as e:  # 쿼터 초과·타임아웃·파싱 실패 모두 폴백 대상
            log.warning("Gemini 실패(%s, %s): %s", model, schema.__name__, e)
            return None


gemini = GeminiClient()


# ─────────────────────────── Groq (OpenAI 호환) ───────────────────────────
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqClient:
    """Groq 클라이언트. 실패(한도 초과 포함) 시 기다리지 않고 None/예외 → 호출자가 Gemini 로 즉시 전환.
    무료 한도가 분당 8천 토큰으로 작기 때문에, 여기서 재시도하면 다음 공급자로 넘어가는 시간만 늦어진다."""

    def __init__(self) -> None:
        self.enabled = bool(settings.groq_api_key)
        self._client = None  # httpx 클라이언트는 이벤트 루프에 묶이므로 호출마다 생성 (서버리스 안전)

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {settings.groq_api_key}"}

    def _body(self, messages: list[dict], reasoning: str, temperature: float, **extra) -> dict:
        body = {"model": settings.groq_model, "messages": messages, "temperature": temperature, **extra}
        if "gpt-oss" in settings.groq_model:
            body["reasoning_effort"] = reasoning
            body["include_reasoning"] = False  # 추론 과정이 사용자에게 노출되지 않도록
        return body

    async def generate_json(self, prompt: str, schema: type[T], *, system: str | None = None,
                            temperature: float = 0.2, reasoning: str = "low") -> T | None:
        if not self.enabled or OFFLINE.get():
            return None
        import httpx
        messages = ([{"role": "system", "content": system + "\n반드시 지정된 JSON 스키마로만 답한다."}] if system else []) \
            + [{"role": "user", "content": prompt}]
        body = self._body(messages, reasoning, temperature, response_format={
            "type": "json_schema", "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()}})
        try:
            async with httpx.AsyncClient(timeout=settings.llm_timeout) as c:
                r = await c.post(GROQ_URL, headers=self._headers(), json=body)
            if r.status_code != 200:
                log.warning("Groq 실패(%s, %s): %s %s", settings.groq_model, schema.__name__, r.status_code, r.text[:160])
                return None
            return schema.model_validate_json(r.json()["choices"][0]["message"]["content"])
        except Exception as e:
            log.warning("Groq 실패(%s, %s): %s", settings.groq_model, schema.__name__, e)
            return None

    async def stream_text(self, messages: list[dict], *, temperature: float = 0.3, reasoning: str = "low"):
        """챗봇용 스트리밍. 글자 조각(str)을 순서대로 내보낸다. 시작 전에 실패하면 예외."""
        import httpx
        body = self._body(messages, reasoning, temperature, stream=True)
        async with httpx.AsyncClient(timeout=settings.llm_timeout) as c:
            async with c.stream("POST", GROQ_URL, headers=self._headers(), json=body) as r:
                if r.status_code != 200:
                    raise RuntimeError(f"Groq {r.status_code}: {(await r.aread())[:160]!r}")
                async for line in r.aiter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    import json as _json
                    delta = _json.loads(line[6:])["choices"][0].get("delta") or {}
                    if delta.get("content"):
                        yield delta["content"]


groq = GroqClient()
