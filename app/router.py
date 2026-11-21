"""모델 분기(가벼운/고성능) 정책 — 어떤 작업을 어떤 모델로 보낼지 여기서만 결정한다.

1) 작업별 기본 등급 (TASK_TIER)
     analyze·refine·answer → LIGHT   : 짧고 정형화된 출력, 실시간 타이핑마다 호출 → 속도·쿼터 우선
     policy_draft·faq_draft → HEAVY  : 긴 글 작성, 버튼 클릭 시에만 호출 → 품질 우선
2) 난이도 기반 승격
     answer   : 근거가 2개 이상 카테고리(법령+강좌 등)에 걸치거나, 글이 길거나, 상위 근거 점수가 비슷해 판단이 애매하면 HEAVY
     analyze  : LIGHT 결과의 확신도가 낮거나, '오분류' 판정이 확신 없이 나오면 HEAVY 로 재판단 (cascade)
3) 실패 시 반대쪽 모델로 재시도
     LIGHT 실패(파싱 오류·타임아웃) → HEAVY 로 승격 / HEAVY 실패(쿼터 초과 등) → LIGHT 로 강등
     Gemini 무료 쿼터는 모델별로 따로 잡히므로 한쪽이 429 여도 다른 쪽은 살아 있는 경우가 많다.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TypeVar

from pydantic import BaseModel

from .config import settings
from .llm import OFFLINE, gemini, groq

T = TypeVar("T", bound=BaseModel)

LIGHT, HEAVY = "light", "heavy"

TASK_TIER = {
    "analyze": LIGHT,
    "refine": LIGHT,
    "answer": LIGHT,
    "policy_draft": HEAVY,
    "faq_draft": HEAVY,
}


@dataclass
class Route:
    task: str
    tier: str
    reason: str


def model_of(tier: str) -> str:
    return settings.llm_heavy if tier == HEAVY else settings.llm_light


def thinking_of(tier: str) -> str:
    return settings.thinking_heavy if tier == HEAVY else settings.thinking_light


# ─────────────────────────── 라우팅 정책 ───────────────────────────
def route_task(task: str) -> Route:
    tier = TASK_TIER[task]
    return Route(task, tier, "작업 기본값(" + ("긴 글 작성" if tier == HEAVY else "짧은 정형 출력") + ")")


def route_answer(query: str, cands: list) -> Route:
    """RAG 답변: 근거 구성과 질문 길이로 난이도 판단."""
    cats = {h.metadata.get("category") for h in cands}
    if len(cats) >= 2 and "law_rule" in cats:
        return Route("answer", HEAVY, "법령+데이터 복합 근거")
    if len(cats) >= 3:
        return Route("answer", HEAVY, f"근거 카테고리 {len(cats)}종")
    if len(query) > 400:
        return Route("answer", HEAVY, f"긴 본문({len(query)}자)")
    if len(cands) >= 3 and cands[0].score - cands[2].score < 0.02:
        return Route("answer", HEAVY, "상위 근거 점수 차이가 작아 판단이 애매함")
    return Route("answer", LIGHT, "단일 근거 단순 질의")


def escalation_reason(analysis: dict, selected: str) -> str | None:
    """가벼운 모델의 분류 결과를 고성능 모델로 다시 판단해야 하는지."""
    conf = float(analysis.get("confidence", 0))
    if conf < settings.escalate_conf:
        return f"분류 확신도 낮음({conf:.2f} < {settings.escalate_conf})"
    if analysis.get("predicted_board") != selected and conf < 0.8:
        return f"오분류 판정이 확신 부족({conf:.2f}) — 잘못된 이관 안내 방지"
    return None


# ─────────────────────────── 실행 ───────────────────────────
def attempt_chain(tier: str) -> list[tuple[str, str]]:
    """시도 순서 [(공급자, 등급)].
    공급자 순서대로 같은 등급을 시도하고, 마지막에 Gemini 반대 등급으로 한 번 더 (기존 전환 규칙 유지).
    예) groq,gemini + light → [groq:light, gemini:light, gemini:heavy]"""
    providers = [p for p in settings.llm_provider_order
                 if (p == "groq" and groq.enabled) or (p == "gemini" and gemini.enabled)]
    chain = [(p, tier) for p in providers]
    if "gemini" in providers:
        chain.append(("gemini", LIGHT if tier == HEAVY else HEAVY))
    return chain


def label_of(provider: str, tier: str) -> str:
    return f"groq/{settings.groq_model}" if provider == "groq" else model_of(tier)


async def _attempt(provider: str, tier: str, prompt: str, schema: type[T], system: str | None,
                   temperature: float, last: bool) -> T | None:
    if provider == "groq":
        reasoning = settings.groq_reasoning_heavy if tier == HEAVY else settings.groq_reasoning_light
        return await groq.generate_json(prompt, schema, system=system, temperature=temperature, reasoning=reasoning)
    # 마지막 시도가 아니면 재시도 없이 → 실패 시 기다리지 않고 다음 후보로 즉시 전환
    return await gemini.generate_json(prompt, schema, model=model_of(tier), thinking=thinking_of(tier),
                                      system=system, temperature=temperature, retries=1 if last else 0)


async def generate(prompt: str, schema: type[T], route: Route, *, system: str | None = None,
                   temperature: float = 0.2) -> tuple[T | None, dict]:
    """route 대로 공급자·등급 체인을 차례로 시도. → (결과 또는 None, 라우팅 기록 dict)"""
    chain = attempt_chain(route.tier)
    info = {"task": route.task, "tier": route.tier, "reason": route.reason,
            "provider": chain[0][0] if chain else None, "model": label_of(*chain[0]) if chain else None}
    if not chain or OFFLINE.get():
        reason = "빠른 1차 응답 → 규칙 기반" if chain else "API 키 없음 → 규칙 기반"
        return None, {**info, "tier": "rule", "provider": None, "model": None, "reason": reason}
    t0 = time.perf_counter()
    res = None
    for i, (provider, tier) in enumerate(chain):
        res = await _attempt(provider, tier, prompt, schema, system, temperature, last=i == len(chain) - 1)
        if res is not None:
            if i > 0:
                first_p, first_t = chain[0]
                info["fallback"] = (f"{first_t}→{tier}" if provider == first_p
                                    else f"{first_p}:{first_t}→{provider}:{tier}")
            info.update(tier=tier, provider=provider, model=label_of(provider, tier))
            break
    info["ok"] = res is not None
    info["ms"] = round((time.perf_counter() - t0) * 1000)
    return res, info
