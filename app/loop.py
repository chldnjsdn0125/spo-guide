"""민원 선순환: 자동 응답 → 못 답한 질문 수집 → 담당자 FAQ 승인 → 챗봇 지식에 즉시 반영.

    ① 챗봇·작성 도우미가 공공데이터로 답함 (자동 응답 수·'해결됐어요' 수를 센다)
    ② 근거를 못 찾은 '서비스 관련' 질문만 개인정보를 가린 뒤 저장 (chat_miss)
    ③ 관리자 인사이트에서 반복 민원 + 못 답한 질문을 주제별로 묶어 FAQ 후보로 제시
    ④ 담당자가 답변을 확정하면 지식베이스(kb)에 바로 추가 → 다음 같은 질문부터 자동 응답

- 대화 전문은 저장하지 않는다. 저장하는 것은 '답하지 못한 마지막 질문 1문장(마스킹)'과 날짜뿐
- 승인 FAQ 는 kb 와 별도로 faq_admin 에도 보관 → `ingest.py --reset-kb` 로 지식베이스를 다시 만들어도 되살린다
"""
from __future__ import annotations

import logging
import re
import uuid
from collections import Counter

from pydantic import BaseModel, Field

from .config import BOARD_VOC, CATEGORY_FAQ, today_kst
from .llm import LOCAL_BACKEND
from .rag import Doc, get_store
from .safety import mask_pii

log = logging.getLogger("spo.loop")

MISS_KIND, ADMIN_FAQ_KIND = "chat_miss", "faq_admin"
ADMIN_FAQ_SOURCE = "담당자 승인 FAQ (스포-가이드)"
METRIC_WINDOW = 10 * 365 * 86400  # 누적 카운터 (요청 제한 테이블을 재사용)
METRICS = ("chat_answered", "chat_unanswered", "chat_helpful", "helper_resolved", "handoff_click", "faq_approved")
FEEDBACK_KINDS = {"chat_helpful", "helper_resolved", "handoff_click"}  # 화면에서 보낼 수 있는 것만


async def bump(name: str) -> None:
    try:
        await get_store().rate_hit(f"metric:{name}", METRIC_WINDOW)
    except Exception as e:  # 지표 실패로 서비스를 막지 않음
        log.warning("지표 기록 실패(%s): %s", name, e)


async def metrics() -> dict:
    store = get_store()
    out = {}
    for m in METRICS:
        try:
            out[m] = await store.rate_count(f"metric:{m}", METRIC_WINDOW)
        except Exception:
            out[m] = 0
    asked = out["chat_answered"] + out["chat_unanswered"]
    out["answer_rate"] = round(out["chat_answered"] / asked * 100) if asked else None
    out["self_resolved"] = out["chat_helpful"] + out["helper_resolved"]
    return out


async def save_miss(question: str) -> None:
    """챗봇이 근거를 찾지 못한 질문 1문장을 마스킹해 저장."""
    text = re.sub(r"\s+", " ", mask_pii(question).text).strip()[:200]
    if len(text) < 4:
        return
    doc = Doc(f"M{uuid.uuid4().hex[:10]}", text, {"created_at": today_kst().isoformat(), "kind": "chat_miss"})
    try:
        await get_store().upsert(MISS_KIND, [doc], LOCAL_BACKEND)
    except Exception as e:
        log.warning("미응답 질문 저장 실패: %s", e)


async def miss_topics(k: int = 5) -> list[dict]:
    """못 답한 질문을 민원 주제 사전으로 묶어 많이 나온 순으로."""
    from .insights import _anchor  # 순환 import 방지
    rows = await get_store().get(MISS_KIND)
    groups: dict[str, dict] = {}
    for h in rows:
        a = _anchor(BOARD_VOC, h.text)
        label = a[1] if a else h.text[:24]
        g = groups.setdefault(label, {"label": label, "count": 0, "examples": [], "ids": [], "last": ""})
        g["count"] += 1
        g["ids"].append(h.id)
        g["last"] = max(g["last"], h.metadata.get("created_at", ""))
        if len(g["examples"]) < 3 and h.text not in g["examples"]:
            g["examples"].append(h.text)
    out = sorted(groups.values(), key=lambda g: g["last"], reverse=True)  # 최근 것 먼저
    out.sort(key=lambda g: -g["count"])  # 많이 나온 것 먼저 (안정 정렬)
    return out[:k]


def miss_counts_by_label(topics: list[dict]) -> Counter:
    return Counter({t["label"]: t["count"] for t in topics})


class FaqDraft(BaseModel):
    question: str = Field(description="대표 질문 1문장")
    answer: str = Field(description="FAQ 답변 초안 2~4문장. 근거 없는 수치·제도는 '(담당 부서 확인 필요)'로 표기")


async def draft_from_questions(questions: list[str]) -> dict:
    """못 답한 질문들로 FAQ 초안. 근거가 없으므로 수치는 담당자가 채우도록 표시."""
    from . import router
    from .agent import SYSTEM_GUARD
    qs = "\n".join(f"- {mask_pii(q).text[:150]}" for q in questions[:6])
    res, info = await router.generate(
        f"""이용 안내 챗봇이 답하지 못한 아래 질문들을 대표하는 FAQ 항목 초안을 작성하라.
[질문]
{qs}
운영 기준·요금·일정 같은 사실은 모르므로 단정하지 말고 '(담당 부서 확인 필요)'로 비워 두어라.""",
        FaqDraft, router.route_task("faq_draft"), system=SYSTEM_GUARD, temperature=0.3)
    if res is None:
        return {"question": questions[0] if questions else "", "answer": "", "engine": "template"}
    return {"question": res.question, "answer": res.answer, "engine": info["model"]}


async def approve_faq(question: str, answer: str, topic: str = "", miss_ids: list[str] | None = None) -> dict:
    """담당자가 확정한 FAQ 를 지식베이스에 추가. 모든 검색 백엔드에 들어가야 성공으로 본다
    (일부 백엔드에만 들어가면 그 백엔드가 '미완성'으로 판정돼 검색 품질이 떨어지므로 되돌린다)."""
    store = get_store()
    q, a = mask_pii(question).text.strip(), mask_pii(answer).text.strip()
    fid = f"FAQADM{uuid.uuid4().hex[:8].upper()}"
    meta = {"category": CATEGORY_FAQ, "doc_type": "faq", "title": q, "answer": a[:1500], "group": topic or "",
            "source": ADMIN_FAQ_SOURCE, "origin": "admin", "approved_at": today_kst().isoformat()}
    doc = Doc(fid, f"[자주 묻는 질문/담당자 승인] Q. {q}\nA. {a}", meta)
    wanted = await store.active_backends("kb")
    done = await store.add_everywhere("kb", [doc])
    if set(done) != set(wanted):
        await store.delete_docs("kb", [fid])
        raise RuntimeError("검색 색인에 반영하지 못했습니다 (임베딩 한도 초과 가능). 잠시 후 다시 시도해 주세요.")
    await store.upsert(ADMIN_FAQ_KIND, [doc], LOCAL_BACKEND)  # 재적재 대비 보관
    if miss_ids:
        await store.delete_docs(MISS_KIND, miss_ids)  # 해결된 미응답 질문은 목록에서 내림
    await bump("faq_approved")
    return {"id": fid, "question": q, "answer": a, "backends": done}


async def admin_faqs() -> list[Doc]:
    return [Doc(h.id, h.text, h.metadata) for h in await get_store().get(ADMIN_FAQ_KIND)]
