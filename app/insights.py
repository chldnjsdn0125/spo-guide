"""[Tab 2] 기관 관리자 인사이트: 누적 민원·제안 군집화 → 리포트 3종.

군집화 = 하이브리드
  1) 키워드 앵커: 종목 사전(SPORTS)·주제 사전(TOPICS)에 걸리는 글은 같은 주제끼리 묶음
     → 관리자가 "왜 이렇게 묶였는지" 바로 이해할 수 있고, 짧은 글에서도 안정적
  2) 사전에 안 걸리는 글: 임베딩 코사인 유사도 기반 greedy 군집화
     (Gemini 임베딩이면 의미 군집 품질이 크게 올라감)

리포트
  ① 신규 FAQ 추가 제안 Top5 : 반복 '질문형' 군집 중 기존 FAQ 가 다루지 않는 주제 + AI 답변 초안
  ② 신규 강좌 개설 추천 Top5: 프로그램운영제안 군집을 강좌정보와 대조(신규 종목/센터 확대/시간대 증설)
  ③ 유사 민원 급증 조기 경보: 최근 3일 건수 vs 직전 27일 평균 대비 배율
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, timedelta

from pydantic import BaseModel, Field

from .agent import SPORTS, SYSTEM_GUARD
from .config import BOARD_POLICY, BOARD_PROGRAM, CATEGORY_FAQ, settings, today_kst
from . import router
from .rag import Hit, get_store, where

log = logging.getLogger("spo.insights")

# 주제 사전 (구체적인 것 먼저). 키워드는 FAQ 커버리지 판정에도 사용
TOPICS: list[tuple[str, list[str]]] = [
    ("수강 휴회·연기", ["휴회", "일시정지", "수강 연기", "연기 제도", "연기하고", "쉬어야"]),
    ("주차 정기권", ["정기권", "정기주차", "정기 주차", "월 주차", "장기 주차", "주차 할인권"]),
    ("주차 요금", ["주차 요금", "주차요금", "주차비"]),
    ("공연·행사일 주차 혼잡", ["만차", "출차", "불법주차", "불법 주차", "주차장 진입", "주차 통제", "주차 공간", "주차를 못"]),
    ("샤워실 온수·수압", ["샤워", "온수", "수압"]),
    ("사물함·락커 고장", ["사물함", "락커", "잠금장치"]),
    ("반려견 관리", ["반려견", "목줄"]),
    ("대관 문의", ["대관"]),
    ("회원증·출입", ["회원증", "회원카드", "qr"]),
    ("이용료 감면", ["감면", "할인"]),
    ("공원 자전거", ["자전거", "따릉이"]),
    ("강좌 추첨·접수", ["추첨", "대기자", "순번"]),
    ("운영시간", ["운영시간", "시간 연장", "연장해"]),
]
MODIFIERS = {"저녁": "평일 저녁", "야간": "평일 저녁", "퇴근": "평일 저녁", "직장인": "평일 저녁",
             "주말": "주말", "새벽": "새벽", "시니어": "시니어", "어르신": "시니어", "부모님": "시니어",
             "유아": "유아·어린이", "어린이": "유아·어린이", "초급": "초급", "입문": "초급"}
QUESTION_RE = re.compile(r"\?|문의|있나요|있을까요|가능한가요|가능할까요|궁금|할 수 있|되나요|인가요")


@dataclass
class Cluster:
    key: str
    label: str
    board: str
    members: list[Hit] = field(default_factory=list)
    vec_sum: list[float] | None = None
    anchor: list[str] = field(default_factory=list)  # 묶인 근거 키워드

    @property
    def size(self) -> int:
        return len(self.members)

    def sites(self) -> list[tuple[str, int]]:
        return Counter(m.metadata.get("site") or "미상" for m in self.members).most_common()

    def dates(self) -> list[date]:
        out = []
        for m in self.members:
            try:
                out.append(date.fromisoformat((m.metadata.get("created_at") or "")[:10]))
            except ValueError:
                pass
        return out

    def view(self, n_examples: int = 3) -> dict:
        ms = sorted(self.members, key=lambda h: h.metadata.get("created_at", ""), reverse=True)
        return {"key": self.key, "label": self.label, "board": self.board, "count": self.size,
                "anchor": self.anchor, "sites": [{"site": s, "count": c} for s, c in self.sites()],
                "examples": [{"id": h.id, "title": h.metadata.get("title"),
                              "created_at": h.metadata.get("created_at")} for h in ms[:n_examples]]}


def _cos(a: list[float], b: list[float]) -> float:
    na = sum(x * x for x in a) ** 0.5 or 1.0
    nb = sum(x * x for x in b) ** 0.5 or 1.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def _anchor(board: str, text: str) -> tuple[str, str, list[str]] | None:
    """→ (군집키, 라벨, 근거키워드) 또는 None"""
    low = text.lower()
    if board == BOARD_PROGRAM:
        sport = next((s for s in SPORTS if s.lower() in low), None)
        if sport:  # 종목 단위로 묶고, 수식어(저녁·시니어 등)는 군집 라벨 단계에서 다수결로 결정
            return f"prog:{sport}", sport, [sport]
    for label, kws in TOPICS:
        hit = [k for k in kws if k in low]
        if hit:
            return f"topic:{board}:{label}", label, hit
    return None


async def build_clusters() -> tuple[str, list[Cluster]]:
    store = get_store()
    backend, hits, vecs = await store.get_with_vectors("submissions")
    thr = 0.78 if not backend.startswith("local") else 0.40
    clusters: dict[str, Cluster] = {}
    loose: list[Cluster] = []
    for i, h in enumerate(hits):
        board = h.metadata.get("board", "")
        text = f"{h.metadata.get('title', '')} {h.metadata.get('body', '')}"
        a = _anchor(board, text)
        if a:
            key, label, kw = a
            c = clusters.setdefault(key, Cluster(key, label, board))
            c.members.append(h)
            c.anchor = sorted(set(c.anchor) | set(kw))
            continue
        # 임베딩 greedy 군집화
        v = vecs[i] if i < len(vecs) else None
        best, best_s = None, thr
        if v is not None:
            for c in loose:
                if c.board == board and c.vec_sum is not None:
                    s = _cos(v, c.vec_sum)
                    if s >= best_s:
                        best, best_s = c, s
        if best is None:
            best = Cluster(f"emb:{h.id}", h.metadata.get("title", "")[:24], board, vec_sum=list(v) if v else None)
            loose.append(best)
        elif v is not None:
            best.vec_sum = [x + y for x, y in zip(best.vec_sum, v)]
        best.members.append(h)
    for c in clusters.values():
        if c.board == BOARD_PROGRAM:
            mods = Counter(v for m in c.members
                           for v in {v for k, v in MODIFIERS.items()
                                     if k in f"{m.metadata.get('title', '')} {m.metadata.get('body', '')}"})
            if mods:
                mod, n = mods.most_common(1)[0]
                if n * 2 >= c.size:
                    c.label = f"{c.label} ({mod})"
                    c.anchor = sorted(set(c.anchor) | {mod})
    return backend, list(clusters.values()) + loose


# ─────────────────────────── ① 신규 FAQ ───────────────────────────
class FaqDraft(BaseModel):
    question: str = Field(description="대표 질문 1문장")
    answer: str = Field(description="FAQ 답변 초안 2~4문장. 근거 없는 수치·제도는 '담당 부서 확인 필요'로 표기")


_faq_cache: dict[str, tuple[float, dict]] = {}


async def _faq_draft(c: Cluster, related: list[Hit]) -> dict:
    sig = f"{c.key}:{c.size}"
    if sig in _faq_cache and time.time() - _faq_cache[sig][0] < 900:
        return _faq_cache[sig][1]
    qs = "\n".join(f"- {m.metadata.get('title')}: {m.metadata.get('body', '')[:120]}" for m in c.members[:6])
    ref = "\n".join(f"- ({h.metadata.get('source')}) {h.text[:200]}" for h in related[:3])
    res, info = await router.generate(
        f"""반복 접수된 아래 민원 질문들을 대표하는 FAQ 항목 초안을 작성하라.
[반복 질문]
{qs}
[참고할 기존 공공데이터]
{ref or '(없음)'}
기존 자료에 근거가 없는 제도·수치는 단정하지 말고 '(담당 부서 확인 필요)'로 표시하라.""",
        FaqDraft, router.route_task("faq_draft"), system=SYSTEM_GUARD, temperature=0.3)
    if res is not None:
        out = {"question": res.question, "answer": res.answer, "engine": info["model"]}
    else:
        out = {"question": c.members[0].metadata.get("title"), "engine": "template",
               "answer": (f"'{c.label}' 관련 문의가 {c.size}건 반복 접수되었으나 기존 FAQ에 안내가 없습니다. "
                          f"담당 부서에서 운영 기준을 확정해 답변을 등록해 주세요."
                          + (f" (참고: {related[0].metadata.get('title')})" if related else ""))}
    _faq_cache[sig] = (time.time(), out)
    return out


async def faq_suggestions(clusters: list[Cluster], k: int = 5, misses: Counter | None = None) -> list[dict]:
    misses = misses or Counter()
    store = get_store()
    faqs = await store.get("kb", where(category=CATEGORY_FAQ))
    faq_text = " ".join(f"{f.metadata.get('title', '')} {f.metadata.get('answer', '')}" for f in faqs).lower()
    cands = []
    for c in clusters:
        if c.board in (BOARD_POLICY, BOARD_PROGRAM) or c.size < 2:
            continue
        q_ratio = sum(bool(QUESTION_RE.search(f"{m.metadata.get('title')} {m.metadata.get('body')}"))
                      for m in c.members) / c.size
        if q_ratio < 0.5:
            continue
        # 커버리지: 군집 근거 키워드가 기존 FAQ 에 등장하면 이미 안내된 주제로 간주
        covered = bool(c.anchor) and any(k.lower() in faq_text for k in c.anchor)
        if covered:
            continue
        cands.append(c)
    # 같은 주제로 챗봇이 못 답한 질문 수도 합산해 우선순위를 매긴다
    cands.sort(key=lambda c: (-(c.size + misses.get(c.label, 0)), -max(c.dates() or [date.min]).toordinal()))
    async def one(c: Cluster) -> dict:
        qv = await store.embed_query(" ".join(m.metadata.get("title", "") for m in c.members[:4]))
        related = await store.search(qv, "kb", k=3)
        return {**c.view(), "chat_misses": misses.get(c.label, 0), "draft": await _faq_draft(c, related)}
    # 초안 생성(LLM)을 동시에 실행 — 순서대로 하면 후보 수만큼 대기 시간이 늘어남
    return list(await asyncio.gather(*(one(c) for c in cands[:k])))


# ─────────────────────────── ② 신규 강좌 ───────────────────────────
async def course_recommendations(clusters: list[Cluster], k: int = 5) -> list[dict]:
    store = get_store()
    courses = await store.get("kb", where(doc_type="course"))
    by_sport: dict[str, list[dict]] = {}
    for c in courses:
        m = c.metadata
        for s in SPORTS:
            if s in (m.get("sport") or "") or s in (m.get("course_name") or ""):
                by_sport.setdefault(s, []).append(m)
    out = []
    for c in clusters:
        if c.board != BOARD_PROGRAM:
            continue
        sport = next((s for s in SPORTS if c.label.startswith(s)), None)
        existing = by_sport.get(sport, []) if sport else []
        req_sites = {s for s, _ in c.sites() if s != "미상"}
        offered_sites = {m.get("site") for m in existing}
        mod = c.label.split("(")[-1].rstrip(")") if "(" in c.label else None
        if not existing:
            status, detail = "신규 종목", "현재 어느 스포츠센터에서도 운영하지 않는 종목입니다."
        elif req_sites - offered_sites:
            status = "센터 확대"
            detail = f"{', '.join(sorted(offered_sites))}에서만 운영 중 → {', '.join(sorted(req_sites - offered_sites))} 요청"
        elif mod:
            status = "시간대·대상 증설"
            here = [m for m in existing if m.get("site") in req_sites] or existing
            slots = ", ".join(f"{m.get('site', '').replace('올림픽스포츠센터', '')or '올림픽공원'} "
                              f"{m.get('days')} {m.get('time')}" for m in here[:3])
            detail = f"'{mod}' 수요 — 현재 운영: {slots}"
        else:
            status, detail = "정원 확대 검토", "운영 중인 강좌의 수요 초과로 보입니다."
        recent = max(c.dates() or [date.min])
        out.append({**c.view(), "status": status, "detail": detail,
                    "existing_courses": len(existing), "last_at": recent.isoformat()})
    out.sort(key=lambda x: (-x["count"], x["status"] != "신규 종목", -date.fromisoformat(x["last_at"]).toordinal()))
    return out[:k]


# ─────────────────────────── ③ 급증 경보 ───────────────────────────
async def spike_alerts(clusters: list[Cluster], k: int = 6) -> list[dict]:
    today = today_kst()
    store = get_store()
    rentals = await store.get("kb", where(doc_type="rental"))
    out = []
    for c in clusters:
        if c.board == BOARD_POLICY:
            continue
        ds = c.dates()
        recent = sum(0 <= (today - d).days <= 2 for d in ds)
        base = sum(3 <= (today - d).days <= 29 for d in ds)
        expected = base / 27 * 3
        ratio = recent / max(expected, 0.5)
        level = ("경보" if recent >= 3 and ratio >= 3 else
                 "주의" if recent >= 2 and ratio >= 2 else "정상")
        daily = [sum(1 for d in ds if d == today - timedelta(days=i)) for i in range(13, -1, -1)]
        item = {**c.view(2), "level": level, "recent_3d": recent, "expected_3d": round(expected, 2),
                "ratio": round(ratio, 1), "daily_14d": daily, "related_events": []}
        if "주차" in c.label or "혼잡" in c.label:
            for r in rentals:
                m = r.metadata
                try:
                    s, e = date.fromisoformat(m["start"]), date.fromisoformat(m.get("end") or m["start"])
                except (KeyError, ValueError):
                    continue
                if s <= today and e >= today - timedelta(days=2) and (m.get("audience") or 0) >= 5000:
                    item["related_events"].append(f"{m.get('facility')} 「{m.get('title')}」 {m.get('start')}~{m.get('end')}")
        if recent:
            out.append(item)
    rank = {"경보": 0, "주의": 1, "정상": 2}
    out.sort(key=lambda x: (rank[x["level"]], -x["ratio"], -x["recent_3d"]))
    return out[:k]


async def build_report() -> dict:
    t0 = time.perf_counter()
    backend, clusters = await build_clusters()
    today = today_kst()
    all_dates = [d for c in clusters for d in c.dates()]
    from .loop import admin_faqs, metrics, miss_topics, miss_counts_by_label
    misses = await miss_topics(k=20)
    faq = await faq_suggestions(clusters, misses=miss_counts_by_label(misses))
    shown = {f["label"] for f in faq}
    loop = {"metrics": await metrics(), "misses": [m for m in misses if m["label"] not in shown][:5],
            "admin_faq_count": len(await admin_faqs())}
    courses = await course_recommendations(clusters)
    alerts = await spike_alerts(clusters)
    boards = Counter(m.metadata.get("board") for c in clusters for m in c.members)
    return {
        "generated_at": today.isoformat(),
        "backend": backend,
        "kpi": {
            "total": sum(c.size for c in clusters),
            "last_7d": sum((today - d).days <= 6 for d in all_dates),
            "clusters": sum(1 for c in clusters if c.size >= 2),
            "alerts": sum(1 for a in alerts if a["level"] != "정상"),
            "by_board": dict(boards),
        },
        "faq_suggestions": faq,
        "loop": loop,
        "course_recommendations": courses,
        "spike_alerts": alerts,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000),
    }
