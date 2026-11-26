"""챗봇용 강좌 현황 요약 (정형 조회).

"지금 열려 있는 강좌 알려줘", "일산 센터 무슨 강좌 있어?"처럼 목록을 묻는 질문은
벡터 검색으로는 비슷한 강좌 몇 개만 걸린다 → 강좌 문서 전체를 사업장·종목으로 집계해 [강좌 현황]으로 넘긴다.

- 데이터: 공공데이터포털 센터별 강좌정보 (ingest 단계에서 '현재 시간표'만 남김)
- 잔여석·접수 마감 여부는 데이터에 없다 → 홈페이지 수강신청에서 확인하도록 안내
"""
from __future__ import annotations

import re
import time
from collections import Counter

from .rag import get_store, where

COURSE_RE = re.compile(r"강좌|수업|강습|클래스|레슨|수강|프로그램")
LIST_RE = re.compile(r"뭐|무슨|어떤|어느|목록|알려|있어|있나|있는|열려|열린|개설|운영|신청|종류|추천")
# 구체적인 이름을 먼저 본다 ('올림픽수영장'이 '올림픽공원스포츠센터'로 잡히지 않도록)
CENTER_KEYS = [  # 일산·분당을 먼저 ('분당올림픽스포츠센터'에 '올림픽스포츠센터'가 들어 있음)
    ("일산올림픽스포츠센터", ["일산", "고양"]),
    ("분당올림픽스포츠센터", ["분당", "성남", "야탑", "서현"]),
    ("올림픽수영장", ["올림픽수영장", "올림픽 수영장", "수영장"]),
    ("올림픽공원스포츠센터", ["올림픽공원스포츠센터", "올림픽스포츠센터", "올림픽센터", "올림픽공원 스포츠센터", "방이동"]),
]
NOTE = ("기준: 공공데이터포털 센터별 강좌정보(2026년 5~10월 갱신 파일의 현재 시간표). "
        "잔여석·접수 마감 여부는 자료에 없으므로 홈페이지 수강신청(https://www.ksponco.or.kr/spm)에서 확인.")
MAX_LIST = 8

_cache: tuple[float, list[dict]] | None = None
TTL = 300


async def _courses() -> list[dict]:
    global _cache
    if _cache and time.time() - _cache[0] < TTL:
        return _cache[1]
    docs = await get_store().get("kb", where(doc_type="course"))
    rows = [d.metadata for d in docs]
    _cache = (time.time(), rows)
    return rows


def _centers_of(text: str) -> list[str]:
    return [name for name, keys in CENTER_KEYS if any(k in text for k in keys)]


def _center_of(text: str) -> str | None:
    for name, keys in CENTER_KEYS:
        if any(k in text for k in keys):
            return name
    return None


def _line(m: dict) -> str:
    bits = [m.get("course_name") or "", m.get("days") or "", m.get("time") or ""]
    if m.get("fee"):
        bits.append(f"{m['fee']}원" if str(m["fee"]).replace(",", "").isdigit() else str(m["fee"]))
    return f"  - [{m.get('site')}] " + " · ".join(b for b in bits if b)


FREE_SWIM_RE = re.compile(r"자유수영")
LESSON_WITH_FREE_SAT = re.compile(r"토\.?\s*자유수영")  # '(토.자유수영)' 은 강습반(토요일만 자유수영) — 자유수영 시간표 아님


def _free_swim(rows: list[dict], center: str | None) -> str:
    """'자유수영 시간' → 월 자유수영 반(정해진 시간에 50분)을 사업장별로. 일일 자유수영은 [이용 안내] 요금·규칙 참고."""
    hit = [m for m in rows if FREE_SWIM_RE.search(m.get("course_name") or "")
           and not LESSON_WITH_FREE_SAT.search(m.get("course_name") or "")
           and (not center or m.get("site") == center)]
    if not hit:
        where_ = center or "스포츠센터"
        return (f"[강좌 현황] {where_}의 자유수영 시간표는 강좌 자료에 없음. 운영시간을 자유수영 시간으로 쓰지 말고 "
                f"해당 센터 전화로 확인하도록 안내.\n{NOTE}")
    lines = [f"[강좌 현황] 자유수영 시간표 (월 자유수영 = 매월 등록해 정해진 시간대에 50분 이용하는 반)"]
    for site in sorted({m["site"] for m in hit}):
        ms = sorted((m for m in hit if m["site"] == site), key=lambda m: m.get("time") or "")
        lines.append(f"- {site} ({len(ms)}개 반):")
        lines += [_line(m) for m in ms]
    lines.append("수영장 운영시간(예: 06:00~22:00)은 자유수영 시간이 아님 — 위 시간표로만 답할 것. "
                 "일일 자유수영(1회 이용)의 요금·규칙은 [이용 안내]를 따르고, 거기 시간이 없으면 일일 자유수영 시간은 자료에 없다고 말할 것. "
                 + NOTE)
    return "\n".join(lines)


def is_course_list_question(text: str) -> bool:
    from .agent import SPORTS  # 순환 import 방지
    if not LIST_RE.search(text) and "시간" not in text:
        return False
    return bool(COURSE_RE.search(text) or any(sp in text for sp in SPORTS))


_ANY = object()


async def course_overview(text: str, _center=_ANY) -> str | None:
    """강좌 목록 질문이면 [강좌 현황] 문단, 아니면 None.
    센터가 여럿 나오면("일산이랑 분당 중 수영 저녁반은?") 센터마다 따로 집계해 이어 붙인다."""
    if not is_course_list_question(text):
        return None
    if _center is _ANY and len(cs := _centers_of(text)) > 1:
        parts = [await course_overview(text, c) for c in cs]
        return "\n".join(p for p in parts if p) or None
    rows = await _courses()
    if not rows:
        return None
    center = _center_of(text) if _center is _ANY else _center
    if "자유수영" in text.replace(" ", ""):
        return _free_swim(rows, center)
    sports = sorted({(m.get("sport") or "").strip() for m in rows if m.get("sport")}, key=len, reverse=True)
    sport = next((s for s in sports if s and s in text), None)
    if not sport:  # 데이터에 없는 종목을 물은 경우 ("클라이밍 수업 있어요?") → '없음'으로 답하도록
        from .agent import SPORTS
        sport = next((s for s in SPORTS if s in text), None)
    pool = [m for m in rows if (not center or m.get("site") == center)]

    if sport:
        hit = [m for m in pool if sport in (m.get("sport") or "") or sport in (m.get("course_name") or "")]
        from .agent import _fits, _requested_slot
        part, weekend = _requested_slot(text)
        slot = " ".join(x for x in (("주말" if weekend else ""), part or "") if x)
        if hit and slot:  # "저녁반 있어요?" → 해당 시간대 반만
            fitting = [m for m in hit if _fits(m, part, weekend)]
            if not fitting:
                return (f"[강좌 현황] {center or '4개 센터'} 「{sport}」 강좌는 {len(hit)}개 있으나 {slot} 시간대 반은 없음.\n"
                        + "\n".join(_line(m) for m in hit[:4]) + f"\n{NOTE}")
            hit, sport = fitting, f"{sport}({slot})"
        hit.sort(key=lambda m: (m.get("site") or "", m.get("time") or ""))
        if not hit:
            where_ = center or "4개 센터"
            others = Counter(m.get("site") for m in rows if sport in (m.get("sport") or ""))
            extra = f" 다른 센터: {', '.join(f'{s} {n}개' for s, n in others.most_common())}." if others else ""
            return f"[강좌 현황] {where_}에 「{sport}」 강좌 없음.{extra}\n{NOTE}"
        head = f"[강좌 현황] {center or '4개 센터'} 「{sport}」 강좌 {len(hit)}개"
        lines = [head]
        if len(hit) > MAX_LIST:  # 많으면 시작 시각별 개수 + 시각마다 고르게 예시
            by_hour: dict[str, list[dict]] = {}
            for m in hit:
                by_hour.setdefault((m.get("time") or "?")[:2], []).append(m)
            lines.append("  시작 시각별 반 수: " + ", ".join(f"{h}시 {len(v)}개" for h, v in sorted(by_hour.items())))
            picked, i = [], 0
            while len(picked) < MAX_LIST and any(i < len(v) for v in by_hour.values()):
                picked += [v[i] for _, v in sorted(by_hour.items()) if i < len(v)]
                i += 1
            hit = sorted(picked[:MAX_LIST], key=lambda m: (m.get("site") or "", m.get("time") or ""))
            lines.append(f"  예시 {len(hit)}개:")
        return "\n".join(lines + [_line(m) for m in hit] + [NOTE])

    by_site: dict[str, Counter] = {}
    for m in pool:
        by_site.setdefault(m.get("site") or "기타", Counter())[m.get("sport") or "기타"] += 1
    lines = [f"[강좌 현황] {center or '스포츠센터 4곳'} 운영 강좌 (종목별 반 수)"]
    for site, cnt in by_site.items():
        top = ", ".join(f"{s} {n}" for s, n in cnt.most_common(10))
        lines.append(f"  - {site}: 총 {sum(cnt.values())}개 반 — {top}")
    lines.append("답할 때 센터별 총 반 수와 주요 종목 3~5개를 함께 알려 줄 것. 종목을 말씀해 주시면 요일·시간·수강료를 알려 드릴 수 있음. " + NOTE)
    return "\n".join(lines)
