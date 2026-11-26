"""올림픽공원 유실물(습득물) 안내.

데이터: 문화공공데이터광장 「한국체육산업개발_올림픽공원 및 미사경정공원 유실물 정보」 (api.kcisa.kr KSClost)
- 안내센터가 올린 '습득물 현황' 공고 게시글 원문(HTML)이고, 본문 표에 접수일자·품명·수량·습득장소가 있다
- 같은 글이 수집 때마다 다시 쌓여 전체 5만여 건 중 실제 공고는 약 300건. 최신 공고는 뒤쪽 페이지에 있다
- API 가 느리고(동시 요청 시 504) 자주 실패 → 질문 때 부르지 않고 하루 1회(Vercel Cron) 받아 DB(kind=lost)에 저장,
  챗봇은 DB 만 읽는다. 받기에 실패하면 기존 데이터를 그대로 둔다
- 색상·내용물 같은 특징은 공고에서도 가려져 있고, 여기서도 품명·날짜·장소만 안내한다 (본인 확인은 안내센터에서)
"""
from __future__ import annotations

import asyncio
import hashlib
import html
import logging
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import date, timedelta

import httpx

from .config import settings, today_kst
from .llm import LOCAL_BACKEND
from .rag import Doc, get_store

log = logging.getLogger("spo.lost")
# httpx 는 INFO 로그에 요청 주소(서비스키 포함)를 그대로 찍는다 → 키가 로그에 남지 않도록 막음
logging.getLogger("httpx").setLevel(logging.WARNING)

URL = "https://api.kcisa.kr/openapi/service/rest/meta/KSClost"
KIND = "lost"
SOURCE = "문화공공데이터광장 올림픽공원 유실물 정보(습득물 공고)"
KEEP_DAYS = 60    # DB 에 남기는 기간
SHOW_DAYS = 30    # 답변에 보여 주는 기간 (그보다 오래된 것은 이관됐을 수 있음)
PAGE_SIZE = 500   # 1,000건씩 동시에 요청하면 기관 서버가 504 → 500건씩 순서대로 (한 쪽 2~3초)
TAIL_PAGES = 2    # 최신 공고는 뒤쪽 어느 쪽에나 반복 수집돼 있어 2쪽이면 충분 (2026-11 확인)
DEFAULT_TOTAL = 57376
CENTERS = {  # 누리집 하단 고객안내전화 (2026-11 확인)
    "평화의 광장": "평화의 광장 안내센터 02-2180-3564~5",
    "만남의 광장": "만남의 광장 안내센터 02-2180-3566",
}
LOST_RE = re.compile(r"잃어버|잃어 버|분실|두고\s*(왔|온|갔)|놓고\s*(왔|온|갔)|유실물|습득물|잃었")
ITEM_ALIASES = {  # 질문에 쓰는 말 → 공고 품명에 나오는 말
    "지갑": ["지갑"], "카드": ["카드", "지갑"], "가방": ["가방", "백팩", "파우치"], "백팩": ["가방", "백팩"],
    "휴대폰": ["휴대폰", "핸드폰", "휴대전화", "폰"], "핸드폰": ["휴대폰", "핸드폰", "휴대전화", "폰"], "폰": ["휴대폰", "핸드폰", "폰"],
    "에어팟": ["이어폰", "에어팟", "버즈"], "이어폰": ["이어폰", "에어팟", "버즈"], "버즈": ["이어폰", "버즈"],
    "우산": ["우산"], "안경": ["안경"], "선글라스": ["선글라스", "안경"], "열쇠": ["열쇠", "키"],
    "모자": ["모자"], "옷": ["옷", "의류", "외투", "자켓", "점퍼"], "점퍼": ["점퍼", "자켓", "외투", "의류"],
    "시계": ["시계"], "텀블러": ["텀블러", "물병"], "신분증": ["신분증", "주민등록증", "면허증"], "반지": ["반지"],
    "목걸이": ["목걸이"], "팔찌": ["팔찌"], "인형": ["인형"], "책": ["책"], "노트북": ["노트북"], "태블릿": ["태블릿", "아이패드"],
}


# ─────────────────────────── 수집 ───────────────────────────
def _text(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s or ""))).strip()


def _date(s: str) -> date | None:
    m = re.search(r"(20\d\d)\s*[./년-]\s*(\d{1,2})\s*[./월-]\s*(\d{1,2})", s or "")
    if not m:
        return None
    try:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def parse_post(title: str, description: str) -> list[dict]:
    """공고 본문 HTML → 습득물 목록. 표가 여러 개면(안내센터별) 표 앞 문구로 안내센터를 정한다."""
    out = []
    pos = 0
    for tm in re.finditer(r"<table.*?</table>", description or "", re.S | re.I):
        before = _text(description[pos:tm.start()])[-200:]
        pos = tm.end()
        center = next((c for c in CENTERS if c.replace(" ", "") in before.replace(" ", "")), None)
        header: list[str] | None = None
        for row in re.findall(r"<tr.*?</tr>", tm.group(0), re.S | re.I):
            cells = [_text(c) for c in re.findall(r"<t[dh].*?</t[dh]>", row, re.S | re.I)]
            if not cells:
                continue
            if header is None and any("품" in c and "명" in c for c in cells):
                header = [c.replace(" ", "") for c in cells]
                continue
            if header is None:
                continue
            col = {h: i for i, h in enumerate(header)}
            get = lambda *names: next((cells[col[n]] for n in names if n in col and col[n] < len(cells)), "")
            d, item = _date(get("접수일자", "습득일자", "일자")), get("품명")
            if not d or not item:
                continue
            place = get("습득장소", "장소")
            out.append({"date": d.isoformat(), "item": item[:40], "qty": get("수량")[:10] or "1",
                        "place": place[:60], "center": center or next((c for c in CENTERS if c in place), ""),
                        "post": title[:80]})
    return out


async def _page(c: httpx.AsyncClient, page: int, size: int = PAGE_SIZE, tries: int = 3) -> tuple[int | None, list[tuple[str, str]]]:
    for a in range(tries):
        try:
            r = await c.get(URL, params={"serviceKey": settings.lost_api_key, "numOfRows": size, "pageNo": page})
            root = ET.fromstring(r.content)
            total = root.findtext(".//totalCount")
            items = [((it.findtext("title") or "").strip(), it.findtext("description") or "") for it in root.iter("item")]
            return (int(total) if total and total.isdigit() else None), items
        except Exception as e:  # 느린 API: 시간 초과·잘린 응답이 잦음 → 재시도
            log.warning("유실물 %d쪽 실패(%d/%d): %s", page, a + 1, tries, type(e).__name__)
            await asyncio.sleep(1 + a)
    return None, []


async def refresh() -> dict:
    """최근 공고를 받아 DB 를 교체. 하나도 못 받으면 기존 데이터를 유지한다."""
    if not settings.lost_api_key:
        return {"ok": False, "reason": "LOST_API_KEY 없음"}
    t0 = time.perf_counter()
    store = get_store()
    old = await store.get(KIND, limit=1)
    total = int((old[0].metadata.get("total") if old else 0) or DEFAULT_TOTAL)
    async with httpx.AsyncClient(timeout=40) as c:
        last = max(1, -(-total // PAGE_SIZE))
        pages = list(range(last, max(0, last - TAIL_PAGES), -1))  # 뒤에서부터 (마지막 다음 빈 쪽은 매번 시간 초과)
        results = [await _page(c, p) for p in pages]  # 동시에 보내면 기관 서버가 시간 초과
    totals = [t for t, _ in results if t]
    posts = {t: d for _, items in results for t, d in items if t}
    cutoff = today_kst() - timedelta(days=KEEP_DAYS)
    rows = [r for t, d in posts.items() for r in parse_post(t, d) if r["date"] >= cutoff.isoformat()]
    if not rows:
        return {"ok": False, "reason": "최근 습득물을 받지 못함(기존 데이터 유지)", "pages": pages,
                "posts": len(posts), "elapsed_s": round(time.perf_counter() - t0, 1)}
    fetched = today_kst().isoformat()
    uniq = {}
    for r in rows:
        key = hashlib.sha1(f"{r['date']}|{r['item']}|{r['place']}|{r['qty']}".encode()).hexdigest()[:16]
        uniq[key] = r
    docs = [Doc(f"L{k}", f"{r['date']} {r['item']} {r['place']}", {**r, "fetched_at": fetched, "total": max(totals or [total])})
            for k, r in uniq.items()]
    await store.reset(kinds=(KIND,))
    await store.upsert(KIND, docs, LOCAL_BACKEND)
    return {"ok": True, "items": len(docs), "posts": len(posts), "pages": pages,
            "elapsed_s": round(time.perf_counter() - t0, 1)}


# ─────────────────────────── 챗봇 안내 ───────────────────────────
def _wanted(text: str) -> list[str]:
    words = [w for k, ws in ITEM_ALIASES.items() if k in text for w in ws]
    return list(dict.fromkeys(words))


def _asked_day(text: str) -> date | None:
    """'어제', '오늘', '그저께', 'N월 N일' → 잃어버린 날."""
    today = today_kst()
    for word, back in (("그저께", 2), ("그제", 2), ("어제", 1), ("오늘", 0), ("방금", 0), ("아까", 0)):
        if word in text:
            return today - timedelta(days=back)
    m = re.search(r"(\d{1,2})\s*월\s*(\d{1,2})\s*일", text)
    if m:
        try:
            d = date(today.year, int(m.group(1)), int(m.group(2)))
            return d if d <= today else date(today.year - 1, d.month, d.day)
        except ValueError:
            return None
    return None


async def lost_info(text: str) -> tuple[str, list[dict]] | None:
    """분실 질문이면 ([유실물 안내] 문단, 출처), 아니면 None."""
    if not LOST_RE.search(text):
        return None
    contacts = " / ".join(CENTERS.values())
    if re.search(r"미사|경정", text):
        line = ("[유실물 안내] 미사경정공원 습득물은 공개 데이터에 없음. 미사경정공원(031-790-8881)으로 문의하도록 안내. "
                "올림픽공원 습득물만 조회 가능.")
        return line, [{"title": "미사경정공원 연락처", "category": "이용 안내", "source": "한국체육산업개발 누리집"}]
    rows = [h.metadata for h in await get_store().get(KIND)]
    src = [{"title": "올림픽공원 습득물 공고", "category": "유실물 정보", "source": SOURCE}]
    if not rows:
        return (f"[유실물 안내] 습득물 공고 데이터를 지금 불러올 수 없음. 올림픽공원 안내센터로 문의하도록 안내: {contacts}. "
                "특징(색상·내용물)을 말하면 확인해 줌."), src
    since = (today_kst() - timedelta(days=SHOW_DAYS)).isoformat()
    recent = sorted((r for r in rows if r.get("date", "") >= since), key=lambda r: r["date"], reverse=True)
    basis = max(r.get("fetched_at", "") for r in rows)
    newest = max(r.get("date", "") for r in rows)
    head = (f"[유실물 안내] 올림픽공원 습득물 공고 기준(수집 {basis}, 가장 최근 접수 {newest}). "
            f"최근 {SHOW_DAYS}일 접수분만 안내. 색상·내용물 등 특징은 공개하지 않으며, 안내센터에서 특징을 말하고 본인 확인 후 수령. "
            f"연락처: {contacts}. {SHOW_DAYS}일보다 오래된 분실물은 보관 기간이 지나 이관됐을 수 있으니 안내센터에 문의하도록 안내.")
    want = _wanted(text)
    lines = [head]
    lost_day = _asked_day(text)
    if lost_day and newest < lost_day.isoformat():  # "어제 잃어버렸어요"인데 공고는 그 전까지만 있음
        lines.append(f"- 질문한 날({lost_day.isoformat()}) 이후 접수분은 아직 공고되지 않음(가장 최근 접수 {newest}). "
                     "아래 목록은 그 전에 접수된 것이라 해당하지 않을 수 있음을 먼저 말하고, 안내센터에 바로 전화해 확인하도록 권할 것.")
    if want:
        hit = [r for r in recent if any(w in r.get("item", "") for w in want)]
        if hit:
            lines.append(f"- 질문한 물품과 비슷한 습득물 {len(hit)}건:")
            lines += [f"  · {r['date']} {r['item']} {r.get('qty') or 1}개, 습득장소 {r.get('place') or '미기재'}"
                      + (f" → {CENTERS[r['center']]}" if r.get("center") in CENTERS else "") for r in hit[:6]]
        else:
            lines.append(f"- 최근 {SHOW_DAYS}일 공고에 '{want[0]}' 관련 습득물 없음. 공고 전이거나 다른 곳에서 보관 중일 수 있으니 안내센터 문의 권장.")
    else:
        cnt = Counter(r.get("item", "") for r in recent)
        lines.append(f"- 최근 {SHOW_DAYS}일 습득물 {len(recent)}건 (품명별: "
                     + ", ".join(f"{k} {v}" for k, v in cnt.most_common(8)) + "). 무엇을 잃어버렸는지 물어보고 찾아 줄 것.")
    return "\n".join(lines), src
