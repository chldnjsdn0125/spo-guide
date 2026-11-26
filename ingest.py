"""공공데이터(CSV/JSON) + 법령(TXT/MD) → ChromaDB 적재.

    python ingest.py                  # data/raw + data/sample + data/laws 적재 (raw 우선)
    python ingest.py --source raw     # 실제 공공데이터만
    python ingest.py --reset          # 컬렉션 초기화 후 재적재
    python ingest.py --dry-run        # 파일 인식·컬럼 매핑 결과만 출력
    python ingest.py --backend local  # 로컬 해시 임베딩만 (API 키 없이)

파일 인식 규칙: 파일명 키워드로 데이터셋 종류를 판별합니다.
  자주 묻는/FAQ → faq | 강좌·프로그램 → course | 주차 → parking | 대관 → rental | 운영현황 → operation
  submissions*·민원이력·제안이력·게시글·국민참여 (CSV/JSON) → 과거 민원 이력 (확신도 kNN·중복제안·대시보드)
    python ingest.py --label-col 최종처리게시판   # 정답 게시판 컬럼 직접 지정
컬럼명이 공공데이터포털 버전마다 조금씩 달라도 ALIASES 로 흡수합니다.
매핑이 안 되면 --dry-run 출력을 보고 ALIASES 에 컬럼명을 추가하세요.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import io
import json
import logging
import re
from pathlib import Path
from typing import Callable

from app.config import (BOARDS, BOARD_NAMES, BOARD_POLICY, BOARD_PROGRAM, BOARD_VOC, CATEGORY_FAQ, CATEGORY_LAW, CATEGORY_PROGRAM_FACILITY, LAW_DIR, RAW_DIR,
                        SAMPLE_DIR, SITES, settings)
from app.llm import LOCAL_BACKEND, gemini
from app.safety import mask_pii
from app.rag import Doc, get_store

log = logging.getLogger("spo.ingest")

# ─────────────────────────── 컬럼 별칭 ───────────────────────────
ALIASES: dict[str, dict[str, list[str]]] = {
    "faq": {
        "question": ["질문", "질문내용", "제목", "FAQ질문", "질의", "질의내용"],
        "answer": ["답변", "답변내용", "내용", "FAQ답변", "응답", "답변내용(텍스트)"],
        "group": ["구분", "분류", "카테고리", "질문유형", "유형", "질문분류"],
        "dept": ["담당부서", "부서", "사업장", "사업장명"],
        "date": ["등록일자", "등록일", "작성일", "수정일자", "데이터기준일자"],
    },
    "course": {
        "site": ["사업장명", "사업장", "센터명", "시설명", "센터"],
        "sport": ["종목", "종목명", "강좌코드명", "강좌분류", "분류", "구분", "강좌구분"],
        "name": ["강좌명", "프로그램명", "강습명", "과정명", "강좌"],
        "target": ["대상", "수강대상", "강습반", "대상자", "이용대상"],
        "level": ["수준", "등급", "난이도", "반구분", "단계"],
        "days": ["요일", "수강요일", "강습요일", "운영요일", "수업요일"],
        "start": ["시작시간", "강습시작시간", "시작시각", "강좌시작시간"],
        "end": ["종료시간", "강습종료시간", "종료시각", "강좌종료시간"],
        "time": ["시작종료시간", "수강시간", "시간", "강습시간", "운영시간", "수업시간"],
        "capacity": ["정원", "모집인원", "수강정원", "정원수"],
        "fee": ["수강료", "강좌금액", "수강금액", "금액", "이용료", "요금", "월수강료", "강습료"],
        "place": ["장소", "강습장소", "강의실", "운영장소"],
        "apply": ["접수방법", "신청방법", "접수안내", "신청안내"],
        # 실제 공공데이터(월별 이력) 처리용
        "key": ["강좌번호", "강좌일련번호"],
        "month": ["시작월", "수강월"],
        "period": ["시작일자", "시작일", "수강종료일", "기간종료일"],  # 종료일 없음(9999-12-31) = 현재 운영 중
        "link": ["링크주소", "링크"],
    },
    "course_info": {  # 스포츠센터 강좌 정보 (강좌 소개글)
        "site": ["스포츠센터", "센터", "사업장명"],
        "name": ["강좌명"],
        "desc": ["강좌설명", "설명"],
        "link": ["링크주소", "링크"],
    },
    "parking_congestion": {  # 주차장 혼잡도 정보 (구역별 혼잡도 기록)
        "zone": ["주차구역"],
        "level": ["혼잡도"],
        "date": ["등록일"],
        "time": ["등록시간"],
    },
    "parking_monthly": {  # 월별주차현황
        "year": ["연도"],
        "month": ["월"],
        "place": ["주차장소"],
        "count": ["주차대수"],
    },
    "lawn": {  # 잔디시설정보
        "place": ["장소"],
        "open": ["개방내용"],
        "link": ["링크"],
    },
    "parking": {
        "name": ["주차장명", "주차장", "주차장명칭"],
        "kind": ["주차장구분", "구분", "주차장유형", "유형"],
        "total": ["총주차면수", "주차면수", "총면수", "주차구획수", "주차구획"],
        "available": ["주차가능면수", "잔여면수", "가용면수", "현재잔여", "잔여주차면수"],
        "current": ["현재주차대수", "주차대수", "현재주차차량수"],
        "updated": ["기준일시", "갱신일시", "데이터기준일자", "기준시간", "수집일시"],
        "base_fee": ["기본요금", "기본주차요금", "기본시간요금"],
        "extra_fee": ["추가요금", "추가단위요금"],
        "hours": ["운영시간", "운영시각"],
        "busy": ["주요혼잡시간대", "혼잡시간대"],
        "address": ["주소", "소재지도로명주소", "위치", "소재지"],
    },
    "rental": {
        "facility": ["시설명", "대관시설", "장소", "공연장", "대관장소"],
        "event": ["행사명", "대관행사명", "공연명", "행사", "대관명"],
        "kind": ["행사구분", "구분", "장르", "행사유형"],
        "start": ["대관시작일", "시작일", "행사시작일", "대관일자", "행사일자", "대관일"],
        "end": ["대관종료일", "종료일", "행사종료일"],
        "time": ["행사시간", "대관시간", "시간"],
        "host": ["주최", "주최자", "주관", "주최기관"],
        "audience": ["예상관람인원", "예상인원", "관람인원", "예상참가인원"],
    },
    "operation": {
        "facility": ["시설명", "시설", "구역", "시설구역"],
        "kind": ["구분", "시설구분", "유형"],
        "hours": ["운영시간", "이용시간", "개방시간"],
        "closed": ["휴무일", "휴관일", "정기휴관일", "휴장일"],
        "fee": ["이용요금", "요금", "입장료"],
        "phone": ["문의전화", "전화번호", "연락처"],
        "location": ["위치", "주소"],
        "note": ["비고", "참고사항"],
    },
}

# 과거 민원·제안 이력 (기관 보유 데이터). board = 정답 라벨
#  → 작성자가 처음 고른 게시판보다 '최종 처리/이관된 게시판'을 우선 사용 (오분류가 교정된 진짜 정답)
SUBMISSION_ALIASES: dict[str, list[str]] = {
    "id": ["id", "글번호", "접수번호", "민원번호", "번호"],
    "board": ["최종게시판", "최종처리게시판", "처리게시판", "이관게시판", "이관후게시판",
              "board", "게시판", "게시판명", "게시판구분"],  # '분류'는 고객의 소리 질문/개선/건의 컬럼이라 제외
    "title": ["title", "제목", "민원제목", "제안제목"],
    "body": ["body", "내용", "본문", "민원내용", "제안내용"],
    "site": ["site", "소관사업장", "사업장", "사업장명", "시설"],
    "dept": ["dept", "담당부서", "처리부서", "답변부서"],
    "voc_type": ["voc_type", "분류", "질문유형", "민원유형"],
    "voc_field": ["voc_field", "분야", "민원분야"],
    "policy_field": ["policy_field", "제안분야"],
    "secret": ["secret", "비밀글", "비밀글여부", "공개여부"],
    "answer": ["answer", "답변", "답변내용"],
    "author": ["author", "작성자", "작성자명"],
    "created_at": ["created_at", "등록일", "등록일자", "작성일", "작성일자", "접수일", "접수일자"],
    "likes": ["likes", "공감수", "추천수", "공감"],
    "status": ["status", "처리상태", "진행상태", "상태"],
}
SUBMISSION_FILE_KEYWORDS = ["submissions", "민원이력", "민원 이력", "제안이력", "제안 이력", "게시글", "국민참여"]


def normalize_board(v: str) -> str:
    """'고객의소리', 'VOC', '프로그램 운영 제안' 등 표기 차이를 정식 게시판명으로. 모르면 ''(라벨 없음)."""
    t = re.sub(r"\s", "", str(v or "")).lower()
    if not t:
        return ""
    if "정책" in t:
        return BOARD_POLICY
    if "프로그램" in t or "강좌" in t:
        return BOARD_PROGRAM
    if "고객" in t or "소리" in t or "voc" in t:
        return BOARD_VOC
    return ""


def normalize_secret(v: str) -> bool:
    t = str(v or "").strip().lower()
    return t in ("y", "yes", "true", "1", "예", "비밀", "비밀글", "비공개", "n(비공개)")


def mask_author(v: str) -> str:
    """작성자 이름은 실제 게시판처럼 성만 남기고 마스킹 (이** 형식)."""
    v = str(v or "").strip()
    return (v[0] + "**") if v and "*" not in v else (v or "익명")


def normalize_date(v: str) -> str:
    m = re.search(r"(\d{4})[.\-/년\s]*(\d{1,2})[.\-/월\s]*(\d{1,2})", str(v or ""))
    return f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}" if m else ""


FILE_KEYWORDS: list[tuple[str, list[str]]] = [  # 순서 중요(구체적인 것 먼저)
    ("faq", ["자주 묻는", "자주묻는", "faq", "질문정보"]),
    ("parking_congestion", ["혼잡도"]),
    ("parking_monthly", ["월별주차"]),
    ("parking", ["주차"]),
    ("rental", ["대관"]),
    ("course_info", ["강좌 정보"]),          # '스포츠센터 강좌 정보'(소개글) — 띄어쓰기 있음
    ("course", ["강좌", "프로그램", "강습"]),  # 센터별 '…강좌정보'(시간표)
    ("lawn", ["잔디시설"]),
    ("operation", ["운영현황", "운영정보", "시설현황", "운영"]),
]


# ─────────────────────────── 읽기 유틸 ───────────────────────────
def _norm_col(c: str) -> str:
    return re.sub(r"[\s_()\[\]]", "", str(c)).lower()


def read_table(path: Path) -> list[dict]:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        # data.go.kr OpenAPI 응답 형태 대응
        for key in ("data", "items", "item", "records", "response", "body"):
            while isinstance(data, dict) and key in data:
                data = data[key]
        if isinstance(data, dict):
            data = next((v for v in data.values() if isinstance(v, list)), [data])
        return [r for r in data if isinstance(r, dict)]
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp949", "euc-kr"):  # 공공데이터포털 CSV 는 cp949 가 많음
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"인코딩 판별 실패: {path.name}")
    return list(csv.DictReader(io.StringIO(text)))


def map_columns(rows: list[dict], dataset: str) -> tuple[list[dict], dict[str, str]]:
    if not rows:
        return [], {}
    present = {_norm_col(c): c for c in rows[0].keys() if c}
    mapping: dict[str, str] = {}
    for canon, cands in ALIASES[dataset].items():
        for cand in cands:
            if _norm_col(cand) in present:
                mapping[canon] = present[_norm_col(cand)]
                break
    out = [{k: str(r.get(src, "") or "").strip() for k, src in mapping.items()} for r in rows]
    return out, mapping


def infer_site(text: str) -> str:
    t = text.lower()
    for site in ("올림픽수영장", "일산올림픽스포츠센터", "분당올림픽스포츠센터", "올림픽공원스포츠센터",
                 "미사경정공원", "지샘터도서관", "올림픽공원"):
        if any(k in t for k in SITES[site][:3]) or site in text:
            return site
    return ""


def _id(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:20]


def _int(s: str) -> int | None:
    m = re.sub(r"[^\d]", "", s or "")
    return int(m) if m else None


# ─────────────────────────── 데이터셋 → Doc ───────────────────────────
def faq_docs(rows, source, file_site):
    for i, r in enumerate(rows):
        q, a = r.get("question", ""), r.get("answer", "")
        if not q:
            continue
        g = r.get("group", "")
        yield Doc(_id(source, i, q), f"[자주 묻는 질문{'/' + g if g else ''}] Q. {q}\nA. {a}", {
            "category": CATEGORY_FAQ, "doc_type": "faq", "title": q, "answer": a[:1500],
            "group": g, "dept": r.get("dept"), "source": source})


def current_courses(rows: list[dict]) -> list[dict]:
    """실제 강좌정보는 2013년부터의 월별 이력이 쌓여 있다 → '현재 시간표'만 남긴다.
    - 운영 중: 종료일이 없음(9999-12-31) 또는 파일 내 최신 월 기준 최근 3개월
    - 같은 강좌(강좌번호, 없으면 이름+시간)는 가장 최근 기록 하나만
    샘플 데이터처럼 월 정보가 없으면 그대로 반환."""
    months = [r["month"][:7] for r in rows if re.match(r"20\d\d-\d\d", r.get("month") or "") and r["month"][:4] <= "2100"]
    if not months:
        return rows
    latest = max(months)
    y, m = int(latest[:4]), int(latest[5:7]) - 2
    if m <= 0:
        y, m = y - 1, m + 12
    cutoff = f"{y}-{m:02d}"
    one_year = f"{int(latest[:4]) - 1}-{latest[5:7]}"
    best: dict[str, dict] = {}
    for r in rows:
        mon = (r.get("month") or "")[:7]
        if not re.match(r"20\d\d-\d\d", mon) or mon > latest:
            continue
        open_ended = "9999" in (r.get("period") or "")
        if not ((open_ended and mon >= one_year) or mon >= cutoff):
            continue
        key = r.get("key") or f"{r.get('name')}|{r.get('time')}"
        if key not in best or mon > (best[key].get("month") or "")[:7]:
            best[key] = r
    return list(best.values())


def _days(v: str) -> str:
    return re.sub(r"[,\s]+", "·", (v or "").strip(" ,"))


def course_docs(rows, source, file_site):
    rows = current_courses(rows)
    for i, r in enumerate(rows):
        if r.get("name"):
            r["name"] = re.sub(r"^\d+\s+", "", r["name"]).strip()  # '11 가요교실 화목' → '가요교실 화목'
        if r.get("days"):
            r["days"] = _days(r["days"])
        if r.get("link") and not r.get("apply"):
            r["apply"] = f"홈페이지 수강신청 ({r['link']})"
        name = r.get("name") or r.get("sport")
        if not name:
            continue
        site = r.get("site") or file_site
        time = r.get("time") or "~".join(x for x in (r.get("start"), r.get("end")) if x)
        fee = r.get("fee", "")
        fee_txt = f"{int(fee):,}원" if fee.isdigit() else fee
        parts = [f"대상 {r['target']}" if r.get("target") else "", r.get("level", ""),
                 f"{r.get('days', '')} {time}".strip(), f"정원 {r['capacity']}명" if r.get("capacity") else "",
                 f"수강료 {fee_txt}" if fee_txt else "", f"장소 {r['place']}" if r.get("place") else ""]
        text = f"[스포츠센터 강좌/{site}] {name} ({r.get('sport', '')}) · " + " · ".join(p for p in parts if p)
        if r.get("apply"):
            text += f"\n신청: {r['apply']}"
        yield Doc(_id(source, i, site, name, r.get("days"), time), text, {
            "category": CATEGORY_PROGRAM_FACILITY, "doc_type": "course", "title": f"{site} {name}",
            "site": site, "sport": r.get("sport"), "course_name": name, "target": r.get("target"),
            "level": r.get("level"), "days": r.get("days"), "time": time, "capacity": r.get("capacity"),
            "fee": fee_txt, "place": r.get("place"), "apply": r.get("apply"), "source": source})


def parking_docs(rows, source, file_site):
    for i, r in enumerate(rows):
        name = r.get("name")
        if not name:
            continue
        total, avail = _int(r.get("total", "")), _int(r.get("available", ""))
        if avail is None and total and _int(r.get("current", "")) is not None:
            avail = total - _int(r["current"])
        occ = round((1 - avail / total) * 100) if total and avail is not None else None
        text = (f"[올림픽공원 주차현황] {name} · 총 {total or '-'}면 · 주차가능 {avail if avail is not None else '-'}면"
                f"{f' (점유율 {occ}%)' if occ is not None else ''} · 기준 {r.get('updated', '-')}\n"
                f"요금: 기본 {r.get('base_fee', '-')}, 추가 {r.get('extra_fee', '-')} · 운영 {r.get('hours', '-')}"
                f"\n혼잡 시간대: {r.get('busy', '-')} · 주소 {r.get('address', '-')}")
        yield Doc(_id(source, i, name), text, {
            "category": CATEGORY_PROGRAM_FACILITY, "doc_type": "parking", "title": name,
            "site": "올림픽공원", "total": total, "available": avail, "occupancy": occ,
            "updated": r.get("updated"), "busy": r.get("busy"), "base_fee": r.get("base_fee"),
            "extra_fee": r.get("extra_fee"), "hours": r.get("hours"), "source": source})


def rental_docs(rows, source, file_site):
    for i, r in enumerate(rows):
        ev = r.get("event")
        if not ev:
            continue
        start = r.get("start", "")[:10]
        end = (r.get("end") or start)[:10]
        aud = _int(r.get("audience", ""))
        text = (f"[올림픽공원 대관정보] {r.get('facility', '')} · {ev} ({r.get('kind', '')}) · "
                f"{start}~{end} {r.get('time', '')} · 주최 {r.get('host', '-')}"
                f"{f' · 예상 {aud:,}명' if aud else ''}")
        yield Doc(_id(source, i, ev, start), text, {
            "category": CATEGORY_PROGRAM_FACILITY, "doc_type": "rental", "title": ev,
            "site": "올림픽공원", "facility": r.get("facility"), "event_kind": r.get("kind"),
            "start": start, "end": end, "time": r.get("time"), "audience": aud, "source": source})


def operation_docs(rows, source, file_site):
    for i, r in enumerate(rows):
        fac = r.get("facility")
        if not fac:
            continue
        text = (f"[올림픽공원 운영현황] {fac} ({r.get('kind', '')}) · 운영 {r.get('hours', '-')} · "
                f"휴무 {r.get('closed', '-')} · 요금 {r.get('fee', '-')} · 문의 {r.get('phone', '-')} · "
                f"위치 {r.get('location', '-')}{' · ' + r['note'] if r.get('note') else ''}")
        yield Doc(_id(source, i, fac), text, {
            "category": CATEGORY_PROGRAM_FACILITY, "doc_type": "operation", "title": fac,
            "site": infer_site(fac) or "올림픽공원", "hours": r.get("hours"), "closed": r.get("closed"),
            "phone": r.get("phone"), "source": source})


def _strip_html(t: str) -> str:
    import html as _h
    return re.sub(r"\s+", " ", _h.unescape(re.sub(r"<[^>]+>", " ", t or ""))).strip()


def course_info_docs(rows, source, file_site):
    """강좌 소개글 → 챗봇 '이 강좌가 뭐예요?' 답변 근거."""
    for i, r in enumerate(rows):
        name, desc = (r.get("name") or "").strip(), _strip_html(r.get("desc"))
        if not name or not desc:
            continue
        site = infer_site(r.get("site") or "") or (r.get("site") or "").strip()
        yield Doc(_id(source, i, site, name), f"[강좌 소개/{site}] {name}: {desc[:1200]}", {
            "category": CATEGORY_PROGRAM_FACILITY, "doc_type": "course_info", "title": f"{site} {name} 소개",
            "site": site, "course_name": name, "link": r.get("link"), "source": source})


WEEKDAYS = "월화수목금토일"


def parking_congestion_docs(rows, source, file_site):
    """혼잡도 기록(구역·시각별 원활/혼잡/만차) → 구역별 '자주 혼잡한 요일·시간대' 요약."""
    from collections import Counter, defaultdict
    from datetime import date as _date
    by_zone: dict[str, list] = defaultdict(list)
    dates = []
    for r in rows:
        zone, level = (r.get("zone") or "").strip(), (r.get("level") or "").strip()
        try:
            d = _date.fromisoformat((r.get("date") or "")[:10])
            hour = int((r.get("time") or "0:")[:2].strip(":"))
        except ValueError:
            continue
        if zone and level:
            by_zone[zone].append((d, hour, level)); dates.append(d)
    if not dates:
        return
    period = f"{min(dates)}~{max(dates)}"
    for zone, recs in sorted(by_zone.items()):
        levels = Counter(l for _, _, l in recs)
        busy = Counter(f"{WEEKDAYS[d.weekday()]} {h}시" for d, h, l in recs if l in ("혼잡", "만차"))
        full = Counter(f"{WEEKDAYS[d.weekday()]} {h}시" for d, h, l in recs if l == "만차")
        busy_txt = ", ".join(k for k, _ in busy.most_common(4)) or "기록 없음"
        lvl_txt = ", ".join(f"{k} {v}회" for k, v in levels.most_common())
        text = (f"[올림픽공원 주차 혼잡도] {zone} 구역 · 기록 {len(recs)}회({lvl_txt}) · 기간 {period}\n"
                f"혼잡·만차가 잦은 시간: {busy_txt}" + (f" · 만차 잦은 시간: {', '.join(k for k, _ in full.most_common(3))}" if full else ""))
        yield Doc(_id(source, zone), text, {
            "category": CATEGORY_PROGRAM_FACILITY, "doc_type": "parking", "title": f"올림픽공원 {zone} 주차구역",
            "site": "올림픽공원", "busy": busy_txt, "records": len(recs), "period": period, "source": source})


def parking_monthly_docs(rows, source, file_site):
    """월별 주차대수 → (연도, 장소)별 요약. 원본에 올림픽공원·미사경정공원이 함께 있어 장소별로 나눈다."""
    from collections import defaultdict
    groups: dict[tuple[str, str], list] = defaultdict(list)
    for r in rows:
        n, mon = _int(r.get("count", "")), _int(r.get("month", ""))
        place = (r.get("place") or "올림픽공원").strip()
        if n is not None and mon and r.get("year"):
            groups[(r["year"].strip(), place)].append((mon, n))
    for (year, place), recs in sorted(groups.items()):
        recs.sort()
        top = max(recs, key=lambda x: x[1])
        detail = ", ".join(f"{m}월 {n:,}대" for m, n in recs)
        yield Doc(_id(source, year, place), f"[{place} 월별 주차대수] {year}년: {detail} · 가장 많은 달 {top[0]}월({top[1]:,}대)", {
            "category": CATEGORY_PROGRAM_FACILITY, "doc_type": "parking_stats", "title": f"{place} {year}년 월별 주차대수",
            "site": infer_site(place) or place, "source": source})


def lawn_docs(rows, source, file_site):
    for i, r in enumerate(rows):
        place = (r.get("place") or "").strip()
        if not place:
            continue
        yield Doc(_id(source, i, place), f"[올림픽공원 잔디시설] {place}: {r.get('open') or '-'}", {
            "category": CATEGORY_PROGRAM_FACILITY, "doc_type": "operation", "title": place, "site": "올림픽공원",
            "hours": r.get("open"), "link": r.get("link"), "source": source})


BUILDERS: dict[str, Callable] = {"faq": faq_docs, "course": course_docs, "parking": parking_docs,
                                 "rental": rental_docs, "operation": operation_docs, "course_info": course_info_docs,
                                 "parking_congestion": parking_congestion_docs, "parking_monthly": parking_monthly_docs,
                                 "lawn": lawn_docs}


def law_docs(path: Path, max_chars: int = 900):
    text = path.read_text(encoding="utf-8-sig")
    title = next((l.lstrip("# ").strip() for l in text.splitlines() if l.startswith("# ")), path.stem)
    sections = re.split(r"\n(?=##\s)", text)
    for i, sec in enumerate(sections):
        head = sec.splitlines()[0].lstrip("# ").strip() if sec.strip() else ""
        body = sec.strip()
        if not body or (i == 0 and len(body) < 40):
            continue
        for j in range(0, len(body), max_chars):  # 긴 조문은 고정 길이로 분할
            chunk = body[j:j + max_chars]
            yield Doc(_id(path.name, i, j), f"[{title}] {chunk}", {
                "category": CATEGORY_LAW, "doc_type": "board_guide" if "분류기준" in path.stem else "law",
                "title": f"{title} - {head}",
                "source": path.stem.replace("_", " "), "law": title})


def submission_docs(path: Path, label_col: str | None = None) -> tuple[list[Doc], dict]:
    """과거 민원 이력(CSV/JSON) → Doc.
    - label_col: 정답 게시판 컬럼을 직접 지정 (예: --label-col 최종처리게시판)
    - 제목·본문의 개인정보는 적재 전에 마스킹 (대시보드 예시 목록 등으로 노출되는 것을 방지)"""
    rows = read_table(path)
    aliases = dict(SUBMISSION_ALIASES)
    if label_col:
        aliases["board"] = [label_col]
    present = {_norm_col(c): c for c in (rows[0].keys() if rows else []) if c}
    mapping = {}
    for canon, cands in aliases.items():
        src = next((present[_norm_col(c)] for c in cands if _norm_col(c) in present), None)
        if src:
            mapping[canon] = src
    if label_col and "board" not in mapping:
        raise ValueError(f"--label-col '{label_col}' 컬럼이 {path.name} 에 없습니다. 컬럼: {list(present.values())}")

    docs, labels, masked, skipped = [], {}, 0, 0
    for i, r in enumerate(rows):
        g = {k: str(r.get(src, "") or "").strip() for k, src in mapping.items()}
        if not g.get("title"):
            skipped += 1
            continue
        title, body = mask_pii(g["title"]), mask_pii(g.get("body", ""))
        masked += len(title.found) + len(body.found)
        board = normalize_board(g.get("board"))
        labels[board or "(라벨 없음)"] = labels.get(board or "(라벨 없음)", 0) + 1
        created = normalize_date(g.get("created_at")) or g.get("created_at", "")
        answer = mask_pii(g.get("answer", "")).text if g.get("answer") else None
        docs.append(Doc(g.get("id") or _id(path.name, i, g["title"], created), f"{title.text}\n{body.text}", {
            "board": board, "site": g.get("site"), "title": title.text, "body": body.text[:1000],
            "created_at": created, "likes": _int(g.get("likes", "")) or 0,
            "status": g.get("status") or (BOARDS[board]["default_status"] if board else "처리중"),
            "voc_type": g.get("voc_type"), "voc_field": g.get("voc_field"), "policy_field": g.get("policy_field"),
            "secret": normalize_secret(g.get("secret")) if "secret" in g else board == BOARD_VOC,
            "dept": g.get("dept"), "answer": answer[:2000] if answer else None,
            "author": mask_author(g.get("author")), "kind": "submission"}))
    stats = {"mapping": mapping, "labels": labels, "masked": masked, "skipped": skipped}
    return docs, stats


# ─────────────────────────── 파일 수집 ───────────────────────────
def classify_file(path: Path) -> str | None:
    name = path.stem.lower()
    for ds, kws in FILE_KEYWORDS:
        if any(k in name for k in kws):
            return ds
    return None


def is_submission_file(p: Path) -> bool:
    return p.suffix.lower() in (".csv", ".json") and any(k in p.stem.lower() for k in SUBMISSION_FILE_KEYWORDS)


def collect(source: str) -> tuple[list[tuple[str, Path, bool]], list[Path]]:
    """→ ([(dataset, path, is_sample)], [submission json paths])"""
    dirs = {"raw": [(RAW_DIR, False)], "sample": [(SAMPLE_DIR, True)],
            "all": [(RAW_DIR, False), (SAMPLE_DIR, True)]}[source]
    tables, subs, raw_sets = [], [], set()
    for folder, is_sample in dirs:
        if not folder.exists():
            continue
        sub_files = [p for p in sorted(folder.iterdir()) if is_submission_file(p)]
        if sub_files and not (is_sample and subs):  # raw 에 민원 이력이 있으면 샘플 이력은 사용 안 함
            subs.extend(sub_files)
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() not in (".csv", ".json") or is_submission_file(p):
                continue
            ds = classify_file(p)
            if not ds:
                log.warning("데이터셋 종류 판별 불가 → 건너뜀: %s (파일명에 %s 중 하나 포함 필요)",
                            p.name, [k for _, ks in FILE_KEYWORDS for k in ks[:1]])
                continue
            if is_sample and ds in raw_sets:
                log.info("raw 데이터 우선 → 샘플 생략: %s", p.name)
                continue
            if not is_sample:
                raw_sets.add(ds)
            tables.append((ds, p, is_sample))
    return tables, subs


def source_label(path: Path, is_sample: bool) -> str:
    stem = re.sub(r"_?샘플$", "", path.stem).replace("_", " ")
    return f"{stem} (샘플)" if is_sample else stem


# ─────────────────────────── 실행 ───────────────────────────
async def run(source: str = "all", reset: bool = False, backend: str = "auto", dry_run: bool = False,
              label_col: str | None = None, reset_kb_only: bool = False, resume: bool = False) -> None:
    tables, sub_files = collect(source)
    kb: list[Doc] = []
    print("▶ 공공데이터 파싱")
    for ds, path, is_sample in tables:
        rows, mapping = map_columns(read_table(path), ds)
        docs = list(BUILDERS[ds](rows, source_label(path, is_sample), infer_site(path.stem)))
        missing = [c for c in ALIASES[ds] if c not in mapping]
        print(f"  [{ds:9}] {path.name}: {len(rows)}행 → {len(docs)}문서"
              + (f"  (미매핑 컬럼: {', '.join(missing)})" if missing and dry_run else ""))
        if dry_run:
            print(f"             매핑: {mapping}")
        kb.extend(docs)
    # data/laws: 실제 법령 원문·자체 규칙 / data/sample/laws: 시연용 요약 (샘플 적재 때만)
    law_dirs = [LAW_DIR] + ([SAMPLE_DIR / "laws"] if source in ("all", "sample") else [])
    law_files = sorted(p for d in law_dirs if d.exists() for p in [*d.glob("*.md"), *d.glob("*.txt")])
    for p in law_files:
        docs = list(law_docs(p))
        print(f"  [law      ] {p.name}: {len(docs)}청크")
        kb.extend(docs)
    subs: list[Doc] = []
    for p in sub_files:
        docs, st = submission_docs(p, label_col)
        subs.extend(docs)
        print(f"  [submission] {p.name}: {len(docs)}건 · 라벨 {st['labels']} · 개인정보 마스킹 {st['masked']}건"
              + (f" · 제목 없음 {st['skipped']}건 제외" if st["skipped"] else ""))
        if dry_run:
            print(f"             매핑: {st['mapping']}  (정답 라벨 컬럼: {st['mapping'].get('board', '없음')})")
        if st["labels"].get("(라벨 없음)"):
            print("             ⚠ 라벨 없는 글은 확신도 kNN 투표에서 제외됩니다 (대시보드 군집화에는 사용)")

    if dry_run:
        print("(dry-run: 적재하지 않음)")
        return
    if not kb:
        print("⚠ 적재할 문서가 없습니다. 먼저 `python seed_data.py` 를 실행하거나 data/raw/ 에 CSV 를 넣으세요.")
        return

    store = get_store()
    print(f"▶ 저장소: {store.name}" + ("" if store.name == "postgres" else "  (⚠ DATABASE_URL 미설정 — 메모리에만 적재되고 프로세스 종료 시 사라집니다)"))
    if reset:
        await store.reset()
    elif reset_kb_only:  # 지식베이스만 교체하고 민원·제안 이력은 보존
        await store.reset(kinds=("kb",))
    backends = [LOCAL_BACKEND]  # 폴백용 로컬 인덱스는 항상 생성
    if backend in ("auto", "gemini") and gemini.enabled and settings.embed_backend != "local":
        backends.insert(0, gemini.embed_backend)
    elif backend == "gemini":
        print("⚠ GEMINI_API_KEY 가 없어 local 백엔드만 적재합니다.")

    from app.loop import admin_faqs
    kept = await admin_faqs()  # 담당자가 승인한 FAQ 는 공공데이터 재적재와 무관하게 유지
    if kept:
        kb = list(kb) + kept
        print(f"▶ 담당자 승인 FAQ {len(kept)}건 함께 적재")
    print(f"▶ 임베딩·적재 (backends={backends})")
    for b in backends:
        try:
            n_kb = await store.upsert("kb", kb, b, skip_existing=resume)
            n_sub = await store.upsert("submissions", subs, b, skip_existing=resume) if subs else 0
            print(f"  ✓ {b}: kb {n_kb}건, submissions {n_sub}건")
        except Exception as e:
            print(f"  ✗ {b} 적재 실패: {e}\n    → local 인덱스로 계속 동작합니다. 쿼터 회복 후 `python ingest.py` 재실행")
    print("▶ 저장 현황:", await store.stats())


def main() -> None:
    ap = argparse.ArgumentParser(description="Spo-Guide 데이터 적재")
    ap.add_argument("--source", choices=["all", "raw", "sample"], default="all")
    ap.add_argument("--backend", choices=["auto", "gemini", "local"], default="auto")
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--label-col", help="과거 민원 이력의 정답 게시판 컬럼명 (기본: 최종게시판→처리게시판→게시판 순 자동 탐색)")
    ap.add_argument("--reset-kb", action="store_true", help="지식베이스만 지우고 다시 적재 (민원·제안 이력은 유지)")
    ap.add_argument("--resume", action="store_true", help="중단된 적재 이어 하기 (이미 벡터가 있는 문서는 건너뜀)")
    a = ap.parse_args()
    asyncio.run(run(a.source, a.reset, a.backend, a.dry_run, a.label_col, reset_kb_only=a.reset_kb, resume=a.resume))


if __name__ == "__main__":
    main()
