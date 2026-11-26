"""사업장 이용안내 (운영시간·휴관일·전화·일일입장 요금·등록 일정·이용 규칙) + '오늘' 상태 계산.

출처: 한국체육산업개발 누리집 각 사업장 이용안내·요금/시간안내·공지 (2026-11-22 확인)
- 원문에서 확인한 내용만 넣었다. 확인 못 한 항목은 비워 두고, 답변에서 공식 안내 페이지를 알려 준다.
- '오늘 문 열어요?'는 LLM 이 추측하지 않도록 서버가 날짜(정기휴관일·공휴일)로 직접 계산해 넘긴다.
"""
from __future__ import annotations

import calendar
import re
from datetime import date

from .config import now_kst

try:  # 공휴일(대체공휴일 포함) — 없으면 공휴일 판단만 생략
    import holidays as _hol
    _KR = _hol.KR(years=range(2025, 2031))
except Exception:  # pragma: no cover
    _KR = {}

SRC = "한국체육산업개발 누리집 이용안내"
CENTER_HEALTH = "헬스 월~금 06:00~21:50 / 토·일·공휴일 09:00~17:50"
CENTER_CLOSED = "매월 두 번째 일요일 정기휴관"

INFO: dict[str, dict] = {
    "올림픽수영장": {
        "phone": "02-2180-3743~4",
        "hours": "수영장 평일 06:00~22:00 / 주말·공휴일 09:00~18:00. " + CENTER_HEALTH +
                 ". 회원안내실(현장 등록) 평일 06:00~21:30 / 토·일·공휴일 09:00~17:30",
        "closed": CENTER_CLOSED,
        "fees": "일일 자유수영: 당월회원(수영·타종목) 성인 6,000원 / 초중고생 5,000원, 비회원 성인 7,000원 / 초중고생 6,000원",
        "register": ("재등록(기존·당월회원) 매월 20~26일(온라인 20일 00:10~26일 23:50), 신규 27일~말일(온라인 27일 00:10~말일 23:50). "
                     "수영 신규기초반·신설반은 20일~말일. 매일 23:50~00:10 온라인 정산으로 등록 불가. "
                     "온라인은 말일까지, 이후는 방문 접수만. 헬스PT·패키지 신규는 방문 접수만. "
                     "신규 입회비 성인 10,000원 / 초중고생 5,000원(환불 불가). 자동이체 신청 매월 1~15일, 이체일 매월 22일. "
                     "잔여 인원은 매달 20일~익월 5일 홈페이지 실시간 등록현황에서 확인"),
        "register_rule": "olympic_pool",
        "rules": ("키 140cm 미만 입장 불가, 일일자유수영은 미취학 아동 입장 불가, 정원 초과 시 입장 제한, "
                  "일일자유수영 주차요금 지원 없음, 지정 이용시간 종료 후 환불 불가, "
                  "수영·수중 종목 당월회원은 매주 토요일 일일자유수영 무료(1일 1회)"),
        "url": "https://www.ksponco.or.kr/sports/menu.es?mid=a50203000000",
        "kind": "center",
    },
    "올림픽공원스포츠센터": {
        "phone": "02-2180-3772~3",
        "hours": CENTER_HEALTH,
        "closed": CENTER_CLOSED,
        "fees": "헬스 일일입장 회원 6,000원 / 비회원 8,000원, 골프 일일입장 당월회원 8,000원(1시간) / 비회원 10,000원(1시간)",
        "register": "12월 회원모집 일정은 센터 공지사항 첨부 안내문 참고 (온라인 수강신청 https://www.ksponco.or.kr/spm)",
        "rules": "",
        "url": "https://www.ksponco.or.kr/sports/menu.es?mid=a60203000000",
        "kind": "center",
    },
    "일산올림픽스포츠센터": {
        "phone": "031-900-1780",
        "hours": CENTER_HEALTH + ". 자유수영 월~금 08·12·13·16·18시 시작(50분 수영·10분 휴식), 토·일·공휴일 1부 09:00~11:50 / 2부 13:00~14:50 / 3부 16:00~17:50",
        "closed": CENTER_CLOSED,
        "fees": "자유수영 일일입장: 일반(비회원) 성인 6,000원 / 청소년 5,000원, 월회원 성인 4,500원 / 청소년 3,500원",
        "register": "12월 재등록: 20일부터 기존회원 접수 시작(센터 공지). 신규·결원보충 일정은 공지 첨부 안내문 참고",
        "rules": "타투(문신) 노출 자제(래쉬가드·커버업 권장), 강습 준비물 수영복·수모·수경·수건·샤워도구, 월 자유수영 이용 시 50% 할인",
        "url": "https://www.ksponco.or.kr/sports/menu.es?mid=a90203000000",
        "kind": "center",
    },
    "분당올림픽스포츠센터": {
        "phone": "031-708-7481",
        "hours": CENTER_HEALTH,
        "closed": CENTER_CLOSED,
        "fees": "주말·공휴일 수영 일일입장은 유료(금액은 센터 일일입장안내 참고)",
        "register": "12월 신설·결원보충 일정은 센터 공지 참고 (온라인 수강신청 https://www.ksponco.or.kr/spm)",
        "rules": "수영 준비물 수영복·수모·수경·수건·샤워용품",
        "url": "https://www.ksponco.or.kr/sports/menu.es?mid=b10203000000",
        "kind": "center",
    },
    "올림픽공원": {
        "phone": "02-410-1114",
        "hours": ("연중무휴·입장 무료. 도보·자전거 05:00~22:00(광장지역 24:00), 차량 출입 06:00~22:00, "
                  "차량 출차 동2문 24시간 / 북2문·남2문 06:00~22:30. 22시 이후 공원 안쪽 출입 금지(심야 행사 시 조정)"),
        "closed": "연중무휴",
        "fees": "입장 무료",
        "register": "",
        "rules": "제동장치 없는 자전거 금지·과속·묘기 주행 제한, 그늘막(텐트) 설치 금지, 수영장·KSPO DOME 등 공사로 일부 구역 통제",
        "url": "https://www.ksponco.or.kr/olympicpark/menu.es?mid=a20101000000",
        "kind": "park",
    },
    "미사경정공원": {
        "phone": "031-790-8881",
        "hours": "",
        "closed": "자전거대여는 2026년 11~12월 매주 월·화 휴장, 12월 12~13일 휴장",
        "fees": "주차요금 웹결제 시 할인 적용 불가",
        "register": "",
        "rules": "",
        "url": "https://www.ksponco.or.kr/boatracepark/",
        "kind": "misa",
    },
    "지샘터도서관": {
        "phone": "02-2180-3578",
        "hours": "평일 09:00~19:00 / 토·일 09:00~18:00",
        "closed": "매주 월요일, 법정공휴일, 기타 관장이 정하는 휴관일",
        "fees": "열람 무료(올림픽공원 방문자 누구나)",
        "register": "",
        "rules": ("대출은 회원카드 소지 본인만, 1인 3책 14일(1회 7일 연장), 회원카드는 서울·성남·하남 주민 또는 재직·재학자 등, "
                  "연체·대출정지 중 대출 불가, 열람실 노트북 사용·개인학습 금지"),
        "url": "https://www.ksponco.or.kr/lib/menu.es?mid=b30102000000",
        "kind": "library",
    },
}

INFO_RE = re.compile(r"운영\s*시간|이용\s*시간|몇\s*시|언제까지|문\s*(열|닫)|열어|여나요|닫아|휴관|쉬는\s*날|쉬어|쉬나|"
                     r"전화|연락처|문의처|번호|등록|접수|모집|결원|일일\s*(입장|이용|권)|일일권|1회\s*(이용|입장|권)|하루\s*(이용|입장|권)|자유\s*수영|입장료|입장\s*요금|입회비|자동\s*이체|"
                     r"대출|회원\s*카드|준비물|수모|수영모|타투|문신|키\s*제한|아이|어린이|미취학|무료")
# "내일 도서관 해요?"처럼 날짜 말과 운영 동사가 떨어져 있는 질문
DATE_Q = re.compile(r"오늘|내일|낼|모레|주말|[월화수목금토일]요일|\d+\s*일|공휴일|연휴|설날|추석|크리스마스")
OPEN_Q = re.compile(r"해요|하나요|하나|열어|열려|열리|여나|운영|영업|가도|가면|쉬|문\s*(열|닫)|이용\s*(가능|돼|되)")


def is_info_question(text: str) -> bool:
    return bool(INFO_RE.search(text) or (DATE_Q.search(text) and OPEN_Q.search(text)))


HOLIDAY_WORDS = {"크리스마스": "기독탄신일", "성탄절": "기독탄신일", "설날": "설날", "설 연휴": "설날", "추석": "추석",
                 "어린이날": "어린이날", "광복절": "광복절", "개천절": "개천절", "한글날": "한글날", "삼일절": "삼일절",
                 "현충일": "현충일", "신정": "신정"}
DAY_WORDS = {"오늘": 0, "내일": 1, "낼": 1, "모레": 2, "글피": 3}
WEEKDAY_KO = "월화수목금토일"


def target_date(text: str, base: date | None = None) -> date:
    """질문이 가리키는 날짜 (오늘·내일·모레·이번 주 토요일·12월 25일 …). 없으면 오늘."""
    from datetime import timedelta
    base = base or now_kst().date()
    m = re.search(r"(\d{1,2})\s*월\s*(\d{1,2})\s*일", text)
    if m:
        y = base.year + (1 if int(m.group(1)) < base.month else 0)
        try:
            return date(y, int(m.group(1)), int(m.group(2)))
        except ValueError:
            pass
    m = re.search(r"(다음\s*달|담달|이번\s*달)?\s*(\d{1,2})\s*일(?!\s*(동안|간|짜리|권))", text)
    if m and 1 <= int(m.group(2)) <= 31:  # '다음 달 13일', '13일에' (지났으면 다음 달)
        y, mo, dd = base.year, base.month, int(m.group(2))
        if (m.group(1) and "다음" in m.group(1).replace(" ", "")) or (m.group(1) and "담달" in m.group(1)) \
                or (not m.group(1) and dd < base.day):
            y, mo = (y + 1, 1) if mo == 12 else (y, mo + 1)
        try:
            return date(y, mo, dd)
        except ValueError:
            pass
    for w, name in HOLIDAY_WORDS.items():  # '크리스마스에 열어요?' → 다가오는 해당 공휴일
        if w in text and _KR:
            nxt = sorted(d for d, n in _KR.items() if name in n and d >= base)
            if nxt:
                return nxt[0]
    for w, n in DAY_WORDS.items():
        if w in text:
            return base + timedelta(days=n)
    m = re.search(r"(다음\s*주|담주)?\s*([월화수목금토일])요일", text) or re.search(r"(이번\s*)?주말", text)
    if m:
        if m.re.pattern.endswith("주말"):
            wd = 5
            nxt = False
        else:
            wd, nxt = WEEKDAY_KO.index(m.group(2)), bool(m.group(1))
        if nxt:  # '다음 주 X요일' = 다음 주 월요일부터 센 X요일
            return base + timedelta(days=7 - base.weekday() + wd)
        return base + timedelta(days=(wd - base.weekday()) % 7)
    return base


def _is_second_sunday(d: date) -> bool:
    return d.weekday() == 6 and 8 <= d.day <= 14


def _holiday(d: date) -> str | None:
    return _KR.get(d) if _KR else None


def today_status(site: str, d: date | None = None) -> str:
    """오늘 휴관/운영 여부를 규칙으로 계산 (LLM 이 날짜 계산을 틀리지 않도록)."""
    d = d or now_kst().date()
    info = INFO[site]
    hol = _holiday(d)
    wd = "월화수목금토일"[d.weekday()]
    today = now_kst().date()
    word = {0: "오늘", 1: "내일", 2: "모레"}.get((d - today).days, "그날")
    label = f"{word}({d.month}/{d.day} {wd}{', ' + hol if hol else ''})"
    kind = info["kind"]
    if kind == "center":
        if _is_second_sunday(d):
            return f"{label}은 매월 두 번째 일요일 정기휴관일이라 휴관"
        weekend = d.weekday() >= 5 or bool(hol)
        note = " (설·추석 명절 휴관 여부는 자료 없음 — 센터 공지·전화 확인)" if hol and ("설날" in hol or "추석" in hol) else ""
        return f"{label}은 정기휴관일 아님 → {'주말·공휴일' if weekend else '평일'} 운영시간 적용{note}"
    if kind == "library":
        if d.weekday() == 0:
            return f"{label}은 월요일 정기휴관"
        if hol:
            return f"{label}은 법정공휴일 휴관"
        return f"{label}은 운영 ({'토·일 09:00~18:00' if d.weekday() >= 5 else '평일 09:00~19:00'}, 관장이 정한 임시휴관은 공지 확인)"
    if kind == "park":
        return f"{label}도 개방 (연중무휴)"
    if kind == "misa":
        if d.year == 2026 and d.month in (11, 12) and (d.weekday() in (0, 1) or (d.month == 12 and d.day in (12, 13))):
            return f"{label}은 자전거대여 휴장일"
        return f"{label} 공원 운영시간은 자료 없음(전화 문의)"
    return ""


def register_status(site: str, d: date | None = None) -> str:
    """올림픽수영장처럼 등록 규칙이 확인된 곳만 '지금 무슨 기간인지' 계산."""
    if INFO[site].get("register_rule") != "olympic_pool":
        return ""
    d = d or now_kst().date()
    last = calendar.monthrange(d.year, d.month)[1]
    nxt = d.month % 12 + 1
    if 20 <= d.day <= 26:
        return f"지금은 {nxt}월 강습 재등록 기간(기존·당월회원, {d.month}/20~{d.month}/26). 신규 등록은 {d.month}/27~{d.month}/{last}"
    if d.day >= 27:
        return f"지금은 {nxt}월 강습 신규·결원보충 등록 기간({d.month}/27~{d.month}/{last})"
    return f"지금은 등록 기간이 아님. 다음 재등록은 {d.month}/20부터, 신규는 {d.month}/27부터"


def facility_info(text: str, site: str | None) -> tuple[str, list[dict]] | None:
    """이용안내 질문이면 ([이용 안내] 문단, 출처), 아니면 None."""
    if not is_info_question(text):
        return None
    day = target_date(text)
    names = [site] if site in INFO else list(INFO)
    lines = ["[이용 안내] (출처: 한국체육산업개발 누리집 이용안내·공지, 2026-11-22 확인. 비어 있는 항목은 자료 없음)"]
    for n in names:
        p = INFO[n]
        parts = [f"운영 여부: {today_status(n, day)}", f"전화 {p['phone']}"]
        if site in INFO:  # 사업장을 특정했으면 자세히, 아니면 요약만
            parts += [f"운영시간 {p['hours']}" if p["hours"] else "", f"휴관 {p['closed']}" if p["closed"] else "",
                      f"요금 {p['fees']}" if p["fees"] else "", f"등록 {p['register']}" if p["register"] else "",
                      register_status(n), f"이용 규칙 {p['rules']}" if p["rules"] else "", f"안내 페이지 {p['url']}"]
        else:
            parts += [f"운영시간 {p['hours'][:60]}" if p["hours"] else ""]
        lines.append(f"- {n}: " + " · ".join(x for x in parts if x))
    srcs = [{"title": f"{n} 이용안내", "category": "이용 안내", "source": SRC} for n in names[:3]]
    return "\n".join(lines), srcs


STATUS_Q = re.compile(r"열어|열려|여나|운영\s*(해|하|돼|되|중)|영업|쉬|휴관|문\s*(열|닫)|가도|가면|이용\s*(가능|돼|되|할 수)")


def _eun(word: str) -> str:
    """받침이 있으면 '은', 없으면 '는'."""
    ch = next((c for c in reversed(word) if "가" <= c <= "힣"), "가")  # 괄호·숫자는 건너뜀
    return "은" if (ord(ch) - 0xAC00) % 28 else "는"


def status_sentence(text: str, site: str | None) -> str | None:
    """'다음 달 13일에 수영장 가도 돼요?' → 서버가 계산한 운영 여부를 첫 문장으로 (AI 가 날짜 판단을 뒤집지 않게)."""
    if site not in INFO or not STATUS_Q.search(text):
        return None
    d = target_date(text)
    hol = _holiday(d)
    wd = WEEKDAY_KO[d.weekday()]
    today = now_kst().date()
    word = {0: "오늘", 1: "내일", 2: "모레"}.get((d - today).days)
    when = f"{word}({d.month}월 {d.day}일 {wd}요일)" if word else f"{d.month}월 {d.day}일({wd}요일)"
    if hol:
        when += f" {hol}"
    s = f"{site}{_eun(site)}"
    kind = INFO[site]["kind"]
    j = _eun(word) if word and not hol else _eun(when)  # '모레(…토요일)는' — 괄호 앞 단어 기준
    if kind == "center":
        if _is_second_sunday(d):
            return f"{when}{j} 매월 두 번째 일요일 정기휴관일이라 {s} 쉽니다."
        if hol and ("설날" in hol or "추석" in hol):
            return f"{when}{j} 정기휴관일은 아니지만, 명절 휴관 여부는 자료에 없어 {s} 전화로 확인이 필요합니다."
        return f"{when}{j} 정기휴관일이 아니라 {s} 운영합니다({'주말·공휴일' if d.weekday() >= 5 or hol else '평일'} 운영시간 적용)."
    if kind == "library":
        if d.weekday() == 0:
            return f"{when}{j} 월요일 정기휴관이라 {s} 쉽니다."
        if hol:
            return f"{when}{j} 법정공휴일이라 {s} 쉽니다."
        return f"{when}에 {s} 운영합니다({'토·일 09:00~18:00' if d.weekday() >= 5 else '평일 09:00~19:00'})."
    if kind == "park":
        return f"{when}에도 {s} 연중무휴로 개방합니다."
    return None
