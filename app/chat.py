"""이용 안내 챗봇 — 공공데이터 근거 답변(스트리밍) + 필요 시 민원 접수로 연결.

흐름 (요청 1회당 LLM 호출 1회)
  1. 사용자 메시지 전부 개인정보 마스킹 (AI 로 보내기 전)
  2. 검색: 마지막 질문 + 직전 질문을 합쳐 지식베이스 검색 → "그럼 저녁반은요?" 같은 후속 질문도 대응
  3. 답변: Groq 스트리밍 → 실패 시 Gemini 스트리밍 → 둘 다 실패 시 근거 원문(FAQ) 그대로
  4. 민원 연결: 불편·건의·제안 의도이거나 근거가 없으면 접수 버튼 + 대화 기반 초안 제공

응답은 SSE(text/event-stream) 이벤트:
  meta  {"sources": [...]}      → 근거 목록 (답변 전에 먼저)
  delta {"text": "..."}         → 답변 글자 조각
  done  {"engine", "handoff"}   → 끝. handoff 는 민원 접수 제안(없으면 null)
"""
from __future__ import annotations

import json
import logging
import re
from typing import AsyncIterator

from .agent import SYSTEM_GUARD, rule_analysis
from .config import BOARD_VOC, CATEGORY_LABELS, TIME_RULE, settings, today_line
from .live import parking_now, weather_now
from .facility_info import INFO, facility_info, status_sentence
from .lost import lost_info
from .rental import rental_info
from .places import location_info, site_in
from .llm import gemini, groq
from .courses import course_overview
from .rag import answer_hits, expand_query, get_store
from .router import model_of, LIGHT
from .safety import mask_pii

log = logging.getLogger("spo.chat")

MAX_TURNS = 8          # 기억하는 최근 메시지 수 (토큰 절약: Groq 무료 한도 분당 8천 토큰)
MAX_CHARS = 600        # 메시지당 최대 길이

CHAT_INTRO = SYSTEM_GUARD + "\n너는 한국체육산업개발(주) 국민참여 '이용 안내 챗봇'이다.\n"
# 범위 판단 문구 — 시설 관련 단어(DOMAIN_RE)가 없는 질문에만 넣는다.
# (넣어 두면 '수영장 수온'처럼 자료가 없는 시설 질문까지 범위 밖으로 거절하는 경우가 있어서)
SCOPE_RULE = """- 먼저 질문이 안내 범위인지 판단한다. 범위: 올림픽공원·스포츠센터·미사경정공원·지샘터도서관 이용, 강좌, 주차, 대관, 민원·제안 제도.
  범위 밖 질문(시설 방문과 관계없는 일반 상식·시세·다른 기관 등)이면 "죄송하지만 이 챗봇은 한국체육산업개발 시설 이용 안내만 도와드릴 수 있어요."라고만 답하고, 민원 문의를 권하지 않는다.
"""
CHAT_RULES = """- 질문에는 [참고 자료]에 있는 내용만으로 답한다. 자료에 없는 시간·요금·규정은 절대 지어내지 않는다.
- 전화번호·주소·URL은 [참고 자료]에 적힌 것만 그대로 쓴다. 자료에 없으면 번호를 만들지 말고 쓰지 않는다. 번호에는 자료에 적힌 사업장 이름을 그대로 붙이고, '대표번호'·'고객센터' 같은 이름을 지어 붙이지 않는다.
- 물어본 시설(스케이트장·테니스장·대관 등)의 번호가 자료에 없으면 다른 사업장 번호로 대신하지 말고, 자료에 그 번호가 없다고 말한다.
- [유실물 안내]가 있으면: 비슷한 습득물이 있으면 접수일·품명·습득장소와 보관 안내센터 전화번호를 하나씩 먼저 알려 준다. '습득물 없음'이면 최근 공고에는 없다고 분명히 말하고 안내센터 문의를 권한다. 공고 기준일을 함께 밝힌다. 자료에 없는 메뉴 경로나 다른 전화번호는 덧붙이지 않는다.
- 자료로 답했으면 '담당 부서 확인이 필요합니다'·'민원으로 문의' 문장을 붙이지 않는다. 필요하면 마지막에 문의 전화번호만 한 줄 덧붙인다.
- 시설·이용 관련 질문인데 자료로 답할 수 없으면 "정확한 내용은 담당 부서 확인이 필요합니다. 민원으로 문의해 주시면 답변드립니다."라고 안내한다.
- 법령 조문은 조문 번호·항목 이름·기간(일수)을 한 묶음으로 그대로 옮긴다. 다른 조문이나 다른 호의 항목과 기간을 섞거나 바꿔 붙이지 않는다(예: 질의민원 제14조 1호·2호, 건의민원 제15조는 각각 따로).
- 요일·시간·요금·인원·날짜 같은 숫자 정보는 [참고 자료]에 적힌 그대로 옮긴다. 바꿔 말하거나 요약하지 않는다(예: '월·수·금'을 '매일'로 쓰지 않음).
  같은 강좌인데 자료끼리 표기가 다르면(예: 강좌명에는 '화목', 요일 칸에는 '월~일') 추측하지 말고 두 표기를 그대로 알려 준다.
- 법령을 근거로 답할 때는 법령명과 조문을 밝히고 적용 조건(예: 약관에 따로 정하지 않은 경우)을 함께 알려 준다. 법령상 일반 기준임을 밝히고, 개별 사안은 담당 부서 확인이 필요하다고 덧붙인다.
""" + TIME_RULE + """
- 존댓말로 읽기 쉽게 쓴다. 핵심 답을 첫 줄에 쓰고, 내용이 바뀔 때마다 줄을 바꾼다(한 문단 1~2문장).
  항목이 3개 이상(강좌 목록·요금표·조건 등)이면 한 줄에 하나씩 '- '로 시작해 나열한다.
  굵게(**), 제목(#), 표 같은 마크다운은 쓰지 않는다. 전체 길이는 8줄 이내.
- 질문한 상황에 해당하는 기준만 답한다(예: '한 달 다니다 그만두면' → 이용 개시 후 기준만). 해당 없는 경우까지 나열하지 않는다.
- [실시간 날씨]가 있으면 그 값으로 답하고 기준 시각과 지역(사업장 기준)을 밝힌다. 방문·운동 계획에 도움이 되게 한 줄 덧붙여도 된다(예: 비 예보 → 우산).
  [실시간 날씨]가 없는데 날씨를 물으면 지금 날씨 정보를 불러오지 못했다고 말한다. 날씨를 추측하지 않는다.
- 위치·가는 길은 [위치 안내]의 주소·교통편으로 답하고 안내 페이지 주소를 알려 준다.
  [위치 안내]에 없는 주변 정보(맛집·근처 명소 등)는 널리 알려진 내용만 짧게 말하고 '일반 정보'라고 밝힌다.
- [이용 안내]가 있으면 운영시간·휴관·전화·요금·등록 일정은 그 내용으로 답한다. '운영 여부'는 서버가 날짜(정기휴관·공휴일)로 계산한 값이니 그대로 따르고, 등록 기간 계산값이 있으면 날짜를 구체적으로 밝힌다.
  [이용 안내]에 없는 항목은 지어내지 말고 해당 사업장 전화번호와 안내 페이지를 알려 준다.
- 질문한 시설과 다른 시설의 자료는 쓰지 않는다(예: 분당 센터 가는 길을 물었는데 올림픽공원 길 안내를 쓰지 않음).
- 공식 누리집 확인 안내는 위치·운영 정보에만 붙이고, 날씨 답변에는 붙이지 않는다.
- 요금·운영시간·규정·일정·강좌는 자료에 있는 것만 말한다.
- 사용자에게 이름·연락처 같은 개인정보를 묻지 않는다."""

# 불편 신고·건의·제안처럼 '접수'가 필요한 의도
HANDOFF_RE = re.compile(r"불편|고장|안\s*나와|안\s*돼|불친절|개선|건의|제안|요청|해\s*주세요|해주세요|만들어|개설|신설|"
                        r"늘려|바꿔|환불해|신고|항의|민원\s*(을|를)?\s*(넣|접수|제기|신청|올리|남기)")  # "민원 처리 기간"은 접수 의도 아님


LIVE_PARKING_RE = re.compile(r"주차.*(지금|현재|붐비|혼잡|자리|여유|만차|몇\s*대)|(지금|현재).*주차")
WEATHER_RE = re.compile(r"날씨|기온|온도(?!.*(수영|물|수온))|비\s*(와|오|올)|눈\s*(와|오|올)|우산|덥|춥|더워|추워|"
                        r"미세먼지|초미세|황사|바람\s*(불|세)|소나기|일기예보|예보")


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _clean(messages: list[dict]) -> list[dict]:
    """역할 검증 + 길이 제한 + 사용자 메시지 개인정보 마스킹 (AI 로 보내기 전에)."""
    out = []
    for m in messages[-MAX_TURNS:]:
        role = m.get("role")
        text = str(m.get("content") or "")[:MAX_CHARS].strip()
        if role not in ("user", "assistant") or not text:
            continue
        if role == "user":
            text = mask_pii(text).text
        out.append({"role": role, "content": text})
    return out


# 답변이 '자료 없음'으로 끝났는지 (근거 자료가 붙었어도 못 답한 것으로 본다)
NO_ANSWER_RE = re.compile(r"(자료|정보|내용|데이터|안내)(가|이|는|에는|에서는|에)?\s*(없|포함되어 있지|나와 있지|확인되지|찾을 수 없)"
                          r"|담당 부서 확인|확인이 필요|확인할 수 없|알 수 없|찾지 못|답변(을)? 드리기 어렵")

REPEAT_RE = re.compile(r"\d+\s*일.*(쉬|휴관|운영|개방|열)")
STANDARD_NO_ANSWER = "정확한 내용은 담당 부서 확인이 필요합니다"
CAVEAT_RE = re.compile(r"개별\s*사안[^.\n]*|[^.\n]*누리집[^.\n]*확인[^.\n]*")  # 정상 답변 끝에 붙는 안내 문구


def _unanswered(answer: str) -> bool:
    """못 답했는지: 표준 문장이 있거나, 첫 문장이 '자료 없음'이면. (끝의 '개별 사안은 확인' 같은 안내는 보지 않음)"""
    if STANDARD_NO_ANSWER in answer:
        return True
    body = CAVEAT_RE.sub("", answer).strip()
    first = re.split(r"(?<=[.!?。])\s|\n", body, maxsplit=1)[0] if body else ""
    return bool(NO_ANSWER_RE.search(first))


# ── 전화번호 검증: 답변의 번호가 근거 자료(또는 확인된 사업장 번호)에 없으면 내보내지 않는다 ──
PHONE_RE = re.compile(r"(?<![\d])(0\d{1,2})\s*[‑\-–.)]\s*(\d{3,4})\s*[‑\-–.]\s*(\d{4})(?:\s*~\s*\d{1,2})?(?![\d])"
                      r"|(?<![\d])(1[5-9]\d{2})\s*[‑\-–]\s*(\d{4})(?![\d])")
PHONE_TAIL_RE = re.compile(r"[\d‑\-–.~() ]*$")  # 스트리밍 중 아직 끝나지 않았을 수 있는 번호 꼬리


def _phone_key(m: re.Match) -> str:
    return "".join(g for g in m.groups() if g)


def phone_whitelist(*texts: str) -> set[str]:
    keys = {_phone_key(m) for t in texts for m in PHONE_RE.finditer(t or "")}
    keys |= {_phone_key(m) for p in INFO.values() for m in PHONE_RE.finditer(p.get("phone") or "")}
    return keys


class PhoneGuard:
    """스트리밍 조각을 받아, 근거 없는 전화번호를 지운 텍스트만 내보낸다 (번호가 조각 경계에 걸리면 잠시 보류)."""
    def __init__(self, allowed: set[str]):
        self.allowed, self.buf, self.removed = allowed, "", []

    def _clean(self, text: str) -> str:
        def sub(m: re.Match) -> str:
            if _phone_key(m) in self.allowed:
                return m.group(0)
            self.removed.append(m.group(0))
            return "누리집 확인 필요"
        return PHONE_RE.sub(sub, text)

    def feed(self, piece: str) -> str:
        self.buf += piece
        tail = PHONE_TAIL_RE.search(self.buf)
        cut = tail.start() if tail and re.search(r"\d", tail.group(0)) else len(self.buf)
        out, self.buf = self._clean(self.buf[:cut]), self.buf[cut:]
        return out

    def flush(self) -> str:
        out, self.buf = self._clean(self.buf), ""
        return out

# 서비스 관련 질문인지 (범위 밖 질문 — 날씨 등 — 에는 민원 접수를 권하지 않기 위함)
DOMAIN_RE = re.compile(r"공원|센터|스포츠|수영|강좌|강습|수강|회원|주차|대관|예약|요금|환불|시설|샤워|탈의|사물함|"
                       r"경정|도서관|체육|운동|프로그램|직원|운영|휴관|개방|입장|공연|행사|민원|제안|"
                       r"위치|어디|주소|가는\s*길|오시는|지하철|버스|역에서|날씨|기온|비\s*(와|오|올)|미세먼지|우산")


def _handoff(user_texts: list[str], grounded: bool) -> dict | None:
    """민원 접수 제안: 불편·건의·제안 의도이거나, 서비스 관련인데 자료로 답하지 못한 질문."""
    last = user_texts[-1]
    joined = "\n".join(user_texts[-3:])
    wants = bool(HANDOFF_RE.search(last))
    # 범위 판단은 '마지막 질문'만 본다 — 앞 대화에 주차 얘기가 있었다고 날씨 질문을 민원으로 권하지 않도록
    # 날씨·위치 질문은 답을 못 해도 민원으로 넘길 일이 아님
    if not wants and (grounded or not DOMAIN_RE.search(last) or WEATHER_RE.search(last)
                      or re.search(r"위치|어디|주소|가는\s*길|오시는|지하철|버스|전화|연락처|운영\s*시간|휴관|몇\s*시", last)):
        return None
    board = rule_analysis(joined, "")["predicted_board"] if wants else BOARD_VOC
    title = re.sub(r"\s+", " ", last)[:40]
    return {"reason": "request" if wants else "unanswered", "board": board,
            "title": title, "body": joined,
            "message": ("이 내용은 담당 부서에 정식으로 접수하시면 답변을 받으실 수 있어요."
                        if wants else "자료에서 답을 찾지 못했어요. 담당 부서에 문의로 남기시겠어요?")}


async def chat_stream(messages: list[dict]) -> AsyncIterator[str]:
    msgs = _clean(messages)
    user_texts = [m["content"] for m in msgs if m["role"] == "user"]
    if not user_texts:
        yield _sse("done", {"engine": None, "handoff": None, "error": "질문을 입력해 주세요."})
        return

    # 1) 검색 — 마지막 질문 + 직전 질문 (후속 질문 대응, 추가 LLM 호출 없음)
    query = "\n".join(user_texts[-2:])
    store = get_store()
    hits = []
    try:
        qv = await store.embed_query(expand_query(query))
        th = settings.threshold("rag", qv.backend) * 0.95
        raw = await store.search(qv, "kb", k=6)
        hits = answer_hits(raw, th)
        if not hits:  # 짧은 구어 질문("주차장 몇 시까지?")은 기준에 살짝 못 미침 → 근접한 2건만 '낮은 관련도'로 제공
            weak = answer_hits(raw, th * 0.96, limit=2)
            for h in weak:
                h.metadata["_weak"] = True
            hits = weak
    except Exception:
        log.exception("챗봇 검색 실패")
    sources = [{"title": h.metadata.get("title"), "category": CATEGORY_LABELS.get(h.metadata.get("category", ""), ""),
                "source": h.metadata.get("source")} for h in hits if not h.metadata.get("_weak")]
    live_line = ""
    if LIVE_PARKING_RE.search(user_texts[-1]):  # "지금 주차장 붐벼요?" → 실시간 주차대수
        live = await parking_now()
        if live:
            live_line = (f"- (실시간 주차현황 {live['at']} 기준) 올림픽공원 {live['lots']} 현재 주차대수 {live['count']:,}대. "
                         f"전체 주차면수 정보는 없으므로 만차 여부는 단정하지 말 것.")
            sources.insert(0, {"title": f"실시간 주차대수 {live['count']:,}대 ({live['at']})", "category": "실시간 주차현황",
                               "source": live["source"]})
    if WEATHER_RE.search(user_texts[-1]):  # "올림픽공원 지금 날씨 어때?" → 실시간 날씨
        site = site_in(user_texts[-1]) or "올림픽공원"
        wx = await weather_now(site)
        if wx:
            live_line = (live_line + "\n" if live_line else "") + (
                f"[실시간 날씨] {wx['site']} 일대, {wx['at']} 기준 — 현재 {wx['now']}. 오늘 {wx['today']}. "
                f"내일 {wx['tomorrow']}." + (f" 대기질: {wx['air']}." if wx['air'] else ""))
            sources.insert(0, {"title": f"{wx['site']} 날씨 ({wx['at']})", "category": "실시간 날씨", "source": wx["source"]})
    loc = location_info(user_texts[-1])
    if loc:  # 위치 질문 → 확인된 주소·교통편 (검색으로 걸린 다른 시설의 길 안내는 제외)
        live_line = (live_line + "\n" if live_line else "") + loc[0]
        hits = [h for h in hits if not re.search(r"찾아가는 길|찾아오|대중교통", h.metadata.get("title") or "")
                or (site_in(user_texts[-1]) or "올림픽공원") in (h.text or "")]
        keep = {h.metadata.get("title") for h in hits}
        sources = loc[1] + [x for x in sources if x["title"] in keep]
    info = facility_info(user_texts[-1], site_in(user_texts[-1]))
    lead = None  # 운영 여부처럼 서버가 계산한 결론은 AI 에게 맡기지 않고 첫 문장으로 직접 씀
    if info:  # 운영시간·휴관·전화·등록 일정 → 확인된 이용안내 + 오늘 휴관 여부(서버 계산)
        live_line = (live_line + "\n" if live_line else "") + info[0]
        sources = info[1] + sources
        lead = status_sentence(user_texts[-1], site_in(user_texts[-1]))
        if lead:
            live_line += (f"\n[이미 화면에 쓴 첫 문장] {lead}\n→ 운영 여부는 다시 말하거나 바꾸지 말고, "
                          "이 문장 바로 뒤에 이어질 내용(운영시간·전화 등 질문에 필요한 것)만 쓴다.")
    elif (site := site_in(user_texts[-1])) and site in INFO:  # 다른 질문이라도 연락처는 확인된 번호만 쓰도록
        contact = f"[연락처] {site} 전화 {INFO[site]['phone']} · 안내 {INFO[site]['url']}"
        live_line = (live_line + "\n" if live_line else "") + contact
    try:  # "어제 가방 잃어버렸어요" → 하루 1회 받아 둔 습득물 공고에서 찾기 (질문 때 외부 API 호출 없음)
        lost = await lost_info(user_texts[-1])
    except Exception:
        log.exception("유실물 조회 실패")
        lost = None
    if lost:
        live_line = (live_line + "\n" if live_line else "") + lost[0]
        sources = lost[1] + sources
    rental = rental_info(user_texts[-1])  # 대관 절차·요금·위약금 (누리집에서 확인한 정보)
    if rental:
        live_line = (live_line + "\n" if live_line else "") + rental[0]
        sources = rental[1] + sources
    course_line = None
    try:  # "열려 있는 강좌 알려줘" 같은 목록 질문 → 정형 집계 (벡터 검색은 몇 개만 걸림)
        course_line = await course_overview(user_texts[-1])
    except Exception:
        log.exception("강좌 현황 집계 실패")
    if course_line:  # 집계가 있으면 검색으로 걸린 개별 강좌 몇 개는 빼서 '이것만 운영'으로 오해하지 않게
        hits = [h for h in hits if h.metadata.get("doc_type") != "course"]
        keep = {h.metadata.get("title") for h in hits}
        sources = [x for x in sources if x["title"] in keep or x.get("category") in ("실시간 주차현황", "실시간 날씨", "위치 안내", "이용 안내", "대관 안내", "유실물 정보")]
        sources.insert(0, {"title": "센터별 강좌 현황 집계", "category": "스포츠센터 강좌", "source": "공공데이터포털 강좌정보"})
    yield _sse("meta", {"sources": sources})

    # 2) 답변 생성 (스트리밍)
    ctx = "\n\n".join([live_line] * bool(live_line) + [course_line] * bool(course_line) + [f"- ({h.metadata.get('source')}){' (관련도 낮음 — 질문과 직접 관련 있을 때만 사용)' if h.metadata.get('_weak') else ''} {h.text}" for h in hits]) \
        or "(관련 자료 없음)"
    in_domain = bool(DOMAIN_RE.search(user_texts[-1]))
    system = CHAT_INTRO + ("" if in_domain else SCOPE_RULE) + CHAT_RULES
    convo = [{"role": "system", "content": system}] + msgs[:-1] + [
        {"role": "user", "content": f"{today_line()}\n\n[참고 자료]\n{ctx}\n\n[질문]\n{user_texts[-1]}"}]
    engine, answered = None, ""
    for provider in settings.llm_provider_order:
        try:
            if provider == "groq" and groq.enabled:
                stream = groq.stream_text(convo, reasoning=settings.groq_reasoning_light)
            elif provider == "gemini" and gemini.enabled:
                stream = gemini.stream_text(convo, model=model_of(LIGHT), thinking=settings.thinking_light)
            else:
                continue
            guard = PhoneGuard(phone_whitelist(ctx))
            if lead and not answered:
                answered = lead + "\n"
                yield _sse("delta", {"text": answered})
            head, head_done = "", not lead  # 서버가 쓴 첫 문장을 AI 가 첫 줄에서 반복하면 버림
            async for piece in stream:
                if not head_done:
                    head += piece
                    if "\n" not in head and len(head) < 160:
                        continue
                    first, _, rest = head.partition("\n")
                    head_done = True
                    piece = rest if REPEAT_RE.search(first) else head
                out = guard.feed(piece)
                if out:
                    answered += out
                    yield _sse("delta", {"text": out})
            out = guard.flush()
            if out:
                answered += out
                yield _sse("delta", {"text": out})
            if guard.removed:
                log.warning("근거 없는 전화번호 %d개 제거", len(guard.removed))
            if not answered.strip():  # 오류 없이 빈 응답 → 다음 공급자
                continue
            engine = provider
            break
        except Exception as e:
            log.warning("챗봇 %s 실패 → 다음 공급자: %s", provider, e)
            if answered:  # 중간에 끊긴 경우: 이어 붙이지 않고 여기서 마무리
                engine = provider
                break

    # 3) 둘 다 실패(또는 키 없음) → 근거 원문
    if engine is None:
        engine = "extractive"
        text = (hits[0].metadata.get("answer") or hits[0].text) if hits else \
            "죄송합니다. 지금은 답변을 만들 수 없어요. 정확한 내용은 담당 부서 확인이 필요합니다."
        yield _sse("delta", {"text": text})

    # 근거 자료가 붙었어도 답변이 '확인 필요'로 끝났으면 못 답한 것으로 본다 (지표·FAQ 후보·민원 연결)
    grounded = bool(hits or live_line or course_line) and not _unanswered(answered)
    # 선순환: 서비스 관련인데 못 답한 질문만 세고 FAQ 후보로 저장 (답한 질문 수는 세지 않음)
    from .loop import bump, save_miss  # 답한 질문은 세지 않음 (이용자 수만큼 늘어날 뿐 의미 없음)
    last = user_texts[-1]
    if not grounded and DOMAIN_RE.search(last) and not WEATHER_RE.search(last):
        await bump("chat_unanswered")
        await save_miss(last)
    yield _sse("done", {"engine": engine, "grounded": grounded, "handoff": _handoff(user_texts, grounded=grounded)})
