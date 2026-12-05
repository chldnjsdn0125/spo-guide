"""환경설정 + 도메인 상수(게시판·사업장·카테고리). 모든 모듈이 여기만 참조한다."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"        # 공공데이터포털에서 받은 실제 CSV/JSON 투입 위치
SAMPLE_DIR = DATA_DIR / "sample"  # seed_data.py 가 생성하는 샘플
LAW_DIR = DATA_DIR / "laws"       # 법령·규정·분류기준 (TXT/MD)

KST = ZoneInfo("Asia/Seoul")


def now_kst() -> datetime:
    return datetime.now(KST)


def today_kst() -> date:
    return now_kst().date()


# ─────────────────────────── 도메인 상수 ───────────────────────────
BOARD_POLICY = "정책제안"
BOARD_PROGRAM = "프로그램운영제안"
BOARD_VOC = "고객의 소리"

# 실제 누리집(ksponco.or.kr, 2026-11 조사) 게시판 운영 방식 반영
BOARDS: dict[str, dict] = {
    BOARD_POLICY: {
        "code": "policy",
        "desc": "기관의 제도·규정·경영 개선, 여러 사업장/국민 전체에 영향을 주는 신규 사업 아이디어",
        "examples": ["회원증 모바일화 도입", "이용료 감면 대상 확대", "예약 제도 개편"],
        "rule": "등록 후 한 달 안에 추천 30명을 모으면 기관 내부 검토 대상이 됨",
        "stages": ["토론중", "토론종료", "숙성중", "숙성종료", "정책반영"],
        "default_status": "토론중",
        "public": True,   # 전부 공개 · 추천/비추천 · 댓글 토론
    },
    BOARD_PROGRAM: {
        "code": "program",
        "desc": "스포츠센터(올림픽수영장·올림픽공원·일산·분당) 신규 강좌 개설, 커리큘럼·시간표·반 편성 개선 건의",
        "examples": ["피클볼 강좌 개설 요청", "저녁 요가 반 증설", "초급 수영 커리큘럼 개선"],
        "rule": "센터 검토 후 채택된 제안은 이용자 선호도 조사를 거쳐 개설 여부 결정",
        "stages": ["논의중", "논의완료", "선호도조사", "최종결과"],
        "default_status": "논의중",
        "public": True,
    },
    BOARD_VOC: {
        "code": "voc",
        "desc": "시설물 이용 불편, 주차·대관·예약·환불 문의, 직원 응대 등 개별 이용 질문·개선·건의",
        "examples": ["주차장 혼잡", "샤워실 온수 고장", "대관 예약 문의"],
        "rule": "담당 부서가 확인해 이메일 또는 휴대폰 중 고른 방법으로 회신",
        "stages": ["처리중", "답변완료"],
        "default_status": "처리중",
        "public": False,  # 대부분 비밀글 · 공개 목록에는 제목/분류/상태만
    },
}
BOARD_NAMES = list(BOARDS)
BOARD_BY_CODE = {b["code"]: n for n, b in BOARDS.items()}

# 고객의 소리 분류 체계 (실제 게시판 목록 컬럼과 동일)
VOC_TYPES = ["질문", "개선", "건의"]
VOC_FIELDS = ["시설환경", "제도운영", "인적서비스"]
# 정책제안 분야 태그 (실제 게시판과 동일)
POLICY_FIELDS = ["시설운영", "대관예약", "올림픽공원", "미사경정공원", "스포츠센터", "지샘터도서관", "기타"]
# 프로그램운영제안 시설 탭 (실제 게시판과 동일)
PROGRAM_FACILITIES = ["올림픽수영장", "올림픽공원스포츠센터", "일산올림픽스포츠센터", "분당올림픽스포츠센터"]

SITES: dict[str, list[str]] = {
    # 사업장명: 본문 매칭 키워드 (구체적인 사업장을 먼저 매칭하도록 _detect_site 에서 순서 지정)
    "올림픽공원": ["올림픽공원", "공원", "평화의문", "몽촌토성", "88잔디마당", "kspo dome", "체조경기장",
                "핸드볼경기장", "남1문", "북2문", "테니스장"],
    "올림픽공원스포츠센터": ["올림픽공원스포츠센터", "올림픽스포츠센터", "올림픽센터", "방이동"],
    "올림픽수영장": ["올림픽수영장", "올림픽 수영장", "자유수영"],
    "일산올림픽스포츠센터": ["일산", "고양"],
    "분당올림픽스포츠센터": ["분당", "성남", "야탑"],
    "미사경정공원": ["미사", "경정", "조정호"],
    "지샘터도서관": ["지샘터", "도서관"],
    "본사(경영기획)": ["본사", "제도", "규정", "경영", "전 사업장", "모든 센터"],
}
SITE_NAMES = list(SITES)

CATEGORY_FAQ = "faq"
CATEGORY_PROGRAM_FACILITY = "program_facility"
CATEGORY_LAW = "law_rule"
CATEGORIES = (CATEGORY_FAQ, CATEGORY_PROGRAM_FACILITY, CATEGORY_LAW)

CATEGORY_LABELS = {
    CATEGORY_FAQ: "자주 묻는 질문",
    CATEGORY_PROGRAM_FACILITY: "강좌·시설 정보",
    CATEGORY_LAW: "법령·규정",
}


# ─────────────────────────── 런타임 설정 ───────────────────────────
def _s(name: str, default: str = "") -> str:
    """환경변수 문자열. 비어 있으면(KEY= ) 기본값 사용."""
    return (os.getenv(name) or "").strip() or default


def _f(name: str, default: float) -> float:
    try:
        return float(_s(name) or default)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str = _s("GEMINI_API_KEY") or _s("GOOGLE_API_KEY")
    # 모델 분기: 가벼운 모델(분류·추출·순화) / 고성능 모델(초안 작성·복합 근거 답변·애매한 분류 재판단)
    # 2026-11 실측: gemini-2.5-* 는 신규 키에서 404, 3.5-flash-lite ≈1~2초, 3.6-flash ≈3초 (3.7/3.8 은 지연·503 잦음)
    llm_light: str = _s("GEMINI_LLM_LIGHT", "gemini-3.5-flash-lite")
    llm_heavy: str = _s("GEMINI_LLM_HEAVY") or _s("GEMINI_LLM_MODEL", "gemini-3.6-flash")
    # 사고(thinking) 수준: Gemini 3 계열은 thinking_level(minimal|low|medium|high), 2.5 계열은 토큰 예산
    thinking_light: str = _s("GEMINI_THINKING_LIGHT", "low")
    thinking_heavy: str = _s("GEMINI_THINKING_HEAVY", "low")
    escalate_conf: float = _f("ESCALATE_CONFIDENCE", 0.65)         # 이보다 낮은 분류 확신도 → 고성능 재판단
    embed_model: str = _s("GEMINI_EMBED_MODEL", "gemini-embedding-001")
    embed_dim: int = int(_f("GEMINI_EMBED_DIM", 768))
    llm_timeout: float = _f("LLM_TIMEOUT_SEC", 15)
    # Groq (OpenAI 호환 API) — 2026-11 실측: gpt-oss-120b 가 1초 안팎, 정확도 Gemini 수준. 무료 한도 분당 8천 토큰
    groq_api_key: str = _s("GROQ_API_KEY")
    groq_model: str = _s("GROQ_MODEL", "openai/gpt-oss-120b")
    groq_reasoning_light: str = _s("GROQ_REASONING_LIGHT", "low")     # gpt-oss: low|medium|high
    groq_reasoning_heavy: str = _s("GROQ_REASONING_HEAVY", "medium")
    # 문장 생성 공급자 순서. 비우면 Groq 키가 있을 때 groq,gemini / 없으면 gemini
    llm_provider_order_raw: str = _s("LLM_PROVIDER_ORDER")

    @property
    def llm_provider_order(self) -> list[str]:
        raw = self.llm_provider_order_raw or ("groq,gemini" if self.groq_api_key else "gemini")
        order = [p.strip().lower() for p in raw.split(",") if p.strip().lower() in ("groq", "gemini")]
        return order or ["gemini"]
    embed_backend: str = _s("EMBED_BACKEND", "auto").lower()
    # Neon PostgreSQL (pgvector). Vercel-Neon 연동 시 DATABASE_URL 또는 POSTGRES_URL 이 자동 주입됨.
    # 비어 있으면 메모리 저장소(로컬 개발·테스트용, 재시작 시 초기화)를 사용.
    database_url: str = _s("DATABASE_URL") or _s("POSTGRES_URL")
    db_pool_max: int = int(_f("DB_POOL_MAX", 5))
    db_insert_batch: int = int(_f("DB_INSERT_BATCH", 100))  # 한 INSERT 문에 넣는 행 수 (벡터 1행 ≈ 7KB)
    # 실시간 주차현황 API (기관 홈페이지에 공개된 키: https://www.ksponco.or.kr/pubData/64)
    parking_api_key: str = _s("PARKING_API_KEY", "PARKING21803504")
    # 유실물(문화공공데이터광장 KSClost) — 하루 1회 Cron 으로 받아 DB 에 저장
    lost_api_key: str = _s("LOST_API_KEY")
    cron_secret: str = _s("CRON_SECRET")  # Vercel Cron 이 Authorization: Bearer 로 보내는 값
    live_parking: bool = _s("LIVE_PARKING", "on").lower() not in ("off", "0", "false")
    live_weather: bool = _s("LIVE_WEATHER", "on").lower() not in ("off", "0", "false")
    # 관리자 로그인 비밀번호 (비우면 관리자 기능 비활성) · 요청 횟수 제한
    admin_password: str = _s("ADMIN_PASSWORD")
    # 경진대회 심사 기간에만: 관리자 로그인 화면에 비밀번호를 연하게 표시 (값은 환경변수에서 읽어 코드·GitHub 에 남지 않음)
    show_admin_hint: bool = _s("SHOW_ADMIN_HINT", "on").lower() not in ("off", "0", "false")
    rate_limit: bool = _s("RATE_LIMIT", "on").lower() not in ("off", "0", "false")
    top_k: int = 8
    misroute_min_conf: float = _f("MISROUTE_MIN_CONFIDENCE", 0.6)
    # (gemini, local) 백엔드별 코사인 유사도 임계치
    # Gemini 값은 실측 기반 (gemini-embedding-001/768): 관련 0.76~0.85, 무관 0.60~0.67
    thresholds: dict = field(default_factory=lambda: {
        "rag": (_f("RAG_THRESHOLD", 0.74), _f("RAG_THRESHOLD_LOCAL", 0.22)),
        "dup": (_f("DUP_THRESHOLD", 0.80), _f("DUP_THRESHOLD_LOCAL", 0.35)),
        "course": (_f("COURSE_THRESHOLD", 0.75), _f("COURSE_THRESHOLD_LOCAL", 0.25)),
        # 확신도 kNN: 이 유사도 미만의 과거 민원은 '무관한 이웃'으로 보고 투표 제외
        "knn": (_f("KNN_THRESHOLD", 0.70), _f("KNN_THRESHOLD_LOCAL", 0.25)),
    })

    def threshold(self, kind: str, backend: str) -> float:
        gemini_t, local_t = self.thresholds[kind]
        return local_t if backend.startswith("local") else gemini_t


settings = Settings()

logging.basicConfig(
    level=_s("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
)


WEEKDAYS_KO = "월화수목금토일"
TIME_RULE = ("- '지금·오늘·이번 주·요즘'처럼 시점을 묻는 질문은 [오늘] 날짜와 자료의 시기(개화 시기·운영 기간·요일 등)를 비교해 답한다. "
             "자료의 시기가 오늘과 맞지 않으면 '지금은 그 시기가 아니다'라고 분명히 말하고, 다음 시기를 알려 준다. "
             "오늘 해당하는 자료가 없으면 지어내지 않는다. "
             "단, '현재 열려 있는/개설된/운영 중인 강좌'는 지금 이 시각 수업 중인 반이 아니라 현재 시간표에 개설된 강좌를 뜻한다. [강좌 현황]이 있으면 그 집계를 그대로 요약해 답한다.")


def today_line() -> str:
    d = now_kst()
    return f"[오늘] {d:%Y-%m-%d}({WEEKDAYS_KO[d.weekday()]}) {d:%H:%M} (한국 시간)"
