"""공통 안전장치: 개인정보 마스킹(정규식) + 격앙 표현 감지/규칙 기반 순화.

마스킹은 LLM 호출 '이전'에 수행 → 원문 개인정보가 외부 API 로 전송되지 않는다.
반환값에는 원문을 남기지 않고 마스킹 결과만 담는다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_PLATE_CHARS = "가나다라마거너더러머버서어저고노도로모보소오조구누두루무부수우주하허호배바사아자"
_REGIONS = "(?:서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충북|충남|전북|전남|경북|경남|제주)"

# (유형, 패턴, 마스킹 함수) — 순서가 중요: 긴/구체적인 패턴 먼저
_PATTERNS: list[tuple[str, re.Pattern, callable]] = [
    ("주민등록번호",
     re.compile(r"(?<!\d)(\d{6})\s?-\s?([1-4])\d{6}(?!\d)"),
     lambda m: f"{m.group(1)}-{m.group(2)}******"),
    ("카드번호",
     re.compile(r"(?<!\d)(\d{4})[- ]?\d{4}[- ]?\d{4}[- ]?(\d{4})(?!\d)"),
     lambda m: f"{m.group(1)}-****-****-{m.group(2)}"),
    ("휴대전화",
     re.compile(r"(?<!\d)(01[016789])[-. ]?\d{3,4}[-. ]?(\d{4})(?!\d)"),
     lambda m: f"{m.group(1)}-****-{m.group(2)}"),
    ("전화번호",
     re.compile(r"(?<!\d)(0(?:2|[3-6][1-5]|70))[-. )]\s?\d{3,4}[-. ]?(\d{4})(?!\d)"),
     lambda m: f"{m.group(1)}-****-{m.group(2)}"),
    ("계좌번호",
     re.compile(r"(?:계좌|입금|송금|환불)[^\d\n]{0,12}(\d[\d-]{8,18}\d)"),
     None),  # 아래 _mask_account 에서 처리
    ("계좌번호",
     re.compile(r"(?<!\d)(\d{3,6})-(\d{2,6})-(\d{2,7})(?:-(\d{1,3}))?(?!\d)"),
     None),
    ("차량번호",
     re.compile(rf"(?<!\d)((?:{_REGIONS}\s?)?\d{{2,3}}\s?[{_PLATE_CHARS}])\s?\d{{4}}(?!\d)"),
     lambda m: f"{m.group(1).replace(' ', '')} ****"),
    ("이메일",
     re.compile(r"([A-Za-z0-9._%+-])[A-Za-z0-9._%+-]*@([A-Za-z0-9.-]+\.[A-Za-z]{2,})"),
     lambda m: f"{m.group(1)}***@{m.group(2)}"),
]

_DATE_LIKE = re.compile(r"^(19|20)\d{2}-\d{1,2}-\d{1,2}$")


def _mask_digits(s: str) -> str:
    """앞 3자리·뒤 2자리만 남기고 숫자를 * 처리 (하이픈 유지)."""
    digits = [i for i, ch in enumerate(s) if ch.isdigit()]
    keep = set(digits[:3] + digits[-2:])
    return "".join(ch if (not ch.isdigit() or i in keep) else "*" for i, ch in enumerate(s))


@dataclass
class MaskResult:
    text: str
    found: list[dict] = field(default_factory=list)  # [{"type": "휴대전화", "masked": "010-****-1234"}]


def mask_pii(text: str) -> MaskResult:
    if not text:
        return MaskResult(text or "")
    found: list[dict] = []
    for kind, pat, fn in _PATTERNS:
        def _repl(m: re.Match, kind=kind, fn=fn) -> str:
            raw = m.group(0)
            if "*" in raw:
                return raw  # 이미 마스킹됨
            if kind == "계좌번호":
                num = m.group(1) if m.re.groups == 1 else raw
                n_digits = sum(ch.isdigit() for ch in num)
                if _DATE_LIKE.match(num) or not 10 <= n_digits <= 16:
                    return raw
                masked_num = _mask_digits(num)
                found.append({"type": kind, "masked": masked_num})
                return raw.replace(num, masked_num)
            masked = fn(m)
            found.append({"type": kind, "masked": masked})
            return masked
        text = pat.sub(_repl, text)
    return MaskResult(text, found)


def mask_terms(text: str, terms: list[str], kind: str = "개인식별정보") -> MaskResult:
    """LLM 이 추가로 찾아낸 이름·상세주소 등 비정형 개인정보를 마스킹."""
    found = []
    for t in sorted({t.strip() for t in terms if t and len(t.strip()) >= 2}, key=len, reverse=True):
        if t in text:
            masked = t[0] + "*" * (len(t) - 1)
            text = text.replace(t, masked)
            found.append({"type": kind, "masked": masked})
    return MaskResult(text, found)


# ─────────────────────────── 문체 ───────────────────────────
_AGGRESSIVE = [
    r"씨\s*[발빨팔]", r"시\s*발", r"ㅅㅂ", r"ㅆㅂ", r"개\s*같", r"개판", r"병\s*신", r"ㅂㅅ", r"미친", r"또라이",
    r"꺼져", r"닥쳐", r"짜증\s*나", r"어이\s*없", r"한심", r"무능", r"쓰레기", r"엿\s*먹", r"뭐\s*하는\s*(?:곳|데|짓)",
    r"책임\s*져", r"세금\s*도둑", r"제정신", r"장난\s*하", r"똑바로\s*해",
]
_AGGRESSIVE_RE = re.compile("|".join(_AGGRESSIVE))
_NOISE_RE = re.compile(r"[ㅋㅎㅠㅜ]{2,}|ㅡㅡ+|;;+")


def detect_aggressive(text: str) -> list[str]:
    hits = [m.group(0) for m in _AGGRESSIVE_RE.finditer(text or "")]
    if re.search(r"[!?]{3,}", text or ""):
        hits.append("과도한 문장부호")
    return hits


def rule_based_soften(text: str, closing: bool = True) -> str:
    """LLM 폴백용 최소 순화.
    격앙 표현이 든 문장 중 사실(숫자·시간·장소)이 없는 문장은 통째로 제거하고,
    사실이 담긴 문장은 해당 표현만 지운다 → 단어 단위 삭제로 문장이 깨지는 것을 방지."""
    t = _NOISE_RE.sub("", text or "")
    sentences = re.split(r"(?<=[.!?。])\s+|\n+", t)
    kept = []
    for s in sentences:
        if not s.strip():
            continue
        if _AGGRESSIVE_RE.search(s):
            if not re.search(r"\d|[가-힣]+(?:문|장|실|관|센터|공원)", s):
                continue  # 감정 표현뿐인 문장
            s = re.sub(r"\s*(?:진짜|정말|너무)?\s*(?:" + "|".join(_AGGRESSIVE) + r")[가-힣]*", "", s)
        kept.append(s.strip())
    t = " ".join(kept)
    t = re.sub(r"!+", ".", t)
    t = re.sub(r"\?{2,}", "?", t)
    t = re.sub(r"\.{2,}", ".", t)
    t = re.sub(r"[ \t]{2,}", " ", t).strip()
    if closing and t and not re.search(r"(부탁드립니다|바랍니다)[.!]?$", t):
        t = t.rstrip(".") + ". 확인 및 개선 부탁드립니다."
    return t
