"""분류 체계 규칙 + AI 담당 배정.

- 고객의 소리 분류(질문/개선/건의) · 분야(시설환경/제도운영/인적서비스)
- 정책제안 분야 태그 (시설운영·대관예약·올림픽공원·미사경정공원·스포츠센터·지샘터도서관·기타)
- 게시판 + 사업장 + 분야 → 담당 부서 추천

LLM 이 있으면 에이전트가 LLM 결과를 우선 쓰고, 없거나 값이 이상하면 여기 규칙으로 보정한다.

⚠ 실제 부서명은 누리집 답변에서 확인된 '공원시설팀'(올림픽공원 시설환경)뿐이다.
  나머지는 실제 조직명처럼 보이지 않도록 '○○ 담당 부서'로만 표기한다 (확인되지 않은 팀명을 지어내지 않음).
  운영 시 기관의 실제 업무분장표로 교체한다.
"""
from __future__ import annotations

import re

from .config import (BOARD_POLICY, BOARD_PROGRAM, BOARD_VOC, POLICY_FIELDS, PROGRAM_FACILITIES,
                     VOC_FIELDS, VOC_TYPES)

QUESTION_RE = re.compile(r"\?|문의|있나요|있을까요|가능한가요|가능할까요|궁금|할 수 있|되나요|인가요|어떻게|언제|얼마")
CENTERS = ["올림픽공원스포츠센터", "올림픽수영장", "일산올림픽스포츠센터", "분당올림픽스포츠센터"]


# ─────────────────────────── 고객의 소리 분류·분야 ───────────────────────────
def rule_voc_type(text: str) -> str:
    if re.search(r"개선|바꿔|변경|고쳐|보완|개편", text):
        return "개선"
    if QUESTION_RE.search(text):
        return "질문"
    return "건의"


def rule_voc_field(text: str) -> str:
    if re.search(r"직원|강사|응대|불친절|친절|태도|안내데스크|상담원|관리자분", text):
        return "인적서비스"
    if re.search(r"요금|환불|예약|접수|규정|제도|운영시간|할인|정산|정기권|휴회|연기|추첨|회원|수강료|감면|방침", text):
        return "제도운영"
    return "시설환경"


def rule_policy_field(text: str, site: str | None) -> str:
    if re.search(r"대관|예약", text):
        return "대관예약"
    if site == "미사경정공원" or "경정" in text:
        return "미사경정공원"
    if site == "지샘터도서관" or "도서관" in text:
        return "지샘터도서관"
    if site in CENTERS or re.search(r"스포츠센터|강좌|수강|회원증|회원", text):
        return "스포츠센터"
    if site == "올림픽공원" or "공원" in text:
        return "올림픽공원"
    if re.search(r"시설|운영시간|화장실|탈의실|주차", text):
        return "시설운영"
    return "기타"


def valid_or(value: str | None, allowed: list[str], fallback: str) -> str:
    return value if value in allowed else fallback


# ─────────────────────────── 담당 부서 배정 ───────────────────────────
def assign_department(board: str, site: str | None, voc_field: str | None, text: str) -> dict:
    """→ {"name", "basis", "verified"}  verified=True 는 실제 누리집 답변에서 확인된 부서."""
    site = site if site and site != "미상" else None

    if board == BOARD_POLICY:
        return {"name": "국민제안 담당 부서", "basis": "정책제안은 토론·숙성 단계를 거쳐 내부 논의", "verified": False}

    if board == BOARD_PROGRAM:
        fac = site if site in PROGRAM_FACILITIES else None
        return {"name": f"{fac} 프로그램 담당 부서" if fac else "스포츠센터 프로그램 담당 부서",
                "basis": f"시설 탭 '{fac}' 소관" if fac else "시설 미지정 → 스포츠센터 공통", "verified": False}

    # 고객의 소리
    if re.search(r"주차|정산|만차|출차|주차비", text):
        return {"name": "올림픽공원 주차 담당 부서", "basis": "주차·정산 관련", "verified": False}
    if "대관" in text:
        return {"name": "대관 담당 부서", "basis": "대관 관련", "verified": False}
    if site == "올림픽공원":
        if voc_field == "시설환경":
            return {"name": "공원시설팀", "basis": "올림픽공원 시설환경 (실제 답변 부서 확인)", "verified": True}
        return {"name": "올림픽공원 운영 담당 부서", "basis": f"올림픽공원 {voc_field or ''}".strip(), "verified": False}
    if site in CENTERS:
        if voc_field == "인적서비스":
            return {"name": f"{site} 고객응대 담당 부서", "basis": "센터 인적서비스", "verified": False}
        return {"name": f"{site} 운영 담당 부서", "basis": f"센터 {voc_field or ''}".strip(), "verified": False}
    if site in ("미사경정공원", "지샘터도서관"):
        return {"name": f"{site} 운영 담당 부서", "basis": f"{site} 소관", "verified": False}
    return {"name": "고객의 소리 접수 담당 부서", "basis": "사업장 미상 → 접수 후 배분", "verified": False}


__all__ = ["VOC_TYPES", "VOC_FIELDS", "POLICY_FIELDS", "CENTERS", "QUESTION_RE", "rule_voc_type",
           "rule_voc_field", "rule_policy_field", "valid_or", "assign_department", "BOARD_VOC"]
