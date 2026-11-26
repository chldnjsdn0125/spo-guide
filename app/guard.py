"""남용 방지(요청 횟수 제한) + 관리자 인증.

요청 횟수 제한
- 서버리스(Vercel)는 요청마다 다른 인스턴스가 처리할 수 있어 메모리로 세면 공유되지 않는다 → DB(rate_limits)에서 센다
- 사용자 구분은 IP 해시 (원본 IP 는 저장하지 않음). Vercel 은 x-real-ip / x-forwarded-for 에 실제 IP 를 넣는다
- DB 오류 시: 글 등록·조회 등은 통과(fail-open), AI 를 부르는 챗봇·분석은 차단(fail-closed — 외부 AI 할당량 보호)
- 비밀글 비밀번호: IP 제한과 별개로 글마다 실패 횟수를 세어 잠금 (IP 를 바꿔 가며 대입하는 공격 대비)

관리자 인증
- ADMIN_PASSWORD 환경변수 하나로 로그인 → 서명된 토큰(8시간) 발급, 이후 X-Admin-Token 헤더로 확인
- ADMIN_PASSWORD 가 없으면 관리자 기능 전체 비활성
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import time

from fastapi import HTTPException, Request

from .config import settings
from .rag import get_store

log = logging.getLogger("spo.guard")

# 구분: (허용 횟수, 창 길이 초)
LIMITS = {
    "analyze": (40, 60),
    "chat": (20, 60),
    "submit": (5, 600),
    "empathize": (30, 600),
    "verify": (10, 600),
    "feedback": (30, 600),
    "admin_login": (5, 600),
}
FAIL_CLOSED = {"chat", "analyze"}  # 외부 AI 를 호출하는 구분
PW_FAIL_LIMIT, PW_LOCK_SEC = 10, 3600   # 글 하나당 비밀번호 10회 실패 → 1시간 잠금
MESSAGES = {
    "chat": "질문이 너무 많아요. 1분 정도 뒤에 다시 물어봐 주세요.",
    "submit": "짧은 시간에 너무 많은 글이 등록되었어요. 10분 뒤에 다시 시도해 주세요.",
    "verify": "비밀번호 확인을 너무 많이 시도했어요. 10분 뒤에 다시 시도해 주세요.",
    "admin_login": "로그인을 너무 많이 시도했어요. 10분 뒤에 다시 시도해 주세요.",
}


def client_id(request: Request) -> str:
    """요청자 식별용 IP 해시 (원본 IP 는 저장·로그하지 않음)."""
    ip = (request.headers.get("x-real-ip")
          or (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
          or (request.client.host if request.client else "unknown"))
    salt = settings.admin_password or "spo-guide"
    return hashlib.sha256(f"{salt}|{ip}".encode()).hexdigest()[:24]


async def rate_limit(request: Request, bucket: str) -> None:
    if not settings.rate_limit:
        return
    limit, window = LIMITS[bucket]
    try:
        n = await get_store().rate_hit(f"{bucket}:{client_id(request)}", window)
    except Exception as e:
        if bucket in FAIL_CLOSED:
            log.warning("요청 횟수 확인 실패(차단): %s", e)
            raise HTTPException(503, "잠시 후 다시 시도해 주세요.")
        log.warning("요청 횟수 확인 실패(통과): %s", e)
        return
    if n > limit:
        raise HTTPException(429, MESSAGES.get(bucket, "요청이 너무 많아요. 잠시 후 다시 시도해 주세요."))


async def pw_locked(post_id: str) -> bool:
    try:
        return await get_store().rate_count(f"pwfail:{post_id}", PW_LOCK_SEC) >= PW_FAIL_LIMIT
    except Exception as e:
        log.warning("비밀번호 잠금 확인 실패: %s", e)
        return False


async def pw_failed(post_id: str) -> None:
    try:
        await get_store().rate_hit(f"pwfail:{post_id}", PW_LOCK_SEC)
    except Exception as e:
        log.warning("비밀번호 실패 기록 실패: %s", e)


# ─────────────────────────── 관리자 ───────────────────────────
TOKEN_TTL = 8 * 3600


def _key() -> bytes:
    return hashlib.sha256(f"spo-admin:{settings.admin_password}".encode()).digest()


def issue_token() -> tuple[str, int]:
    exp = int(time.time()) + TOKEN_TTL
    sig = hmac.new(_key(), str(exp).encode(), hashlib.sha256).hexdigest()
    return f"{exp}.{sig}", exp


def check_password(password: str) -> bool:
    return bool(settings.admin_password) and hmac.compare_digest(
        hashlib.sha256(password.encode()).digest(), hashlib.sha256(settings.admin_password.encode()).digest())


def is_admin(request: Request) -> bool:
    if not settings.admin_password:
        return False
    token = request.headers.get("x-admin-token", "")
    try:
        exp_s, sig = token.split(".", 1)
        return int(exp_s) > time.time() and hmac.compare_digest(
            sig, hmac.new(_key(), exp_s.encode(), hashlib.sha256).hexdigest())
    except ValueError:
        return False


def require_admin(request: Request) -> None:
    if not settings.admin_password:
        raise HTTPException(403, "관리자 기능이 설정되지 않았습니다 (ADMIN_PASSWORD 필요).")
    if not is_admin(request):
        raise HTTPException(401, "관리자 로그인이 필요합니다.")
