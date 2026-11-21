"""남용 방지(요청 횟수 제한) + 관리자 인증.

요청 횟수 제한
- 서버리스(Vercel)는 요청마다 다른 인스턴스가 처리할 수 있어 메모리로 세면 공유되지 않는다 → DB(rate_limits)에서 센다
- 사용자 구분은 IP 해시 (원본 IP 는 저장하지 않음). Vercel 은 x-real-ip / x-forwarded-for 에 실제 IP 를 넣는다
- DB 오류 시에는 서비스를 막지 않고 통과 (fail-open)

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
    "admin_login": (5, 600),
}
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
    except Exception as e:  # 횟수 확인 실패로 서비스를 막지 않음
        log.warning("요청 횟수 확인 실패(통과): %s", e)
        return
    if n > limit:
        raise HTTPException(429, MESSAGES.get(bucket, "요청이 너무 많아요. 잠시 후 다시 시도해 주세요."))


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


def require_admin(request: Request) -> None:
    if not settings.admin_password:
        raise HTTPException(403, "관리자 기능이 설정되지 않았습니다 (ADMIN_PASSWORD 필요).")
    token = request.headers.get("x-admin-token", "")
    try:
        exp_s, sig = token.split(".", 1)
        ok = int(exp_s) > time.time() and hmac.compare_digest(
            sig, hmac.new(_key(), exp_s.encode(), hashlib.sha256).hexdigest())
    except ValueError:
        ok = False
    if not ok:
        raise HTTPException(401, "관리자 로그인이 필요합니다.")
