"""FastAPI 서버: 시연용 UI + 코파일럿 / 등록 / 게시판 조회 / 비밀글 확인 / 공감 / 인사이트 API.

    uvicorn app.main:app --reload --port 7860

공개 범위 (실제 누리집 운영 방식 반영)
- 정책제안·프로그램운영제안: 목록·본문 공개
- 고객의 소리: 목록에는 제목·분류·분야·상태만. 비밀글은 제목도 가림. 본문은 비밀글이 아닐 때만 공개
- 비밀글 조회: 목록에서 글을 누르고 비밀번호 입력 (실제 본인인증을 흉내 내지 않음 — 시연에서 실제 개인정보를 받지 않기 위함)
"""
from __future__ import annotations

import asyncio
import hashlib
import os
import hmac
import json
import logging
import secrets
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import date

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agent import AUTO, run_copilot
from .config import (BASE_DIR, BOARD_BY_CODE, BOARD_NAMES, BOARD_POLICY, BOARD_PROGRAM, BOARD_VOC, BOARDS,
                     POLICY_FIELDS, PROGRAM_FACILITIES, SITE_NAMES, VOC_FIELDS, VOC_TYPES, settings, today_kst)
from .guard import check_password, client_id, is_admin, issue_token, pw_failed, pw_locked, rate_limit, require_admin
from .insights import build_report
from .llm import LOCAL_BACKEND, gemini
from .rag import Doc, Hit, get_store, where
from .safety import mask_pii
from .taxonomy import assign_department, rule_policy_field, rule_voc_field, rule_voc_type, valid_or

log = logging.getLogger("spo.main")
PUBLIC = BASE_DIR / "public"  # Vercel 은 public/ 을 CDN 으로 제공 (로컬에서는 아래 "/" 라우트가 제공)


# ─────────────────────────── 기동 시 데이터 준비 ───────────────────────────
async def _ensure_data() -> None:
    """- Neon(PgStore): 스키마만 확인. 데이터 적재는 로컬에서 `python seed_data.py` / `python ingest.py` 로 한다
      (서버리스 함수에서 적재하면 콜드 스타트마다 느려지고 동시 실행 시 중복 적재 위험).
    - 메모리 저장소(DATABASE_URL 없음, 로컬 개발): 기동 시 샘플을 생성·적재."""
    store = get_store()
    if store.name == "postgres":
        await store.db.ensure_schema()
        if await store.count("kb", LOCAL_BACKEND) == 0:
            log.warning("Neon 지식베이스가 비어 있습니다 → 로컬에서 `python seed_data.py` 로 적재하세요")
        return
    if os.getenv("VERCEL"):
        log.error("Vercel 에서 DATABASE_URL 이 없습니다 → Neon 연동(Storage) 또는 환경변수를 설정하세요")
        return
    if await store.count("kb", LOCAL_BACKEND) == 0:
        import ingest
        import seed_data
        log.info("메모리 저장소에 샘플 데이터를 생성·적재합니다")
        await asyncio.to_thread(seed_data.generate)
        await ingest.run(source="all", backend="local")


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        await _ensure_data()
    except Exception:
        log.exception("데이터 준비 실패 — 서버는 계속 기동합니다")
    yield


PROD = bool(os.getenv("VERCEL"))
# 운영에서는 API 문서(/docs, /openapi.json)를 끈다 — 관리자 API 구조 노출 방지
app = FastAPI(title="Spo-Guide API", version="0.4.0", lifespan=lifespan,
              docs_url=None if PROD else "/docs", redoc_url=None, openapi_url=None if PROD else "/openapi.json")

# 보안 헤더 (Vercel 에서는 vercel.json 이 붙임 — 로컬·기타 환경용)
SECURITY_HEADERS = {
    "Content-Security-Policy": ("default-src 'self'; script-src 'self' 'unsafe-inline'; "
                                "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; font-src https://fonts.gstatic.com; "
                                "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; "
                                "form-action 'self'; object-src 'none'"),
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}
if not PROD:
    @app.middleware("http")
    async def _security_headers(request: Request, call_next):
        resp = await call_next(request)
        for k, v in SECURITY_HEADERS.items():
            resp.headers.setdefault(k, v)
        return resp
if not os.getenv("VERCEL"):  # Vercel 은 public/ 을 CDN 으로 제공 (public 을 mount 하지 말 것 — Vercel 문서)
    app.mount("/img", StaticFiles(directory=PUBLIC / "img"), name="img")


# ─────────────────────────── 요청 모델 ───────────────────────────
class AnalyzeReq(BaseModel):
    title: str = Field("", max_length=200)
    body: str = Field("", max_length=4000)
    board: str = AUTO  # "auto" = 통합 입구(AI 배정), 게시판명 = 직접 선택
    options: dict = Field(default_factory=dict)


class SubmitReq(BaseModel):
    title: str = Field(..., min_length=2, max_length=200)
    body: str = Field(..., min_length=5, max_length=4000)
    board: str
    site: str | None = None
    password: str = Field(..., min_length=4, max_length=20, description="비회원 글 조회용")
    author: str | None = Field(None, max_length=20, description="표시 이름 (성만 노출, 예: 김**)")
    secret: bool = True                  # 고객의 소리 비밀글 여부
    voc_type: str | None = None          # 질문/개선/건의
    voc_field: str | None = None         # 시설환경/제도운영/인적서비스
    policy_field: str | None = None      # 정책제안 분야
    reply_method: str | None = Field(None, pattern="^(email|phone)$")  # 연락처 자체는 저장하지 않음


class ChatReq(BaseModel):
    messages: list[dict] = Field(..., min_length=1, max_length=40)  # [{"role": "user"|"assistant", "content": str}]


class PasswordReq(BaseModel):
    password: str = Field(..., min_length=1, max_length=20)


# 실시간 타이핑으로 같은 내용이 반복 요청되므로 짧은 TTL 캐시 (Gemini 무료 쿼터 보호)
_cache: OrderedDict[str, tuple[float, dict]] = OrderedDict()
CACHE_TTL, CACHE_MAX = 120, 256


def _check_board(board: str) -> None:
    if board not in BOARD_NAMES:
        raise HTTPException(422, f"board 는 {BOARD_NAMES} 중 하나여야 합니다")


def _hash_pw(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 100_000).hex()


def _days_left(created_at: str) -> int:
    try:
        return max(0, 30 - (today_kst() - date.fromisoformat(created_at[:10])).days)
    except ValueError:
        return 0


# ─────────────────────────── 게시글 직렬화 (공개 범위 적용) ───────────────────────────
def _summary(h: Hit) -> dict:
    m, board = h.metadata, h.metadata.get("board")
    base = {"id": h.id, "board": board, "status": m.get("status"), "created_at": m.get("created_at"),
            "author": m.get("author") or "익명", "site": m.get("site")}
    if board == BOARD_VOC:
        secret = bool(m.get("secret"))
        return {**base, "secret": secret, "title": "비밀글입니다." if secret else m.get("title"),
                "voc_type": m.get("voc_type"), "voc_field": m.get("voc_field")}
    out = {**base, "title": m.get("title"), "excerpt": (m.get("body") or "")[:90]}
    if board == BOARD_POLICY:
        likes = int(m.get("likes") or 0)
        out.update(policy_field=m.get("policy_field"), likes=likes, likes_needed=max(0, 30 - likes),
                   days_left=_days_left(m.get("created_at", "")) if m.get("status") == "토론중" else 0)
    return out


def _detail(h: Hit) -> dict:
    m = h.metadata
    return {**_summary(h), "title": m.get("title"), "body": m.get("body"), "dept": m.get("dept"),
            "answer": m.get("answer"), "reply_method": m.get("reply_method"),
            "voc_type": m.get("voc_type"), "voc_field": m.get("voc_field"),
            "policy_field": m.get("policy_field")}


async def _get_post(pid: str, include_hidden: bool = False) -> Hit:
    h = await get_store().get_by_id("submissions", pid)
    if not h or h.metadata.get("board") not in BOARD_NAMES or (h.metadata.get("hidden") and not include_hidden):
        raise HTTPException(404, "게시글을 찾을 수 없습니다")
    return h


# ─────────────────────────── 라우트 ───────────────────────────
@app.get("/", include_in_schema=False)
async def index():
    # 화면을 고치면 브라우저가 옛 파일을 재사용하지 않도록 매번 재검증
    return FileResponse(PUBLIC / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/health")
async def health(request: Request):
    store = get_store()
    if PROD and not is_admin(request):  # 운영: 내부 정보(모델·공급자·데이터 건수)는 관리자에게만
        try:
            await store.stats()
            return {"status": "ok"}
        except Exception:
            return {"status": "db_error"}
    try:
        stats, db_ok = await store.stats(), True
    except Exception as e:
        log.exception("DB 상태 확인 실패")
        stats, db_ok = {"error": type(e).__name__}, False
    return {"status": "ok" if db_ok else "db_error", "store": store.name,
            "mode": "gemini" if gemini.enabled else "offline",
            "llm_providers": settings.llm_provider_order,
            "models": {"groq": settings.groq_model if settings.groq_api_key else None,
                       "light": settings.llm_light, "heavy": settings.llm_heavy} if gemini.enabled else None,
            "live_parking": settings.live_parking,
            "search_backends": store.backends(), "data": stats, "today": today_kst().isoformat()}


@app.get("/api/meta")
async def meta():
    return {"boards": [{"name": n, **b} for n, b in BOARDS.items()], "sites": SITE_NAMES,
            "voc_types": VOC_TYPES, "voc_fields": VOC_FIELDS, "policy_fields": POLICY_FIELDS,
            "program_facilities": PROGRAM_FACILITIES,
            "mode": "gemini" if gemini.enabled else "offline",
            "models": {"light": settings.llm_light, "heavy": settings.llm_heavy},
            # 심사용으로 공개하는 관리자 비밀번호 (SHOW_ADMIN_HINT=off 면 숨김). 심사 후 비밀번호를 바꾸면 표시도 따라 바뀜
            "admin_hint": settings.admin_password if settings.show_admin_hint and settings.admin_password else None}


@app.post("/api/analyze")
async def analyze(req: AnalyzeReq, request: Request):
    await rate_limit(request, "analyze")
    if req.board != AUTO:
        _check_board(req.board)
    if len((req.title + req.body).strip()) < 4:
        raise HTTPException(422, "분석할 내용이 너무 짧습니다")
    key = hashlib.sha1(json.dumps(req.model_dump(), ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < CACHE_TTL:
        return {**hit[1], "cached": True}
    res = await run_copilot(req.title, req.body, req.board, req.options)
    _cache[key] = (time.time(), res)
    if len(_cache) > CACHE_MAX:
        _cache.popitem(last=False)
    return res


@app.post("/api/submit")
async def submit(req: SubmitReq, request: Request):
    await rate_limit(request, "submit")
    """등록: 서버에서 한 번 더 마스킹(클라이언트 우회 방지) → 분류 검증 → 담당부서 배정 → 저장."""
    _check_board(req.board)
    title, body = mask_pii(req.title), mask_pii(req.body)
    text = f"{title.text} {body.text}"
    site = req.site if req.site in SITE_NAMES else "미상"
    salt = secrets.token_hex(8)
    meta = {"board": req.board, "site": site, "title": title.text, "body": body.text[:1000],
            "created_at": today_kst().isoformat(), "likes": 0, "status": BOARDS[req.board]["default_status"],
            "author": ((req.author or "").strip()[:1] + "**") if (req.author or "").strip() else "익명",
            "pw_salt": salt, "pw_hash": _hash_pw(req.password, salt), "kind": "submission"}
    if req.board == BOARD_VOC:
        meta.update(secret=req.secret, reply_method=req.reply_method,
                    voc_type=valid_or(req.voc_type, VOC_TYPES, rule_voc_type(text)),
                    voc_field=valid_or(req.voc_field, VOC_FIELDS, rule_voc_field(text)))
    elif req.board == BOARD_POLICY:
        meta["policy_field"] = valid_or(req.policy_field, POLICY_FIELDS, rule_policy_field(text, site))
    meta["dept"] = assign_department(req.board, site, meta.get("voc_field"), text)["name"]
    sid = f"U{uuid.uuid4().hex[:8].upper()}"
    await get_store().add_everywhere("submissions", [Doc(sid, f"{title.text}\n{body.text}", meta)])
    return {"id": sid, "board": req.board, "status": meta["status"], "dept": meta["dept"],
            "rule": BOARDS[req.board]["rule"], "masked_count": len(title.found) + len(body.found)}


@app.get("/api/posts")
async def list_posts(board: str = "policy", page: int = 1, size: int = 9, sort: str = "latest",
                     status: str | None = None, facility: str | None = None, field: str | None = None,
                     q: str | None = None, target: str = "all"):
    """게시판 목록 (board = policy | program | voc). 고객의 소리는 본문 없이 요약만.
    field: 정책제안 분야 탭 · facility: 프로그램 시설 탭 · q/target: 검색어(all|title|body|author)"""
    name = BOARD_BY_CODE.get(board) or (board if board in BOARD_NAMES else None)
    if not name:
        raise HTTPException(422, "board 는 policy | program | voc")
    hits = [h for h in await get_store().get("submissions", where(board=name)) if not h.metadata.get("hidden")]
    counts: dict[str, int] = {}
    for h in hits:
        counts[h.metadata.get("status", "")] = counts.get(h.metadata.get("status", ""), 0) + 1
    if status:
        hits = [h for h in hits if h.metadata.get("status") == status]
    if facility:
        hits = [h for h in hits if h.metadata.get("site") == facility]
    if field:
        hits = [h for h in hits if h.metadata.get("policy_field") == field]
    if q and q.strip():
        kw = q.strip().lower()

        def _hit(h: Hit) -> bool:
            m = h.metadata
            secret = name == BOARD_VOC and m.get("secret")  # 비밀글은 본문·제목으로 검색되지 않음
            fields = {"title": "" if secret else m.get("title", ""),
                      "body": "" if (secret or name == BOARD_VOC) else m.get("body", ""),
                      "author": m.get("author", "")}
            pool = fields.values() if target == "all" else [fields.get(target, "")]
            return any(kw in (v or "").lower() for v in pool)
        hits = [h for h in hits if _hit(h)]
    key = (lambda h: int(h.metadata.get("likes") or 0)) if sort == "likes" else (lambda h: h.metadata.get("created_at", ""))
    hits.sort(key=key, reverse=True)
    size = max(1, min(size, 30))
    start = (max(page, 1) - 1) * size
    return {"board": name, "total": len(hits), "page": page, "size": size,
            "status_counts": counts, "stages": BOARDS[name]["stages"],
            "items": [_summary(h) for h in hits[start:start + size]]}


@app.get("/api/posts/{pid}")
async def get_post(pid: str):
    h = await _get_post(pid)
    if h.metadata.get("board") == BOARD_VOC and h.metadata.get("secret"):
        raise HTTPException(403, "비밀글입니다. 작성 시 입력한 비밀번호로 확인할 수 있습니다.")
    return _detail(h)


@app.post("/api/posts/{pid}/verify")
async def verify_post(pid: str, req: PasswordReq, request: Request):
    await rate_limit(request, "verify")
    """비밀글 확인: 비밀번호 (비밀글 포함 본문·담당부서·답변 확인)."""
    h = await _get_post(pid)
    m = h.metadata
    if await pw_locked(pid):
        raise HTTPException(429, "비밀번호를 여러 번 틀려 이 글은 1시간 동안 잠겼습니다. 잠시 후 다시 시도해 주세요.")
    if not m.get("pw_hash"):
        raise HTTPException(403, "비밀번호가 설정되지 않은 글입니다 (시연용 샘플 데이터).")
    if not hmac.compare_digest(_hash_pw(req.password, m.get("pw_salt", "")), m["pw_hash"]):
        await pw_failed(pid)
        await asyncio.sleep(0.5)  # 무차별 대입 완화
        raise HTTPException(403, "접수번호 또는 비밀번호가 일치하지 않습니다.")
    return _detail(h)


@app.post("/api/posts/{pid}/empathize")
async def empathize(pid: str, request: Request):
    """정책제안 추천(공감). 1인 1회. 30명이 되어도 자동 전환하지 않고 담당자 검토 대상으로 표시."""
    await rate_limit(request, "empathize")
    h = await _get_post(pid)
    m = h.metadata
    if m.get("board") != BOARD_POLICY:
        raise HTTPException(422, "추천은 정책제안에서만 가능합니다")
    if m.get("status") != "토론중":
        raise HTTPException(422, "토론이 종료된 제안입니다")
    if not await get_store().like_once(pid, client_id(request)):
        raise HTTPException(409, "이미 추천하신 제안입니다.")
    # 추천 +1 은 DB 에서 원자적으로 (동시 추천에도 정확). 단계는 바꾸지 않음(next_status = 현재 단계)
    merged = await get_store().increment_likes(pid, BOARD_POLICY, open_status="토론중", next_status="토론중")
    if merged is None:
        raise HTTPException(422, "토론이 종료된 제안입니다")
    likes = int(merged.get("likes") or 0)
    return {"id": pid, "likes": likes, "status": merged.get("status"), "likes_needed": max(0, 30 - likes),
            "review_ready": likes >= 30}


@app.post("/api/chat")
async def chat(req: ChatReq, request: Request):
    await rate_limit(request, "chat")
    """이용 안내 챗봇 (SSE 스트리밍). 대화 기록은 브라우저가 보관하고 매 요청에 함께 보냄 — 서버·DB 에 저장하지 않음."""
    from .chat import chat_stream
    return StreamingResponse(chat_stream(req.messages), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/cron/lost")
async def cron_lost(request: Request):
    """유실물 공고 갱신 (Vercel Cron 하루 1회). CRON_SECRET 이 맞거나 관리자 토큰이 있을 때만 실행."""
    auth = request.headers.get("authorization", "")
    ok = bool(settings.cron_secret) and hmac.compare_digest(auth, f"Bearer {settings.cron_secret}")
    if not ok and not is_admin(request):
        raise HTTPException(401, "권한이 없습니다")
    from .lost import refresh
    return await refresh()


class FeedbackReq(BaseModel):
    kind: str = Field(..., max_length=30)


@app.post("/api/feedback")
async def feedback(req: FeedbackReq, request: Request):
    """자동 응답 효과 지표: 챗봇 '도움이 됐어요' / 작성 도우미 '해결됐어요' / 민원 연결 클릭. 내용은 저장하지 않고 수만 센다."""
    from .loop import FEEDBACK_KINDS, bump
    await rate_limit(request, "feedback")
    if req.kind not in FEEDBACK_KINDS:
        raise HTTPException(422, "알 수 없는 피드백입니다")
    await bump(req.kind)
    return {"ok": True}


# ─────────────────────────── 관리자 ───────────────────────────
class AdminLoginReq(BaseModel):
    password: str = Field(..., min_length=1, max_length=100)


class AdminUpdateReq(BaseModel):
    answer: str | None = Field(None, max_length=4000)
    status: str | None = None
    hidden: bool | None = None


@app.post("/api/admin/login")
async def admin_login(req: AdminLoginReq, request: Request):
    await rate_limit(request, "admin_login")
    if not check_password(req.password):
        raise HTTPException(401, "비밀번호가 올바르지 않습니다.")
    token, exp = issue_token()
    return {"token": token, "expires": exp}


@app.get("/api/insights")
async def insights(request: Request):
    require_admin(request)
    return await build_report()


class FaqApproveReq(BaseModel):
    question: str = Field(..., min_length=4, max_length=300)
    answer: str = Field(..., min_length=10, max_length=1500)
    topic: str | None = Field(None, max_length=40)
    miss_ids: list[str] = Field(default_factory=list, max_length=200)


class FaqDraftReq(BaseModel):
    questions: list[str] = Field(..., min_length=1, max_length=6)


@app.post("/api/admin/faq")
async def admin_faq_approve(req: FaqApproveReq, request: Request):
    """담당자가 확정한 FAQ 를 챗봇 지식베이스에 즉시 반영 (선순환 ④)."""
    require_admin(request)
    from .loop import approve_faq
    try:
        return await approve_faq(req.question, req.answer, req.topic or "", req.miss_ids)
    except RuntimeError as e:
        raise HTTPException(503, str(e))


@app.post("/api/admin/faq/draft")
async def admin_faq_draft(req: FaqDraftReq, request: Request):
    require_admin(request)
    from .loop import draft_from_questions
    return await draft_from_questions([q[:300] for q in req.questions])


@app.get("/api/admin/posts")
async def admin_posts(request: Request, board: str | None = None, status: str | None = None, limit: int = 100):
    """처리 대기 목록 — 비밀글·숨김 글 포함 전체 (본문은 등록 시 마스킹된 상태)."""
    require_admin(request)
    name = BOARD_BY_CODE.get(board or "") or (board if board in BOARD_NAMES else None)
    hits = await get_store().get("submissions", where(board=name) if name else None)
    if status:
        hits = [h for h in hits if h.metadata.get("status") == status]
    hits.sort(key=lambda h: h.metadata.get("created_at", ""), reverse=True)
    items = []
    for h in hits[:max(1, min(limit, 300))]:
        d = _detail(h)
        d.update(hidden=bool(h.metadata.get("hidden")), secret=bool(h.metadata.get("secret")),
                 review_ready=h.metadata.get("board") == BOARD_POLICY and int(h.metadata.get("likes") or 0) >= 30
                 and h.metadata.get("status") == "토론중",
                 stages=BOARDS[h.metadata["board"]]["stages"], answered_at=h.metadata.get("answered_at"))
        items.append(d)
    return {"items": items, "total": len(hits)}


@app.post("/api/admin/posts/{pid}")
async def admin_update(pid: str, req: AdminUpdateReq, request: Request):
    """담당자 처리: 답변 등록 · 단계(상태) 변경 · 숨김."""
    require_admin(request)
    h = await _get_post(pid, include_hidden=True)
    board = h.metadata["board"]
    patch: dict = {}
    if req.status is not None:
        if req.status not in BOARDS[board]["stages"]:
            raise HTTPException(422, f"{board} 단계는 {BOARDS[board]['stages']} 중 하나여야 합니다")
        patch["status"] = req.status
    if req.answer is not None:
        patch["answer"] = mask_pii(req.answer).text.strip() or None  # 답변에도 개인정보가 들어가지 않도록
        patch["answered_at"] = today_kst().isoformat()
        if board == BOARD_VOC and req.status is None and patch["answer"]:
            patch["status"] = "답변완료"
    if req.hidden is not None:
        patch["hidden"] = req.hidden
    if not patch:
        raise HTTPException(422, "변경할 내용이 없습니다")
    merged = await get_store().patch_metadata("submissions", pid, patch)
    return {"id": pid, **{k: merged.get(k) for k in ("status", "answer", "hidden", "answered_at")}}
