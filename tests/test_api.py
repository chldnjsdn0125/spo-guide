"""API 테스트: 공개 범위 · 비밀글 확인 · 추천 · 통합 입구 (API 키 불필요)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def submit(client, **kw):
    body = {"title": "테스트 제목입니다", "body": "테스트 본문 내용입니다 010-1234-5678", "board": "고객의 소리",
            "site": "올림픽공원", "password": "pw1234", "secret": True, "reply_method": "phone", **kw}
    r = client.post("/api/submit", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def test_analyze_auto_mode_assigns_board_and_department(client):
    r = client.post("/api/analyze", json={"title": "분당 피클볼 강좌", "body": "분당센터에 피클볼 반 만들어 주세요"})
    d = r.json()
    assert d["mode"] == "auto" and d["board"] == "프로그램운영제안"
    assert d["misroute"] is None                       # 통합 입구에는 오분류 개념 없음
    assert "프로그램 담당" in d["assignment"]["department"]["name"]


def test_secret_voc_hidden_from_public_but_visible_with_password(client):
    res = submit(client)
    assert res["masked_count"] == 1 and res["status"] == "처리중"
    items = client.get("/api/posts", params={"board": "voc", "size": 30}).json()["items"]
    mine = next(i for i in items if i["id"] == res["id"])
    assert mine["title"] == "비밀글입니다." and "body" not in mine
    assert client.get(f"/api/posts/{res['id']}").status_code == 403
    assert client.post(f"/api/posts/{res['id']}/verify", json={"password": "wrong"}).status_code == 403
    d = client.post(f"/api/posts/{res['id']}/verify", json={"password": "pw1234"}).json()
    assert d["title"] == "테스트 제목입니다" and "010-****-5678" in d["body"]   # 서버 측 마스킹
    assert "pw_hash" not in d and "pw_salt" not in d


def test_public_voc_post_readable(client):
    res = submit(client, secret=False, title="공개 문의입니다")
    assert client.get(f"/api/posts/{res['id']}").json()["title"] == "공개 문의입니다"


def test_voc_list_never_includes_body(client):
    for item in client.get("/api/posts", params={"board": "voc", "size": 30}).json()["items"]:
        assert "body" not in item and "excerpt" not in item


def admin_headers(client):
    tok = client.post("/api/admin/login", json={"password": "test-admin-pw"}).json()["token"]
    return {"X-Admin-Token": tok}


def test_policy_empathize_one_per_person_and_admin_review(client):
    res = submit(client, board="정책제안", title="공원 그늘막 확충 제안", body="여름철 그늘막을 늘려 주세요")
    pid = res["id"]
    assert res["status"] == "토론중"
    for i in range(30):                                          # 서로 다른 30명
        r = client.post(f"/api/posts/{pid}/empathize", headers={"x-real-ip": f"10.0.0.{i}"})
        assert r.status_code == 200
    last = r.json()
    assert last["likes"] == 30 and last["status"] == "토론중" and last["review_ready"]   # 자동 전환 없음
    dup = client.post(f"/api/posts/{pid}/empathize", headers={"x-real-ip": "10.0.0.1"})
    assert dup.status_code == 409                                # 같은 사람 두 번째 추천 차단
    h = admin_headers(client)
    queue = client.get("/api/admin/posts", params={"board": "policy"}, headers=h).json()["items"]
    assert next(i for i in queue if i["id"] == pid)["review_ready"]
    assert client.post(f"/api/admin/posts/{pid}", json={"status": "숙성중"}, headers=h).json()["status"] == "숙성중"
    assert client.post(f"/api/posts/{pid}/empathize", headers={"x-real-ip": "10.9.9.9"}).status_code == 422


def test_empathize_rejected_for_non_policy(client):
    res = submit(client, board="프로그램운영제안", site="분당올림픽스포츠센터", body="필라테스 저녁반 개설 요청")
    assert client.post(f"/api/posts/{res['id']}/empathize").status_code == 422


def test_invalid_taxonomy_falls_back_to_rules(client):
    res = submit(client, voc_type="잘못된값", voc_field="??", secret=False, body="직원이 불친절했어요")
    d = client.get(f"/api/posts/{res['id']}").json()
    assert d["voc_type"] in ("질문", "개선", "건의") and d["voc_field"] == "인적서비스"


def test_sample_post_has_no_password(client):
    items = client.get("/api/posts", params={"board": "policy"}).json()["items"]
    sample = next(i for i in items if i["id"].startswith("S"))
    assert client.post(f"/api/posts/{sample['id']}/verify", json={"password": "x"}).status_code == 403


def test_list_filters_and_counts(client):
    d = client.get("/api/posts", params={"board": "program", "facility": "분당올림픽스포츠센터"}).json()
    assert all(i["site"] == "분당올림픽스포츠센터" for i in d["items"])
    assert set(d["stages"]) == {"논의중", "논의완료", "선호도조사", "최종결과"}


# ─────────────────────────── 이용 안내 챗봇 ───────────────────────────
import json as _json


def chat(client, *texts):
    msgs = []
    for i, t in enumerate(texts):
        msgs.append({"role": "user", "content": t})
        if i < len(texts) - 1:
            msgs.append({"role": "assistant", "content": "이전 답변"})
    r = client.post("/api/chat", json={"messages": msgs})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = []
    for block in r.text.strip().split("\n\n"):
        lines = dict(l.split(": ", 1) for l in block.split("\n"))
        events.append((lines["event"], _json.loads(lines["data"])))
    return events


def test_chat_stream_event_order_and_grounded_answer(client):
    ev = chat(client, "수강료 환불 기준이 어떻게 되나요?")
    kinds = [k for k, _ in ev]
    assert kinds[0] == "meta" and kinds[-1] == "done" and "delta" in kinds
    assert ev[0][1]["sources"]                                   # 근거가 먼저 옴
    answer = "".join(d["text"] for k, d in ev if k == "delta")
    assert "환불" in answer
    assert ev[-1][1]["engine"] == "extractive"                   # 테스트는 키 없음 → 근거 원문
    assert ev[-1][1]["handoff"] is None                          # 자료로 답했고 요청 의도 없음


def test_chat_handoff_for_complaint(client):
    done = chat(client, "일산센터 샤워실 온수가 안 나와요. 고쳐 주세요")[-1][1]
    assert done["handoff"] and done["handoff"]["reason"] == "request"
    assert "샤워실" in done["handoff"]["body"]


def test_chat_no_handoff_for_out_of_scope(client):
    assert chat(client, "오늘 서울 날씨 어때요?")[-1][1]["handoff"] is None
    assert chat(client, "비트코인 가격 알려줘")[-1][1]["handoff"] is None


def test_chat_follow_up_uses_previous_question(client):
    ev = chat(client, "분당 스포츠센터 수영 강좌 있어요?", "그럼 저녁반은요?")
    titles = " ".join(s["title"] or "" for s in ev[0][1]["sources"])
    assert "분당" in titles                                      # 직전 질문 맥락으로 검색


def test_chat_masks_pii_before_handoff(client):
    done = chat(client, "제 번호 010-1234-5678 인데 탈의실 사물함이 고장났어요")[-1][1]
    assert "010-1234-5678" not in _json.dumps(done, ensure_ascii=False)
    assert "010-****-5678" in done["handoff"]["body"]


def test_chat_rejects_empty(client):
    assert client.post("/api/chat", json={"messages": []}).status_code == 422


def test_chat_out_of_scope_after_in_scope_turns(client):
    """앞 대화가 서비스 관련이어도, 마지막 질문이 범위 밖이면 민원 연결을 권하지 않음."""
    assert chat(client, "올림픽공원 주차요금 얼마예요?", "오늘 서울 날씨 어때요?")[-1][1]["handoff"] is None


# ─────────────────────────── 실시간 주차현황 연결 ───────────────────────────
FAKE_LIVE = {"count": 1027, "at": "14:05", "lots": "동2·남2·북2 주차장", "source": "한국체육산업개발 실시간 주차현황 API"}


def test_chat_uses_live_parking_for_now_questions(client, monkeypatch):
    import app.chat as chatmod

    async def fake():
        return FAKE_LIVE
    monkeypatch.setattr(chatmod, "parking_now", fake)
    ev = chat(client, "지금 올림픽공원 주차장 붐벼요?")
    assert any("실시간" in (s.get("category") or "") for s in ev[0][1]["sources"])
    ev2 = chat(client, "올림픽공원 주차요금 얼마예요?")            # '현재 상황' 질문이 아니면 호출 안 함
    assert not any("실시간" in (s.get("category") or "") for s in ev2[0][1]["sources"])


def test_voc_parking_complaint_gets_live_tag(client, monkeypatch):
    import app.agent as agentmod

    async def fake():
        return FAKE_LIVE
    monkeypatch.setattr(agentmod, "parking_now", fake)
    r = client.post("/api/analyze", json={"title": "주차 대기", "body": "주차장 들어가는 데 30분 걸렸어요", "board": "고객의 소리"}).json()
    assert any("현재 주차대수 1,027대" in t["label"] for t in r["board_result"]["situation_tags"])


# ─────────────────────────── 관리자 · 남용 방지 ───────────────────────────
def test_admin_required_for_insights_and_queue(client):
    assert client.get("/api/insights").status_code == 401
    assert client.get("/api/admin/posts").status_code == 401
    assert client.post("/api/admin/login", json={"password": "wrong"}).status_code == 401
    assert client.get("/api/insights", headers=admin_headers(client)).status_code == 200


def test_admin_answer_voc_and_hide(client):
    res = submit(client, title="샤워실 고장 신고", body="일산센터 샤워실 온수가 안 나와요")
    h = admin_headers(client)
    r = client.post(f"/api/admin/posts/{res['id']}", json={"answer": "점검 후 수리했습니다. 담당자 010-9999-8888"}, headers=h).json()
    assert r["status"] == "답변완료" and "010-****-8888" in r["answer"]     # 답변도 마스킹
    mine = client.post(f"/api/posts/{res['id']}/verify", json={"password": "pw1234"}).json()
    assert mine["status"] == "답변완료" and "수리했습니다" in mine["answer"]
    client.post(f"/api/admin/posts/{res['id']}", json={"hidden": True}, headers=h)
    ids = [i["id"] for i in client.get("/api/posts", params={"board": "voc", "size": 30}).json()["items"]]
    assert res["id"] not in ids                                              # 숨김 → 공개 목록에서 제외
    assert client.post(f"/api/admin/posts/{res['id']}", json={"status": "없는상태"}, headers=h).status_code == 422


def test_rate_limit_blocks_burst(client, monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings.__class__, "rate_limit", property(lambda self: True))
    hdr = {"x-real-ip": "203.0.113.7"}
    codes = [client.post("/api/submit", headers=hdr, json={"title": "도배 테스트", "body": "짧은 시간 반복 등록",
             "board": "고객의 소리", "password": "pw1234"}).status_code for _ in range(6)]
    assert codes[:5] == [200] * 5 and codes[5] == 429
    other = client.post("/api/submit", headers={"x-real-ip": "203.0.113.8"}, json={"title": "다른 사람", "body": "다른 사람 등록",
                        "board": "고객의 소리", "password": "pw1234"})
    assert other.status_code == 200                                          # 다른 사람은 영향 없음


def test_verify_locks_post_after_repeated_failures(client):
    """IP 제한과 별개로 글마다 비밀번호 실패를 세어 잠근다 (IP 를 바꿔 가며 대입하는 공격 대비)."""
    from app.guard import PW_FAIL_LIMIT
    res = client.post("/api/submit", json={"board": "고객의 소리", "title": "잠금 테스트", "body": "비밀번호 잠금 확인용 글입니다",
                                           "password": "pw1234", "secret": True}).json()
    for _ in range(PW_FAIL_LIMIT):
        assert client.post(f"/api/posts/{res['id']}/verify", json={"password": "wrong"}).status_code == 403
    # 잠긴 뒤에는 맞는 비밀번호도 거부
    assert client.post(f"/api/posts/{res['id']}/verify", json={"password": "pw1234"}).status_code == 429


def test_security_headers_present(client):
    r = client.get("/api/meta")
    assert r.headers["X-Frame-Options"] == "DENY"
    assert "frame-ancestors 'none'" in r.headers["Content-Security-Policy"]


def test_feedback_counts_only_known_kinds(client):
    assert client.post("/api/feedback", json={"kind": "chat_helpful"}).json()["ok"]
    assert client.post("/api/feedback", json={"kind": "faq_approved"}).status_code == 422  # 화면에서 올릴 수 없는 지표


def test_loop_unanswered_question_becomes_faq_and_is_searchable(client):
    """선순환: 못 답한 질문 저장 → 인사이트에 표시 → 담당자 승인 → 지식베이스 검색에 바로 걸림."""
    import asyncio
    from app.loop import MISS_KIND, save_miss
    from app.rag import get_store

    async def go():
        await save_miss("샤워실 드라이기 사용 시간 제한 있나요? 010-1234-5678")
        return await get_store().get(MISS_KIND)
    misses = asyncio.run(go())
    assert misses and "010-1234-5678" not in misses[-1].text  # 개인정보는 가려서 저장

    h = admin_headers(client)
    rep = client.get("/api/insights", headers=h).json()
    assert {"chat_unanswered", "self_resolved"} <= set(rep["loop"]["metrics"]) and "chat_answered" not in rep["loop"]["metrics"]
    miss = next(m for t in [rep["loop"]["misses"]] for m in t if any("드라이기" in e for e in m["examples"]))

    assert client.post("/api/admin/faq", json={"question": "드라이기 시간", "answer": "관리자만 등록할 수 있어야 합니다."}).status_code == 401
    res = client.post("/api/admin/faq", headers=h, json={
        "question": "샤워실 드라이기 사용 시간 제한이 있나요?",
        "answer": "샤워실 드라이기는 1인 5분 이내로 사용해 주세요. 혼잡 시간대에는 양보 부탁드립니다.",
        "topic": miss["label"], "miss_ids": miss["ids"]}).json()
    assert res["id"].startswith("FAQADM")

    async def after():
        store = get_store()
        qv = await store.embed_query("샤워실 드라이기 사용 시간")
        return await store.search(qv, "kb", k=3), await store.get(MISS_KIND)
    hits, left = asyncio.run(after())
    assert any(x.id == res["id"] for x in hits)                  # 다음 질문부터 근거로 검색됨
    assert not any(x.id in miss["ids"] for x in left)            # 해결된 미응답 질문은 목록에서 내려감
    assert client.get("/api/insights", headers=h).json()["loop"]["admin_faq_count"] >= 1


def test_cron_lost_requires_secret_or_admin(client):
    assert client.get("/api/cron/lost").status_code == 401
    assert client.get("/api/cron/lost", headers={"Authorization": "Bearer guess"}).status_code == 401
    # 관리자는 수동 실행 가능 (테스트 환경엔 키가 없어 받지 않고 끝남)
    assert client.get("/api/cron/lost", headers=admin_headers(client)).json()["ok"] is False


def test_admin_hint_shown_for_judging_and_can_be_turned_off(client, monkeypatch):
    """심사 기간: 관리자 로그인 화면용 비밀번호를 meta 로 내려줌 (코드엔 값 없음). SHOW_ADMIN_HINT=off 면 숨김."""
    import dataclasses
    import app.main as main
    assert client.get("/api/meta").json()["admin_hint"] == "test-admin-pw"
    monkeypatch.setattr(main, "settings", dataclasses.replace(main.settings, show_admin_hint=False))
    assert client.get("/api/meta").json()["admin_hint"] is None
