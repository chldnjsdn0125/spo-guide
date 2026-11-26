"""확신도 결합 · 개인정보 마스킹 · 관리자 인사이트 테스트 (API 키 불필요)."""
from __future__ import annotations

import asyncio

import pytest

from app.agent import fuse_confidence, knn_board_distribution, resolve_dates, _requested_slot
from app.insights import build_report
from app.safety import mask_pii, rule_based_soften


# ─────────────────────────── 확신도 결합 ───────────────────────────
class H:
    def __init__(self, board, score):
        self.metadata, self.score = {"board": board}, score


RULE_PROG = {"predicted_board": "프로그램운영제안", "confidence": 0.9, "has_evidence": True}
RULE_NONE = {"predicted_board": "고객의 소리", "confidence": 0.3, "has_evidence": False}


def test_knn_distribution_weights_closer_cases():
    d, strength = knn_board_distribution([H("프로그램운영제안", 0.8), H("고객의 소리", 0.4), H("고객의 소리", 0.4)])
    assert d["프로그램운영제안"] == pytest.approx(0.64 / 0.96)
    assert strength == 1.0
    assert knn_board_distribution([]) == ({}, 0.0)


def test_knn_floor_drops_unrelated_neighbors():
    """무관한 이웃(유사도 < 하한) 다수결이 거짓 확신을 만들지 않아야 함"""
    weak = [H("고객의 소리", 0.18)] * 7 + [H("정책제안", 0.16)]
    d, strength = knn_board_distribution(weak, floor=0.25)
    assert d == {} and strength == 0.0


def test_knn_few_neighbors_reduce_strength():
    d, strength = knn_board_distribution([H("정책제안", 0.5), H("고객의 소리", 0.1)], floor=0.25)
    assert d == {"정책제안": 1.0} and strength == pytest.approx(1 / 3)


def test_fusion_scales_knn_weight_by_strength():
    full = fuse_confidence("정책제안", 0.9, RULE_NONE, {"정책제안": 1.0}, knn_strength=1.0)
    weak = fuse_confidence("정책제안", 0.9, RULE_NONE, {"정책제안": 1.0}, knn_strength=1 / 3)
    none = fuse_confidence("정책제안", 0.9, RULE_NONE, {"정책제안": 1.0}, knn_strength=0.0)
    assert full["weights"]["knn"] > weak["weights"]["knn"]
    assert "knn" not in none["signals"] and none["value"] == pytest.approx(0.9)


def test_fusion_all_signals_agree():
    r = fuse_confidence("프로그램운영제안", 0.9, RULE_PROG, {"프로그램운영제안": 0.8})
    assert r["value"] == pytest.approx(0.9 * 0.5 + 0.8 * 0.3 + 1.0 * 0.2, abs=1e-3)
    assert set(r["signals"]) == {"llm", "knn", "rule_agree"}


def test_fusion_penalizes_overconfident_llm():
    r = fuse_confidence("정책제안", 0.95, RULE_PROG, {"프로그램운영제안": 0.9, "정책제안": 0.1})
    assert r["value"] < 0.65


def test_fusion_ignores_rule_without_evidence():
    r = fuse_confidence("정책제안", 0.8, RULE_NONE, {"정책제안": 0.5})
    assert "rule_agree" not in r["signals"]
    assert r["value"] == pytest.approx((0.8 * 0.5 + 0.5 * 0.3) / 0.8, abs=1e-3)


def test_fusion_offline_uses_rule_score_not_agreement():
    r = fuse_confidence("프로그램운영제안", None, RULE_PROG, {"프로그램운영제안": 0.5})
    assert set(r["signals"]) == {"rule_score", "knn"}


# ─────────────────────────── 마스킹 ───────────────────────────
@pytest.mark.parametrize("text,expected,kind", [
    ("연락처 01012345678 입니다", "010-****-5678", "휴대전화"),
    ("집 02-410-1114", "02-****-1114", "전화번호"),
    ("주민번호 900101-1234567", "900101-1******", "주민등록번호"),
    ("카드 1234-5678-9012-3456", "1234-****-****-3456", "카드번호"),
    ("서울12가 3456 차량", "서울12가 ****", "차량번호"),
    ("메일 hong.gildong@example.com", "h***@example.com", "이메일"),
    ("국민은행 계좌 123456-01-234567", "123***-**-****67", "계좌번호"),
])
def test_mask_pii(text, expected, kind):
    r = mask_pii(text)
    assert expected in r.text and r.found[0]["type"] == kind


@pytest.mark.parametrize("text", ["2026-11-19 방문", "11월 18일 3시", "10월 2026년", "차량12가"])
def test_mask_pii_no_false_positive(text):
    assert mask_pii(text).found == []


def test_soften_keeps_facts_drops_pure_emotion():
    out = rule_based_soften("어제 저녁 남1문 주차장 1시간 걸렸습니다. 뭐하는 곳인지 모르겠네요.")
    assert "남1문 주차장 1시간" in out and "뭐하는" not in out


# ─────────────────────────── 시간 해석 ───────────────────────────
def test_requested_slot_ignores_status_description():
    assert _requested_slot("오전만 있어요. 저녁 반 만들어 주세요")[0] == "저녁"


def test_resolve_dates_relative():
    from datetime import date
    today = date(2026, 11, 19)
    got = {lbl: d for d, lbl in resolve_dates("어제 저녁, 11월 15일", today)}
    assert got["어제"] == date(2026, 11, 18) and got["11월 15일"] == date(2026, 11, 15)


# ─────────────────────────── 인사이트 (샘플 데이터 기준) ───────────────────────────
@pytest.fixture(scope="module")
def report():
    return asyncio.run(build_report())


def test_faq_suggestions_exclude_covered_topics(report):
    labels = [f["label"] for f in report["faq_suggestions"]]
    assert "주차 정기권" in labels and "수강 휴회·연기" in labels
    assert "주차 요금" not in labels  # 기존 FAQ 가 다루는 주제


def test_course_recommendation_flags_new_sport(report):
    top = {c["label"].split(" (")[0]: c["status"] for c in report["course_recommendations"]}
    assert top.get("피클볼") == "신규 종목"


def test_spike_alert_detects_parking_surge(report):
    alerts = {a["label"]: a for a in report["spike_alerts"]}
    a = alerts["공연·행사일 주차 혼잡"]
    assert a["level"] == "경보" and a["related_events"]


# ─────────────────────────── 일부만 적재된 벡터는 검색에 쓰지 않음 ───────────────────────────
def test_partially_loaded_backend_is_not_used(monkeypatch):
    """예: Gemini 하루 한도로 일부 문서만 Gemini 벡터가 있으면, 전체가 있는 local 로 검색해야 함."""
    from app.llm import LOCAL_BACKEND, gemini
    from app.rag import Doc, MemoryStore
    GEM = "gemini-test"
    store = MemoryStore()
    monkeypatch.setattr(store, "backends", lambda: [GEM, LOCAL_BACKEND])

    async def fake_docs(texts, backend):
        return [[1.0, 0.0] if backend == GEM else [0.0, 1.0] for _ in texts]

    async def fake_embed(texts, **kw):
        return [[1.0, 0.0] for _ in texts]
    monkeypatch.setattr(store, "embed_documents", fake_docs)
    monkeypatch.setattr(gemini, "enabled", True)
    monkeypatch.setattr(gemini, "embed", fake_embed)
    docs = [Doc(f"d{i}", f"문서 {i}", {}) for i in range(3)]

    async def scenario():
        await store.upsert("kb", docs, LOCAL_BACKEND)
        await store.upsert("kb", docs[:1], GEM)                  # 1/3 만 적재
        partial = (await store.embed_query("질문")).backend
        await store.upsert("kb", docs[1:], GEM)                  # 나머지 적재 → 완전
        store._invalidate_counts()
        full = (await store.embed_query("질문")).backend
        return partial, full
    partial, full = asyncio.run(scenario())
    assert partial == LOCAL_BACKEND and full == GEM


# ─────────────────────────── 이용안내: 오늘 휴관·등록 기간 계산 ───────────────────────────
def test_today_status_rules():
    from datetime import date
    from app.facility_info import today_status
    assert "정기휴관" in today_status("올림픽수영장", date(2026, 12, 13))      # 12월 둘째 일요일
    assert "아님" in today_status("올림픽수영장", date(2026, 11, 22))          # 11월 넷째 일요일
    assert "월요일" in today_status("지샘터도서관", date(2026, 11, 23))
    assert "공휴일" in today_status("지샘터도서관", date(2026, 12, 25))
    assert "연중무휴" in today_status("올림픽공원", date(2026, 12, 13))


def test_register_status_olympic_pool():
    from datetime import date
    from app.facility_info import register_status
    assert "재등록 기간" in register_status("올림픽수영장", date(2026, 11, 22))
    assert "신규" in register_status("올림픽수영장", date(2026, 11, 28))
    assert "아님" in register_status("올림픽수영장", date(2026, 12, 5))
    assert register_status("분당올림픽스포츠센터", date(2026, 11, 22)) == ""   # 규칙 미확인 센터는 계산 안 함


def test_site_detection_prefers_specific_center():
    from app.places import site_in
    assert site_in("분당올림픽스포츠센터 전화번호") == "분당올림픽스포츠센터"
    assert site_in("올림픽공원스포츠센터 운영시간") == "올림픽공원스포츠센터"
    assert site_in("올림픽공원 몇 시까지") == "올림픽공원"


SAMPLE_LOST = """<p>(만남의 광장 안내센터) 습득물 공고</p>
<table><tr><td>접수일자</td><td>품 명</td><td>수 량</td><td>습득장소</td><td>형상 · 모양 · 색채 · 품질 · 특징 등</td><td>비 고</td></tr>
<tr><td>2026/ 11/ 9</td><td>가방</td><td>1</td><td>만남의 광장 화장실</td><td>색상, 내용물, 특징 등으로 확인 가능</td><td></td></tr>
<tr><td>2026/ 11/ 7</td><td>카드지갑</td><td>1</td><td>88잔디마당</td><td>성함으로 확인 가능</td><td></td></tr></table>"""


def test_lost_post_parsing_and_answer():
    """습득물 공고 표 → 물품 단위, 질문한 물품만 골라 안내 (특징은 넘기지 않음)."""
    import asyncio
    from app import lost
    from app.llm import LOCAL_BACKEND
    from app.rag import Doc, get_store

    rows = lost.parse_post("2026년 11월 9일까지 습득물 현황입니다.", SAMPLE_LOST)
    assert [(r["date"], r["item"], r["center"]) for r in rows] == [
        ("2026-11-09", "가방", "만남의 광장"), ("2026-11-07", "카드지갑", "만남의 광장")]
    assert all("특징" not in str(r) and "성함" not in str(r) for r in rows)

    async def go(q):
        store = get_store()
        await store.reset(kinds=(lost.KIND,))
        await store.upsert(lost.KIND, [Doc(f"L{i}", r["item"], {**r, "fetched_at": "2026-11-10"}) for i, r in enumerate(rows)],
                           LOCAL_BACKEND)
        return await lost.lost_info(q)
    from unittest.mock import patch
    from datetime import date
    with patch("app.lost.today_kst", return_value=date(2026, 11, 12)):
        line, _ = asyncio.run(go("어제 올림픽공원에서 지갑 잃어버렸어요"))
        assert "카드지갑" in line and "가방 1개" not in line and "02-2180-3566" in line
        line, _ = asyncio.run(go("우산 두고 왔어요"))
        assert "'우산' 관련 습득물 없음" in line
        assert "031-790-8881" in asyncio.run(go("미사경정공원에서 분실했어요"))[0]
    assert asyncio.run(lost.lost_info("수영 강좌 알려줘")) is None


def test_lost_asked_day_newer_than_posts():
    import asyncio
    from datetime import date
    from unittest.mock import patch
    from app import lost
    from app.llm import LOCAL_BACKEND
    from app.rag import Doc, get_store
    rows = lost.parse_post("t", SAMPLE_LOST)

    async def go(q):
        store = get_store()
        await store.reset(kinds=(lost.KIND,))
        await store.upsert(lost.KIND, [Doc(f"L{i}", r["item"], {**r, "fetched_at": "2026-11-26"}) for i, r in enumerate(rows)], LOCAL_BACKEND)
        return (await lost.lost_info(q))[0]
    with patch("app.lost.today_kst", return_value=date(2026, 11, 26)):
        assert "아직 공고되지 않음" in asyncio.run(go("어제 가방 잃어버렸어요"))
        assert "아직 공고되지 않음" not in asyncio.run(go("11월 8일에 가방 잃어버렸어요"))


def test_phone_guard_removes_unbacked_numbers_across_chunks():
    """근거에 없는 번호는 조각이 나뉘어 와도 지우고, 확인된 번호는 그대로 둔다."""
    from app.chat import PhoneGuard, phone_whitelist
    g = PhoneGuard(phone_whitelist("[연락처] 분당올림픽스포츠센터 전화 031-708-7481"))
    pieces = ["고객센터(전화: 02", "‑1234‑56", "78)로 문의하세요. 분당은 031-708-", "7481입니다. 수영장 02-2180-3743~4"]
    out = "".join(g.feed(p) for p in pieces) + g.flush()
    assert "1234" not in out and "누리집 확인 필요" in out
    assert "031-708-7481" in out and "02-2180-3743~4" in out  # 확인된 사업장 번호는 유지
    assert g.removed == ["02‑1234‑5678"]


def test_no_answer_phrases_detected():
    from app.chat import NO_ANSWER_RE
    for t in ["해당 문의에 대한 구체적인 자료가 없습니다.", "제공된 자료에는 주차선 폭에 관한 내용이 없습니다.",
              "관련 정보가 포함되어 있지 않습니다.", "정확한 내용은 담당 부서 확인이 필요합니다."]:
        assert NO_ANSWER_RE.search(t), t
    for t in ["자유수영은 평일 06:00~22:00입니다.", "11월 9일 만남의 광장에서 가방 1개가 습득됐습니다."]:
        assert not NO_ANSWER_RE.search(t), t


def test_status_sentence_is_server_computed():
    """운영 여부 첫 문장은 서버가 쓴다 (AI 가 둘째 일요일 휴관을 '운영'으로 뒤집은 사례 방지)."""
    from datetime import datetime
    from unittest.mock import patch
    from app.facility_info import status_sentence
    with patch("app.facility_info.now_kst", return_value=datetime(2026, 11, 26, 16, 0)):
        s = status_sentence("다음 달 13일에 올림픽수영장 가도 돼요?", "올림픽수영장")
        assert s.startswith("12월 13일(일요일)은") and "쉽니다" in s
        assert "운영합니다" in status_sentence("내일 도서관 열어요?", "지샘터도서관")
        assert status_sentence("수영장 운영시간 알려줘", "올림픽수영장") is None


def test_unanswered_ignores_trailing_caveat():
    from app.chat import _unanswered
    assert not _unanswered("시행령 제21조의3에 따라 3영업일 이내에 반환해야 합니다.\n개별 사안은 담당 부서 확인이 필요합니다.")
    assert not _unanswered("현재 주차 대수는 2,017대입니다.\n전체 주차면수 정보가 없어 만차 여부는 단정하기 어렵습니다.")
    assert _unanswered("현재 제공된 자료에는 주차선 폭에 관한 내용이 포함되어 있지 않습니다.")


def test_rental_info_by_park():
    from app.rental import rental_info
    line, src = rental_info("미사경정공원 족구장 대관 취소하면 위약금 있어요?")
    assert "61일 전" in line and "031-790-8881" in line and "KSPO DOME" not in line
    line, _ = rental_info("KSPO DOME 대관료 얼마예요?")
    assert "1,205,000원" in line and "미사" not in line
    line, src = rental_info("대관 신청 방법")
    assert "올림픽공원" in line and "미사경정공원" in line and len(src) == 2
    assert rental_info("수영 강좌 알려줘") is None


def test_free_swim_uses_timetable_not_opening_hours():
    import asyncio
    from app.courses import course_overview
    line = asyncio.run(course_overview("올림픽수영장 자유수영 시간"))
    assert line and "자유수영 시간표" in line and "토.자유수영" not in line
