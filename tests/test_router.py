"""모델 분기 시나리오 테스트 — 실제 API 대신 가짜 Gemini 를 끼워 넣어 라우팅만 검증.

    pip install -r requirements-dev.txt
    pytest -q
(사전 조건: python seed_data.py 로 로컬 인덱스가 적재되어 있어야 함)
"""
from __future__ import annotations

import asyncio

import pytest

from app import router
from app.agent import AnalysisOut, AnswerOut, DraftOut, PoliteOut, run_copilot
from app.config import settings
from app.llm import gemini

LIGHT_M, HEAVY_M = settings.llm_light, settings.llm_heavy


class FakeGemini:
    """모델별로 다른 응답/실패를 흉내 낸다. calls 에 (모델, 스키마) 호출 기록."""

    def __init__(self, light_conf=0.95, light_board="프로그램운영제안", heavy_board="프로그램운영제안",
                 fail: set[str] = frozenset()):
        self.light_conf, self.light_board, self.heavy_board, self.fail = light_conf, light_board, heavy_board, fail
        self.calls: list[tuple[str, str]] = []

    async def generate_json(self, prompt, schema, *, model, **_):
        self.calls.append((model, schema.__name__))
        if model in self.fail:
            return None
        heavy = model == HEAVY_M
        if schema is AnalysisOut:
            return AnalysisOut(
                predicted_board=self.heavy_board if heavy else self.light_board,
                confidence=0.92 if heavy else self.light_conf, reason=f"{model} 판단",
                site="분당올림픽스포츠센터", intent_summary="강좌 개설 요청", requested_program="피클볼",
                time_expressions=[], places=[], is_aggressive=False, extra_pii=[],
                voc_type="건의", voc_field="시설환경", policy_field="스포츠센터")
        if schema is AnswerOut:
            return AnswerOut(answer=f"{model} 답변 [1]", cited=[1], resolvable=True)
        if schema is DraftOut:
            return DraftOut(title="초안", body=f"{model} 초안", evidence_used=[1])
        if schema is PoliteOut:
            return PoliteOut(title="정중한 제목", body="정중한 본문", changes=["감정 표현 제거"])
        raise AssertionError(schema)


@pytest.fixture
def fake(monkeypatch):
    def _install(**kw):
        f = FakeGemini(**kw)
        monkeypatch.setattr(gemini, "enabled", True)
        monkeypatch.setattr(gemini, "generate_json", f.generate_json)
        # 질의 임베딩은 로컬 인덱스를 쓰도록 고정 (가짜 키로 실제 API 호출 방지)
        monkeypatch.setattr(settings.__class__, "embed_backend", property(lambda self: "local"))
        return f
    return _install


def run(board, title, body, **opts):
    return asyncio.run(run_copilot(title, body, board, opts))


def routes_of(res, task):
    return [r for r in res["model_routes"] if r["task"] == task]


# ─────────────────────────── analyze ───────────────────────────
def test_analyze_confident_light_no_escalation(fake):
    f = fake(light_conf=0.95, light_board="프로그램운영제안")
    res = run("프로그램운영제안", "피클볼 강좌", "분당에 피클볼 반 만들어 주세요")
    r = routes_of(res, "analyze")
    assert [x["tier"] for x in r] == ["light"]
    assert (HEAVY_M, "AnalysisOut") not in f.calls


def test_analyze_low_confidence_escalates_to_heavy(fake):
    fake(light_conf=0.4, light_board="정책제안", heavy_board="프로그램운영제안")
    res = run("정책제안", "피클볼 강좌", "분당에 피클볼 반 만들어 주세요")
    r = routes_of(res, "analyze")
    assert [x["tier"] for x in r] == ["light", "heavy"]
    assert "확신도 낮음" in r[1]["reason"]
    assert res["analysis"]["escalated"] is True
    assert res["misroute"]["suggested_board"] == "프로그램운영제안"  # 고성능 모델 판단이 최종 반영


def test_uncertain_misroute_is_double_checked(fake):
    """오분류 판정인데 확신도 0.7 → 잘못된 이관 안내를 막기 위해 고성능 재판단"""
    fake(light_conf=0.7, light_board="고객의 소리", heavy_board="프로그램운영제안")
    res = run("프로그램운영제안", "피클볼 강좌", "분당에 피클볼 반 만들어 주세요")
    assert [x["tier"] for x in routes_of(res, "analyze")] == ["light", "heavy"]
    assert res["misroute"] is None  # 고성능 모델이 '현재 게시판이 맞다'고 판단


def test_light_failure_falls_back_to_heavy(fake):
    fake(fail={LIGHT_M})
    res = run("프로그램운영제안", "피클볼 강좌", "분당에 피클볼 반 만들어 주세요")
    r = routes_of(res, "analyze")[0]
    assert r["fallback"] == "light→heavy" and r["model"] == HEAVY_M and r["ok"]


def test_overconfident_wrong_llm_is_caught_by_fusion(fake):
    """LLM 이 0.95 로 자신하며 틀려도, kNN·규칙 신호가 반대면 확신도가 떨어져 고성능 재판단"""
    fake(light_conf=0.95, light_board="정책제안", heavy_board="프로그램운영제안")
    res = run("프로그램운영제안", "피클볼 강좌", "분당에 피클볼 반 만들어 주세요")
    analyze_routes = routes_of(res, "analyze")
    assert [x["tier"] for x in analyze_routes] == ["light", "heavy"]
    assert res["analysis"]["first_pass"]["board"] == "정책제안"
    assert res["analysis"]["first_pass"]["confidence"] < 0.65
    assert res["misroute"] is None  # 잘못된 이관 안내가 사용자에게 노출되지 않음


def test_escalation_runs_at_most_once(fake):
    """고성능도 확신이 낮아도 calibrate→reanalyze 루프는 1회로 끝나야 함"""
    f = fake(light_conf=0.3, light_board="정책제안", heavy_board="정책제안")
    run("프로그램운영제안", "피클볼 강좌", "분당에 피클볼 반 만들어 주세요")
    assert sum(1 for m, s in f.calls if s == "AnalysisOut") == 2


# ─────────────────────────── heavy 작업 ───────────────────────────
def test_policy_draft_uses_heavy(fake):
    fake(light_board="정책제안")
    res = run("정책제안", "공연일 셔틀버스 운영", "공연일 주차 만차 해소를 위해 셔틀버스 제도를 도입해 주세요",
              enhance_draft=True)
    r = routes_of(res, "policy_draft")[0]
    assert r["tier"] == "heavy" and r["model"] == HEAVY_M
    assert res["board_result"]["draft"]["body"] == f"{HEAVY_M} 초안"


def test_heavy_quota_exhausted_degrades_to_light(fake):
    fake(light_board="정책제안", fail={HEAVY_M})
    res = run("정책제안", "공연일 셔틀버스 운영", "공연일 주차 만차 해소를 위해 셔틀버스 제도를 도입해 주세요",
              enhance_draft=True)
    r = routes_of(res, "policy_draft")[0]
    assert r["fallback"] == "heavy→light" and r["ok"]


def test_both_fail_uses_rule_template(fake):
    fake(light_board="정책제안", fail={LIGHT_M, HEAVY_M})
    res = run("정책제안", "공연일 셔틀버스 운영", "공연일 주차 만차 해소를 위해 셔틀버스 제도를 도입해 주세요",
              enhance_draft=True)
    assert res["board_result"]["draft"]["engine"] == "template"
    assert res["analysis"]["reason"].startswith("키워드 기반")


def test_refine_uses_light(fake):
    fake(light_board="고객의 소리")
    res = run("고객의 소리", "주차장 짜증나요!!!", "어제 저녁 남1문 주차장 1시간 대기", refine_tone=True)
    assert routes_of(res, "refine")[0]["tier"] == "light"


# ─────────────────────────── answer 난이도 판단 (단위) ───────────────────────────
class H:
    def __init__(self, cat, score):
        self.metadata, self.score = {"category": cat}, score


def test_route_answer_rules():
    assert router.route_answer("환불 되나요", [H("faq", 0.4)]).tier == "light"
    assert router.route_answer("환불 되나요", [H("faq", 0.4), H("law_rule", 0.3)]).tier == "heavy"
    assert router.route_answer("x" * 401, [H("faq", 0.4)]).tier == "heavy"
    assert router.route_answer("질문", [H("faq", 0.40), H("faq", 0.395), H("faq", 0.39)]).tier == "heavy"


def test_offline_mode_marks_rule(monkeypatch):
    monkeypatch.setattr(gemini, "enabled", False)
    res = run("고객의 소리", "수강료 환불 문의", "개강 후에 취소하면 환불 받을 수 있나요?")
    assert all(r["tier"] == "rule" for r in res["model_routes"])


# ─────────────────────────── Groq 공급자 체인 ───────────────────────────
from app.llm import groq  # noqa: E402


class GroqCalls:
    """가짜 Groq 호출 횟수 기록용."""
    def __init__(self):
        self.calls = 0


@pytest.fixture
def with_groq(monkeypatch):
    def _install(ok=True, order="groq,gemini"):
        fg = GroqCalls()

        async def gen(prompt, schema, **kw):
            fg.calls += 1
            if not ok:
                return None
            return await FakeGemini(light_board="프로그램운영제안").generate_json(prompt, schema, model="groq")
        monkeypatch.setattr(groq, "enabled", True)
        monkeypatch.setattr(groq, "generate_json", gen)
        monkeypatch.setattr(settings.__class__, "llm_provider_order", property(lambda self: order.split(",")))
        return fg
    return _install


def test_groq_first_when_available(fake, with_groq):
    g = fake()
    fg = with_groq(ok=True)
    res = run("프로그램운영제안", "피클볼 강좌", "분당에 피클볼 반 만들어 주세요")
    r = routes_of(res, "analyze")[0]
    assert r["provider"] == "groq" and r["model"].startswith("groq/") and fg.calls >= 1
    assert not [c for c in g.calls if c[1] == "AnalysisOut"]   # Gemini 는 호출하지 않음


def test_groq_failure_falls_back_to_gemini(fake, with_groq):
    fake()
    with_groq(ok=False)
    res = run("프로그램운영제안", "피클볼 강좌", "분당에 피클볼 반 만들어 주세요")
    r = routes_of(res, "analyze")[0]
    assert r["provider"] == "gemini" and r["fallback"] == "groq:light→gemini:light" and r["ok"]


def test_provider_order_gemini_only(fake, with_groq):
    fake()
    fg = with_groq(ok=True, order="gemini")
    res = run("프로그램운영제안", "피클볼 강좌", "분당에 피클볼 반 만들어 주세요")
    assert routes_of(res, "analyze")[0]["provider"] == "gemini" and fg.calls == 0
