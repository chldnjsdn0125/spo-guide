"""기관 보유 과거 민원 이력 적재 테스트 — 실제 기관 CSV 를 흉내 낸 파일로 검증."""
from __future__ import annotations

import pytest

import ingest

# 작성자가 고른 게시판(게시판)과 기관이 최종 처리한 게시판(최종처리게시판)이 다른 행 포함
INSTITUTION_CSV = """접수번호,게시판,최종처리게시판,제목,내용,소관사업장,접수일,공감수,처리상태
A-001,정책제안,프로그램운영제안,피클볼 강좌 개설,분당에 피클볼 반 만들어 주세요. 연락처 010-1234-5678,분당올림픽스포츠센터,2026.11.02,0,답변완료
A-002,고객의소리,고객의 소리,주차장 만차,차량 12가3456 주차를 못 했습니다,올림픽공원,2026/11/05,0,답변완료
A-003,VOC,,샤워실 온수 고장,온수가 안 나와요 hong@example.com,일산올림픽스포츠센터,2026년 11월 7일,0,처리중
A-004,정책 제안,정책제안,모바일 회원증 도입,QR 회원증을 도입해 주세요,본사(경영기획),2026-11-09,12,진행중
A-005,프로그램 운영 제안,프로그램운영제안,,제목 없는 글,분당올림픽스포츠센터,2026-11-10,0,접수
"""


@pytest.fixture
def csv_path(tmp_path):
    p = tmp_path / "국민참여_민원이력_2026.csv"
    p.write_bytes(INSTITUTION_CSV.encode("cp949"))  # 공공기관 CSV 는 cp949 가 흔함
    return p


def test_final_board_column_preferred_as_label(csv_path):
    docs, st = ingest.submission_docs(csv_path)
    assert st["mapping"]["board"] == "최종처리게시판"
    by_id = {d.id: d.metadata for d in docs}
    assert by_id["A-001"]["board"] == "프로그램운영제안"  # 작성자는 정책제안을 골랐지만 교정된 정답 사용


def test_explicit_label_col(csv_path):
    docs, st = ingest.submission_docs(csv_path, label_col="게시판")
    assert {d.id: d.metadata["board"] for d in docs}["A-001"] == "정책제안"
    with pytest.raises(ValueError):
        ingest.submission_docs(csv_path, label_col="없는컬럼")


def test_pii_masked_before_storage(csv_path):
    docs, st = ingest.submission_docs(csv_path)
    text = " ".join(d.text + d.metadata["body"] for d in docs)
    assert "010-1234-5678" not in text and "12가3456" not in text and "hong@example.com" not in text
    assert st["masked"] == 3


def test_board_and_date_normalization(csv_path):
    docs, st = ingest.submission_docs(csv_path)
    m = {d.id: d.metadata for d in docs}
    assert m["A-002"]["board"] == "고객의 소리"
    assert m["A-003"]["board"] == ""            # 최종처리게시판이 비어 있으면 라벨 없음
    assert m["A-002"]["created_at"] == "2026-11-05"
    assert m["A-003"]["created_at"] == "2026-11-07"
    assert m["A-004"]["likes"] == 12
    assert st["skipped"] == 1                    # 제목 없는 행 제외
    assert st["labels"]["(라벨 없음)"] == 1


def test_normalize_board_variants():
    assert ingest.normalize_board("고객의소리") == "고객의 소리"
    assert ingest.normalize_board("VOC") == "고객의 소리"
    assert ingest.normalize_board("프로그램 운영 제안") == "프로그램운영제안"
    assert ingest.normalize_board("전자민원") == ""


def test_raw_history_file_recognized_and_overrides_sample(tmp_path, monkeypatch, csv_path):
    raw, sample = tmp_path / "raw", tmp_path / "sample"
    raw.mkdir(), sample.mkdir()
    (raw / csv_path.name).write_bytes(csv_path.read_bytes())
    (sample / "submissions_seed.json").write_text("[]", encoding="utf-8")
    monkeypatch.setattr(ingest, "RAW_DIR", raw)
    monkeypatch.setattr(ingest, "SAMPLE_DIR", sample)
    tables, subs = ingest.collect("all")
    assert [p.name for p in subs] == [csv_path.name]   # 기관 이력이 샘플 이력을 대체
    assert tables == []                                # 공공데이터 테이블로 오인하지 않음
