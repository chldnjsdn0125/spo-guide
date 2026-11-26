"""테스트 격리.

- 기본: 메모리 저장소 (DB 불필요)
- TEST_DATABASE_URL 이 있으면 그 Postgres(+pgvector)로 실행 — Neon 테스트 브랜치 등.
  ⚠ 지정한 DB 의 documents/embeddings 데이터를 지우고 다시 적재하므로 운영 DB 를 넣지 말 것.
- .env 에 Gemini 키가 있어도 테스트는 오프라인 + 가짜 Gemini 로만 동작.

app 모듈이 import 되기 전에 환경변수를 바꿔야 하므로 conftest 최상단에서 설정한다.
"""
from __future__ import annotations

import asyncio
import os

os.environ["DATABASE_URL"] = os.environ.get("TEST_DATABASE_URL", "")
os.environ["POSTGRES_URL"] = ""
os.environ["EMBED_BACKEND"] = "local"
os.environ["GEMINI_API_KEY"] = ""
os.environ["GOOGLE_API_KEY"] = ""
os.environ["GROQ_API_KEY"] = ""          # 테스트는 실제 Groq 호출도 하지 않음
os.environ["LLM_PROVIDER_ORDER"] = ""
os.environ["LIVE_WEATHER"] = "off"       # 테스트는 날씨 API 를 호출하지 않음
os.environ["LIVE_PARKING"] = "off"       # 테스트는 실시간 API 를 호출하지 않음
os.environ["LOST_API_KEY"] = ""          # 테스트는 유실물 API 를 호출하지 않음
os.environ["CRON_SECRET"] = ""
os.environ["RATE_LIMIT"] = "off"         # 횟수 제한은 전용 테스트에서만 켬
os.environ["ADMIN_PASSWORD"] = "test-admin-pw"

import pytest  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def seeded_db():
    import ingest
    import seed_data

    seed_data.generate()
    asyncio.run(ingest.run(source="sample", backend="local", reset=True))
    yield
