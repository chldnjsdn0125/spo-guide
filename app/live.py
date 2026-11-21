"""실시간 공공데이터 — 올림픽공원 실시간 주차현황 (한국체육산업개발 오픈 API, 공공데이터포털 15168686).

- 제공: https://www.ksponco.or.kr/pubData/64 (키 공개, 출력값 parking_sum = 동2·남2·북2 주차장 현재 주차대수)
- 응답 코드: 0000 정상 / 9999 서비스 점검중
- 1분 캐시 (기관 서버 부담 방지), 3초 타임아웃, 실패 시 None → 호출하는 쪽은 실시간 정보 없이 계속 동작
"""
from __future__ import annotations

import logging
import time

from .config import now_kst, settings

log = logging.getLogger("spo.live")

PARKING_URL = "https://www.ksponco.or.kr/online/main/parkingorsApi.do"
PARKING_SOURCE = "한국체육산업개발 실시간 주차현황 API"
_cache: dict[str, tuple[float, dict | None]] = {}
TTL = 60


async def parking_now() -> dict | None:
    """→ {"count": 1027, "at": "14:05", "lots": "동2·남2·북2 주차장", "source": ...} 또는 None"""
    if not settings.live_parking:
        return None
    hit = _cache.get("parking")
    if hit and time.time() - hit[0] < TTL:
        return hit[1]
    result = None
    try:
        import httpx
        async with httpx.AsyncClient(timeout=3) as c:
            r = await c.get(PARKING_URL, params={"apiKey": settings.parking_api_key})
        data = r.json() if r.status_code == 200 else None
        row = data[0] if isinstance(data, list) and data else data if isinstance(data, dict) else None
        if row and str(row.get("parking_sum", "")).isdigit():
            result = {"count": int(row["parking_sum"]), "at": now_kst().strftime("%H:%M"),
                      "lots": "동2·남2·북2 주차장", "source": PARKING_SOURCE}
        else:
            log.info("실시간 주차현황 응답 없음/점검중: %s", str(data)[:80])
    except Exception as e:
        log.warning("실시간 주차현황 조회 실패: %s", e)
    _cache["parking"] = (time.time(), result)
    return result
