"""실시간 정보 — ① 올림픽공원 실시간 주차현황 (한국체육산업개발 오픈 API, 공공데이터포털 15168686)
              ② 사업장 날씨·미세먼지 (Open-Meteo, 키 없음 · 사업장 고정 좌표만 전송, 사용자 정보 전송 없음)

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


# ─────────────────────────── 날씨 ───────────────────────────
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_SOURCE = "Open-Meteo 날씨 API"
# 사업장 대표 좌표 (날씨 조회용 — 동네 단위 정확도면 충분)
SITE_COORDS = {
    "올림픽공원": (37.5208, 127.1214),
    "미사경정공원": (37.5650, 127.1900),
    "일산올림픽스포츠센터": (37.6760, 126.7500),
    "분당올림픽스포츠센터": (37.4110, 127.1280),
}
SITE_ALIAS = {"올림픽수영장": "올림픽공원", "올림픽공원스포츠센터": "올림픽공원", "지샘터도서관": "올림픽공원"}
WMO = {0: "맑음", 1: "대체로 맑음", 2: "구름 조금", 3: "흐림", 45: "안개", 48: "안개", 51: "약한 이슬비", 53: "이슬비",
       55: "강한 이슬비", 61: "약한 비", 63: "비", 65: "강한 비", 66: "어는 비", 67: "어는 비", 71: "약한 눈", 73: "눈",
       75: "강한 눈", 77: "싸락눈", 80: "약한 소나기", 81: "소나기", 82: "강한 소나기", 85: "약한 눈 소나기",
       86: "눈 소나기", 95: "뇌우", 96: "우박 동반 뇌우", 99: "우박 동반 뇌우"}
WEATHER_TTL = 600


def _pm_grade(pm10: float | None, pm25: float | None) -> str:
    """환경부 기준 등급 (미세먼지 PM10 / 초미세먼지 PM2.5)."""
    def g(v, cuts):
        if v is None:
            return None
        return next((n for c, n in zip(cuts, ("좋음", "보통", "나쁨")) if v <= c), "매우나쁨")
    a, b = g(pm10, (30, 80, 150)), g(pm25, (15, 35, 75))
    return " / ".join(x for x in (a and f"미세먼지 {a}({pm10:.0f}㎍/㎥)", b and f"초미세먼지 {b}({pm25:.0f}㎍/㎥)") if x)


async def weather_now(site: str | None = None) -> dict | None:
    """→ {"site", "at", "now", "today", "tomorrow", "air", "source"} 또는 None"""
    if not settings.live_weather:
        return None
    site = SITE_ALIAS.get(site or "", site) if site in SITE_COORDS or site in SITE_ALIAS else "올림픽공원"
    key = f"weather:{site}"
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < WEATHER_TTL:
        return hit[1]
    lat, lon = SITE_COORDS[site]
    result = None
    try:
        import httpx
        async with httpx.AsyncClient(timeout=4) as c:
            w = await c.get(WEATHER_URL, params={
                "latitude": lat, "longitude": lon, "timezone": "Asia/Seoul", "forecast_days": 2,
                "current": "temperature_2m,apparent_temperature,relative_humidity_2m,precipitation,weather_code,wind_speed_10m",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "wind_speed_unit": "ms"})
            try:
                a = await c.get(AIR_URL, params={"latitude": lat, "longitude": lon, "timezone": "Asia/Seoul",
                                                 "current": "pm10,pm2_5"})
                air = a.json().get("current", {}) if a.status_code == 200 else {}
            except Exception:
                air = {}
        d = w.json() if w.status_code == 200 else None
        if d and "current" in d:
            cur, day = d["current"], d.get("daily", {})

            def daily(i: int) -> str:
                try:
                    return (f"{WMO.get(day['weather_code'][i], '')}, 최저 {day['temperature_2m_min'][i]:.0f}℃ / "
                            f"최고 {day['temperature_2m_max'][i]:.0f}℃, 강수확률 {day['precipitation_probability_max'][i]}%")
                except (KeyError, IndexError, TypeError):
                    return ""
            result = {
                "site": site, "at": now_kst().strftime("%H:%M"),
                "now": (f"{WMO.get(cur.get('weather_code'), '')}, 기온 {cur['temperature_2m']:.1f}℃"
                        f"(체감 {cur['apparent_temperature']:.1f}℃), 습도 {cur['relative_humidity_2m']}%, "
                        f"바람 {cur['wind_speed_10m']:.1f}m/s, 현재 강수량 {cur['precipitation']}mm"),
                "today": daily(0), "tomorrow": daily(1),
                "air": _pm_grade(air.get("pm10"), air.get("pm2_5")),
                "source": WEATHER_SOURCE,
            }
    except Exception as e:
        log.warning("날씨 조회 실패: %s", e)
    _cache[key] = (time.time(), result)
    return result
