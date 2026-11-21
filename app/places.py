"""사업장 위치·찾아오는 길 (챗봇 '위치 질문'에 붙이는 확인된 정보).

출처: 한국체육산업개발 누리집 각 사업장 '오시는 길' 페이지 (2026-11-22 확인)
주소·교통편은 사실 정보라 그대로 옮김. 바뀔 수 있으므로 답변에 공식 누리집 확인을 함께 안내한다.
"""
from __future__ import annotations

import re

PLACES: dict[str, dict] = {
    "올림픽공원": {
        "keys": ["올림픽공원", "공원"],
        "addr": "서울특별시 송파구 올림픽로 424",
        "transit": "지하철 5·9호선 올림픽공원역 3·4번 출구 / 8호선 몽촌토성역 1번 출구 / 9호선 한성백제역 2번 출구",
        "url": "https://www.ksponco.or.kr/olympicpark/menu.es?mid=a20109000000",
    },
    "올림픽수영장": {
        "keys": ["올림픽수영장", "올림픽 수영장", "수영장"],
        "addr": "서울특별시 송파구 올림픽로 424 올림픽공원 내 올림픽수영장",
        "transit": "지하철 5·9호선 올림픽공원역 3·4번 출구 / 8호선 몽촌토성역 1번 출구 / 9호선 한성백제역 2번 출구",
        "url": "https://www.ksponco.or.kr/sports/menu.es?mid=a50505000000",
    },
    "올림픽공원스포츠센터": {
        "keys": ["올림픽공원스포츠센터", "올림픽스포츠센터", "올림픽센터", "올림픽공원 스포츠센터"],
        "addr": "서울특별시 송파구 올림픽로 424 올림픽체조경기장(KSPO DOME) 내, 1-2문 출입",
        "transit": "지하철 5·9호선 올림픽공원역 3·4번 출구 / 8호선 몽촌토성역 1번 출구 / 9호선 한성백제역 2번 출구",
        "url": "https://www.ksponco.or.kr/sports/menu.es?mid=a60505000000",
    },
    "일산올림픽스포츠센터": {
        "keys": ["일산", "고양"],
        "addr": "경기도 고양시 일산동구 중앙로 1182",
        "transit": "지하철 3호선(일산선) 마두역 6번 출구 (지하통로 연결)",
        "url": "https://www.ksponco.or.kr/sports/menu.es?mid=a90505000000",
    },
    "분당올림픽스포츠센터": {
        "keys": ["분당", "성남", "서현"],
        "addr": "경기도 성남시 분당구 중앙공원로 35",
        "transit": "수인분당선 서현역 2번 출구 방향 AK플라자 3번 출구에서 도보 10분 / 시내버스 520번 / 마을버스 3-1·3-2번(도보 1분)",
        "url": "https://www.ksponco.or.kr/sports/menu.es?mid=b10505000000",
    },
    "미사경정공원": {
        "keys": ["미사", "경정"],
        "addr": "경기도 하남시 미사대로 505 (신장동)",
        "transit": ("5호선 하남풍산역 2번 출구 도보 15분 / 5호선 미사역 2번 출구 → 마을버스 10번 → 나룰도서관 하차 후 도보 5분 / "
                    "천호역 6번 출구 → 112-5번 버스 → 미사리 경정장 하차"),
        "url": "https://www.ksponco.or.kr/boatracepark/menu.es?mid=b40105000000",
    },
    "지샘터도서관": {
        "keys": ["지샘터", "도서관"],
        "addr": "서울특별시 송파구 올림픽로 424(방이동) 스포츠비즈홀 1층",
        "transit": "지하철 5·9호선 올림픽공원역 3·4번 출구 / 8호선 몽촌토성역 1번 출구 / 9호선 한성백제역 2번 출구",
        "url": "https://www.ksponco.or.kr/lib/menu.es?mid=b30103000000",
    },
}
# 구체적인 이름을 먼저 본다 ('올림픽공원스포츠센터'가 '올림픽공원'으로 잡히지 않도록)
# (일산·분당을 먼저 — '분당올림픽스포츠센터'에 '올림픽스포츠센터'가 들어 있음)
ORDER = ["일산올림픽스포츠센터", "분당올림픽스포츠센터", "올림픽공원스포츠센터", "올림픽수영장", "지샘터도서관",
         "미사경정공원", "올림픽공원"]
LOCATION_RE = re.compile(r"위치|어디|주소|가는\s*길|오시는|찾아가|어떻게\s*가|가려면|지하철|버스|몇\s*번\s*출구|역에서|교통")
SOURCE = "한국체육산업개발 누리집 오시는 길"


def site_in(text: str) -> str | None:
    return next((n for n in ORDER if any(k in text for k in PLACES[n]["keys"])), None)


def location_info(text: str) -> tuple[str, list[dict]] | None:
    """위치 질문이면 ([위치 안내] 문단, 출처 목록), 아니면 None."""
    if not LOCATION_RE.search(text):
        return None
    site = site_in(text)
    names = [site] if site else ORDER
    lines = ["[위치 안내] (출처: 한국체육산업개발 누리집 '오시는 길')"]
    for n in names:
        p = PLACES[n]
        lines.append(f"- {n}: 주소 {p['addr']} · 대중교통 {p['transit']} · 안내 페이지 {p['url']}")
    srcs = [{"title": f"{n} 오시는 길", "category": "위치 안내", "source": SOURCE} for n in names[:3]]
    return "\n".join(lines), srcs
