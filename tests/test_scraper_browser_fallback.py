from unittest.mock import Mock

import scrape_update_data as scraper


def test_fotmob_browser_falls_back_to_direct_api_when_chrome_disconnects(monkeypatch):
    driver = Mock()
    driver.get_cookies.side_effect = ConnectionError("Chrome session closed")
    monkeypatch.setattr(scraper.uc, "Chrome", lambda **kwargs: driver)

    response = Mock(status_code=200)
    response.json.return_value = {"fixtures": {"allMatches": []}}
    session = Mock()
    session.headers = {}
    session.get.return_value = response
    monkeypatch.setattr(scraper.requests, "Session", lambda: session)

    with scraper.FotMobBrowser() as browser:
        assert browser.fetch_json("/api/data/leagues?id=47") == response.json.return_value

    assert session.headers["User-Agent"] == scraper.HEADERS["User-Agent"]
    driver.quit.assert_called_once()


def test_api_401_falls_back_to_page_embedded_json(monkeypatch):
    # FotMob's /api/data endpoints need a signed x-mas header since Dec 2026;
    # the public page embeds the same payload in __NEXT_DATA__.
    payload = {"general": {"matchId": "1"}, "content": {"playerStats": {}}}
    page = ('<html><script id="__NEXT_DATA__" type="application/json" crossorigin="anonymous">'
            '{"props":{"pageProps":' + __import__("json").dumps({**payload, "ssr": True}) + '}}'
            '</script></html>')
    calls = []

    def get(url, timeout=None):
        calls.append(url)
        return Mock(status_code=401) if "/api/" in url else Mock(status_code=200, text=page)

    browser = object.__new__(scraper.FotMobBrowser)
    browser._session = Mock(get=get)
    assert browser.fetch_match_json(1) == payload
    assert calls[-1] == "https://www.fotmob.com/match/1"
    assert scraper.FotMobBrowser._page_for_api("/api/data/leagues?id=47&season=2025/2026") == \
        "/leagues/47/fixtures/x?season=2025%2F2026"
