"""Safe web datasheet lookup fallback with XML isolation and Safety Guard filtering."""

from __future__ import annotations

import html
import re
from html.parser import HTMLParser
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

import httpx

from ..agents import safety

_DDG_HTML_URL = "https://html.duckduckgo.com/html/"
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
_CAPTCHA_MARKERS = ("g-recaptcha", "cf-turnstile", "hcaptcha", "anomaly-modal", "verify you are human")


class _DdgHtmlParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.items: list[dict[str, str]] = []
        self._in_title = False
        self._in_snippet = False
        self._cur_url = ""
        self._cur_title: list[str] = []
        self._cur_snippet: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls = attr_map.get("class") or ""
        if tag == "a" and "result__a" in cls:
            if self._cur_url and self._cur_title:
                self.items.append({
                    "title": " ".join("".join(self._cur_title).split()),
                    "url": self._cur_url,
                    "snippet": " ".join("".join(self._cur_snippet).split()),
                })
                self._cur_title = []
                self._cur_snippet = []
            self._in_title = True
            self._cur_url = attr_map.get("href") or ""
        elif "result__snippet" in cls:
            self._in_snippet = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_title:
            self._in_title = False
        elif self._in_snippet and tag in {"a", "div", "span"}:
            self._in_snippet = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._cur_title.append(data)
        elif self._in_snippet:
            self._cur_snippet.append(data)

    def close(self) -> None:
        super().close()
        if self._cur_url and self._cur_title:
            self.items.append({
                "title": " ".join("".join(self._cur_title).split()),
                "url": self._cur_url,
                "snippet": " ".join("".join(self._cur_snippet).split()),
            })
            self._cur_title = []
            self._cur_snippet = []


def _resolve_safe_url(raw_href: str) -> str | None:
    href = unquote(raw_href.strip())
    parsed = urlsplit(href)
    if parsed.path.startswith("/l/") or "duckduckgo.com/l/" in href:
        qs = parse_qs(parsed.query)
        target = (qs.get("uddg") or [""])[0]
        if target:
            href = unquote(target)
            parsed = urlsplit(href)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    return href


_ELECTRONICS_KEYWORDS = (
    "datasheet",
    "pinout",
    "absolute maximum",
    "forward voltage",
    "forward current",
    "collector",
    "emitter",
    "voltage",
    "current",
    "regulator",
    "microcontroller",
    "transistor",
    "diode",
    "capacitor",
    "resistor",
    "relay",
    "schematic",
    ".pdf",
)


def _matches_component_token(component_name: str, text: str) -> bool:
    raw = component_name.strip().casefold()
    if not raw:
        return False
    compact = re.sub(r"[^0-9a-zа-я]", "", raw)
    text_cf = text.casefold()
    text_compact = re.sub(r"[^0-9a-zа-я]", "", text_cf)
    token_ok = raw in text_cf or (len(compact) >= 3 and compact in text_compact)
    return token_ok and any(kw in text_cf for kw in _ELECTRONICS_KEYWORDS)


def format_web_results_xml(results: list[dict[str, Any]]) -> str:
    """Wrap web snippets inside escaped <web_result> isolation tags."""
    if not results:
        return '<web_result source="none">Данные по компоненту в сети не найдены.</web_result>'
    blocks = []
    for item in results:
        src = html.escape(str(item.get("url") or "unknown"))
        title = html.escape(str(item.get("title") or ""), quote=False)
        snippet = html.escape(str(item.get("snippet") or ""), quote=False)
        body = f"{title}: {snippet}" if title else snippet
        blocks.append(f'<web_result source="{src}">\n{body}\n</web_result>')
    return "\n".join(blocks)


async def search_web_datasheet(
    component_name: str,
    query_params: str = "",
    *,
    timeout: float = 5.0,
    max_results: int = 3,
) -> dict[str, Any]:
    """Search public web results for component datasheet ratings/pinout when local RAG misses."""
    comp = " ".join(component_name.split())
    extra = " ".join(query_params.split())
    if not comp:
        return {
            "status": "error",
            "found": False,
            "component": "",
            "results": [],
            "flagged_count": 0,
            "wrapped_xml": format_web_results_xml([]),
            "note": "Не указано имя компонента для поиска.",
        }

    if not safety.inspect("user_input", f"{comp} {extra}").is_safe:
        return {
            "status": "blocked",
            "found": False,
            "component": comp,
            "results": [],
            "flagged_count": 1,
            "wrapped_xml": '<web_result source="blocked">Поисковый запрос заблокирован проверкой безопасности.</web_result>',
            "note": "Запрос отклонён фильтром безопасности.",
        }

    search_query = f'"{comp}" datasheet {extra}'.strip()
    try:
        async with httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=True,
            headers={"User-Agent": _USER_AGENT},
        ) as client:
            resp = await client.get(_DDG_HTML_URL, params={"q": search_query})
    except (httpx.HTTPError, TimeoutError) as exc:
        return {
            "status": "unavailable",
            "found": False,
            "component": comp,
            "results": [],
            "flagged_count": 0,
            "wrapped_xml": format_web_results_xml([]),
            "note": f"Веб-поиск даташита недоступен ({type(exc).__name__}).",
        }

    body_text = resp.text
    if resp.status_code != 200 or any(marker in body_text.casefold() for marker in _CAPTCHA_MARKERS):
        return {
            "status": "unavailable",
            "found": False,
            "component": comp,
            "results": [],
            "flagged_count": 0,
            "wrapped_xml": format_web_results_xml([]),
            "note": f"Поисковый сервис вернул статус {resp.status_code} или антибот-проверку; обход не выполняется.",
        }

    parser = _DdgHtmlParser()
    parser.feed(body_text)
    parser.close()

    safe_results: list[dict[str, Any]] = []
    flagged_count = 0
    for item in parser.items:
        url = _resolve_safe_url(item["url"])
        if url is None:
            continue
        title = item["title"]
        snippet = item["snippet"]
        combined = f"{title} {snippet} {url}"
        if not safety.inspect("web", combined).is_safe:
            flagged_count += 1
            continue
        if not _matches_component_token(comp, combined):
            continue
        safe_results.append({
            "title": title[:200],
            "url": url,
            "snippet": snippet[:500],
            "wrapped": format_web_results_xml([{"url": url, "title": title[:200], "snippet": snippet[:500]}]),
        })
        if len(safe_results) >= max_results:
            break

    return {
        "status": "ok" if safe_results else "not_found",
        "found": bool(safe_results),
        "component": comp,
        "results": safe_results,
        "flagged_count": flagged_count,
        "wrapped_xml": format_web_results_xml(safe_results),
        "note": (
            f"Найдено источников: {len(safe_results)}."
            if safe_results
            else f"Данные по компоненту {comp} в открытых источниках не найдены."
        ),
    }
