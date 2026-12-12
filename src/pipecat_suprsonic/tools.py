"""Suprsonic tools a voice agent's LLM calls mid-conversation: web answers, places, pages, companies, emails."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

import aiohttp
from loguru import logger
from pipecat.services.llm_service import FunctionCallParams

from pipecat_suprsonic._client import DEFAULT_BASE_URL, SuprsonicError, resolve_api_key, suprsonic_post

if TYPE_CHECKING:
    from pipecat.adapters.llm.schemas.direct_function import DirectFunction
    from pipecat.adapters.llm.schemas.function_schema import FunctionSchema

TOOL_NAMES = ("web_search", "find_places", "read_web_page", "lookup_company", "verify_email")


class SuprsonicTools:
    """Live web data for a voice agent, as Pipecat direct functions.

    Pass :attr:`functions` (or :meth:`select`) to ``LLMContext(tools=...)``. Each tool answers with a short JSON
    object the LLM can speak from, or ``{"error": ...}`` when Suprsonic could not answer, so the agent can say so.

    Example::

        tools = SuprsonicTools(aiohttp_session=session)
        context = LLMContext(tools=tools.select("web_search", "find_places"))

    Credits per call (failed calls cost nothing): web_search 2, find_places 2, read_web_page 1 (fast) or 2,
    lookup_company 3, verify_email 1.
    """

    def __init__(
        self,
        *,
        aiohttp_session: aiohttp.ClientSession,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        country: str = "us",
        page_mode: str = "standard",
        max_page_chars: int = 4000,
        timeout_secs: float = 45.0,
    ):
        """Initialize the tools.

        Args:
            aiohttp_session: Shared aiohttp session for the HTTP requests.
            api_key: Suprsonic API key. Defaults to the ``SUPRSONIC_API_KEY`` environment variable.
            base_url: Suprsonic API base URL.
            country: Two-letter country code for search results.
            page_mode: How read_web_page reads a page: ``fast`` (plain HTTP), ``standard`` (renders
                JavaScript) or ``thorough`` (anti-bot sites).
            max_page_chars: Characters of a page's Markdown handed to the LLM.
            timeout_secs: Seconds to wait for one tool call.
        """
        self._api_key = resolve_api_key(api_key)
        self._session = aiohttp_session
        self._base_url = base_url
        self._country = country
        self._page_mode = page_mode
        self._max_page_chars = max_page_chars
        self._timeout_secs = timeout_secs

    @property
    def functions(self) -> list[FunctionSchema | DirectFunction]:
        """Every tool, as direct functions for ``LLMContext(tools=...)``."""
        return self.select(*TOOL_NAMES)

    def select(self, *names: str) -> list[FunctionSchema | DirectFunction]:
        """Some of the tools, by name.

        Args:
            *names: Tool names from ``web_search``, ``find_places``, ``read_web_page``, ``lookup_company``
                and ``verify_email``.

        Returns:
            The chosen tools as direct functions.
        """
        unknown = [n for n in names if n not in TOOL_NAMES]
        if unknown:
            raise ValueError(f"Unknown Suprsonic tools: {', '.join(unknown)} (choose from {', '.join(TOOL_NAMES)})")
        return [getattr(self, name) for name in names]

    async def _call(
        self, params: FunctionCallParams, path: str, payload: dict[str, Any], shape: Callable[[dict], dict]
    ):
        try:
            data = await suprsonic_post(self._session, self._base_url, path, self._api_key, payload, self._timeout_secs)
            result = shape(data)
        except SuprsonicError as e:
            logger.warning(f"Suprsonic tool {params.function_name} failed: {e}")
            result = {"error": str(e)}
        await params.result_callback(result)

    async def web_search(self, params: FunctionCallParams, query: str):
        """Search the web and get a short written answer with its sources.

        Use it for current facts, news, prices or anything you do not know.

        Args:
            query: What to look up, as a search query.
        """
        await self._call(
            params,
            "/search",
            {"query": query, "mode": "ai", "country": self._country, "num_results": 5},
            _answer,
        )

    async def find_places(self, params: FunctionCallParams, query: str):
        """Find places on Google Maps (shops, restaurants, offices) with address, rating, phone and opening hours.

        Args:
            query: What and where, e.g. "coffee near Union Square San Francisco".
        """
        await self._call(
            params,
            "/search",
            {"query": query, "mode": "serp", "vertical": "maps", "country": self._country},
            _places,
        )

    async def read_web_page(self, params: FunctionCallParams, url: str):
        """Read a web page and get its main text. Use it when the user names a page or a result needs more detail.

        Args:
            url: The full address of the page, starting with https://.
        """
        await self._call(
            params,
            "/scrape",
            {"url": url, "mode": self._page_mode, "output": "markdown", "main_content_only": True},
            lambda data: _page(data, self._max_page_chars),
        )

    async def lookup_company(self, params: FunctionCallParams, domain: str):
        """Look up a company by its website domain: what it does, industry, size, founding year and headquarters.

        Args:
            domain: The company's website domain, e.g. "stripe.com".
        """
        await self._call(params, "/companies/find", {"domain": domain}, _company)

    async def verify_email(self, params: FunctionCallParams, email: str):
        """Check whether an email address exists and can receive mail.

        Args:
            email: The email address to check.
        """
        await self._call(params, "/emails/verify", {"email": email}, _email)


def _first(items: Iterable[Any], n: int) -> list[dict]:
    return [item for item in items if isinstance(item, dict)][:n]


def _answer(data: dict) -> dict:
    results = _first(data.get("organic_results") or [], 3)
    answer = str(data.get("answer") or "")
    if answer:
        return {"answer": answer, "sources": [r.get("title") or r.get("url") for r in results]}
    return {"results": [{"title": r.get("title"), "snippet": r.get("snippet")} for r in results]}


def _places(data: dict) -> dict:
    keep = ("title", "address", "rating", "rating_count", "type", "phone", "website", "opening_hours")
    return {
        "places": [
            {k: p[k] for k in keep if p.get(k) is not None} for p in _first(data.get("organic_results") or [], 5)
        ]
    }


def _page(data: dict, limit: int) -> dict:
    content = str(data.get("content") or "")
    return {"title": data.get("title"), "content": content[:limit], "truncated": len(content) > limit}


def _company(data: dict) -> dict:
    keep = (
        "company_name",
        "domain",
        "description",
        "industry",
        "company_size",
        "employees",
        "founded_year",
        "headquarters",
    )
    return {k: data[k] for k in keep if data.get(k) is not None}


def _email(data: dict) -> dict:
    keep = ("email", "status", "sub_status", "is_free_email", "did_you_mean")
    return {k: data[k] for k in keep if data.get(k) not in (None, "")}
