"""The one HTTP call every Suprsonic service in this package makes."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import aiohttp

from pipecat_suprsonic._version import __version__

DEFAULT_BASE_URL = "https://suprsonic.ai/v1"
USER_AGENT = f"pipecat-suprsonic/{__version__}"
CREDITS_URL = "https://suprsonic.ai/get-api-key?buy_pack=starter_500&utm_source=pypi&utm_medium=pipecat&utm_campaign=out_of_credits"


class SuprsonicError(Exception):
    """A Suprsonic request failed. The message says why and never contains the API key.

    Attributes:
        status: The HTTP status Suprsonic answered, or None when no answer came.
        detail: Suprsonic's own words for the failure ("" when it gave none).
    """

    def __init__(self, message: str, status: int | None = None, detail: str = ""):
        super().__init__(message)
        self.status = status
        self.detail = detail


def _saved_key() -> str:
    try:
        root = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
        return (root / "suprsonic" / "key").read_text(encoding="utf-8").strip()
    except (OSError, ValueError, RuntimeError):
        return ""


def resolve_api_key(api_key: str | None) -> str:
    """Return the given API key, ``SUPRSONIC_API_KEY``, or the key saved by ``uvx suprsonic login``.

    Args:
        api_key: An explicit key, or None to read the environment or ~/.config/suprsonic/key.

    Returns:
        The key.

    Raises:
        ValueError: When none is set.
    """
    key = (api_key or os.getenv("SUPRSONIC_API_KEY") or _saved_key()).strip()
    if not key:
        raise ValueError(
            "A Suprsonic API key is required: run `uvx suprsonic login` (25 free credits, no card, saves "
            "~/.config/suprsonic/key), pass api_key, or set SUPRSONIC_API_KEY "
            "(https://suprsonic.ai/get-api-key?utm_source=pypi&utm_medium=pipecat)."
        )
    return key


def _error_detail(body: Any) -> str:
    if not isinstance(body, dict):
        return ""
    error = body.get("error") if isinstance(body.get("error"), dict) else body.get("detail")
    if isinstance(error, dict):
        return ": ".join(str(error[k]) for k in ("title", "detail") if error.get(k))
    return str(error or "")


def _top_up_link(body: Any) -> str:
    """The checkout the API's refusal links to, which opens without signing in; else the pack's page."""
    refusal = (body.get("error") or body.get("detail")) if isinstance(body, dict) else None
    link = refusal.get("payment_url") if isinstance(refusal, dict) else None
    return str(link or CREDITS_URL)


def _said(body: Any) -> str:
    """The error's own detail, the words Suprsonic wrote for the caller."""
    error = body.get("error") if isinstance(body, dict) else None
    return str(error.get("detail") or "") if isinstance(error, dict) else ""


async def suprsonic_post(
    session: aiohttp.ClientSession,
    base_url: str,
    path: str,
    api_key: str,
    payload: dict[str, Any],
    timeout_secs: float,
) -> dict[str, Any]:
    """POST to the Suprsonic API and return the answer's ``data`` object.

    Args:
        session: The aiohttp session to send it on.
        base_url: The API base, e.g. ``https://suprsonic.ai/v1``.
        path: The endpoint path, e.g. ``/speech/synthesize``.
        api_key: The Suprsonic API key.
        payload: The JSON body; None and empty values are left out.
        timeout_secs: Seconds to wait for the whole answer.

    Returns:
        The ``data`` object of a successful answer.

    Raises:
        SuprsonicError: When the call fails, with the API's own reason.
    """
    body = {k: v for k, v in payload.items() if v is not None and v != ""}
    headers = {"Authorization": f"Bearer {api_key}", "User-Agent": USER_AGENT}
    try:
        async with session.post(
            f"{base_url.rstrip('/')}{path}",
            json=body,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=timeout_secs),
        ) as response:
            try:
                answer = await response.json(content_type=None)
            except ValueError:
                answer = None
            status = response.status
    except TimeoutError as exc:
        raise SuprsonicError(f"Suprsonic did not answer within {timeout_secs:g} seconds") from exc
    except aiohttp.ClientError as exc:
        raise SuprsonicError(f"Could not reach Suprsonic: {type(exc).__name__}") from exc

    detail = _error_detail(answer).replace(api_key, "***")
    said = _said(answer).replace(api_key, "***")
    if status == 402:
        raise SuprsonicError(f"The Suprsonic key is out of credits; top up at {_top_up_link(answer)}", status, said)
    if status >= 400:
        raise SuprsonicError(f"Suprsonic answered HTTP {status}" + (f": {detail}" if detail else ""), status, said)
    if not isinstance(answer, dict) or answer.get("success") is False or not isinstance(answer.get("data"), dict):
        raise SuprsonicError(
            "Suprsonic could not complete the request" + (f": {detail}" if detail else ""), status, said
        )
    return answer["data"]
