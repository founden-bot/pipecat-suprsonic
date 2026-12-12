"""The one HTTP call every Suprsonic service in this package makes."""

from __future__ import annotations

import os
from typing import Any

import aiohttp

from pipecat_suprsonic._version import __version__

DEFAULT_BASE_URL = "https://suprsonic.ai/v1"
USER_AGENT = f"pipecat-suprsonic/{__version__}"
CREDITS_URL = "https://suprsonic.ai/get-api-key?buy_pack=starter_500&utm_source=pypi&utm_medium=pipecat&utm_campaign=out_of_credits"


class SuprsonicError(Exception):
    """A Suprsonic request failed. The message says why and never contains the API key."""


def resolve_api_key(api_key: str | None) -> str:
    """Return the given API key, or ``SUPRSONIC_API_KEY`` from the environment.

    Args:
        api_key: An explicit key, or None to read the environment.

    Returns:
        The key.

    Raises:
        ValueError: When neither is set.
    """
    key = api_key or os.getenv("SUPRSONIC_API_KEY", "")
    if not key:
        raise ValueError(
            "A Suprsonic API key is required: pass api_key or set SUPRSONIC_API_KEY "
            "(get one with free credits at https://suprsonic.ai/get-api-key)."
        )
    return key


def _error_detail(body: Any) -> str:
    if not isinstance(body, dict):
        return ""
    error = body.get("error") if isinstance(body.get("error"), dict) else body.get("detail")
    if isinstance(error, dict):
        return ": ".join(str(error[k]) for k in ("title", "detail") if error.get(k))
    return str(error or "")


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
    if status == 402:
        raise SuprsonicError(f"The Suprsonic key is out of credits; top up at {CREDITS_URL}")
    if status >= 400:
        raise SuprsonicError(f"Suprsonic answered HTTP {status}" + (f": {detail}" if detail else ""))
    if not isinstance(answer, dict) or answer.get("success") is False or not isinstance(answer.get("data"), dict):
        raise SuprsonicError("Suprsonic could not complete the request" + (f": {detail}" if detail else ""))
    return answer["data"]
