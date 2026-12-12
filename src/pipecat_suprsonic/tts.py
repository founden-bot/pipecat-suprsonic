"""Suprsonic text-to-speech for Pipecat, over Suprsonic's HTTP speech API."""

from __future__ import annotations

import base64
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass
from typing import Literal

import aiohttp
from loguru import logger
from pipecat.frames.frames import ErrorFrame, Frame
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.utils.tracing.service_decorators import traced_tts

from pipecat_suprsonic._client import DEFAULT_BASE_URL, SuprsonicError, resolve_api_key, suprsonic_post

# The raw PCM rates Suprsonic's speech API produces. Audio for a pipeline running at another rate is asked for at
# 24000 Hz and resampled as it plays.
PCM_SAMPLE_RATES = (8000, 16000, 24000)
FALLBACK_SAMPLE_RATE = 24000

Provider = Literal["auto", "deepgram", "elevenlabs"]


@dataclass
class SuprsonicTTSSettings(TTSSettings):
    """Runtime-updatable settings for SuprsonicHttpTTSService.

    Parameters:
        voice: A Deepgram Aura voice model (e.g. ``aura-2-thalia-en``) when the provider is ``auto`` or
            ``deepgram``, or an ElevenLabs voice ID when it is ``elevenlabs``.
    """


class SuprsonicHttpTTSService(TTSService):
    """Suprsonic text-to-speech over HTTP.

    Each sentence is sent to Suprsonic's speech API (``POST /v1/speech/synthesize``), which answers raw 16-bit
    mono PCM from Deepgram Aura, with ElevenLabs as the fallback when Deepgram fails (``provider="auto"``). The
    same Suprsonic key also pays for speech-to-text (:class:`SuprsonicSTTService`) and for the web search,
    page reading, company and email tools of :class:`SuprsonicTools`.

    Example::

        tts = SuprsonicHttpTTSService(
            aiohttp_session=session,
            settings=SuprsonicHttpTTSService.Settings(voice="aura-2-thalia-en"),
        )
    """

    Settings = SuprsonicTTSSettings

    def __init__(
        self,
        *,
        aiohttp_session: aiohttp.ClientSession,
        api_key: str | None = None,
        provider: Provider = "auto",
        base_url: str = DEFAULT_BASE_URL,
        sample_rate: int | None = None,
        timeout_secs: float = 30.0,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the Suprsonic TTS service.

        Args:
            aiohttp_session: Shared aiohttp session for the HTTP requests.
            api_key: Suprsonic API key. Defaults to the ``SUPRSONIC_API_KEY`` environment variable.
            provider: ``auto`` (Deepgram Aura, then ElevenLabs), ``deepgram`` or ``elevenlabs``.
            base_url: Suprsonic API base URL.
            sample_rate: Output sample rate in Hz. If None, uses the pipeline's rate.
            timeout_secs: Seconds to wait for one sentence's audio.
            settings: Runtime-updatable settings (the voice).
            **kwargs: Additional arguments passed to the parent TTSService.
        """
        default_settings = self.Settings(model=None, voice="aura-2-thalia-en", language=None)
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            sample_rate=sample_rate,
            push_start_frame=True,
            push_stop_frames=True,
            settings=default_settings,
            **kwargs,
        )

        self._api_key = resolve_api_key(api_key)
        self._session = aiohttp_session
        self._provider: Provider = provider
        self._base_url = base_url
        self._timeout_secs = timeout_secs

    def can_generate_metrics(self) -> bool:
        """Check if the service can generate metrics.

        Returns:
            True, as the service reports time to first byte and usage.
        """
        return True

    def _request_sample_rate(self) -> int:
        """The PCM rate to ask Suprsonic for: the pipeline's own when Suprsonic makes it, else 24000 Hz."""
        return self.sample_rate if self.sample_rate in PCM_SAMPLE_RATES else FALLBACK_SAMPLE_RATE

    def _request_body(self, text: str) -> dict:
        voice = self._settings.voice if isinstance(self._settings.voice, str) else None
        body: dict = {
            "text": text,
            "encoding": "linear16",
            "sample_rate": self._request_sample_rate(),
            "provider": self._provider,
        }
        body["voice_id" if self._provider == "elevenlabs" else "voice_model"] = voice
        return body

    async def _chunks(self, audio: bytes) -> AsyncIterator[bytes]:
        for start in range(0, len(audio), self.chunk_size):
            yield audio[start : start + self.chunk_size]

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        """Generate speech for one piece of text.

        Args:
            text: The text to speak (Suprsonic takes up to 2,000 characters a call).
            context_id: The context ID the audio frames belong to.

        Yields:
            Frame: Audio frames of the speech, or an ErrorFrame when Suprsonic could not produce it.
        """
        logger.debug(f"{self}: Generating TTS [{text}]")
        try:
            await self.start_ttfb_metrics()
            data = await suprsonic_post(
                self._session,
                self._base_url,
                "/speech/synthesize",
                self._api_key,
                self._request_body(text),
                self._timeout_secs,
            )
            if data.get("format") != "linear16":
                raise SuprsonicError(f"Suprsonic answered {data.get('format')!r} audio instead of linear16")
            audio = base64.b64decode(data.get("audio_base64") or "")
            await self.start_tts_usage_metrics(text)
            async for frame in self._stream_audio_frames_from_iterator(
                self._chunks(audio),
                in_sample_rate=int(data.get("sample_rate") or self._request_sample_rate()),
                context_id=context_id,
            ):
                await self.stop_ttfb_metrics()
                yield frame
        except SuprsonicError as e:
            yield ErrorFrame(error=f"{self} error: {e}")
        except Exception as e:
            yield ErrorFrame(error=f"{self} error: {type(e).__name__}: {e}")
