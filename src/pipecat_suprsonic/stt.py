"""Suprsonic speech-to-text for Pipecat: each VAD speech segment transcribed by Suprsonic's HTTP API."""

from __future__ import annotations

import base64
from collections.abc import AsyncGenerator
from dataclasses import dataclass

import aiohttp
from loguru import logger
from pipecat.frames.frames import ErrorFrame, Frame, TranscriptionFrame
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt

from pipecat_suprsonic._client import DEFAULT_BASE_URL, SuprsonicError, resolve_api_key, suprsonic_post

# Pipecat's guidance for community STT services: drop transcripts the model itself is unsure of.

# How Suprsonic begins its answer to audio that holds no speech (every transcription provider answers it the same way).
NO_SPEECH = "No speech was found"


@dataclass
class SuprsonicSTTSettings(STTSettings):
    """Runtime-updatable settings for SuprsonicSTTService.

    Parameters:
        language: The language spoken (a ``Language`` or a BCP-47 tag such as ``en`` or ``de``).
    """


class SuprsonicSTTService(SegmentedSTTService):
    """Suprsonic speech-to-text over HTTP.

    The pipeline's VAD cuts the user's speech into segments; each segment is sent as WAV to Suprsonic's
    speech-to-text API (``POST /v1/speech/transcribe``, Deepgram underneath), and its transcript is pushed as a
    ``TranscriptionFrame``. A segment without speech yields nothing. The same Suprsonic key also pays for
    text-to-speech (:class:`SuprsonicHttpTTSService`) and for the tools of :class:`SuprsonicTools`.

    Example::

        stt = SuprsonicSTTService(aiohttp_session=session)
    """

    Settings = SuprsonicSTTSettings

    def __init__(
        self,
        *,
        aiohttp_session: aiohttp.ClientSession,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        sample_rate: int | None = None,
        timeout_secs: float = 30.0,
        min_confidence: float | None = None,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the Suprsonic STT service.

        Args:
            aiohttp_session: Shared aiohttp session for the HTTP requests.
            api_key: Suprsonic API key. Defaults to the ``SUPRSONIC_API_KEY`` environment variable.
            base_url: Suprsonic API base URL.
            sample_rate: Input sample rate in Hz. If None, uses the pipeline's rate.
            timeout_secs: Seconds to wait for one segment's transcript.
            min_confidence: Drop transcripts Deepgram is less sure of than this (0 to 1). Off by default: a short
                segment holding one name ("Notion") can be right at 0.4, so set it only for noisy audio.
            settings: Runtime-updatable settings (the language).
            **kwargs: Additional arguments passed to SegmentedSTTService.
        """
        default_settings = self.Settings(model=None, language=Language.EN)
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(sample_rate=sample_rate, settings=default_settings, **kwargs)

        self._api_key = resolve_api_key(api_key)
        self._session = aiohttp_session
        self._base_url = base_url
        self._timeout_secs = timeout_secs
        self._min_confidence = min_confidence

    def can_generate_metrics(self) -> bool:
        """Check if the service can generate processing metrics.

        Returns:
            True, as the service reports processing time.
        """
        return True

    def language_to_service_language(self, language: Language) -> str | None:
        """Convert a Language to the tag Suprsonic takes.

        Args:
            language: The language to convert.

        Returns:
            Its BCP-47 tag (e.g. ``en``, ``en-US``, ``de``).
        """
        return str(language.value)

    @traced_stt
    async def _handle_transcription(self, transcript: str, is_final: bool, language: str | None = None):
        """Handle a transcription result with tracing."""
        await self.stop_processing_metrics()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Transcribe one speech segment.

        Args:
            audio: The segment as WAV bytes (prepared by SegmentedSTTService).

        Yields:
            Frame: A TranscriptionFrame with the words, or an ErrorFrame when Suprsonic could not transcribe them.
        """
        language = self._settings.language if isinstance(self._settings.language, str) else None
        try:
            await self.start_processing_metrics()
            data = await suprsonic_post(
                self._session,
                self._base_url,
                "/speech/transcribe",
                self._api_key,
                {"audio_base64": base64.b64encode(audio).decode("ascii"), "language": language},
                self._timeout_secs,
            )
            text = str(data.get("transcript") or "").strip()
            confidence = data.get("confidence")
            await self._handle_transcription(text, True, language)
            if not text:
                return
            if (
                self._min_confidence is not None
                and isinstance(confidence, (int, float))
                and (confidence < self._min_confidence)
            ):
                logger.debug(f"{self}: dropped a transcript at {confidence:.2f} confidence: [{text}]")
                return
            logger.debug(f"{self}: Transcription: [{text}]")
            yield TranscriptionFrame(
                text,
                self._user_id,
                time_now_iso8601(),
                _language(data.get("language") or language),
                result=data,
            )
        except SuprsonicError as e:
            if e.status == 400 and e.detail.startswith(NO_SPEECH):
                # A segment the VAD let through that holds no words (a breath, a click): nothing was said, and
                # Suprsonic charged nothing for it.
                logger.debug(f"{self}: no speech in a segment")
                return
            yield ErrorFrame(error=f"{self} error: {e}")
        except Exception as e:
            yield ErrorFrame(error=f"{self} error: {type(e).__name__}: {e}")


def _language(tag: object) -> Language | None:
    """The Language a tag names, or None for one Pipecat has no member for."""
    try:
        return Language(str(tag))
    except ValueError:
        return None
