"""Tests for pipecat-suprsonic.

    pip install -e . pytest pytest-asyncio && pytest tests   # SUPRSONIC_API_KEY set also runs the live tests

The offline tests answer through a local aiohttp server or a stand-in for the API call; the live tests call
suprsonic.ai with the key (about 15 credits a run).
"""

import base64
import io
import os
import wave
from types import SimpleNamespace
from typing import cast

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from pipecat.frames.frames import ErrorFrame, TranscriptionFrame, TTSAudioRawFrame, TTSSpeakFrame
from pipecat.services.llm_service import FunctionCallParams
from pipecat.tests.utils import run_test

from pipecat_suprsonic import (
    SuprsonicError,
    SuprsonicHttpTTSService,
    SuprsonicSTTService,
    SuprsonicTools,
    _client,
    stt,
    tools,
    tts,
)

LIVE_KEY = os.environ.get("SUPRSONIC_API_KEY", "")
live = pytest.mark.skipif(not LIVE_KEY, reason="SUPRSONIC_API_KEY not set")
KEY = "omk_test_secret_key"


async def _server(status: int, body: dict) -> TestServer:
    seen: list[web.Request] = []

    async def handle(request: web.Request) -> web.Response:
        seen.append(request)
        request["json"] = await request.json()
        return web.json_response(body, status=status)

    app = web.Application()
    app.router.add_post("/v1/{tail:.*}", handle)
    server = TestServer(app)
    await server.start_server()
    server.seen = seen  # type: ignore[attr-defined]
    return server


async def test_a_successful_answer_returns_its_data_and_drops_empty_fields():
    server = await _server(200, {"success": True, "data": {"ok": 1}})
    async with aiohttp.ClientSession() as session:
        data = await _client.suprsonic_post(
            session, str(server.make_url("/v1")), "/x", KEY, {"a": 1, "b": None, "c": ""}, 5
        )
    assert data == {"ok": 1}
    request = server.seen[0]  # type: ignore[attr-defined]
    assert request["json"] == {"a": 1}
    assert request.headers["Authorization"] == f"Bearer {KEY}"
    assert request.headers["User-Agent"].startswith("pipecat-suprsonic/")
    await server.close()


async def test_out_of_credits_says_where_to_top_up():
    server = await _server(402, {"detail": {"title": "Insufficient credits"}})
    async with aiohttp.ClientSession() as session:
        with pytest.raises(SuprsonicError, match="out of credits.*suprsonic.ai/get-api-key"):
            await _client.suprsonic_post(session, str(server.make_url("/v1")), "/x", KEY, {}, 5)
    await server.close()


async def test_an_error_carries_the_api_reason_never_the_key():
    server = await _server(400, {"success": False, "error": {"title": "Bad input", "detail": f"key {KEY} rejected"}})
    async with aiohttp.ClientSession() as session:
        with pytest.raises(SuprsonicError) as caught:
            await _client.suprsonic_post(session, str(server.make_url("/v1")), "/x", KEY, {}, 5)
    assert "Bad input" in str(caught.value) and KEY not in str(caught.value)
    assert caught.value.status == 400 and caught.value.detail == "key *** rejected"
    await server.close()


def test_a_key_is_required(monkeypatch):
    monkeypatch.delenv("SUPRSONIC_API_KEY", raising=False)
    with pytest.raises(ValueError, match="SUPRSONIC_API_KEY"):
        _client.resolve_api_key(None)


async def test_tts_asks_for_pcm_at_a_rate_suprsonic_makes_and_streams_it(monkeypatch):
    pcm = b"\x01\x00" * 4800  # 0.2 s at 24 kHz
    sent: list[dict] = []

    async def fake_post(session, base_url, path, api_key, payload, timeout_secs):
        sent.append({"path": path, **payload})
        return {
            "audio_base64": base64.b64encode(pcm).decode(),
            "format": "linear16",
            "sample_rate": payload["sample_rate"],
        }

    monkeypatch.setattr(tts, "suprsonic_post", fake_post)
    async with aiohttp.ClientSession() as session:
        service = SuprsonicHttpTTSService(aiohttp_session=session, api_key=KEY, sample_rate=48000)
        down, _ = await run_test(service, frames_to_send=[TTSSpeakFrame("Hello there.")])
    audio = [f for f in down if isinstance(f, TTSAudioRawFrame)]
    assert sent[0]["path"] == "/speech/synthesize"
    assert (sent[0]["encoding"], sent[0]["sample_rate"], sent[0]["voice_model"]) == (
        "linear16",
        24000,
        "aura-2-thalia-en",
    )
    assert sum(len(f.audio) for f in audio) > 0


async def test_tts_sends_an_elevenlabs_voice_as_its_voice_id(monkeypatch):
    async with aiohttp.ClientSession() as session:
        service = SuprsonicHttpTTSService(
            aiohttp_session=session,
            api_key=KEY,
            provider="elevenlabs",
            settings=SuprsonicHttpTTSService.Settings(voice="21m00Tcm4TlvDq8ikWAM"),
        )
        body = service._request_body("Hi")
    assert body["voice_id"] == "21m00Tcm4TlvDq8ikWAM" and "voice_model" not in body


async def test_tts_failure_is_an_error_frame(monkeypatch):
    async def failing(*_args, **_kwargs):
        raise SuprsonicError("The Suprsonic key is out of credits")

    monkeypatch.setattr(tts, "suprsonic_post", failing)
    async with aiohttp.ClientSession() as session:
        service = SuprsonicHttpTTSService(aiohttp_session=session, api_key=KEY)
        _, up = await run_test(service, frames_to_send=[TTSSpeakFrame("Hello there.")], expected_up_frames=None)
    assert any(isinstance(f, ErrorFrame) and "out of credits" in f.error for f in up)


async def _stt_frames(service: SuprsonicSTTService, audio: bytes) -> list:
    return [frame async for frame in service.run_stt(audio)]


async def test_stt_keeps_every_transcript_unless_a_minimum_confidence_is_set(monkeypatch):
    answers = iter(
        [
            {"transcript": "Notion", "confidence": 0.43},
            {"transcript": "maybe", "confidence": 0.3},
            {"transcript": "Hello there.", "confidence": 0.97, "language": "en"},
        ]
    )

    async def fake_post(session, base_url, path, api_key, payload, timeout_secs):
        assert path == "/speech/transcribe" and payload["language"] == "en"
        return next(answers)

    monkeypatch.setattr(stt, "suprsonic_post", fake_post)
    async with aiohttp.ClientSession() as session:
        service = SuprsonicSTTService(aiohttp_session=session, api_key=KEY)
        frames = await _stt_frames(service, b"RIFF")
        assert isinstance(frames[0], TranscriptionFrame) and frames[0].text == "Notion"
        strict = SuprsonicSTTService(aiohttp_session=session, api_key=KEY, min_confidence=0.5)
        assert await _stt_frames(strict, b"RIFF") == []
        frames = await _stt_frames(strict, b"RIFF")
    assert isinstance(frames[0], TranscriptionFrame) and frames[0].text == "Hello there."


async def test_stt_reads_a_segment_without_speech_as_silence_and_other_failures_as_errors(monkeypatch):
    failures = iter(
        [
            SuprsonicError("HTTP 400", 400, "No speech was found in this audio (only music, silence or noise)."),
            SuprsonicError("HTTP 502", 502, "A provider issue."),
        ]
    )

    async def failing(*_args, **_kwargs):
        raise next(failures)

    monkeypatch.setattr(stt, "suprsonic_post", failing)
    async with aiohttp.ClientSession() as session:
        service = SuprsonicSTTService(aiohttp_session=session, api_key=KEY)
        assert await _stt_frames(service, b"RIFF") == []
        frames = await _stt_frames(service, b"RIFF")
    assert len(frames) == 1 and isinstance(frames[0], ErrorFrame)


class _Params(SimpleNamespace):
    async def result_callback(self, result, **_kwargs):
        self.result = result


async def test_tools_shape_answers_for_the_llm_and_report_failures(monkeypatch):
    async def fake_post(session, base_url, path, api_key, payload, timeout_secs):
        if path == "/emails/verify":
            raise SuprsonicError("Suprsonic answered HTTP 502")
        return {"answer": "Sunny, 18 C.", "organic_results": [{"title": "Weather", "url": "https://w.example"}]}

    monkeypatch.setattr(tools, "suprsonic_post", fake_post)
    async with aiohttp.ClientSession() as session:
        kit = SuprsonicTools(aiohttp_session=session, api_key=KEY)
        params = _Params(function_name="web_search")
        await kit.web_search(cast(FunctionCallParams, params), "weather in Lisbon")
        assert params.result == {"answer": "Sunny, 18 C.", "sources": ["Weather"]}
        params = _Params(function_name="verify_email")
        await kit.verify_email(cast(FunctionCallParams, params), "a@b.example")
        assert params.result == {"error": "Suprsonic answered HTTP 502"}
        assert [getattr(f, "__name__", None) for f in kit.functions] == list(tools.TOOL_NAMES)
        with pytest.raises(ValueError):
            kit.select("nope")


def test_tools_are_valid_pipecat_direct_functions():
    from pipecat.adapters.llm.schemas.direct_function import DirectFunctionWrapper

    kit = SuprsonicTools.__new__(SuprsonicTools)
    for name in tools.TOOL_NAMES:
        schema = DirectFunctionWrapper(getattr(kit, name)).to_function_schema()
        assert schema.name == name and schema.description and schema.required


def _wav(pcm: bytes, rate: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(pcm)
    return buffer.getvalue()


@live
async def test_live_speech_round_trip():
    """Suprsonic speaks a sentence as PCM, and its transcription of that audio gives the words back."""
    async with aiohttp.ClientSession() as session:
        service = SuprsonicHttpTTSService(aiohttp_session=session, sample_rate=16000)
        down, _ = await run_test(
            service, frames_to_send=[TTSSpeakFrame("The quick brown fox jumps over the lazy dog.")]
        )
        audio = [f for f in down if isinstance(f, TTSAudioRawFrame)]
        assert audio and all(f.sample_rate == 16000 for f in audio)
        pcm = b"".join(f.audio for f in audio)
        assert len(pcm) > 16000  # over half a second of speech

        listener = SuprsonicSTTService(aiohttp_session=session)
        frames = await _stt_frames(listener, _wav(pcm, 16000))
    assert isinstance(frames[0], TranscriptionFrame), frames
    assert "fox" in frames[0].text.lower() and "lazy dog" in frames[0].text.lower()


@live
async def test_live_tools_answer_for_a_voice_agent():
    async with aiohttp.ClientSession() as session:
        kit = SuprsonicTools(aiohttp_session=session)
        params = _Params(function_name="web_search")
        await kit.web_search(cast(FunctionCallParams, params), "Who founded Anthropic?")
        assert params.result.get("answer"), params.result
        params = _Params(function_name="find_places")
        await kit.find_places(cast(FunctionCallParams, params), "coffee near Union Square San Francisco")
        assert params.result["places"] and params.result["places"][0].get("address"), params.result
