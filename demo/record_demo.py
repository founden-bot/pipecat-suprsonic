#
# Copyright (c) 2026, Suprsonic
#
# SPDX-License-Identifier: MIT
#
"""Record the demo of pipecat-suprsonic: a real Pipecat pipeline talking to a scripted caller.

The pipeline is the one in examples/voice-suprsonic.py: Silero VAD, SuprsonicSTTService, an LLM calling
SuprsonicTools, SuprsonicHttpTTSService. Only the transport is virtual: the caller's lines (spoken by Suprsonic
TTS in a second voice) are fed in at real-time pace, and the bot's audio is "played" at real-time pace, so turn
taking and interruptions behave as on a call. The second line talks over the bot's answer to show an interruption.

The LLM is any OpenAI-compatible endpoint; the published demo used a local Ollama model, so the only paid calls
in it are Suprsonic's. The virtual microphone and speaker record what they hear and play (caller left, bot right)
to demo.wav, each at the moment they do on the same clock as events.json, which holds every pipeline event the
video shows; render_demo.py turns the two into demo.mp4.

    SUPRSONIC_API_KEY=omk_... python record_demo.py --llm-base-url http://127.0.0.1:11434/v1 --llm-model qwen3.5:4b
"""

import argparse
import asyncio
import base64
import json
import os
import time
import wave
from dataclasses import dataclass

import aiohttp
from loguru import logger
from pipecat.audio.utils import create_file_resampler, interleave_stereo_audio
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    InputAudioRawFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    OutputAudioRawFrame,
    StartFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    TTSTextFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair, LLMUserAggregatorParams
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.services.ollama.llm import OLLamaLLMService
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.workers.runner import WorkerRunner

from pipecat_suprsonic import SuprsonicHttpTTSService, SuprsonicSTTService, SuprsonicTools
from pipecat_suprsonic._client import DEFAULT_BASE_URL, resolve_api_key, suprsonic_post

IN_RATE = 16000
OUT_RATE = 24000
FRAME_SECS = 0.02

SYSTEM = (
    "You are a helpful assistant in a voice conversation. Your replies are spoken aloud, so use plain sentences "
    "with no lists or formatting, and keep them short. Use your tools for anything factual: find_places for "
    "places, lookup_company for a company, web_search for anything else. If the user interrupts you, answer only "
    "what they asked, in one short sentence."
)


@dataclass
class Line:
    """One thing the caller says, and when: after the bot finished its turn, or while it is answering."""

    text: str
    when: str  # "start", "bot_done" or "bot_answering"
    delay: float


SCRIPT = [
    Line("Can you find me a good coffee place near Dam Square in Amsterdam?", "start", 1.0),
    Line("Sorry, just tell me the best rated place.", "bot_answering", 2.5),
]


class Timeline:
    """What the pipeline did, in seconds since the recording started, for the driver and for the video."""

    def __init__(self):
        self.t0 = time.monotonic()
        self.events: list[dict] = []
        self.bot_speaking = False
        self.bot_stopped_at = 0.0
        self.llm_busy = False
        self.tools_pending = 0
        self.awaiting_followup = False  # a tool ran and the LLM has not started answering with its result yet
        self.answering_since: float | None = None
        self.bot_spoke = False  # the bot started speaking since the caller's last line
        self.answer_pending = False  # the LLM said something the bot has not finished speaking
        self.answer_queued = False  # that answer's end reached the output, so all its audio is queued there
        self._seen: set[int] = set()

    def now(self) -> float:
        return round(time.monotonic() - self.t0, 3)

    def add(self, kind: str, **data):
        event = {"t": self.now(), "kind": kind, **data}
        last = self.events[-1] if self.events else None
        # A broadcast frame goes both ways as two frames; the moment is one event.
        if last and {**last, "t": 0} == {**event, "t": 0} and event["t"] - last["t"] < 0.1:
            return
        self.events.append(event)

    def first(self, frame) -> bool:
        if frame.id in self._seen:
            return False
        self._seen.add(frame.id)
        return True

    def turn_done(self) -> bool:
        quiet = self.bot_spoke and not self.bot_speaking and time.monotonic() - self.bot_stopped_at > 1.0
        idle = not self.llm_busy and self.tools_pending == 0 and not self.awaiting_followup
        return quiet and idle and not self.answer_pending


class TimelineObserver(BaseObserver):
    def __init__(self, timeline: Timeline, output: FrameProcessor):
        super().__init__()
        self._tl = timeline
        self._output = output

    async def on_push_frame(self, data: FramePushed):
        frame, tl = data.frame, self._tl
        if isinstance(frame, LLMFullResponseEndFrame) and data.destination is self._output and tl.answer_pending:
            tl.answer_queued = True
        if not tl.first(frame):
            return
        if isinstance(frame, TranscriptionFrame):
            tl.add("stt", text=frame.text)
        elif isinstance(frame, BotStartedSpeakingFrame):
            tl.bot_speaking = True
            tl.bot_spoke = True
            if tl.answering_since is None and not tl.awaiting_followup and tl.tools_pending == 0:
                tl.answering_since = time.monotonic()
            tl.add("bot_started")
        elif isinstance(frame, BotStoppedSpeakingFrame):
            tl.bot_speaking = False
            if tl.answer_queued:
                tl.answer_pending = tl.answer_queued = False
            tl.bot_stopped_at = time.monotonic()
            tl.add("bot_stopped")
        elif isinstance(frame, LLMTextFrame) and frame.text.strip():
            tl.answer_pending = True
        elif isinstance(frame, TTSTextFrame):
            tl.add("bot_text", text=frame.text)
        elif isinstance(frame, LLMFullResponseStartFrame):
            tl.llm_busy = True
            if tl.tools_pending == 0:
                tl.awaiting_followup = False
        elif isinstance(frame, LLMFullResponseEndFrame):
            tl.llm_busy = False
        elif isinstance(frame, FunctionCallInProgressFrame):
            tl.tools_pending += 1
            tl.awaiting_followup = True
            tl.add("tool_call", name=frame.function_name, arguments=frame.arguments)
        elif isinstance(frame, FunctionCallResultFrame):
            tl.tools_pending = max(0, tl.tools_pending - 1)
            ok = isinstance(frame.result, dict) and "error" not in frame.result
            tl.add("tool_result", name=frame.function_name, ok=ok)
        elif isinstance(frame, InterruptionFrame):
            # Every user turn start interrupts; only one that cuts the bot off shows in the video.
            tl.add("interruption", cut_bot_off=tl.bot_speaking)
            tl.llm_busy = False
            tl.tools_pending = 0
            tl.awaiting_followup = False
            tl.answer_pending = tl.answer_queued = False


class Tape:
    """Both sides of the call, each piece of audio placed at the moment it was heard or played.

    Pipecat's AudioBufferProcessor places audio by when frames reach it and fills wall-clock gaps with silence, so a
    burst of frames that arrives late after the event loop was busy counts that time twice; in this demo its file
    drifted 1.4 s from the events in 20 s, and the captions ran ahead of the voices. The transports know when each
    frame is heard or played, so they record it here, on the timeline's clock.
    """

    def __init__(self, timeline: Timeline):
        self._tl = timeline
        self._pieces: dict[str, list[tuple[float, bytes]]] = {"caller": [], "bot": []}

    def put(self, side: str, at: float, pcm: bytes):
        self._pieces[side].append((at, pcm))

    def _track(self, side: str, rate: int, seconds: float) -> bytes:
        track = bytearray(int(seconds * rate) * 2)
        for at, pcm in self._pieces[side]:
            start = int((at - self._tl.t0) * rate) * 2
            if start < 0:
                pcm, start = pcm[-start:], 0
            pcm = pcm[: max(0, len(track) - start)]
            track[start : start + len(pcm)] = pcm
        return bytes(track)

    async def save(self, path: str):
        seconds = max(
            (
                at - self._tl.t0 + len(pcm) / (2 * rate)
                for side, rate in (("caller", IN_RATE), ("bot", OUT_RATE))
                for at, pcm in self._pieces[side]
            ),
            default=0.0,
        )
        caller = await create_file_resampler().resample(self._track("caller", IN_RATE, seconds), IN_RATE, OUT_RATE)
        stereo = interleave_stereo_audio(caller, self._track("bot", OUT_RATE, seconds))
        with wave.open(path, "wb") as f:
            f.setnchannels(2)
            f.setsampwidth(2)
            f.setframerate(OUT_RATE)
            f.writeframes(stereo)
        logger.info(f"Recorded {len(stereo) / (4 * OUT_RATE):.1f}s")


class VirtualInput(BaseInputTransport):
    """A microphone that plays the queued caller audio, and silence between lines, at real-time pace."""

    def __init__(self, params: TransportParams, tape: Tape):
        super().__init__(params)
        self._tape = tape
        self._queue: asyncio.Queue[bytes] = asyncio.Queue()
        self._task: asyncio.Task | None = None

    def say(self, pcm: bytes):
        self._queue.put_nowait(pcm)

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)
        self._task = self.create_task(self._feed())

    async def stop(self, frame):
        await super().stop(frame)
        if self._task:
            await self.cancel_task(self._task)

    async def _feed(self):
        step = int(IN_RATE * FRAME_SECS) * 2
        pending = b""
        next_at = time.monotonic()
        while True:
            if not pending and not self._queue.empty():
                pending = self._queue.get_nowait()
            chunk, pending = (pending[:step], pending[step:]) if pending else (b"\0" * step, b"")
            chunk = chunk.ljust(step, b"\0")
            self._tape.put("caller", next_at, chunk)
            await self.push_audio_frame(InputAudioRawFrame(audio=chunk, sample_rate=IN_RATE, num_channels=1))
            next_at += FRAME_SECS
            await asyncio.sleep(max(0.0, next_at - time.monotonic()))


class VirtualOutput(BaseOutputTransport):
    """A speaker that takes as long to play the bot's audio as the audio lasts."""

    def __init__(self, params: TransportParams, tape: Tape):
        super().__init__(params)
        self._tape = tape
        self._next_at = 0.0

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        now = time.monotonic()
        start = max(self._next_at, now)
        self._tape.put("bot", start, frame.audio)
        self._next_at = start + len(frame.audio) / (2 * frame.sample_rate * frame.num_channels)
        await asyncio.sleep(max(0.0, self._next_at - now - 0.005))
        return True


class VirtualTransport(BaseTransport):
    def __init__(self, params: TransportParams, tape: Tape):
        super().__init__()
        self._in = VirtualInput(params, tape)
        self._out = VirtualOutput(params, tape)

    def input(self) -> FrameProcessor:
        return self._in

    def output(self) -> FrameProcessor:
        return self._out


async def caller_audio(session: aiohttp.ClientSession, text: str, voice: str) -> bytes:
    data = await suprsonic_post(
        session,
        DEFAULT_BASE_URL,
        "/speech/synthesize",
        resolve_api_key(None),
        {"text": text, "voice_model": voice, "encoding": "linear16", "sample_rate": IN_RATE},
        30,
    )
    return base64.b64decode(data["audio_base64"])


async def warm_up(session: aiohttp.ClientSession, base_url: str, model: str):
    """Load the local model before the recording starts, so its load time is not in the video."""
    payload = {"model": model, "messages": [{"role": "user", "content": "Say ready."}], "reasoning_effort": "none"}
    async with session.post(f"{base_url.rstrip('/')}/chat/completions", json=payload) as response:
        await response.read()


async def drive(transport: VirtualTransport, timeline: Timeline, lines: list[tuple[Line, bytes]], worker):
    for line, pcm in lines:
        if line.when == "bot_answering":
            while timeline.answering_since is None:
                await asyncio.sleep(0.05)
            await asyncio.sleep(max(0.0, line.delay - (time.monotonic() - timeline.answering_since)))
        else:
            while line.when == "bot_done" and not timeline.turn_done():
                await asyncio.sleep(0.05)
            await asyncio.sleep(line.delay)
        timeline.answering_since = None
        timeline.bot_spoke = False
        timeline.add("caller_line", text=line.text, secs=round(len(pcm) / (2 * IN_RATE), 2))
        transport._in.say(pcm)
        await asyncio.sleep(len(pcm) / (2 * IN_RATE))
    while not timeline.turn_done():
        await asyncio.sleep(0.05)
    await asyncio.sleep(0.8)
    timeline.add("end")
    await worker.queue_frame(EndFrame())


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-base-url", default="http://127.0.0.1:11434/v1")
    ap.add_argument("--llm-model", default="qwen3.5:4b")
    ap.add_argument("--caller-voice", default="aura-2-orion-en")
    ap.add_argument("--bot-voice", default="aura-2-thalia-en")
    ap.add_argument("--out", default=".")
    args = ap.parse_args()

    async with aiohttp.ClientSession() as session:
        lines = [(line, await caller_audio(session, line.text, args.caller_voice)) for line in SCRIPT]
        await warm_up(session, args.llm_base_url, args.llm_model)

        timeline = Timeline()
        params = TransportParams(audio_in_enabled=True, audio_out_enabled=True)
        tape = Tape(timeline)
        transport = VirtualTransport(params, tape)

        stt = SuprsonicSTTService(aiohttp_session=session)
        tts = SuprsonicHttpTTSService(
            aiohttp_session=session, settings=SuprsonicHttpTTSService.Settings(voice=args.bot_voice)
        )
        tools = SuprsonicTools(aiohttp_session=session)
        llm = OLLamaLLMService(
            base_url=args.llm_base_url,
            settings=OLLamaLLMService.Settings(
                model=args.llm_model, system_instruction=SYSTEM, extra={"reasoning_effort": "none"}
            ),
        )

        @llm.event_handler("on_function_calls_started")
        async def on_function_calls_started(service, function_calls):
            await tts.queue_frame(TTSSpeakFrame("Let me check."))

        context = LLMContext(tools=tools.select("find_places", "lookup_company", "web_search"))
        user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
            context, user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer())
        )

        pipeline = Pipeline(
            [
                transport.input(),
                stt,
                user_aggregator,
                llm,
                tts,
                transport.output(),
                assistant_aggregator,
            ]
        )
        worker = PipelineWorker(
            pipeline,
            params=PipelineParams(audio_in_sample_rate=IN_RATE, audio_out_sample_rate=OUT_RATE),
            observers=[TimelineObserver(timeline, transport.output())],
            idle_timeout_secs=None,
        )

        async def begin():
            await asyncio.sleep(0.5)
            timeline.t0 = time.monotonic()
            timeline.add("start")
            await drive(transport, timeline, lines, worker)

        runner = WorkerRunner(handle_sigint=True)
        await runner.add_workers(worker)
        driver = asyncio.create_task(begin())
        await runner.run()
        await driver
        await tape.save(os.path.join(args.out, "demo.wav"))
        with open(os.path.join(args.out, "events.json"), "w") as f:
            json.dump(timeline.events, f, indent=1)


if __name__ == "__main__":
    asyncio.run(main())
