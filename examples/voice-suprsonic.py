#
# Copyright (c) 2026, Suprsonic
#
# SPDX-License-Identifier: MIT
#
"""A voice agent that hears, speaks and looks things up with Suprsonic.

Suprsonic transcribes the user (SuprsonicSTTService), speaks the replies (SuprsonicHttpTTSService) and gives the
LLM live web tools (SuprsonicTools): web answers, Google Maps places, page reading, company lookup and email
checks, all on one SUPRSONIC_API_KEY. The LLM is OpenAI's.

    pip install "pipecat-suprsonic[example]"
    export SUPRSONIC_API_KEY=omk_...   # free credits: https://suprsonic.ai/get-api-key
    export OPENAI_API_KEY=sk-...
    python voice-suprsonic.py          # then open http://localhost:7860/client in a browser

Try: "What's the weather in Lisbon today?", "Find me a good coffee place near Union Square in San Francisco",
or "What does stripe.com do?". Talk over the bot to interrupt it.
"""

import os

import aiohttp
from dotenv import load_dotenv
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair, LLMUserAggregatorParams
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.workers.runner import WorkerRunner

from pipecat_suprsonic import SuprsonicHttpTTSService, SuprsonicSTTService, SuprsonicTools

load_dotenv(override=True)


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info("Starting bot")

    async with aiohttp.ClientSession() as session:
        stt = SuprsonicSTTService(aiohttp_session=session)

        tts = SuprsonicHttpTTSService(
            aiohttp_session=session,
            settings=SuprsonicHttpTTSService.Settings(voice="aura-2-thalia-en"),
        )

        tools = SuprsonicTools(aiohttp_session=session)

        llm = OpenAILLMService(
            api_key=os.environ["OPENAI_API_KEY"],
            settings=OpenAILLMService.Settings(
                system_instruction=(
                    "You are a helpful assistant in a voice conversation. Your responses will be spoken aloud, "
                    "so avoid emojis, bullet points, or other formatting that can't be spoken. Use your tools for "
                    "anything current or specific: web_search for facts and news, find_places for places, "
                    "read_web_page for a page, lookup_company for a company, verify_email for an address. "
                    "Answer briefly."
                ),
            ),
        )

        @llm.event_handler("on_function_calls_started")
        async def on_function_calls_started(service, function_calls):
            await tts.queue_frame(TTSSpeakFrame("Let me check."))

        context = LLMContext(tools=tools.functions)
        # SuprsonicSTTService transcribes each spoken segment, so the VAD that cuts them is required.
        user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
            context, user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer())
        )

        pipeline = Pipeline(
            [
                transport.input(),  # Transport user input
                stt,  # Suprsonic speech-to-text
                user_aggregator,  # User responses
                llm,  # LLM, calling Suprsonic tools
                tts,  # Suprsonic text-to-speech
                transport.output(),  # Transport bot output
                assistant_aggregator,  # Assistant spoken responses
            ]
        )

        worker = PipelineWorker(
            pipeline,
            idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
            processor_unusable_policy=ProcessorUnusablePolicy.END,
        )

        runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)

        await runner.add_workers(worker)

        @transport.event_handler("on_client_connected")
        async def on_client_connected(transport, client):
            logger.info("Client connected")
            context.add_message({"role": "developer", "content": "Please introduce yourself to the user."})
            await worker.queue_frames([LLMRunFrame()])

        @transport.event_handler("on_client_disconnected")
        async def on_client_disconnected(transport, client):
            logger.info("Client disconnected")
            await runner.cancel()

        await runner.run()


async def bot(runner_args: RunnerArguments):
    """Main bot entry point compatible with Pipecat Cloud."""
    transport_params = {
        "webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True),
    }
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
