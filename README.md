# pipecat-suprsonic

[Suprsonic](https://suprsonic.ai/integrations/pipecat?utm_source=pypi&utm_medium=pipecat&utm_campaign=readme) services for [Pipecat](https://github.com/pipecat-ai/pipecat) voice agents, on one API key:

- **`SuprsonicSTTService`**: speech-to-text. Each speech segment the pipeline's VAD detects is transcribed by Suprsonic (Deepgram underneath); a segment without speech yields nothing, and `min_confidence` can drop unsure transcripts in noisy audio.
- **`SuprsonicHttpTTSService`**: text-to-speech. Raw 16-bit PCM from Deepgram Aura voices, with ElevenLabs as the fallback when Deepgram fails.
- **`SuprsonicTools`**: live web data the agent's LLM can call mid-conversation: `web_search` (a short answer with its sources), `find_places` (Google Maps places with address, rating, phone and hours), `read_web_page`, `lookup_company` and `verify_email`.

This integration is built and maintained by Suprsonic, the company behind the API (support@suprsonic.ai).

## Demo

[A 39-second uncut recording](https://github.com/founden-bot/pipecat-suprsonic/blob/main/demo/demo.mp4) of the pipeline below: a caller asks for a coffee place near Dam Square, the bot calls `find_places` and answers, and the caller talks over the answer, so the bot stops, listens and answers the shorter question. `demo/record_demo.py` recorded it (a scripted caller on a virtual real-time transport) and `demo/render_demo.py` drew every caption from the pipeline's own events.

## Installation

```bash
pip install pipecat-suprsonic
```

## Prerequisites

A Suprsonic API key: get one with free credits at [suprsonic.ai/get-api-key](https://suprsonic.ai/get-api-key?utm_source=pypi&utm_medium=pipecat&utm_campaign=readme) and set it as `SUPRSONIC_API_KEY` (or pass `api_key=`).

## Usage with a Pipecat pipeline

```python
import aiohttp
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.services.openai.llm import OpenAILLMService

from pipecat_suprsonic import SuprsonicHttpTTSService, SuprsonicSTTService, SuprsonicTools

async with aiohttp.ClientSession() as session:
    stt = SuprsonicSTTService(aiohttp_session=session)
    tts = SuprsonicHttpTTSService(
        aiohttp_session=session,
        settings=SuprsonicHttpTTSService.Settings(voice="aura-2-thalia-en"),
    )
    tools = SuprsonicTools(aiohttp_session=session)

    llm = OpenAILLMService(api_key="...")
    context = LLMContext(tools=tools.functions)  # or tools.select("web_search", "find_places")
    # The STT transcribes each spoken segment, so the VAD that cuts them is required.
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
```

Each service also works on its own, beside other providers' services.

### SuprsonicSTTService

| Parameter | Default | |
|---|---|---|
| `aiohttp_session` | required | Shared aiohttp session. |
| `api_key` | `SUPRSONIC_API_KEY` | |
| `sample_rate` | pipeline's rate | Input sample rate. |
| `settings` | `Settings(language=Language.EN)` | The spoken language, updatable at runtime. |

### SuprsonicHttpTTSService

| Parameter | Default | |
|---|---|---|
| `aiohttp_session` | required | Shared aiohttp session. |
| `api_key` | `SUPRSONIC_API_KEY` | |
| `provider` | `auto` | `auto` (Deepgram Aura, then ElevenLabs), `deepgram` or `elevenlabs`. |
| `sample_rate` | pipeline's rate | Audio comes at 8000, 16000 or 24000 Hz; other rates are asked for at 24000 Hz and resampled. |
| `settings` | `Settings(voice="aura-2-thalia-en")` | A Deepgram Aura voice model, or an ElevenLabs voice ID with `provider="elevenlabs"`. |

### SuprsonicTools

`SuprsonicTools(aiohttp_session=session)` takes `country` (search results, default `us`), `page_mode` (`fast`, `standard` or `thorough` page reading) and `max_page_chars`. `tools.functions` returns every tool as Pipecat direct functions; `tools.select(...)` returns some. A tool that fails answers `{"error": ...}` so the agent can say it could not look it up.

## Run the example

[`examples/voice-suprsonic.py`](examples/voice-suprsonic.py) is a voice agent with Suprsonic STT, TTS and tools and an OpenAI LLM, run with Pipecat's development runner:

```bash
pip install "pipecat-suprsonic[example]"
export SUPRSONIC_API_KEY=omk_...
export OPENAI_API_KEY=sk-...
python examples/voice-suprsonic.py
```

Open http://localhost:7860/client and ask "What's the weather in Lisbon today?" or "Find me a coffee place near Union Square in San Francisco". Talk over the bot to interrupt it.

## Credits

Failed calls cost nothing. Per call: speech-to-text 2 credits, text-to-speech 2, `web_search` 2, `find_places` 2, `read_web_page` 1 (fast) or 2, `lookup_company` 3, `verify_email` 1. Credits are bought once, with no subscription, and are valid for 12 months: [$9 for 500](https://suprsonic.ai/get-api-key?buy_pack=starter_500&utm_source=pypi&utm_medium=pipecat&utm_campaign=readme), [$25 for 2,000](https://suprsonic.ai/get-api-key?buy_pack=builder_2000&utm_source=pypi&utm_medium=pipecat&utm_campaign=readme), or a [$25 balance priced per 1,000 calls](https://suprsonic.ai/get-api-key?buy_pack=balance_25&utm_source=pypi&utm_medium=pipecat&utm_campaign=readme).

Need keyless pay-per-call for autonomous agents? All 28 capabilities (including speaker-diarized transcription, STT, TTS, subtitles, video download & clipping, ad breakdown, search, and scraping) are also live at [suprsonic.ai/pay-per-call](https://suprsonic.ai/pay-per-call) ($0.01 to $0.18/call via x402 Base USDC or Stripe MPP).

## Compatibility

Tested with Pipecat v1.18.0 on Python 3.12. Requires `pipecat-ai>=1.14,<2`.

## Tests

```bash
pip install -e . pytest pytest-asyncio
pytest tests   # with SUPRSONIC_API_KEY set, the live tests also run (about 15 credits)
```

API reference: https://suprsonic.ai/docs/api. Issues: https://github.com/founden-bot/pipecat-suprsonic/issues. Contact: support@suprsonic.ai.

### Official Integrations & Agent Protocols
- **Official n8n Verified Community Node** (approved for n8n Cloud and self-hosted): search **Suprsonic** (`n8n-nodes-suprsonic`) in n8n or download ready-to-import workflow JSON blueprints at [suprsonic.ai/integrations/n8n](https://suprsonic.ai/integrations/n8n).
- **Official Make.com App** (approved and live across all Make zones): search **Suprsonic** in Make's scenario builder ([setup guide](https://suprsonic.ai/integrations/make)).
- **Remote MCP Server**: `https://suprsonic.ai/v1/mcp` (OAuth 2.1 / API key; Official MCP Registry: `ai.suprsonic/mcp`).
- **Keyless x402 / MPP MCP Server**: `POST https://suprsonic.ai/api/pay/mcp` (no signup or API key; `initialize` & `tools/list` free, unpaid `tools/call` returns HTTP 402 Base USDC / Tempo USDC.e).
- **A2A v0.3 Agent Endpoint**: `https://suprsonic.ai/a2a` (`/.well-known/agent-card.json`, verified on A2A Registry & Agentry).
- **28 Keyless HTTP 402 Endpoints**: `$0.01-$0.18/call` via x402 (Base USDC) and Stripe MPP ([catalog](https://suprsonic.ai/pay-per-call) | [x402 v2 Bazaar](https://suprsonic.ai/discovery/resources)).

## December 2026 Developer Guides & Benchmarks

- [Best Unified APIs for AI Agents in 2026 (One Key)](https://suprsonic.ai/articles/best-unified-apis-for-ai-agents-in-2026-one-key)
- [How to Download YouTube, TikTok, Instagram & Facebook Videos with an API (2026)](https://suprsonic.ai/articles/how-to-download-youtube-tiktok-facebook-videos-api-2026)
- [How to Scrape JavaScript & Anti-Bot Websites to Markdown with an API (2026)](https://suprsonic.ai/articles/how-to-scrape-javascript-websites-to-markdown-api-2026)
- [How to Verify Emails in Real Time & Bulk with a Pay-As-You-Go API (2026)](https://suprsonic.ai/articles/how-to-verify-emails-with-pay-as-you-go-api-2026)
- [How to Screenshot Anti-Bot Protected Websites with an API (2026)](https://suprsonic.ai/articles/how-to-screenshot-anti-bot-protected-websites-api-2026)
- [How to Search Google SERPs, News & Maps Places with a Pay-As-You-Go API (2026)](https://suprsonic.ai/articles/how-to-search-google-serps-and-maps-with-api-2026)

## Live Browser Tools, Agent Skills & Hugging Face Spaces

Try Suprsonic capabilities directly in your browser (25 free credits on signup, no card; failed calls cost $0; keyless x402 & Stripe MPP available from `$0.01-$0.18/call`):

- **Web Data & Enrichment:** [Email Verifier](https://suprsonic.ai/email-verifier), [Work Email Finder](https://suprsonic.ai/email-finder), [Phone Validator](https://suprsonic.ai/phone-validator), [Google Maps Scraper](https://suprsonic.ai/google-maps-scraper), [Company Enrichment](https://suprsonic.ai/company-enrichment), [Website Screenshot](https://suprsonic.ai/website-screenshot)
- **Video, Audio & Media:** [TikTok Downloader](https://suprsonic.ai/tiktok-video-downloader), [Facebook Downloader](https://suprsonic.ai/facebook-video-downloader), [Video Clipper](https://suprsonic.ai/video-clipper), [Subtitle Generator](https://suprsonic.ai/subtitle-generator), [Video to Frames](https://suprsonic.ai/video-to-frames), [Audio Transcriber](https://suprsonic.ai/audio-transcriber), [Background Remover](https://suprsonic.ai/background-remover)
- **Document AI:** [Invoice OCR Parser](https://suprsonic.ai/invoice-parser), [File Converter](https://suprsonic.ai/file-converter), [JSON Extractor](https://suprsonic.ai/json-extractor)
- **Ecosystem:** [14 Agent Skills](https://github.com/founden-bot/suprsonic-skills) | [20 Live Hugging Face Spaces](https://huggingface.co/suprsonic) | [n8n Verified Node & 9 Blueprints](https://github.com/founden-bot/n8n-suprsonic-workflows)

## 1-Click Login, Official MCP OCI Containers & Self-Serve Pricing

- **1-click terminal login (saves `~/.config/suprsonic/key`, 25 free credits, no card):** `uvx suprsonic login`
- **Multi-arch Docker & Official MCP Registry OCI:** `docker run --rm -i suprsonicai/voice-mcp-server` (plus `suprsonicai/mcp-server`, `voice-mcp-server`, `video-mcp-server` with 1-click in-chat device login)
- **Scale on Stripe (failed calls cost $0):** [Start 7-day Pro trial ($0 today, then $29/mo)](https://suprsonic.ai/app/subscription?plan=pro&sent_by=pipecat_suprsonic&screen_hint=signup) | [$9 Starter Pack (500 cr)](https://suprsonic.ai/get-api-key?buy_pack=starter_500&utm_source=github&utm_medium=pipecat_suprsonic) | [$29 Developer Pack (2,500 cr)](https://suprsonic.ai/get-api-key?buy_pack=dev_29&utm_source=github&utm_medium=pipecat_suprsonic) | [$290 Pro Annual Pass (24,000 cr)](https://suprsonic.ai/get-api-key?buy_pack=annual_pro_290&utm_source=github&utm_medium=pipecat_suprsonic)
