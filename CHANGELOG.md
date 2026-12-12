# Changelog

## 0.1.0 (2026-12-12)

- `SuprsonicSTTService`: segmented speech-to-text over Suprsonic's `/v1/speech/transcribe`; segments without speech yield nothing, and an optional `min_confidence` drops unsure transcripts.
- `SuprsonicHttpTTSService`: raw 16-bit PCM text-to-speech over Suprsonic's `/v1/speech/synthesize` (Deepgram Aura, ElevenLabs fallback), at 8, 16 or 24 kHz.
- `SuprsonicTools`: `web_search`, `find_places`, `read_web_page`, `lookup_company` and `verify_email` as Pipecat direct functions.
- Tested with Pipecat v1.18.0.
