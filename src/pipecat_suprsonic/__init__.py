"""Suprsonic for Pipecat: speech-to-text, text-to-speech and live web tools for voice agents, on one API key."""

from pipecat_suprsonic._client import SuprsonicError
from pipecat_suprsonic._version import __version__
from pipecat_suprsonic.stt import SuprsonicSTTService, SuprsonicSTTSettings
from pipecat_suprsonic.tools import SuprsonicTools
from pipecat_suprsonic.tts import SuprsonicHttpTTSService, SuprsonicTTSSettings

__all__ = [
    "SuprsonicError",
    "SuprsonicHttpTTSService",
    "SuprsonicSTTService",
    "SuprsonicSTTSettings",
    "SuprsonicTTSSettings",
    "SuprsonicTools",
    "__version__",
]
