#
# Copyright (c) 2026, Suprsonic
#
# SPDX-License-Identifier: MIT
#
"""Turn record_demo.py's demo.wav and events.json into demo.mp4 (needs ffmpeg with libass).

Nothing is staged: every caption is an event the pipeline produced (what Suprsonic STT heard, what the bot said,
each tool call, each interruption that cut the bot off), at the second it happened.

    python render_demo.py --dir .
"""

import argparse
import json
import os
import subprocess
import wave

CREDITS = {"web_search": 2, "find_places": 2, "read_web_page": 1, "lookup_company": 3, "verify_email": 1}
NAVY, BLUE, MUTED, WHITE = "0a1238", "5b8fff", "9fb0d9", "ffffff"
LANE_Y, LANE_H = (160, 270), 90  # top of the caller's and the bot's waveform, and their height


def ass_color(hex_rgb: str) -> str:
    r, g, b = hex_rgb[0:2], hex_rgb[2:4], hex_rgb[4:6]
    return f"&H00{b}{g}{r}".upper()


def ts(t: float) -> str:
    t = max(0.0, t)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def esc(text: str) -> str:
    return text.replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", " ").strip()


def captions(events: list[dict], end: float) -> dict[str, list[tuple[float, float, str]]]:
    """Each style's lines as (start, end, text), never overlapping within a style."""
    rows: dict[str, list[list]] = {"Heard": [], "Said": [], "Badge": []}

    def put(style: str, start: float, text: str, until: float):
        lane = rows[style]
        if lane and lane[-1][1] > start:
            lane[-1][1] = start
        lane.append([start, until, text])

    said_open = False
    for i, e in enumerate(events):
        t, kind = e["t"], e["kind"]
        if kind == "stt":
            put("Heard", t, f"Suprsonic STT heard: “{esc(e['text'])}”", t + 6)
        elif kind == "bot_text":
            put("Said", t, f"Bot (Suprsonic TTS): {esc(e['text'])}", end)
            said_open = True
        elif kind in ("bot_stopped",) and said_open:
            rows["Said"][-1][1] = t + 0.6
            said_open = False
        elif kind == "tool_call":
            args = e.get("arguments") or {}
            arg = next(iter(args.values()), "") if isinstance(args, dict) else ""
            credits = CREDITS.get(e["name"], 1)
            put("Badge", t, f"Tool call: {e['name']}(“{esc(str(arg))}”), {credits} Suprsonic credits", end)
        elif kind == "tool_result":
            lane = rows["Badge"]
            if lane:
                lane[-1][1] = t + 1.5
        elif kind == "interruption" and e.get("cut_bot_off"):
            put("Badge", t, "Interruption: the caller talked over the bot, so it stopped and listened", t + 3.5)
            if said_open:
                rows["Said"][-1][1] = t + 0.3
                said_open = False
    return {k: [(a, min(b, end), c) for a, b, c in v if b > a] for k, v in rows.items()}


def write_ass(path: str, events: list[dict], end: float, llm: str):
    font = "Helvetica Neue"
    # The bot's reply can run to several lines, so it is anchored above the footer and grows upward, into the room
    # left below what the caller was heard saying.
    styles = [
        # name, size, colour, bold, alignment (7 top-left, 1 bottom-left), marginV
        ("Title", 46, WHITE, -1, 7, 36),
        ("Sub", 24, MUTED, 0, 7, 98),
        ("Lane", 26, MUTED, -1, 7, 0),
        ("Badge", 28, BLUE, -1, 7, 384),
        ("Heard", 30, WHITE, 0, 7, 434),
        ("Said", 30, "dce6ff", 0, 1, 66),
        ("Foot", 18, MUTED, 0, 1, 18),
    ]
    out = [
        "[Script Info]",
        "ScriptType: v4.00+",
        "PlayResX: 1280",
        "PlayResY: 720",
        "WrapStyle: 0",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
        "MarginR, MarginV, Encoding",
    ]
    for name, size, colour, bold, align, margin_v in styles:
        c = ass_color(colour)
        out.append(
            f"Style: {name},{font},{size},{c},{c},&H00000000,&H00000000,{bold},0,0,0,100,100,0,0,1,0,0,"
            f"{align},60,60,{margin_v},1"
        )
    out += ["", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]

    def line(style: str, a: float, b: float, text: str, margin_v: int = 0):
        out.append(f"Dialogue: 0,{ts(a)},{ts(b)},{style},,0,0,{margin_v},,{text}")

    line("Title", 0, end, "pipecat-suprsonic")
    subtitle = "Suprsonic speech-to-text, text-to-speech and live web tools in a Pipecat pipeline, one API key"
    line("Sub", 0, end, subtitle)
    line("Lane", 0, end, "Caller", LANE_Y[0] + LANE_H // 2 - 16)
    line("Lane", 0, end, "Bot", LANE_Y[1] + LANE_H // 2 - 16)
    line(
        "Foot",
        0,
        end,
        f"Recorded live: Pipecat 1.18, Silero VAD, SuprsonicSTTService, SuprsonicHttpTTSService, SuprsonicTools, "
        f"LLM {llm}. Uncut.",
    )
    for style, rows in captions(events, end).items():
        for a, b, text in rows:
            line(style, a, b, text)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".")
    ap.add_argument("--llm", default="qwen3.5:4b on Ollama")
    args = ap.parse_args()
    wav = os.path.join(args.dir, "demo.wav")
    with wave.open(wav) as w:
        end = w.getnframes() / w.getframerate()
    with open(os.path.join(args.dir, "events.json")) as f:
        events = json.load(f)
    ass = os.path.join(args.dir, "demo.ass")
    write_ass(ass, events, end, args.llm)
    graph = (
        "[1:a]asplit=2[a1][a2];"
        "[a1]channelsplit=channel_layout=stereo[l][r];"
        f"[l]showwaves=s=960x{LANE_H}:mode=cline:rate=30:scale=sqrt:draw=full:colors=0x{MUTED}[wl];"
        f"[r]showwaves=s=960x{LANE_H}:mode=cline:rate=30:scale=sqrt:draw=full:colors=0x{BLUE}[wr];"
        f"[0:v][wl]overlay=260:{LANE_Y[0]}:shortest=1[v1];[v1][wr]overlay=260:{LANE_Y[1]}[v2];"
        f"[v2]ass={ass}[v];"
        "[a2]pan=stereo|c0=0.9*c0+0.9*c1|c1=0.9*c0+0.9*c1[a]"
    )
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c=0x{NAVY}:s=1280x720:r=30",
        "-i", wav,
        "-filter_complex", graph,
        "-map", "[v]", "-map", "[a]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "medium",
        "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", "-shortest",
        os.path.join(args.dir, "demo.mp4"),
    ]  # fmt: skip
    subprocess.run(cmd, check=True)
    print(f"demo.mp4: {end:.1f}s")


if __name__ == "__main__":
    main()
