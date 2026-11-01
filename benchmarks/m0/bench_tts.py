"""Kokoro-82M (int8 ONNX) text-to-speech speed on CPU.

    uv run python benchmarks/m0/bench_tts.py
"""

from __future__ import annotations

import time

from common import MODELS, PeakMemory, save

SENTENCES = [
    "A switch forwards a frame only to the port of the destination device.",
    "Correct. Every router interface is a separate broadcast domain.",
    ("Not quite. A hub repeats each frame out of every other port, so all devices share one "
     "collision domain. Look at the second paragraph of your notes for the explanation."),
]


def main() -> None:
    from kokoro_onnx import Kokoro

    with PeakMemory() as mem:
        t0 = time.perf_counter()
        tts = Kokoro(str(MODELS / "tts/kokoro-v1.0.int8.onnx"), str(MODELS / "tts/voices-v1.0.bin"))
        load_s = time.perf_counter() - t0
        tts.create("Warm up.", voice="af_heart", speed=1.0, lang="en-us")
        rows = []
        for text in SENTENCES:
            t0 = time.perf_counter()
            audio, sr = tts.create(text, voice="af_heart", speed=1.0, lang="en-us")
            wall = time.perf_counter() - t0
            dur = len(audio) / sr
            rows.append({"chars": len(text), "audio_s": round(dur, 2), "wall_s": round(wall, 2),
                         "rtf": round(wall / dur, 3)})
            print(rows[-1], flush=True)
    res = {"model": "kokoro-v1.0.int8", "load_s": round(load_s, 1), "items": rows,
           "mean_rtf": round(sum(r["rtf"] for r in rows) / len(rows), 3), "peak_rss_gb": mem.peak_gb}
    save("tts_kokoro", res)


if __name__ == "__main__":
    main()
