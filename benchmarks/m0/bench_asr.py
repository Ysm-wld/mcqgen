"""faster-whisper speed and word error rate on CPU.

    uv run python benchmarks/m0/bench_asr.py --model small [--compute int8]

Data: the 73-utterance LibriSpeech validation sample (CC BY 4.0). Measures per-utterance
WER and real-time factor, then long-form RTF on all utterances concatenated (closer to a
lecture recording, with VAD on).
"""

from __future__ import annotations

import argparse
import io
import re
import time

import numpy as np
import pyarrow.parquet as pq
from common import MODELS, PeakMemory, save

REPOS = {"base": ("Systran/faster-whisper-base", "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66"),
         "small": ("Systran/faster-whisper-small", "536b0662742c02347bc0e980a01041f333bce120")}
DATA = MODELS / "data/librispeech_dummy/clean/validation-00000-of-00001.parquet"


def normalize(text: str) -> list[str]:
    return re.sub(r"[^a-z' ]+", " ", text.lower()).split()


def word_errors(ref: list[str], hyp: list[str]) -> int:
    """Levenshtein distance over words."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="small", choices=REPOS)
    ap.add_argument("--compute", default="int8")
    args = ap.parse_args()

    from faster_whisper import WhisperModel, decode_audio
    from huggingface_hub import snapshot_download

    table = pq.read_table(DATA).to_pylist()
    clips = [(decode_audio(io.BytesIO(row["audio"]["bytes"])), row["text"]) for row in table]
    total_audio = sum(len(a) for a, _ in clips) / 16000

    repo, rev = REPOS[args.model]
    with PeakMemory() as mem:
        t0 = time.perf_counter()
        model = WhisperModel(snapshot_download(repo, revision=rev, local_files_only=True),
                             device="cpu", compute_type=args.compute)
        load_s = time.perf_counter() - t0

        errors = words = 0
        t0 = time.perf_counter()
        for audio, ref in clips:
            segments, _ = model.transcribe(audio, language="en", beam_size=5)
            hyp = " ".join(s.text for s in segments)
            r = normalize(ref)
            errors += word_errors(r, normalize(hyp))
            words += len(r)
        utter_s = time.perf_counter() - t0

        long_audio = np.concatenate([np.concatenate([a, np.zeros(8000, dtype=a.dtype)]) for a, _ in clips])
        t0 = time.perf_counter()
        segments, _ = model.transcribe(long_audio, language="en", beam_size=5, vad_filter=True,
                                       word_timestamps=True)
        n_words = sum(len(s.words or []) for s in segments)
        long_s = time.perf_counter() - t0

    res = {
        "model": args.model, "compute_type": args.compute, "load_s": round(load_s, 1),
        "n_utterances": len(clips), "audio_s": round(total_audio, 1),
        "wer": round(errors / words, 4), "utterance_rtf": round(utter_s / total_audio, 3),
        "longform_audio_s": round(len(long_audio) / 16000, 1), "longform_rtf": round(long_s / (len(long_audio) / 16000), 3),
        "longform_words_with_timestamps": n_words, "peak_rss_gb": mem.peak_gb,
    }
    print(res)
    save(f"asr_whisper-{args.model}_{args.compute}", res)


if __name__ == "__main__":
    main()
