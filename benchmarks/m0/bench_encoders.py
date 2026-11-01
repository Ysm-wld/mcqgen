"""Encoder costs in the current pipeline: per-sentence vs batched MiniLM, KeyBERT, BERT-NER.

    uv run python benchmarks/m0/bench_encoders.py

Quantifies roadmap items P1/P2: the baseline encodes one sentence per call (to stay
bit-identical with the 2025 run) and runs KeyBERT + NER on every sentence.
"""

from __future__ import annotations

import time

from common import PASSAGE, PeakMemory, save

from mcqgen import models
from mcqgen.config import PipelineConfig


def timed(fn, *args, repeat: int = 1, **kwargs) -> float:
    fn(*args, **kwargs)  # warm-up
    t0 = time.perf_counter()
    for _ in range(repeat):
        fn(*args, **kwargs)
    return (time.perf_counter() - t0) / repeat


def main() -> None:
    cfg = PipelineConfig()
    nlp = models.spacy_nlp(cfg.spacy_model)
    base = [s.text.strip() for s in nlp(PASSAGE.replace("\n", " ")).sents]
    sentences = (base * (200 // len(base) + 1))[:200]
    with PeakMemory() as mem:
        emb = models.embedder(cfg.embedder)
        per_call = timed(lambda: [emb.encode(s) for s in sentences])
        batched = timed(lambda: emb.encode(sentences, batch_size=32))
        kb = models.keybert(cfg.embedder)
        sample = sentences[:40]
        keybert = timed(lambda: [kb.extract_keywords(s, keyphrase_ngram_range=(1, 3),
                                                     stop_words="english", top_n=5) for s in sample])
        ner = models.ner_pipeline(cfg.ner)
        ner_t = timed(lambda: [ner(s) for s in sample])
    n = len(sentences)
    res = {
        "n_sentences": n,
        "minilm_per_call_sent_per_s": round(n / per_call, 1),
        "minilm_batched_sent_per_s": round(n / batched, 1),
        "batching_speedup": round(per_call / batched, 1),
        "keybert_ms_per_sentence": round(1000 * keybert / len(sample), 1),
        "ner_ms_per_sentence": round(1000 * ner_t / len(sample), 1),
        "peak_rss_gb": mem.peak_gb,
    }
    print(res)
    save("encoders", res)


if __name__ == "__main__":
    main()
