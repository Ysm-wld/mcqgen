"""Stage 2: sentence segmentation, answer candidates and relevance filtering.

Ported from the notebook's Stage 2 with unchanged behaviour. Known baseline issues kept
on purpose (fixed and measured in Phase 3):
  * relevance is cosine similarity to the *first* `global_context_chars` of the document,
    which biases selection towards the start of the document;
  * KeyBERT keyphrases are stopword-stripped n-grams, often not verbatim spans.
"""

from __future__ import annotations

import re

from . import models
from .config import PipelineConfig
from .schemas import EnrichedSentence, Section


def clean_sentence(sentence: str) -> str:
    sentence = re.sub(r"^[\d\)\.\-\s]+", "", sentence)  # leading numbering / bullets
    return sentence.replace("\n", " ").strip()


def segment_sentences(text: str, cfg: PipelineConfig) -> list[str]:
    doc = models.spacy_nlp(cfg.spacy_model)(text)
    return [s.text.strip() for s in doc.sents if len(s.text.strip()) > cfg.min_sentence_chars]


def extract_keywords(sentence: str, cfg: PipelineConfig) -> list[str]:
    kws = models.keybert(cfg.embedder).extract_keywords(
        sentence,
        keyphrase_ngram_range=tuple(cfg.keyphrase_ngram_range),
        stop_words="english",
        top_n=cfg.keyphrase_top_n,
    )
    return [kw for kw, _score in kws]


def extract_entities(sentence: str, cfg: PipelineConfig) -> list[str]:
    entities = models.ner_pipeline(cfg.ner)(sentence)
    # dict.fromkeys keeps first-seen order; the notebook used a set (arbitrary order).
    return list(dict.fromkeys(e["word"].strip() for e in entities if e["word"].strip()))


def build_global_context(sections: list[Section], cfg: PipelineConfig) -> str:
    combined = " ".join(f"{s.header} {s.content}" for s in sections)
    return combined[: cfg.global_context_chars]


def relevance_scores(sentences: list[str], context: str, cfg: PipelineConfig) -> list[float]:
    model = models.embedder(cfg.embedder)
    context_emb = model.encode(context, convert_to_tensor=True)
    # One sentence per call, as in the notebook: batching pads inputs and can move a
    # score across the 4th decimal, which would change which sentences pass the threshold.
    return [
        round(models.cos_sim(model.encode(s, convert_to_tensor=True), context_emb).item(), 4)
        for s in sentences
    ]


def enrich_section(
    section: Section, section_index: int, context: str, cfg: PipelineConfig
) -> list[EnrichedSentence]:
    sentences = segment_sentences(section.content, cfg)
    cleaned = [clean_sentence(s) for s in sentences]
    scores = relevance_scores(cleaned, context, cfg)
    results = []
    for i, (raw, clean, score) in enumerate(zip(sentences, cleaned, scores)):
        keywords = extract_keywords(clean, cfg)
        entities = extract_entities(clean, cfg)
        results.append(
            EnrichedSentence(
                header=section.header.strip(),
                sentence_num=i + 1,
                sentence=raw,
                clean_sentence=clean,
                keywords=keywords,
                entities=entities,
                answer_candidates=entities if entities else keywords,
                relevance_score=score,
                section_index=section_index,
            )
        )
    return results


def enrich(sections: list[Section], cfg: PipelineConfig) -> tuple[list[EnrichedSentence], int]:
    """Return (sentences passing the relevance threshold, total sentences seen)."""
    context = build_global_context(sections, cfg)
    all_sentences = [
        s for idx, sec in enumerate(sections) for s in enrich_section(sec, idx, context, cfg)
    ]
    kept = [s for s in all_sentences if s.relevance_score >= cfg.relevance_threshold]
    return kept, len(all_sentences)
