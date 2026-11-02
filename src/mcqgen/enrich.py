"""Stage 2: sentence segmentation, relevance filtering and answer candidates.

Defaults reproduce the 2025 notebook. Switches in PipelineConfig (all off by default):
  * relevance_method="centroid": similarity to the mean of all sentence embeddings
    instead of to the document's first 2,048 characters (which biased selection towards
    the start of the document);
  * relevance_keep_fraction: keep the top fraction by score instead of a fixed threshold;
  * answer_candidates="noun_chunks": spaCy noun chunks ranked by similarity to the
    sentence. Unlike KeyBERT's stopword-stripped n-grams they are always verbatim spans;
  * use_ner=False: skip BERT-NER (CoNLL entity types rarely occur in lecture text).

In every mode, relevance is scored first and the expensive candidate extraction runs
only on sentences that survive the filter. Outputs are unchanged by that ordering.
"""

from __future__ import annotations

import math
import re

from . import models
from .config import PipelineConfig
from .schemas import EnrichedSentence, Section

# Leading words that are part of a noun chunk but not of an answer term.
_CHUNK_TRIM_POS = {"DET", "PRON", "PART", "PUNCT", "NUM", "ADV", "CCONJ", "SPACE", "X"}
# Zero-width and byte-order characters that PDFs leave in extracted text.
_INVISIBLE = "\u200b\u200c\u200d\u2060\ufeff"


def _is_noise(token) -> bool:
    return (token.pos_ in _CHUNK_TRIM_POS or token.is_stop or token.is_space
            or not token.text.strip(_INVISIBLE + " "))


def clean_sentence(sentence: str) -> str:
    sentence = re.sub(r"^[\d\)\.\-\s]+", "", sentence)  # leading numbering / bullets
    return sentence.replace("\n", " ").strip()


def _sentence_spans(text: str, cfg: PipelineConfig) -> list:
    doc = models.spacy_nlp(cfg.spacy_model)(text)
    return [s for s in doc.sents if len(s.text.strip()) > cfg.min_sentence_chars]


def segment_sentences(text: str, cfg: PipelineConfig) -> list[str]:
    return [s.text.strip() for s in _sentence_spans(text, cfg)]


def extract_keywords(sentence: str, cfg: PipelineConfig) -> list[str]:
    kws = models.keybert(cfg.embedder).extract_keywords(
        sentence,
        keyphrase_ngram_range=tuple(cfg.keyphrase_ngram_range),
        stop_words="english",
        top_n=cfg.keyphrase_top_n,
    )
    return [kw for kw, _score in kws]


def noun_chunk_terms(span, clean: str) -> list[str]:
    """Noun chunks of a sentence span, trimmed of leading determiners etc., kept only if
    the trimmed text occurs verbatim in the cleaned sentence."""
    terms: list[str] = []
    for chunk in span.noun_chunks:
        tokens = list(chunk)
        while tokens and _is_noise(tokens[0]):
            tokens = tokens[1:]
        while tokens and _is_noise(tokens[-1]) and not tokens[-1].is_alpha:
            tokens = tokens[:-1]
        if not tokens or all(t.pos_ == "PRON" or t.is_stop for t in tokens):
            continue
        term = span.doc.text[tokens[0].idx: tokens[-1].idx + len(tokens[-1].text)]
        if any(ch in term for ch in _INVISIBLE):
            continue
        if len(term) >= 3 and term in clean and term not in terms:
            terms.append(term)
    return terms


def document_terms(sections: list[Section], cfg: PipelineConfig) -> list[str]:
    """Every noun-chunk term in the document, in first-seen order (distractor pool)."""
    seen: dict[str, None] = {}
    for sec in sections:
        for span in _sentence_spans(sec.content, cfg):
            for term in noun_chunk_terms(span, clean_sentence(span.text)):
                seen.setdefault(term, None)
    return list(seen)


def rank_terms(sentence: str, terms: list[str], cfg: PipelineConfig) -> list[str]:
    """KeyBERT's ranking (cosine to the sentence) over a given candidate list."""
    if not terms:
        return []
    model = models.embedder(cfg.embedder)
    sims = models.cos_sim(model.encode(sentence, convert_to_tensor=True),
                          model.encode(terms, convert_to_tensor=True))[0]
    order = sims.argsort(descending=True).tolist()
    return [terms[i] for i in order[: cfg.keyphrase_top_n]]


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


def centroid_scores(sentences: list[str], cfg: PipelineConfig) -> list[float]:
    if not sentences:
        return []
    embs = models.embedder(cfg.embedder).encode(sentences, convert_to_tensor=True,
                                                normalize_embeddings=True, batch_size=32)
    centroid = embs.mean(dim=0, keepdim=True)
    return [round(s, 4) for s in models.cos_sim(embs, centroid)[:, 0].tolist()]


def _keep_mask(scores: list[float], cfg: PipelineConfig) -> list[bool]:
    if cfg.relevance_keep_fraction is None:
        return [s >= cfg.relevance_threshold for s in scores]
    k = math.ceil(cfg.relevance_keep_fraction * len(scores))
    cutoff = sorted(scores, reverse=True)[k - 1] if k else math.inf
    return [s >= cutoff for s in scores]


def enrich(sections: list[Section], cfg: PipelineConfig) -> tuple[list[EnrichedSentence], int]:
    """Return (sentences passing the relevance filter, total sentences seen)."""
    rows = []  # (section_index, header, sentence_num, raw, clean, span)
    for idx, sec in enumerate(sections):
        for i, span in enumerate(_sentence_spans(sec.content, cfg)):
            raw = span.text.strip()
            rows.append((idx, sec.header.strip(), i + 1, raw, clean_sentence(raw), span))

    cleaned = [r[4] for r in rows]
    if cfg.relevance_method == "prefix":
        scores = relevance_scores(cleaned, build_global_context(sections, cfg), cfg)
    else:
        scores = centroid_scores(cleaned, cfg)

    kept = []
    for (idx, header, num, raw, clean, span), score, keep in zip(rows, scores, _keep_mask(scores, cfg)):
        if not keep:
            continue
        if cfg.answer_candidates == "keybert":
            keywords = extract_keywords(clean, cfg)
        else:
            keywords = rank_terms(clean, noun_chunk_terms(span, clean), cfg)
        entities = extract_entities(clean, cfg) if cfg.use_ner else []
        kept.append(EnrichedSentence(
            header=header, sentence_num=num, sentence=raw, clean_sentence=clean,
            keywords=keywords, entities=entities,
            answer_candidates=entities if entities else keywords,
            relevance_score=score, section_index=idx,
        ))
    return kept, len(rows)
