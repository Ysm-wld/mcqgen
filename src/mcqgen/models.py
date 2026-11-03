"""Lazy, cached access to the pretrained models.

Each model is loaded at most once per process. The original notebook loaded
all-MiniLM-L6-v2 three times (inside KeyBERT, for relevance, and for distractors);
here a single instance is shared, which gives identical outputs at a third of the memory.
"""

from __future__ import annotations

import logging
from functools import cache

from .config import ModelSpec

log = logging.getLogger(__name__)


def cos_sim(a, b):
    from sentence_transformers import util

    return util.cos_sim(a, b)


@cache
def spacy_nlp(name: str):
    import spacy

    log.info("loading spaCy model %s", name)
    return spacy.load(name)


@cache
def embedder(spec: ModelSpec):
    from sentence_transformers import SentenceTransformer

    log.info("loading embedder %s@%s", spec.name, spec.revision or "main")
    return SentenceTransformer(spec.name, revision=spec.revision, device="cpu")


@cache
def keybert(spec: ModelSpec):
    from keybert import KeyBERT

    return KeyBERT(model=embedder(spec))


@cache
def ner_pipeline(spec: ModelSpec):
    from transformers import pipeline

    log.info("loading NER model %s@%s", spec.name, spec.revision or "main")
    return pipeline(
        "ner",
        model=spec.name,
        tokenizer=spec.name,
        revision=spec.revision,
        aggregation_strategy="simple",
        device=-1,
    )


@cache
def qg_pipeline(spec: ModelSpec):
    from transformers import pipeline

    log.info("loading QG model %s@%s", spec.name, spec.revision or "main")
    return pipeline("text2text-generation", model=spec.name, revision=spec.revision, device=-1)


@cache
def wordnet():
    import nltk

    for pkg in ("wordnet", "omw-1.4"):
        try:
            nltk.data.find(f"corpora/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)
    from nltk.corpus import wordnet as wn

    return wn


def release_all() -> None:
    """Drop every cached model, e.g. before loading a local LLM that needs the RAM."""
    import gc

    for loader in (spacy_nlp, embedder, keybert, ner_pipeline, qg_pipeline):
        loader.cache_clear()
    gc.collect()
