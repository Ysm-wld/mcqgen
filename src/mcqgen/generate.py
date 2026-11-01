"""Stage 3: question generation and distractor selection.

Ported from the notebook's Stage 3. Behaviour is unchanged except for determinism:
the notebook picked distractors with `list(set(...))[:3]` (order depends on Python's
per-process hash seed) and shuffled options without a seed. Here duplicates are removed
in ranked order and shuffling uses `cfg.seed`. Known baseline issues kept on purpose:
answer = first candidate only, every occurrence highlighted, distractors drawn from the
answer's own sentence, case-inconsistent leak repair, first-N (not best-N) selection.
"""

from __future__ import annotations

import logging
import random
import re

from . import models
from .config import PipelineConfig
from .schemas import MCQ, EnrichedSentence, GenerationResult, Rejection

log = logging.getLogger(__name__)

REJECT_NO_CANDIDATE = "no_answer_candidate"
REJECT_NOT_VERBATIM = "answer_not_verbatim_in_sentence"
REJECT_QG_EMPTY = "qg_empty_output"
REJECT_TOO_SHORT = "question_too_short"
REJECT_LEAK = "answer_leaks_into_question"
REJECT_FEW_DISTRACTORS = "too_few_distractors"


def generate_question(context: str, answer: str, cfg: PipelineConfig) -> str:
    highlighted = context.replace(answer, f"<hl> {answer} <hl>")
    try:
        result = models.qg_pipeline(cfg.qg)(
            f"generate question: {highlighted}",
            max_new_tokens=cfg.qg_max_new_tokens,
            do_sample=False,
        )
    except Exception:
        log.exception("question generation failed for answer %r", answer)
        return ""
    return result[0]["generated_text"].strip() if result else ""


def wordnet_distractors(word: str) -> list[str]:
    names: dict[str, None] = {}
    for syn in models.wordnet().synsets(word):
        for lemma in syn.lemmas():
            name = lemma.name().replace("_", " ").lower()
            if name != word.lower():
                names[name] = None
    return list(names)[:5]


def embedding_distractors(answer: str, context: str, cfg: PipelineConfig) -> list[str]:
    words = list(dict.fromkeys(context.lower().split()))
    words = [w.strip(".,()[]") for w in words if len(w) > 3 and w.lower() != answer.lower()]
    words = [w for w in words if w.isalpha()]
    if not words:
        return []
    model = models.embedder(cfg.embedder)
    answer_emb = model.encode(answer, convert_to_tensor=True)
    word_embs = model.encode(words, convert_to_tensor=True)
    sims = models.cos_sim(answer_emb, word_embs)[0]
    out: list[str] = []
    for idx in sims.argsort(descending=True).tolist():
        cand = words[idx]
        if cand.lower() != answer.lower() and cand not in out:
            out.append(cand)
        if len(out) == cfg.distractor_top_k:
            break
    return out


def clean_question(question: str, answer: str) -> str:
    if answer.lower() in question.lower():
        return question.replace(answer, "_____").strip()  # case-sensitive: baseline bug A5
    return question.strip()


def find_abbreviations(sentence: str, answer: str) -> list[str]:
    """'Network Interface Card (NIC)' with answer 'Network Interface Card' -> ['NIC']."""
    match = re.search(rf"{re.escape(answer)}\s*\(([^)]+)\)", sentence, flags=re.IGNORECASE)
    if not match:
        return []
    abbrs = [a.strip() for a in re.split(r"[;,]", match.group(1))]
    return [a for a in abbrs if len(a) <= 6 and a.isupper()]


def replace_abbreviations(question: str, answer: str, abbreviations: list[str]) -> str:
    for abbr in abbreviations:
        pattern = re.compile(r"\b" + re.escape(abbr) + r"\b", flags=re.IGNORECASE)
        question = pattern.sub(answer, question)
    return question


def generate_mcqs(sentences: list[EnrichedSentence], cfg: PipelineConfig) -> GenerationResult:
    rng = random.Random(cfg.seed)
    mcqs: list[MCQ] = []
    rejections: list[Rejection] = []

    def reject(entry: EnrichedSentence, answer: str, reason: str, question: str = "") -> None:
        log.debug("rejected: %s", reason,
                  extra={"stage": "generate", "reason": reason, "answer": answer, "header": entry.header})
        rejections.append(
            Rejection(header=entry.header, sentence=entry.clean_sentence, answer=answer,
                      reason=reason, question=question)
        )

    for i, entry in enumerate(sentences):
        if len(mcqs) >= cfg.mcq_target:
            return GenerationResult(mcqs=mcqs, rejections=rejections, unexamined=len(sentences) - i)

        sentence = entry.clean_sentence.strip()
        answer = entry.answer_candidates[0] if entry.answer_candidates else ""
        if not sentence or not answer:
            reject(entry, answer, REJECT_NO_CANDIDATE)
            continue
        if answer not in sentence:
            reject(entry, answer, REJECT_NOT_VERBATIM)
            continue

        question = generate_question(sentence, answer, cfg)
        if not question:
            reject(entry, answer, REJECT_QG_EMPTY)
            continue
        if abbreviations := find_abbreviations(sentence, answer):
            question = replace_abbreviations(question, answer, abbreviations)
        question = clean_question(question, answer)
        if len(question.split()) < cfg.min_question_words:
            reject(entry, answer, REJECT_TOO_SHORT, question)
            continue
        if answer.lower() in question.lower():
            reject(entry, answer, REJECT_LEAK, question)
            continue

        distractors = embedding_distractors(answer, sentence, cfg)
        if len(distractors) < cfg.n_distractors:
            distractors += wordnet_distractors(answer)
        distractors = list(dict.fromkeys(distractors))[: cfg.n_distractors]
        if len(distractors) < cfg.n_distractors:
            reject(entry, answer, REJECT_FEW_DISTRACTORS, question)
            continue

        options = distractors + [answer]
        rng.shuffle(options)
        mcqs.append(
            MCQ(header=entry.header, question=question, options=options,
                answer=answer, source_sentence=sentence)
        )

    return GenerationResult(mcqs=mcqs, rejections=rejections)
