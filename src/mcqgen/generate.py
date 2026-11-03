"""Stage 3: question generation and distractor selection.

Ported from the notebook's Stage 3. With default PipelineConfig the behaviour is the
2025 one except for determinism: the notebook picked distractors with
`list(set(...))[:3]` (order depends on Python's per-process hash seed) and shuffled
options without a seed. Here duplicates are removed in ranked order and shuffling uses
`cfg.seed`.

The 2025 issues are kept by default and fixed by switches (see config.py): answer =
first candidate only (`answer_policy`), every occurrence highlighted
(`highlight_all_occurrences`), case-inconsistent leak repair (`leak_repair_ignore_case`),
first-N selection (`selection`), distractors from the answer's own sentence
(`distractor_source`).
"""

from __future__ import annotations

import logging
import random
import re
from dataclasses import dataclass

from . import models
from .config import PipelineConfig
from .metrics import BLANK, distractor_overlaps_answer, terms
from .schemas import MCQ, EnrichedSentence, GenerationResult, Rejection

log = logging.getLogger(__name__)

REJECT_NO_CANDIDATE = "no_answer_candidate"
REJECT_NOT_VERBATIM = "answer_not_verbatim_in_sentence"
REJECT_QG_EMPTY = "qg_empty_output"
REJECT_TOO_SHORT = "question_too_short"
REJECT_LEAK = "answer_leaks_into_question"
REJECT_FEW_DISTRACTORS = "too_few_distractors"


def generate_question(context: str, answer: str, cfg: PipelineConfig) -> str:
    count = -1 if cfg.highlight_all_occurrences else 1
    highlighted = context.replace(answer, f"<hl> {answer} <hl>", count)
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


@dataclass
class TermPool:
    """A document's candidate distractor terms (one per normalised form), embedded once."""

    terms: list[str]
    embeddings: object

    @classmethod
    def build(cls, raw: list[str], cfg: PipelineConfig) -> TermPool:
        seen: set[frozenset[str]] = set()
        unique = []
        for c in raw:
            key = terms(c)
            if key and key not in seen:
                seen.add(key)
                unique.append(c)
        embs = models.embedder(cfg.embedder).encode(unique, convert_to_tensor=True, batch_size=64) if unique else None
        return cls(unique, embs)


def document_distractors(answer: str, question: str, pool: TermPool | list[str],
                         cfg: PipelineConfig) -> list[str]:
    """Distractors from the whole document's noun phrases.

    Excluded: anything that overlaps the answer (metrics.distractor_overlaps_answer) or
    appears in the question. Ranked by similarity to the answer inside a band: too
    similar is likely a synonym, too dissimilar is implausible. Candidates within one
    word of the answer's length are preferred; the length rule is relaxed only if too
    few remain. Chosen distractors may not overlap each other.
    """
    if not isinstance(pool, TermPool):
        pool = TermPool.build(pool, cfg)
    if not pool.terms:
        return []
    sims = models.cos_sim(models.embedder(cfg.embedder).encode(answer, convert_to_tensor=True),
                          pool.embeddings)[0].tolist()
    question_lower = question.lower()
    lo, hi = cfg.distractor_similarity_band
    ranked = sorted(((s, c) for s, c in zip(sims, pool.terms)
                     if lo <= s <= hi and not distractor_overlaps_answer(c, answer)
                     and c.lower() not in question_lower), reverse=True)
    n_words = len(answer.split())
    out: list[str] = []
    for strict in (True, False):
        for _, c in ranked:
            if strict and abs(len(c.split()) - n_words) > 1:
                continue
            if c in out or any(distractor_overlaps_answer(c, o) for o in out):
                continue
            out.append(c)
            if len(out) == cfg.n_distractors:
                return out
    return out


def clean_question(question: str, answer: str, ignore_case: bool = False) -> str:
    if answer.lower() not in question.lower():
        return question.strip()
    if ignore_case:
        return re.sub(re.escape(answer), BLANK, question, flags=re.IGNORECASE).strip()
    return question.replace(answer, BLANK).strip()  # case-sensitive: baseline bug A5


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


def choose_answer(entry: EnrichedSentence, cfg: PipelineConfig) -> tuple[str, str | None]:
    """(answer, rejection reason or None)."""
    sentence = entry.clean_sentence.strip()
    candidates = entry.answer_candidates
    if not sentence or not candidates or not candidates[0]:
        return (candidates[0] if candidates else ""), REJECT_NO_CANDIDATE
    if cfg.answer_policy == "first":
        answer = candidates[0]
        return answer, None if answer in sentence else REJECT_NOT_VERBATIM
    verbatim = [c for c in candidates if c and c in sentence]
    return (verbatim[0], None) if verbatim else (candidates[0], REJECT_NOT_VERBATIM)


def build_item(entry: EnrichedSentence, cfg: PipelineConfig, rng: random.Random,
               pool: list[str] | TermPool | None) -> MCQ | Rejection:
    """One MCQ from one enriched sentence, or the reason it could not be built."""

    def reject(answer: str, reason: str, question: str = "") -> Rejection:
        log.debug("rejected: %s", reason,
                  extra={"stage": "generate", "reason": reason, "answer": answer, "header": entry.header})
        return Rejection(header=entry.header, sentence=entry.clean_sentence, answer=answer,
                         reason=reason, question=question)

    sentence = entry.clean_sentence.strip()
    answer, reason = choose_answer(entry, cfg)
    if reason:
        return reject(answer, reason)

    question = generate_question(sentence, answer, cfg)
    if not question:
        return reject(answer, REJECT_QG_EMPTY)
    if abbreviations := find_abbreviations(sentence, answer):
        question = replace_abbreviations(question, answer, abbreviations)
    question = clean_question(question, answer, cfg.leak_repair_ignore_case)
    if len(question.split()) < cfg.min_question_words:
        return reject(answer, REJECT_TOO_SHORT, question)
    if answer.lower() in question.lower():
        return reject(answer, REJECT_LEAK, question)

    if cfg.distractor_source == "document":
        distractors = document_distractors(answer, question, pool or [], cfg)
    else:
        distractors = embedding_distractors(answer, sentence, cfg)
        if len(distractors) < cfg.n_distractors:
            distractors += wordnet_distractors(answer)
        distractors = list(dict.fromkeys(distractors))[: cfg.n_distractors]
    if len(distractors) < cfg.n_distractors:
        return reject(answer, REJECT_FEW_DISTRACTORS, question)

    options = distractors + [answer]
    rng.shuffle(options)
    return MCQ(header=entry.header, question=question, options=options,
               answer=answer, source_sentence=sentence)


def select_ranked(items: list[tuple[EnrichedSentence, MCQ]], target: int) -> list[MCQ]:
    """Best items by relevance, one section at a time, no repeated answers or sources.

    Sections take turns in the order of their best item, so a quiz shorter than the
    number of sections covers the most relevant sections first. Output is in document order.
    """
    by_section: dict[object, list[tuple[float, int, MCQ]]] = {}
    for pos, (entry, mcq) in enumerate(items):
        key = entry.section_index if entry.section_index is not None else entry.header
        by_section.setdefault(key, []).append((entry.relevance_score, pos, mcq))
    queues = sorted((sorted(v, key=lambda t: -t[0]) for v in by_section.values()),
                    key=lambda q: -q[0][0])
    chosen: list[tuple[int, MCQ]] = []
    used_answers: set[frozenset[str]] = set()
    used_sources: set[str] = set()
    while len(chosen) < target and any(queues):
        for queue in queues:
            while queue:
                _, pos, mcq = queue.pop(0)
                if terms(mcq.answer) in used_answers or mcq.source_sentence in used_sources:
                    continue
                chosen.append((pos, mcq))
                used_answers.add(terms(mcq.answer))
                used_sources.add(mcq.source_sentence)
                break
            if len(chosen) == target:
                break
    return [mcq for _, mcq in sorted(chosen, key=lambda t: t[0])]


def shortlist(sentences: list[EnrichedSentence], k: int) -> list[EnrichedSentence]:
    """The k most relevant sentences, taking sections in turn (document order kept), so
    ranked selection builds a bounded number of candidate items on long documents."""
    if len(sentences) <= k:
        return sentences
    by_section: dict[object, list[tuple[float, int]]] = {}
    for pos, s in enumerate(sentences):
        key = s.section_index if s.section_index is not None else s.header
        by_section.setdefault(key, []).append((s.relevance_score, pos))
    queues = sorted((sorted(v, reverse=True) for v in by_section.values()), key=lambda q: -q[0][0])
    picked: list[int] = []
    while len(picked) < k:
        for queue in queues:
            if queue and len(picked) < k:
                picked.append(queue.pop(0)[1])
    return [sentences[i] for i in sorted(picked)]


def generate_mcqs(sentences: list[EnrichedSentence], cfg: PipelineConfig,
                  pool: list[str] | TermPool | None = None) -> GenerationResult:
    """`pool`: the document's candidate terms, used when distractor_source="document"."""
    rng = random.Random(cfg.seed)
    rejections: list[Rejection] = []
    if cfg.distractor_source == "document" and pool is not None:
        pool = TermPool.build(pool, cfg)  # embed the document's terms once, not per item

    if cfg.selection == "document_order":
        mcqs: list[MCQ] = []
        for i, entry in enumerate(sentences):
            if len(mcqs) >= cfg.mcq_target:
                return GenerationResult(mcqs=mcqs, rejections=rejections, unexamined=len(sentences) - i)
            item = build_item(entry, cfg, rng, pool)
            (mcqs if isinstance(item, MCQ) else rejections).append(item)
        return GenerationResult(mcqs=mcqs, rejections=rejections)

    if cfg.candidate_multiplier:
        sentences = shortlist(sentences, round(cfg.candidate_multiplier * cfg.mcq_target))
    built: list[tuple[EnrichedSentence, MCQ]] = []
    for entry in sentences:
        item = build_item(entry, cfg, rng, pool)
        if isinstance(item, MCQ):
            built.append((entry, item))
        else:
            rejections.append(item)
    mcqs = select_ranked(built, cfg.mcq_target)
    return GenerationResult(mcqs=mcqs, rejections=rejections, unselected=len(built) - len(mcqs))
