"""Reference-free quality metrics for a set of generated MCQs.

These need no gold labels, so they work on any document, including the saved legacy
run. They measure *structural* quality (are the options well formed, is the answer given
away, is the whole document covered). They do not measure whether a question is
pedagogically good; that needs the gold set planned for Phase 3.
"""

from __future__ import annotations

import re
from collections import Counter

from .schemas import MCQ, EnrichedSentence, Rejection, Section

BLANK = "_____"
_ARTICLES = {"a", "an", "the"}


def _singular(word: str) -> str:
    """Naive English plural strip: routers -> router, switches -> switch; 'access' unchanged."""
    if len(word) > 4 and word.endswith("es") and word[:-2].endswith(("ch", "sh", "x", "ss", "z")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def terms(text: str) -> frozenset[str]:
    """Lower-cased, singularised words without articles; a trailing number on a word is
    dropped so labels like "Switch1" count as the word "switch"."""
    words = (re.sub(r"(?<=[a-z])\d+$", "", w) for w in re.findall(r"[a-z0-9]+", text.lower()))
    return frozenset(_singular(w) for w in words if w not in _ARTICLES)


def distractor_overlaps_answer(distractor: str, answer: str) -> bool:
    """True if `distractor` gives away, or is a fragment of, the correct `answer`.

    Example from the baseline output: answer "program specification" with distractors
    "program" and "specification". A student can pick the longest option that contains
    the others without knowing anything.

    Rule: one option's words are a subset of the other's (either direction). Word-level,
    so "broadcast"/"multicast" do not overlap, and options that merely share a word
    ("software engineering"/"software process") are allowed.
    """
    d, a = terms(distractor), terms(answer)
    if not d or not a:
        return False
    return d <= a or a <= d


def _locate(sentence: str, sections: list[Section]) -> tuple[int, int] | None:
    """(section index, char offset in the whole document) of a sentence, if found."""
    needle = sentence.strip()[:60]
    offset = 0
    for idx, sec in enumerate(sections):
        pos = sec.content.find(needle)
        if pos >= 0:
            return idx, offset + pos
        offset += len(sec.content) + 1
    return None


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def compute_metrics(
    sections: list[Section],
    mcqs: list[MCQ],
    enriched: list[EnrichedSentence] | None = None,
    rejections: list[Rejection] | None = None,
    n_sentences_total: int | None = None,
    unexamined: int | None = None,
    unselected: int | None = None,
) -> dict:
    n = len(mcqs)
    doc_chars = sum(len(s.content) + 1 for s in sections) or 1

    located = [_locate(q.source_sentence, sections) for q in mcqs]
    covered = {loc[0] for loc in located if loc}
    positions = [loc[1] / doc_chars for loc in located if loc]

    n_distractors = 0
    duplicates = 0
    overlaps = 0
    valid_options = 0
    for q in mcqs:
        distractors = [o for o in q.options if o != q.answer]
        n_distractors += len(distractors)
        lowered = [o.lower() for o in q.options]
        duplicates += len(lowered) - len(set(lowered))
        if len(q.options) == 4 and len(set(lowered)) == 4 and q.answer in q.options:
            valid_options += 1
        overlaps += sum(distractor_overlaps_answer(d, q.answer) for d in distractors)
    answer_counts = Counter(terms(q.answer) for q in mcqs)

    m: dict = {
        "n_sections": len(sections),
        "n_mcqs": n,
        # --- coverage: does the quiz span the document, or just its beginning? -------
        "section_coverage": _rate(len(covered), len(sections)),
        # The same, but out of what n items could reach: 7 items cannot cover 17 sections.
        "section_coverage_attainable": _rate(len(covered), min(len(sections), n)),
        "mean_source_position": round(sum(positions) / len(positions), 4) if positions else None,
        # --- option quality ------------------------------------------------------------
        "option_validity_rate": _rate(valid_options, n),
        "distractor_duplicate_rate": _rate(duplicates, n_distractors),
        "distractor_answer_overlap_rate": _rate(overlaps, n_distractors),
        # Items whose answer repeats an earlier item's answer (same words) in this document.
        "duplicate_answer_count": sum(c - 1 for c in answer_counts.values()),
        # --- question form -------------------------------------------------------------
        "answer_leak_rate": _rate(sum(q.answer.lower() in q.question.lower() for q in mcqs), n),
        "answer_verbatim_in_source_rate": _rate(sum(q.answer in q.source_sentence for q in mcqs), n),
        "cloze_rate": _rate(sum(BLANK in q.question for q in mcqs), n),
        # Test-wise cue: the key is strictly the longest option (chance level is ~0.25).
        "key_longest_rate": _rate(sum(len(q.answer) > max((len(o) for o in q.options if o != q.answer),
                                                           default=0) for q in mcqs), n),
        "mean_question_words": round(sum(len(q.question.split()) for q in mcqs) / n, 2) if n else None,
    }

    if enriched is not None:
        m["n_sentences_kept"] = len(enriched)
        kept_sections = Counter(e.header for e in enriched)
        m["sections_with_kept_sentences"] = sum(1 for s in sections if kept_sections[s.header.strip()])
        m["kept_candidate_verbatim_rate"] = _rate(
            sum(bool(e.answer_candidates) and e.answer_candidates[0] in e.clean_sentence for e in enriched),
            len(enriched),
        )
        m["kept_any_candidate_verbatim_rate"] = _rate(
            sum(any(c in e.clean_sentence for c in e.answer_candidates) for e in enriched),
            len(enriched),
        )
    if n_sentences_total is not None:
        m["n_sentences_total"] = n_sentences_total
    if rejections is not None:
        # Yield = valid items built / sentences examined. With ranked selection, valid
        # items beyond mcq_target are built but not selected; they still count as yield.
        built = n + (unselected or 0)
        m["n_rejected"] = len(rejections)
        m["yield_rate"] = _rate(built, built + len(rejections))
        m["rejections_by_reason"] = dict(Counter(r.reason for r in rejections).most_common())
    if unexamined is not None:
        m["n_unexamined"] = unexamined
    if unselected is not None:
        m["n_unselected"] = unselected
    return m
