import pytest

from mcqgen.evaluate import aggregate
from mcqgen.metrics import compute_metrics, distractor_overlaps_answer


def test_legacy_run_metrics_match_audit(legacy_sections, legacy_enriched, legacy_mcqs):
    m = compute_metrics(legacy_sections, legacy_mcqs, legacy_enriched)
    assert m["n_mcqs"] == 7
    assert m["n_sentences_kept"] == 21
    assert m["kept_candidate_verbatim_rate"] == round(7 / 21, 4)      # audit §5.2
    assert m["kept_any_candidate_verbatim_rate"] == round(19 / 21, 4)
    assert m["sections_with_kept_sentences"] == 7                     # 2 of 9 sections get nothing
    assert m["option_validity_rate"] == 1.0
    assert m["cloze_rate"] == 0.0
    assert m["answer_leak_rate"] == 0.0
    assert 0 <= m["mean_source_position"] < 0.5                       # skewed to the start


def test_aggregate_micro_averages_by_mcq_count():
    docs = {
        "a": {"n_mcqs": 1, "n_rejected": 1, "cloze_rate": 1.0, "section_coverage": 1.0},
        "b": {"n_mcqs": 3, "n_rejected": 0, "cloze_rate": 0.0, "section_coverage": 0.5},
    }
    agg = aggregate(docs)
    assert agg["cloze_rate"] == 0.25
    assert agg["section_coverage"] == 0.75
    assert agg["yield_rate"] == 0.8


# --- the overlap rule: enabled once distractor_overlaps_answer is implemented ---------

def _overlap_or_skip(d, a):
    try:
        return distractor_overlaps_answer(d, a)
    except NotImplementedError:
        pytest.skip("distractor_overlaps_answer not implemented yet")


@pytest.mark.parametrize(
    "distractor, answer",
    [
        ("program", "program specification"),   # fragment of the answer (baseline output)
        ("specification", "program specification"),
        ("Software", "software"),                # same word, different case
        ("software process", "process"),          # answer inside the distractor
    ],
)
def test_overlap_detected(distractor, answer):
    assert _overlap_or_skip(distractor, answer) is True


@pytest.mark.parametrize(
    "distractor, answer",
    [
        ("router", "switch"),
        ("broadcast", "multicast"),               # shares letters, not a word
    ],
)
def test_distinct_terms_do_not_overlap(distractor, answer):
    assert _overlap_or_skip(distractor, answer) is False
