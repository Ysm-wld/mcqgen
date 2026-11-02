"""The M1 fixes, each behind its own PipelineConfig switch (models stubbed)."""

import pytest
import torch

from mcqgen import enrich as E
from mcqgen import generate as G
from mcqgen import models
from mcqgen.config import PipelineConfig
from mcqgen.schemas import MCQ, EnrichedSentence

from .conftest import ROOT

FIXED = PipelineConfig.load(ROOT / "configs" / "classic-fixed.json")


def sentence(text, candidates, header="H", score=0.9, section=0):
    return EnrichedSentence(header=header, sentence_num=1, sentence=text, clean_sentence=text,
                            keywords=candidates, entities=[], answer_candidates=candidates,
                            relevance_score=score, section_index=section)


class StubEmbedder:
    """encode() passes strings through; similarity comes from a lookup table."""

    def __init__(self, sims: dict[str, float]):
        self.sims = sims

    def encode(self, x, **_):
        return x


@pytest.fixture
def stub_similarity(monkeypatch):
    def install(sims: dict[str, float]):
        monkeypatch.setattr(models, "embedder", lambda spec: StubEmbedder(sims))
        monkeypatch.setattr(models, "cos_sim",
                            lambda a, b: torch.tensor([[sims.get(c, 0.0) for c in b]]))
    return install


# --- answer choice -----------------------------------------------------------------

def test_first_policy_rejects_non_span_first_candidate():
    entry = sentence("A hub repeats every frame.", ["hub repeats frame", "hub"])
    assert G.choose_answer(entry, PipelineConfig()) == ("hub repeats frame", G.REJECT_NOT_VERBATIM)


def test_first_verbatim_policy_takes_first_real_span():
    entry = sentence("A hub repeats every frame.", ["hub repeats frame", "hub"])
    assert G.choose_answer(entry, FIXED) == ("hub", None)


# --- question input and leak repair --------------------------------------------------

@pytest.mark.parametrize("highlight_all, expected", [
    (True, "generate question: <hl> hub <hl> and <hl> hub <hl>"),
    (False, "generate question: <hl> hub <hl> and hub"),
])
def test_highlight_occurrences(monkeypatch, highlight_all, expected):
    prompts = []
    monkeypatch.setattr(models, "qg_pipeline",
                        lambda spec: lambda p, **kw: prompts.append(p) or [{"generated_text": "Q?"}])
    G.generate_question("hub and hub", "hub", PipelineConfig(highlight_all_occurrences=highlight_all))
    assert prompts == [expected]


def test_leak_repair_ignoring_case():
    assert G.clean_question("Hub relays frames?", "hub", ignore_case=True) == "_____ relays frames?"


# --- distractors -----------------------------------------------------------------------

def test_document_distractors_filter_and_band(stub_similarity):
    stub_similarity({"switch": 0.7, "router": 0.65, "bridge": 0.6, "hub port": 0.9,
                     "hubs": 0.95, "frame": 0.1, "network switch": 0.68})
    pool = ["hubs", "hub port", "switch", "network switch", "router", "frame", "bridge"]
    out = G.document_distractors("hub", "What repeats frames?", pool, FIXED)
    # "hubs"/"hub port" overlap the answer, "frame" is in the question and below the band,
    # "network switch" overlaps the already chosen "switch".
    assert out == ["switch", "router", "bridge"]


def test_document_distractors_relax_length_only_when_needed(stub_similarity):
    stub_similarity({"collision domain": 0.7, "broadcast domain": 0.6, "single wire": 0.5,
                     "router": 0.4})
    pool = ["router", "collision domain", "broadcast domain", "single wire"]
    out = G.document_distractors("access point", "What is wireless?", pool, FIXED)
    assert out == ["collision domain", "broadcast domain", "single wire"]


# --- selection -------------------------------------------------------------------------

def mcq(answer, source):
    return MCQ(header="H", question=f"What is {source}?", options=[answer, "a", "b", "c"],
               answer=answer, source_sentence=source)


def test_ranked_selection_spreads_over_sections_and_skips_repeated_answers():
    items = [
        (sentence("s1", ["x"], score=0.9, section=0), mcq("switch", "s1")),
        (sentence("s2", ["x"], score=0.8, section=0), mcq("router", "s2")),
        (sentence("s3", ["x"], score=0.7, section=1), mcq("Switches", "s3")),  # repeats an answer
        (sentence("s4", ["x"], score=0.6, section=1), mcq("hub", "s4")),
        (sentence("s5", ["x"], score=0.5, section=2), mcq("bridge", "s5")),
    ]
    chosen = G.select_ranked(items, target=3)
    assert [m.answer for m in chosen] == ["switch", "hub", "bridge"]  # one per section, document order


def test_ranked_generation_counts_unselected(monkeypatch):
    monkeypatch.setattr(G, "generate_question", lambda ctx, ans, cfg: f"What is described here about {ans[::-1]}?")
    monkeypatch.setattr(G, "document_distractors", lambda *a: ["d1", "d2", "d3"])
    cfg = FIXED.overrides(mcq_target=2)
    words = ["hub", "switch", "router", "bridge", "gateway"]
    data = [sentence(f"The {w} matters.", [w], section=i % 2) for i, w in enumerate(words)]
    res = G.generate_mcqs(data, cfg, pool=[])
    assert len(res.mcqs) == 2 and res.unselected == 3 and res.unexamined == 0


# --- stage 2 switches ----------------------------------------------------------------

def test_keep_fraction_keeps_top_ranked():
    cfg = PipelineConfig(relevance_keep_fraction=0.5)
    assert E._keep_mask([0.1, 0.9, 0.5, 0.3], cfg) == [False, True, True, False]


def test_noun_chunk_terms_are_verbatim_spans():
    doc = models.spacy_nlp("en_core_web_sm")("The switch forwards each frame to the destination port.")
    span = next(iter(doc.sents))
    terms = E.noun_chunk_terms(span, span.text)
    assert terms and all(t in span.text for t in terms)
    assert "switch" in terms and not any(t.lower().startswith("the ") for t in terms)


def test_noun_chunk_terms_skip_zero_width_characters():
    doc = models.spacy_nlp("en_core_web_sm")("The \u200b Software development process has phases.")
    span = next(iter(doc.sents))
    assert all("\u200b" not in t for t in E.noun_chunk_terms(span, span.text))


def test_fixed_preset_turns_every_switch_on():
    default = PipelineConfig()
    changed = {k for k in PipelineConfig.model_fields if getattr(FIXED, k) != getattr(default, k)}
    assert changed == {"ingestion", "relevance_method", "relevance_keep_fraction", "answer_candidates", "use_ner",
                       "answer_policy", "highlight_all_occurrences", "leak_repair_ignore_case",
                       "selection", "candidate_multiplier", "distractor_source"}


def test_shortlist_takes_sections_in_turn_and_keeps_order():
    data = [sentence(f"s{i}", ["x"], score=sc, section=sec)
            for i, (sc, sec) in enumerate([(0.9, 0), (0.8, 0), (0.7, 0), (0.2, 1), (0.6, 2)])]
    assert [s.sentence for s in G.shortlist(data, 3)] == ["s0", "s3", "s4"]
