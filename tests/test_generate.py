import pytest

from mcqgen import generate as G
from mcqgen.config import PipelineConfig
from mcqgen.schemas import EnrichedSentence


def sentence(text, candidates, header="H"):
    return EnrichedSentence(header=header, sentence_num=1, sentence=text, clean_sentence=text,
                            keywords=candidates, entities=[], answer_candidates=candidates,
                            relevance_score=0.9)


@pytest.fixture
def fake_models(monkeypatch):
    """Replace the model calls so generation logic is tested without downloads."""
    monkeypatch.setattr(G, "generate_question", lambda ctx, ans, cfg: "What does the hub repeat to hosts?")
    monkeypatch.setattr(G, "embedding_distractors", lambda ans, ctx, cfg: ["switch", "router", "bridge", "switch"])
    monkeypatch.setattr(G, "wordnet_distractors", lambda word: [])


def test_clean_question_blanks_answer():
    assert G.clean_question("Is a hub a device?", "hub") == "Is a _____ a device?"


def test_clean_question_case_mismatch_is_a_known_baseline_bug():
    # Detected case-insensitively but replaced case-sensitively (audit §10.4).
    assert G.clean_question("Hub relays frames?", "hub") == "Hub relays frames?"


def test_abbreviations_found_and_replaced():
    s = "Every host has a Network Interface Card (NIC) to connect."
    abbrs = G.find_abbreviations(s, "Network Interface Card")
    assert abbrs == ["NIC"]
    assert G.replace_abbreviations("What does a nic do?", "Network Interface Card", abbrs) == \
        "What does a Network Interface Card do?"


def test_rejection_reasons(fake_models, monkeypatch):
    cfg = PipelineConfig()
    data = [
        sentence("No candidates here at all.", []),
        sentence("A hub repeats information to hosts.", ["hub repeats hosts"]),  # not a span
        sentence("A hub repeats information to hosts.", ["hub"]),
    ]
    res = G.generate_mcqs(data, cfg)
    assert [r.reason for r in res.rejections] == [G.REJECT_NO_CANDIDATE, G.REJECT_NOT_VERBATIM]
    assert len(res.mcqs) == 1
    q = res.mcqs[0]
    assert sorted(q.options) == ["bridge", "hub", "router", "switch"]  # deduped, top-3 kept
    assert q.answer == "hub"


def test_leak_and_short_question_rejected(monkeypatch):
    cfg = PipelineConfig()
    monkeypatch.setattr(G, "embedding_distractors", lambda *a: ["a1", "b1", "c1"])
    monkeypatch.setattr(G, "generate_question", lambda *a: "Why?")
    assert G.generate_mcqs([sentence("The hub repeats.", ["hub"])], cfg).rejections[0].reason == G.REJECT_TOO_SHORT
    monkeypatch.setattr(G, "generate_question", lambda *a: "What does the Hub repeat to hosts?")
    assert G.generate_mcqs([sentence("The Hub repeats.", ["Hub"])], cfg).mcqs  # repaired by blanking
    monkeypatch.setattr(G, "generate_question", lambda *a: "What does the HUB repeat to hosts?")
    assert G.generate_mcqs([sentence("The Hub repeats.", ["Hub"])], cfg).rejections[0].reason == G.REJECT_LEAK


def test_mcq_target_stops_early(fake_models):
    cfg = PipelineConfig(mcq_target=2)
    data = [sentence(f"The hub number {i} repeats.", ["hub"]) for i in range(5)]
    res = G.generate_mcqs(data, cfg)
    assert len(res.mcqs) == 2 and res.unexamined == 3


def test_option_order_is_seeded(fake_models):
    data = [sentence("A hub repeats information to hosts.", ["hub"])]
    a = G.generate_mcqs(data, PipelineConfig(seed=1)).mcqs[0].options
    b = G.generate_mcqs(data, PipelineConfig(seed=1)).mcqs[0].options
    assert a == b
