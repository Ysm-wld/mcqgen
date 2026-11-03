"""LLM generation and verification with a scripted fake model server (no models needed)."""

import json

from mcqgen import llm_generate as L
from mcqgen.config import PipelineConfig
from mcqgen.schemas import EnrichedSentence, Section
from mcqgen.serving import ChatResult

SECTION = Section(header="Devices", content=(
    "A hub repeats every frame to all ports. A switch learns which address is on which port. "
    "It forwards a frame only to the destination port. A router connects different networks. "
    "Each router interface is its own broadcast domain."))


def entry(sentence, score=0.9, section=0):
    return EnrichedSentence(header="Devices", sentence_num=1, sentence=sentence, clean_sentence=sentence,
                            keywords=[], entities=[], answer_candidates=[], relevance_score=score,
                            section_index=section)


def item(stem, options, key, quote):
    return json.dumps({"stem": stem, "options": options, "answer_index": key,
                       "rationale": "Stated directly in the passage.", "evidence_quote": quote})


class FakeServer:
    def __init__(self, role, script):
        self.role, self.script = role, script

    def chat(self, messages, schema=None, max_tokens=0, seed=0):
        return ChatResult(self.script(messages, schema), 10, 10, 0.01, "stop")


class FakeManager:
    def __init__(self, generator_script, checker_script):
        self.scripts = {"gen": generator_script, "check": checker_script}
        self.swaps = 0
        self.current = None

    def use(self, spec):
        role = "gen" if "Qwen" in spec.gguf else "check"
        if role != self.current:
            self.swaps += 1
            self.current = role
        return FakeServer(role, self.scripts[role])

    def close(self):
        pass


def test_passage_is_the_sentence_with_neighbours():
    e = entry("A switch learns which address is on which port.")
    p = L.passage_for(e, [SECTION], window=1, max_chars=1000)
    assert p.startswith("A hub repeats") and p.endswith("destination port.")
    short = L.passage_for(e, [SECTION], window=2, max_chars=120)
    assert "switch learns" in short and len(short) <= 120


def test_local_checks():
    good = L.GeneratedItem.model_validate_json(item(
        "Which device forwards a frame only to the destination port?",
        ["switch", "hub", "router", "repeater"], 0, "It forwards a frame only to the destination port."))
    assert L.local_failures(good, SECTION.content) == []
    bad = good.model_copy(update={"options": ["switch", "switches", "router", "hub"],
                                  "evidence_quote": "Switches are fast."})
    # "switches" duplicates the key "switch" and so also overlaps it
    assert set(L.local_failures(bad, SECTION.content)) == {L.REJECT_EVIDENCE, L.REJECT_DUP_OPTIONS,
                                                           L.REJECT_OVERLAP}
    leak = good.model_copy(update={"stem": "Why does a switch forward frames to one port?"})
    assert L.local_failures(leak, SECTION.content) == [L.REJECT_LEAK]


def test_generate_verify_repair(monkeypatch):
    sentences = [entry("A hub repeats every frame to all ports.", 0.9),
                 entry("A switch learns which address is on which port.", 0.8),
                 entry("A router connects different networks.", 0.7)]
    calls = {"gen": 0}

    def generator(messages, schema):
        calls["gen"] += 1
        focus = messages[1]["content"]
        repair = len(messages) > 2
        if "hub repeats" in focus.split("Focus on this sentence:")[1]:
            return item("Which device repeats every frame to all ports?",
                        ["hub", "switch", "router", "bridge"], 0, "A hub repeats every frame to all ports.")
        if "switch learns" in focus.split("Focus on this sentence:")[1]:
            quote = "A switch learns which address is on which port." if repair else "Switches learn things."
            return item("Which device learns which address is on which port?",
                        ["switch", "hub", "router", "modem"], 0, quote)
        return item("What connects different networks?", ["router", "hub", "switch", "cable"], 0,
                    "A router connects different networks.")

    def checker(messages, schema):
        text = messages[0]["content"]
        return "B" if "connects different networks?" in text else "A"  # disagrees on the router item

    manager = FakeManager(generator, checker)
    cfg = PipelineConfig(generator="llm", mcq_target=3, candidate_multiplier=1)
    res = L.generate_llm(sentences, [SECTION], cfg, manager=manager)

    assert sorted(q.answer for q in res.mcqs) == ["hub", "switch"]
    assert [r.reason for r in res.rejections] == [L.REJECT_CHECKER]
    assert res.stats["repaired_attempts"] == 2 and res.stats["repaired_and_passed"] == 1
    assert calls["gen"] == 5                       # 3 first drafts + 2 repairs
    assert manager.swaps == 4                      # gen -> check -> gen -> check
    assert all(q.source_sentence in SECTION.content for q in res.mcqs)
    assert all(set(q.options) >= {q.answer} and len(q.options) == 4 for q in res.mcqs)


def test_invalid_output_is_rejected_not_raised():
    manager = FakeManager(lambda m, s: "not json", lambda m, s: "A")
    cfg = PipelineConfig(generator="llm", mcq_target=1, candidate_multiplier=1, llm_repair=False)
    res = L.generate_llm([entry("A hub repeats every frame to all ports.")], [SECTION], cfg, manager=manager)
    assert res.mcqs == [] and res.rejections[0].reason == L.REJECT_LLM_INVALID
