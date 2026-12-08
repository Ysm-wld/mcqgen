"""Post-processing of LLM items and llama-server retry (no models, no network)."""

import io
import json
import urllib.error

import pytest

from mcqgen import serving
from mcqgen.llm_generate import (
    FEEDBACK,
    OPTION_MAX_CHARS,
    REJECT_TRUNCATED,
    GeneratedItem,
    complete_sentences,
    local_failures,
    remap_option_letters,
)
from mcqgen.serving import LlamaServer, ServingError

# order[new_pos] = old_pos: old option A moves to position C, old B to position A, ...
ORDER = [1, 3, 0, 2]


def test_option_letters_follow_the_shuffle():
    text = "Option A is right. Option B confuses causes; (D) is unrelated."
    assert remap_option_letters(text, ORDER) == "Option C is right. Option A confuses causes; (B) is unrelated."


def test_lowercase_and_plural_option_words():
    assert remap_option_letters("options B and option D", ORDER) == "options A and option B"


def test_non_references_are_left_alone():
    text = "A switch (A layer-2 device) is not a hub. Plan B failed."
    assert remap_option_letters(text, ORDER) == text


def test_numbered_references_become_the_letters_shown():
    # seen in a real run: "Option 2 describes ..., while Option 3 ..."
    assert remap_option_letters("Option 2 is wrong, while Option 3 is unrelated.", ORDER) == (
        "Option A is wrong, while Option D is unrelated.")


def test_numbers_outside_option_references_are_left_alone():
    text = "Ethernet uses 2 wires; option 7 is not a thing; (3 devices)."
    assert remap_option_letters(text, ORDER) == text


def test_field_at_length_cap_is_rejected_as_truncated():
    passage = "A switch forwards a frame only to the destination port."
    base = {"stem": "What does a switch do with a frame?", "answer_index": 0,
            "rationale": "Stated in the passage.", "evidence_quote": passage}
    ok = GeneratedItem(options=["forwards it to one port", "floods it", "drops it", "routes it"], **base)
    cut = GeneratedItem(options=["x" * OPTION_MAX_CHARS, "floods it", "drops it", "routes it"], **base)
    assert REJECT_TRUNCATED not in local_failures(ok, passage)
    assert REJECT_TRUNCATED in local_failures(cut, passage)
    assert REJECT_TRUNCATED in FEEDBACK  # so the repair prompt can explain it


def test_identity_order_changes_nothing():
    text = "Option A, option B, (C) and (D)."
    assert remap_option_letters(text, [0, 1, 2, 3]) == text


@pytest.mark.parametrize("raw, expected", [
    ("Stated in the passage.", "Stated in the passage."),
    ("First point. Second point is cut off becau", "First point."),
    ('The passage says "X." Then Option B is wrong because \'', 'The passage says "X."'),
    ("no sentence end at all, cut mid", "no sentence end at all, cut mid…"),
    ("", ""),
])
def test_complete_sentences(raw, expected):
    assert complete_sentences(raw) == expected


def _server(monkeypatch, responses):
    """A LlamaServer whose HTTP calls return/raise `responses` in order."""
    calls = []

    def fake_urlopen(req, timeout):
        calls.append(req)
        r = responses[len(calls) - 1]
        if isinstance(r, Exception):
            raise r
        return io.BytesIO(json.dumps(r).encode())

    monkeypatch.setattr(serving.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(serving.time, "sleep", lambda s: None)
    s = LlamaServer.__new__(LlamaServer)
    s.port = 1
    return s, calls


OK = {"choices": [{"message": {"content": "B"}, "finish_reason": "stop"}], "usage": {}}


def _http(code):
    return urllib.error.HTTPError("u", code, "err", {}, io.BytesIO(b""))


def test_chat_retries_once_on_5xx(monkeypatch):
    s, calls = _server(monkeypatch, [_http(500), OK])
    assert s.chat([{"role": "user", "content": "q"}]).content == "B"
    assert len(calls) == 2


def test_chat_gives_up_after_second_5xx(monkeypatch):
    s, calls = _server(monkeypatch, [_http(500), _http(500)])
    with pytest.raises(ServingError):
        s.chat([{"role": "user", "content": "q"}])
    assert len(calls) == 2


def test_chat_does_not_retry_4xx_or_connection_errors(monkeypatch):
    for err in (_http(400), urllib.error.URLError("refused")):
        s, calls = _server(monkeypatch, [err, OK])
        with pytest.raises(ServingError):
            s.chat([{"role": "user", "content": "q"}])
        assert len(calls) == 1
