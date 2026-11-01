import json
import logging

from mcqgen.cli import JsonFormatter


def test_json_formatter_includes_extra_fields():
    record = logging.makeLogRecord({
        "name": "mcqgen.pipeline", "levelname": "INFO", "msg": "%s: %d sections",
        "args": ("ex1.pdf", 9), "doc": "ex1.pdf", "stage": "extract", "n_sections": 9,
    })
    out = json.loads(JsonFormatter().format(record))
    assert out["msg"] == "ex1.pdf: 9 sections"
    assert (out["doc"], out["stage"], out["n_sections"]) == ("ex1.pdf", "extract", 9)
    assert out["level"] == "INFO" and "args" not in out
