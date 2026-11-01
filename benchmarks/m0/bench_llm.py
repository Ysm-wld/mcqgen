"""LLM / VLM feasibility on this machine through llama.cpp's llama-server.

    uv run python benchmarks/m0/bench_llm.py --model qwen3.5-0.8b [--backend cpu|vulkan] [--vision]

Per model and backend it records: load time, prompt and generation tokens/s, wall time per
structured MCQ item, JSON-schema validity, peak memory of the server and, with --vision,
how many labels of a synthetic network diagram the model reads back.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.error
import urllib.request

from common import MODELS, PASSAGE, PeakMemory, save
from pydantic import BaseModel, Field, ValidationError, field_validator

MODELS_GGUF = {
    "qwen3.5-0.8b": ("gguf/Qwen3.5-0.8B-Q4_K_M.gguf", None),
    "qwen3.5-2b": ("gguf/Qwen3.5-2B-Q4_K_M.gguf", None),
    "qwen3.5-4b": ("gguf/Qwen3.5-4B-Q4_K_M.gguf", "gguf/qwen3.5-4b/mmproj-F16.gguf"),
    "gemma-4-e2b": ("gguf/gemma-4-E2B-it-Q4_K_M.gguf", None),
}
BACKENDS = {"cpu": "bin/llama-b12032-cpu", "vulkan": "bin/llama-b12032-vulkan"}
PORT = 8089
FOCUS = ["hub", "switch", "router", "network interface card", "collision domain"]


class MCQItem(BaseModel):
    stem: str = Field(min_length=10)
    options: list[str] = Field(min_length=4, max_length=4)
    answer_index: int = Field(ge=0, le=3)
    rationale: str = Field(min_length=10)
    evidence_quote: str

    @field_validator("options")
    @classmethod
    def distinct(cls, v: list[str]) -> list[str]:
        if len({o.strip().lower() for o in v}) != 4:
            raise ValueError("options must be distinct")
        return v


class MCQItemBounded(MCQItem):
    """Same item with length limits in the schema: the grammar then cannot copy the passage."""

    stem: str = Field(min_length=10, max_length=250)
    options: list[str] = Field(min_length=4, max_length=4,
                               json_schema_extra={"items": {"type": "string", "maxLength": 120}})
    rationale: str = Field(min_length=10, max_length=300)
    evidence_quote: str = Field(max_length=300)


class FigureDescription(BaseModel):
    labels: list[str]
    connections: list[str]
    summary: str


def quote_in_passage(quote: str) -> bool:
    """Whitespace-insensitive: PASSAGE has hard line breaks inside sentences."""
    norm = " ".join
    return norm(quote.lower().split()).strip(" .\"'") in norm(PASSAGE.lower().split())


def post(path: str, body: dict, timeout: float = 900) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_ready(proc: subprocess.Popen, timeout: float = 300) -> float:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return time.perf_counter() - t0
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(0.5)
    raise TimeoutError("llama-server did not become ready")


GREEDY = {"temperature": 0}
# Qwen's suggested non-thinking settings; small models can loop under greedy decoding.
SAMPLED = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
SAMPLING = GREEDY


def chat(messages: list, schema: dict, max_tokens: int) -> tuple[dict, float]:
    body = {
        "messages": messages,
        **SAMPLING,
        "seed": 13,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}},
        # Qwen3.5 thinks by default; structured items don't need it. Ignored by other templates.
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.perf_counter()
    resp = post("/v1/chat/completions", body)
    return resp, time.perf_counter() - t0


def mcq_messages(focus: str) -> list:
    return [
        {"role": "system", "content": "You write one multiple-choice question for students. "
         "Use only the passage. Exactly one option is correct; the three distractors must be "
         "plausible terms from the same topic, not fragments of the answer."},
        {"role": "user", "content": f"Passage:\n<<<\n{PASSAGE}>>>\n\nWrite one question about: {focus}"},
    ]


def figure_png() -> tuple[str, list[str]]:
    """A synthetic network diagram (PIL), returned as a data URL plus its ground-truth labels."""
    import base64
    import io

    from PIL import Image, ImageDraw, ImageFont

    labels = ["Router R1", "Switch S1", "Hub H1", "PC-A", "PC-B", "PC-C", "Internet"]
    pos = {"Internet": (400, 40), "Router R1": (400, 150), "Switch S1": (250, 280),
           "Hub H1": (550, 280), "PC-A": (150, 420), "PC-B": (350, 420), "PC-C": (550, 420)}
    edges = [("Internet", "Router R1"), ("Router R1", "Switch S1"), ("Router R1", "Hub H1"),
             ("Switch S1", "PC-A"), ("Switch S1", "PC-B"), ("Hub H1", "PC-C")]
    img = Image.new("RGB", (800, 480), "white")
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    for a, b in edges:
        d.line([pos[a], pos[b]], fill="black", width=3)
    for name, (x, y) in pos.items():
        d.rectangle([x - 75, y - 25, x + 75, y + 25], fill="#dbe9ff", outline="black", width=2)
        d.text((x, y), name, fill="black", font=font, anchor="mm")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), labels


def run(model: str, backend: str, vision: bool, threads: int | None, bounded: bool = False) -> dict:
    gguf, mmproj = MODELS_GGUF[model]
    exe = MODELS / BACKENDS[backend] / "llama-server.exe"
    cmd = [str(exe), "-m", str(MODELS / gguf), "-c", "4096", "--host", "127.0.0.1",
           "--port", str(PORT), "-ngl", "99" if backend == "vulkan" else "0",
           # Thinking off for every model (Gemma 4 ignores Qwen's enable_thinking kwarg and
           # otherwise spends the token budget on hidden reasoning). Added after the first
           # Qwen runs, which disabled thinking through the chat template instead.
           "--reasoning", "off"]
    if threads:
        cmd += ["-t", str(threads)]
    if vision:
        if not mmproj:
            raise SystemExit(f"{model} has no mmproj configured")
        cmd += ["--mmproj", str(MODELS / mmproj)]
    log = (MODELS / f"llama-server-{model}-{backend}.log").open("w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    item_cls = MCQItemBounded if bounded else MCQItem
    result: dict = {"model": model, "backend": backend, "threads": threads, "gguf": gguf,
                    "schema": item_cls.__name__, "sampling": SAMPLING}
    try:
        with PeakMemory(proc.pid) as mem:
            result["load_s"] = round(wait_ready(proc), 1)
            items = []
            for focus in FOCUS:
                resp, wall = chat(mcq_messages(focus), item_cls.model_json_schema(), 400)
                content = resp["choices"][0]["message"]["content"]
                t = resp.get("timings", {})
                try:
                    item = item_cls.model_validate_json(content)
                    valid, error = True, None
                    in_passage = quote_in_passage(item.evidence_quote)
                except ValidationError as e:
                    item, valid, error, in_passage = None, False, str(e).splitlines()[0], False
                items.append({
                    "focus": focus, "wall_s": round(wall, 1), "valid": valid, "error": error,
                    "evidence_verbatim": in_passage,
                    "prompt_tokens": t.get("prompt_n"), "prompt_tps": round(t.get("prompt_per_second", 0), 1),
                    "gen_tokens": t.get("predicted_n"), "gen_tps": round(t.get("predicted_per_second", 0), 1),
                    "item": item.model_dump() if item else content,
                })
                print(f"  {focus}: {wall:.1f}s valid={valid} gen_tps={items[-1]['gen_tps']}", flush=True)
            result["mcq"] = items
            if vision:
                url, truth = figure_png()
                messages = [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": url}},
                    {"type": "text", "text": "List every text label in this network diagram, the "
                     "connections between labelled boxes, and a one-sentence summary."}]}]
                resp, wall = chat(messages, FigureDescription.model_json_schema(), 500)
                content = resp["choices"][0]["message"]["content"]
                try:
                    desc = FigureDescription.model_validate_json(content)
                    found = {lab.strip().lower() for lab in desc.labels}
                    recall = sum(t.lower() in found for t in truth) / len(truth)
                    result["vision"] = {"wall_s": round(wall, 1), "label_recall": round(recall, 2),
                                        "description": desc.model_dump()}
                except ValidationError as e:
                    result["vision"] = {"wall_s": round(wall, 1), "error": str(e).splitlines()[0],
                                        "raw": content}
                print(f"  vision: {result['vision'].get('label_recall')} in {wall:.1f}s", flush=True)
        result["peak_rss_gb"] = mem.peak_gb
        result["min_system_available_gb"] = mem.min_available_gb
    finally:
        proc.terminate()
        proc.wait(timeout=30)
        log.close()
    ok = [i for i in result["mcq"] if i["valid"]]
    result["summary"] = {
        "schema_valid_rate": round(len(ok) / len(result["mcq"]), 2),
        "evidence_verbatim_rate": round(sum(i["evidence_verbatim"] for i in result["mcq"]) / len(result["mcq"]), 2),
        "median_item_s": sorted(i["wall_s"] for i in result["mcq"])[len(result["mcq"]) // 2],
        "mean_gen_tps": round(sum(i["gen_tps"] for i in result["mcq"]) / len(result["mcq"]), 1),
        "mean_prompt_tps": round(sum(i["prompt_tps"] for i in result["mcq"]) / len(result["mcq"]), 1),
    }
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODELS_GGUF)
    ap.add_argument("--backend", default="cpu", choices=BACKENDS)
    ap.add_argument("--vision", action="store_true")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--bounded", action="store_true", help="length limits in the item schema")
    ap.add_argument("--sampled", action="store_true", help="Qwen-recommended sampling, not greedy")
    args = ap.parse_args()
    global SAMPLING
    SAMPLING = SAMPLED if args.sampled else GREEDY
    res = run(args.model, args.backend, args.vision, args.threads, args.bounded)
    print(json.dumps(res["summary"], indent=2))
    suffix = (f"-t{args.threads}" if args.threads else "") + ("-bounded" if args.bounded else "") + ("-sampled" if args.sampled else "")
    save(f"llm_{args.model}_{args.backend}{suffix}", res)


if __name__ == "__main__":
    main()
