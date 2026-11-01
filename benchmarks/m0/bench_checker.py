"""Second-model checker role (roadmap ADV-1): can a different model family answer the items?

    uv run python benchmarks/m0/bench_checker.py --items llm_qwen3.5-4b_cpu --checker gemma-4-e2b

The checker sees the passage and the question with shuffled-letter options, answers with
one letter (free text, no JSON schema: llama.cpp b12032 cannot turn Gemma 4's thinking off
when a schema is set), and is scored against the generator's key.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time

import bench_llm
from bench_llm import BACKENDS, MODELS_GGUF, PORT, post, wait_ready
from common import MODELS, PASSAGE, RESULTS, PeakMemory, save


def ask(item: dict) -> tuple[str | None, float, int]:
    letters = "ABCD"
    opts = "\n".join(f"{letters[i]}) {o}" for i, o in enumerate(item["options"]))
    body = {
        "messages": [{"role": "user", "content":
                      f"Passage:\n<<<\n{PASSAGE}>>>\n\nQuestion: {item['stem']}\n{opts}\n\n"
                      "Using only the passage, reply with the single letter of the correct option."}],
        "temperature": 0, "seed": 13, "max_tokens": 8,
    }
    t0 = time.perf_counter()
    resp = post("/v1/chat/completions", body)
    wall = time.perf_counter() - t0
    text = resp["choices"][0]["message"].get("content") or ""
    m = re.search(r"\b([ABCD])\b", text.upper())
    return (m.group(1) if m else None), wall, resp["usage"]["completion_tokens"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True, help="result file stem with generated items")
    ap.add_argument("--checker", required=True, choices=MODELS_GGUF)
    ap.add_argument("--backend", default="vulkan", choices=BACKENDS)
    args = ap.parse_args()
    items = [i["item"] for i in json.loads((RESULTS / f"{args.items}.json").read_text(encoding="utf-8"))["mcq"]
             if isinstance(i["item"], dict)]

    gguf, _ = MODELS_GGUF[args.checker]
    cmd = [str(MODELS / BACKENDS[args.backend] / "llama-server.exe"), "-m", str(MODELS / gguf),
           "-c", "4096", "--host", "127.0.0.1", "--port", str(PORT),
           "-ngl", "99" if args.backend == "vulkan" else "0", "--reasoning", "off"]
    log = (MODELS / f"llama-server-checker-{args.checker}.log").open("w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    rows = []
    try:
        with PeakMemory(proc.pid) as mem:
            load_s = wait_ready(proc)
            for item in items:
                letter, wall, ntok = ask(item)
                key = "ABCD"[item["answer_index"]]
                rows.append({"stem": item["stem"], "key": key, "checker": letter,
                             "agree": letter == key, "wall_s": round(wall, 1), "tokens": ntok})
                print(rows[-1], flush=True)
    finally:
        proc.terminate()
        proc.wait(timeout=30)
        log.close()
    res = {"generator_items": args.items, "checker": args.checker, "backend": args.backend,
           "load_s": round(load_s, 1), "rows": rows,
           "agreement": round(sum(r["agree"] for r in rows) / len(rows), 2),
           "median_s": sorted(r["wall_s"] for r in rows)[len(rows) // 2], "peak_rss_gb": mem.peak_gb}
    print({k: res[k] for k in ("agreement", "median_s", "peak_rss_gb")})
    save(f"checker_{args.checker}_on_{args.items}", res)


if __name__ == "__main__":
    bench_llm.SAMPLING = bench_llm.GREEDY
    main()
