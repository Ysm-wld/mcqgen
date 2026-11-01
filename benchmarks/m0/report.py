"""Print the M0 result files as Markdown tables (pasted into results/m0_feasibility/README.md).

    uv run python benchmarks/m0/report.py
"""

from __future__ import annotations

import json
import sys

from common import RESULTS

sys.stdout.reconfigure(encoding="utf-8")


def load(pattern: str) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RESULTS.glob(pattern))]


def table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join("—" if v is None else str(v) for v in r) + " |" for r in rows]
    return "\n".join(out)


def main() -> None:
    llm = load("llm_*.json")

    def variant(r: dict) -> str:
        bounded = r.get("schema") == "MCQItemBounded"
        sampled = r.get("sampling", {}).get("temperature", 0) > 0
        return " + ".join(["length-limited" if bounded else "plain schema"] + (["sampled"] if sampled else []))

    print(table(
        ["Model", "Backend", "Variant", "Load s", "Prompt tok/s", "Gen tok/s", "Median s/item",
         "Schema-valid", "Peak RSS GB", "Min free RAM GB", "Figure label recall"],
        [[r["model"], r["backend"] + (f" t{r['threads']}" if r.get("threads") else ""), variant(r),
          r["load_s"], r["summary"]["mean_prompt_tps"], r["summary"]["mean_gen_tps"],
          r["summary"]["median_item_s"], r["summary"]["schema_valid_rate"], r["peak_rss_gb"],
          r["min_system_available_gb"], r.get("vision", {}).get("label_recall")] for r in llm]))
    print()
    print(table(["Checker", "Items from", "Agreement with key", "Median s/item", "Peak RSS GB"],
                [[r["checker"], r["generator_items"], r["agreement"], r["median_s"], r["peak_rss_gb"]]
                 for r in load("checker_*.json")]))
    print()
    print(table(["ASR model", "Compute", "WER", "Utterance RTF", "Long-form RTF", "Peak RSS GB"],
                [[r["model"], r["compute_type"], r["wer"], r["utterance_rtf"], r["longform_rtf"],
                  r["peak_rss_gb"]] for r in load("asr_*.json")]))
    print()
    for r in load("tts_*.json"):
        print(table(["TTS", "Load s", "Mean RTF", "Peak RSS GB"],
                    [[r["model"], r["load_s"], r["mean_rtf"], r["peak_rss_gb"]]]))
    print()
    for r in load("encoders.json"):
        print(table(["MiniLM per-call sent/s", "Batched sent/s", "Speed-up", "KeyBERT ms/sent",
                     "NER ms/sent", "Peak RSS GB"],
                    [[r["minilm_per_call_sent_per_s"], r["minilm_batched_sent_per_s"],
                      r["batching_speedup"], r["keybert_ms_per_sentence"], r["ner_ms_per_sentence"],
                      r["peak_rss_gb"]]]))


if __name__ == "__main__":
    main()
