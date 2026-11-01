# M0 feasibility spike: measured hardware budget

*Run 2026-11-01/02 on the development laptop. Raw results: the JSON files in this folder (one per run, each with system info). Scripts: [`benchmarks/m0/`](../../benchmarks/m0/). This replaces the provisional latency and resource numbers in roadmap §7.5–7.6.*

## The machine, and what limits it

| Item | Value |
|---|---|
| CPU | Intel Core i7-1255U (2 P + 8 E cores, 12 threads, 15 W) |
| RAM | **one 16 GB DDR4-3200 module, single channel** (25.6 GB/s theoretical) |
| GPU | Intel UHD Graphics (integrated, shares system RAM; Vulkan device in llama.cpp) |
| RAM free in everyday use | **~4.7 GB** (desktop apps and a browser) |
| Disk for models | a second drive (D:), because C: had only 6 GB free |

**The binding constraint is memory, twice over:**

1. **Bandwidth.** Generating one token reads every weight once, so speed ≈ effective bandwidth ÷ model size. Measured: 0.53 GB model → 22 tok/s, 1.28 GB → 12 tok/s, 2.74 GB → 5.6 tok/s, i.e. ~12–15 GB/s effective for every model. Single-channel RAM halves what a dual-channel laptop would get (it is also why the iGPU reports as "UHD" rather than Iris Xe).
2. **Capacity.** With ~4.7 GB free, the 4B model plus its image adapter (peak 4.8 GB) drove free RAM down to **0.07–0.22 GB** (paging). One ~3 GB model at a time is the practical limit unless other apps are closed.

## Results

All LLM runs: llama.cpp b12032, Q4_K_M weights, 4096 context, temperature 0 unless "sampled", thinking disabled, JSON-schema-constrained output, 5 MCQ prompts on a self-written 300-word passage (`benchmarks/m0/common.py`). n = 5 per run, so quality numbers are indicative only.

### Local LLMs as question writers

| Model | Backend | Variant | Gen tok/s | Prompt tok/s | Median s/item | Schema-valid | **Usable items** (author-judged) | Peak RSS GB |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | CPU | plain schema | 22.4 | 238 | 11.8 | 4/5 | **1/5**: 2 wrong keys, 1 stem copies the passage | 1.05 |
| Qwen3.5-0.8B | Vulkan | plain schema | 24.9 | 332 | 8.9 | 4/5 | same outputs | 1.28 |
| Qwen3.5-2B | CPU | plain schema | 11.6 | 96 | 35.8 | 1/5 | **0/5**: copies the passage until the token limit | 2.27 |
| Qwen3.5-2B | Vulkan | length-limited | 12.2 | 209 | 21.7 | 5/5 | **0/5**: still copies, now cut into the fields | 2.04 |
| Qwen3.5-2B | Vulkan | length-limited + sampled | 12.3 | 199 | 26.1 | 4/5 | **0/5**: fields filled with junk (`option_text11`) | 2.11 |
| **Qwen3.5-4B** | CPU | plain schema | 5.6 | 37 | 46.5 | 5/5 | **5/5**: correct keys, same-topic distractors | 4.35 |
| **Qwen3.5-4B** | Vulkan | plain schema + image adapter | 5.7 | 78 | 42.7 | 5/5 | **5/5** | 4.84 |
| **Qwen3.5-4B** | Vulkan | length-limited | 5.6 | 77 | 40.4 | 5/5 | 5/5 | 3.79 |
| Gemma 4 E2B | Vulkan | plain schema | 8.1 | 120 | 51.9 | 0/5 | **0/5**: see note | 3.63 |

"Usable" = I read every item: answer key correct per the passage, stem is a question, distractors are distinct same-topic options. In every run with at least 4 valid items, 80 % of evidence quotes were verbatim from the passage.

**Gemma 4 note:** with a JSON schema, llama.cpp b12032 cannot switch off Gemma 4's thinking (neither `--reasoning off` nor `--reasoning-budget 0` helped). It spends the whole 400-token budget reasoning and never reaches the answer. Without a schema it wrote a correct question in 79 tokens. Not investigated further.

**Qwen3.5-2B note:** failing worse than the 0.8B model is unexpected and may be specific to this GGUF build or its chat template. Not investigated further.

### Second model as an independent checker (roadmap ADV-1)

Gemma 4 E2B answers each generated item from the passage with one letter (no schema needed).

| Items checked | Agreement with the generator's key | Median s/item | Peak RSS GB |
|---|---|---|---|
| Qwen3.5-4B items (all 5 correct) | 5/5 | 2.6 | 3.53 |
| Qwen3.5-0.8B items (1 of 4 correct) | 1/4: **disagreed on all 3 bad items**, picking the right answer for both wrong-key ones | 2.9 | 3.53 |

In this tiny sample the checker caught every bad item and passed every good one, at ~1/15 of the generation cost.

### Vision (Qwen3.5-4B + image adapter)

Synthetic network diagram (7 labelled boxes, 6 links, drawn with PIL): **label recall 7/7, all 6 connections correct**, 34 s. Real lecture figures (denser, noisier) will be harder; that is M3's evaluation.

### Speech recognition (faster-whisper int8, 73 LibriSpeech utterances, 8 min, CC BY 4.0)

| Model | WER | Per-utterance RTF | Long-form RTF (VAD + word timestamps) | Peak RSS GB |
|---|---|---|---|---|
| base | 9.0 % | 0.24 | 0.29 | 0.77 |
| small | **7.2 %** | 0.55 | **0.34** | 0.80 |

RTF = processing time / audio duration (0.34 → a 60-minute lecture in ~20 minutes). WER uses simple normalisation (lowercase, strip punctuation), so it is slightly pessimistic.

### Text-to-speech (Kokoro-82M int8 ONNX)

Mean RTF **0.49** (speech generated ~2× faster than it plays), load 1.3 s, 0.4 GB.

### Baseline pipeline encoders

| MiniLM one sentence per call | MiniLM batched (32) | Speed-up | KeyBERT | BERT-NER |
|---|---|---|---|---|
| 74 sentences/s | 320 sentences/s | **4.3×** | 52 ms/sentence | 46 ms/sentence |

Confirms roadmap P1/P2: the baseline spends ~100 ms per sentence on KeyBERT + NER for every sentence, ~75 % of which the relevance filter then discards.

### Integrated GPU (Vulkan) vs CPU

Prompt processing **1.4–2.1× faster**, generation +0–11 % (bandwidth-bound either way). Model load is a few seconds slower. **Vulkan is the better default.**

## Budget: provisional targets vs measured reality

| Roadmap target (§7.5–7.6, provisional) | Measured on this laptop | Verdict |
|---|---|---|
| 10 verified MCQs in ≤ 5 min (`balanced`) | Qwen3.5-4B: ~41 s/item + checker ~3 s → 10 items ≈ **7.5 min**, ~11 min with 1.5× over-generation | ❌ revise to **≤ 12 min**, run as a background job with progress |
| Describe one figure ≤ 45 s | 34 s (simple synthetic figure) | ✅ (re-test on real slides in M3) |
| Tutor first token ≤ 5 s, answer ≤ 30 s | 4B prompt speed 78 tok/s → a 1,000-token grounded prompt ≈ 13 s before the first token; 150-token answer ≈ 27 s more | ❌ revise to **first token ≤ 15 s, answer ≤ 45 s** with ≤ 1,000-token context, streamed |
| ASR ≤ 0.5× real time | small 0.34, base 0.29 | ✅ |
| Spoken turn: first audio ≤ 6 s | dominated by the LLM above | ❌ revise to ≤ 20 s, or stream TTS sentence by sentence as text arrives |
| `fast` profile: 10 items ≤ 2 min | 0.8B is fast (9 s/item) but writes 1/5 usable items | ❌ no usable small generator; a `fast` profile needs the hosted option or a fine-tuned small model (ADV-5) |
| Peak RAM ≤ 8 GB | 4B + adapter peaks at 4.8 GB, but only ~4.7 GB is free in normal use | ⚠️ fits the 8 GB target, not the machine's everyday free RAM |
| Model storage ≤ 10 GB on D: | 9.6 GB downloaded for the spike (all candidates); the chosen set is ~5 GB | ✅ |

## Decisions taken for M1/M2

1. **Generator: Qwen3.5-4B** (Apache 2.0). It is the only local model that wrote usable items. Drop 2B and 0.8B as generators; 0.8B may still serve cheap jobs such as query rewriting.
2. **Checker: Gemma 4 E2B, free-text letter answers** (no schema). Fast, a different model family, and it caught every bad item in the sample. Load the two models one after the other, never together.
3. **Backend: llama.cpp Vulkan build.**
4. **ASR: faster-whisper small** for recorded lectures (7.2 % WER, 3× real time); base if speed matters more.
5. **TTS: Kokoro int8.**
6. **Always validate beyond the schema.** Schema-valid output was often useless (2B: 5/5 valid, 0/5 usable). The M2 verifier must check content, not only JSON.
7. **Hardware option (not taken):** adding a second 16 GB DDR4-3200 SODIMM would make the RAM dual-channel (roughly 2× generation speed for every model) and leave room for two models at once. Without it, the revised targets above apply.
8. **Hosted reference profile stays optional** but becomes the only way to get a fast `fast` profile today.

## Caveats

* n = 5 prompts per model on one self-written passage; quality verdicts are indicative, not statistically meaningful. M1–M2 evaluation on the open corpus and gold set replaces them.
* Background apps varied slightly between runs; free-RAM figures are snapshots.
* All Qwen runs disabled thinking through the chat template (`enable_thinking: false`). `--reasoning off` was added to the server command afterwards for Gemma; no Qwen run used it.
* The Gemma generator run and the earlier 2B runs were overwritten by reruns with identical settings; the files here are the final ones.
* Not measured: Parakeet ASR (optional in the roadmap), OpenVINO encoders, Qwen3.5-9B / Gemma 4 E4B (would not fit in free RAM).
