# Martyn Glimmer 1.5 30B · ExecuTorch weights with Apple MLX

**Martyn finished a previously timed-out repair in 548 seconds and recalled the changed file after both verified repairs.** This 216 MB LoRA runs on Glimmer’s ExecuTorch Metal INT4 weights through Apple MLX. It kept all 16 previously passing Python checks and passed all six additional exercises.

[Research paper](https://doi.org/10.5281/zenodo.25468219) · [Weights](https://huggingface.co/eldergenix/Martyn-Glimmer-30B-PTE-MLX-LoRA/tree/main) · [Benchmark data](study/README.md) · [Companion adapter](https://huggingface.co/eldergenix/Martyn-Glimmer-30B-GGUF-LoRA) · [Tutorial](https://eldergenix.com/portfolio/index.html?view=writing&post=martyn-local-coding)

## What improved in Martyn

Martyn added project memory and fixed how it handled tool output. Both versions used the same weights on a 36 GB M3 Max.

| Application benchmark | Before | After |
| --- | ---: | ---: |
| Repeated media tags | Timed out at 600 s | **Verified in 548 s** |
| Graph expansion | 389 s | 654 s |
| Correct filename in a fresh chat | 0/1 eligible | **2/2 eligible** |
| Verified repairs under recorded time limits | 1/2 | **2/2** |
| Verified repairs within 10 minutes | 1/2 | 1/2 |

![Martyn running PTE/MLX. A timeout became a verified media repair in 548 seconds. Graph repair took 654 seconds, up from 389.](study/martyn-pte.svg)

Only successful repairs generated a filename question. The gain in completed work depended on allowing extra time.

**Adapter comparison.** The parent and release each passed **16/22** repeated checks and **6/6** additional checks. In a separate multi-agent baseline, Martyn verified **5/6 repairs** using this model for inspection, testing, editing and review.

## Model and requirements

Use this file with the pinned Metal INT4 **text** export and the companion decoder. The decoder reads the named tensor segments from the PTE, runs the network in Apple MLX and adds a separate GGUF adapter at scale 0.5. The native Muse executable does not load this sidecar. The packed base coefficients stay unchanged.

**Download** · This 216 MB rank-8 LoRA requires the separate 30B base checkpoint below. I evaluated English prompts and Python code on one 36 GB M3 Max.

| Property | Value |
| --- | --- |
| Inference base | [meta-models/Muse-Glimmer-1.5-30B-ExecuTorch](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch/tree/e290bb1556dce9ffc4d90b19ee819ea3b5ad89f9) |
| Base file | `metal-int4-text/model.pte` |
| Adapter architecture | 52 decoder layers, 417 matrix pairs, alpha 16 |
| Runtime scale | 0.5 |
| Tested context | 8,192 tokens |
| SHA-256 | `728064c2507353b2c9e135ecb2881c06b1f241294cca627bd515d5e07ea9c51e` |

## Run a local request

Use an Apple Silicon Mac with macOS 26, Metal and Python 3.12. The reader checks the pinned export path and binary header. Preserve the Hugging Face cache path returned by the command below. Do not resolve its symlink or rename the export. Install the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) first. Allow at least 17 GB for the base file alone and leave space for the environment, caches and swap. Run one model at a time.

```bash
git clone https://github.com/Eldergenix/Martyn-Glimmer-30B-PTE-MLX-LoRA.git
cd Martyn-Glimmer-30B-PTE-MLX-LoRA
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
hf download eldergenix/Martyn-Glimmer-30B-PTE-MLX-LoRA adapter.gguf --local-dir .
python verify.py adapter.gguf
BASE=$(hf download meta-models/Muse-Glimmer-1.5-30B-ExecuTorch \
  metal-int4-text/model.pte \
  --revision e290bb1556dce9ffc4d90b19ee819ea3b5ad89f9)
mkdir -p -m 700 "$HOME/.martyn-demo"
python serve.py --model "$BASE" --adapter adapter.gguf --scale 0.5 \
  --socket "$HOME/.martyn-demo/glimmer.sock"
```

In another terminal, check the adapter and send a short prompt.

```bash
curl -sS --unix-socket "$HOME/.martyn-demo/glimmer.sock" http://localhost/lora-adapters
curl -sS --unix-socket "$HOME/.martyn-demo/glimmer.sock" http://localhost/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glimmer_1_5","messages":[{"role":"user","content":"Write a Python function that returns the last nonempty line of a string."}],"temperature":0,"reasoning_effort":"low","max_tokens":768,"stream":false}'
```

Expect one adapter at scale 0.5. Inspect generated code before use and execute it only in an isolated guest. The [manifest](https://github.com/Eldergenix/Martyn-Glimmer-30B-PTE-MLX-LoRA/blob/main/martyn-adapter.json) includes both checkpoints' hashes.

## Evaluation

The immediate comparison is against a shared **parent adapter**. Every case had a 768-token completion budget, greedy generation and an independent offline Python check. The former holdout had already informed selection by the time these release checks ran.

| Function suite | Parent | This file |
| --- | ---: | ---: |
| Original regression | 10/10 | 10/10 |
| Former holdout | 6/12 | 6/12 |
| Additional confirmation | 6/6 | 6/6 |

**What transferred.** Training used the GGUF backbone. This evaluation measures how well the resulting adapter retained performance when applied to the ExecuTorch export in MLX. Total application time for the two repairs rose from 989.6 to 1,201.6 seconds, including the earlier timeout.

**Team baseline.** Martyn verified scoring, ordering, CSV parsing, scheduling and calendar ranges. The number-formatting attempt ended with an incomplete stream. [Case data](https://github.com/Eldergenix/Martyn-Glimmer-30B-PTE-MLX-LoRA/tree/main/study) include failures. The team block is a baseline, with no claim of an optimization speedup.

## How training worked

The initial fit used Adam for 12 steps with learning rate 5e-5, answer and end-token loss, rank 8 and a frozen GGUF base. The two-step continuation used an interval-merging solution and its routing target. The learning rate for this variant was 5e-7. Both variants used gradients from the GGUF backbone. The transfer variant was then checked on the PTE/MLX route. [Training source](https://github.com/Eldergenix/Martyn-Glimmer-30B-GGUF-LoRA/blob/main/train.py) and [the full protocol](https://github.com/Eldergenix/Martyn-Glimmer-30B-PTE-MLX-LoRA/blob/main/REPRODUCE.md) explain the separation.

## Intended use and limitations

Use for local coding experiments, quantized adapter research and controlled comparisons. The sample is small, task families overlap and the study contains no safety or deployment qualification. The training backbone was an uncensored third-party variant. Keep credentials and private project data out of tests. Generated programs can be wrong or unsafe. The wiki, task claims and verification service live in Martyn and are separate from the weights.

This independent release by Stefan Giovanni Creadore uses Meta's [Glimmer export](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch) and [AtomicChat's GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF). Each base is distributed by its original publisher. OpenAI Codex assisted with implementation, evaluation and manuscript preparation.

## Citation

```bibtex
@misc{creadore2026martyn,
  author = {Creadore, Stefan Giovanni},
  title = {Local coding agents on Apple silicon: Separating adapter gains from project memory in Martyn},
  year = {2026},
  publisher = {Zenodo},
  doi = {10.5281/zenodo.25468219},
  url = {https://doi.org/10.5281/zenodo.25468219}
}
```
