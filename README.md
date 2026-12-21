# Martyn Glimmer 1.5 30B · ExecuTorch weights with Apple MLX

[Research paper](https://doi.org/10.5281/zenodo.25468219) · [Weights](https://huggingface.co/eldergenix/Martyn-Glimmer-30B-PTE-MLX-LoRA/tree/main) · [Source and study](https://github.com/Eldergenix/Martyn-Glimmer-30B-PTE-MLX-LoRA) · [Companion adapter](https://huggingface.co/eldergenix/Martyn-Glimmer-30B-GGUF-LoRA) · [Tutorial](https://eldergenix.com/portfolio/index.html?view=writing&post=martyn-local-coding)

This adapter kept **16 of 22** prior checks passing after transfer to the Metal INT4 export. In a separate Martyn team baseline, this route verified **5 of 6** multi-role repairs. Locale-aware formatting ended with an incomplete stream.

Use this file with the pinned Metal INT4 **text** export and the companion decoder. The decoder reads the named tensor segments from the PTE, runs the network in Apple MLX and adds a separate GGUF adapter at scale 0.5. The native Muse executable does not load this sidecar. The packed base coefficients stay unchanged.

**Download scope** · The 216,319,808-byte file is a rank-8 LoRA adapter. It requires the base checkpoint below. The 30B parameter count belongs to the base. This release covers English text and Python coding experiments on a single 36 GB M3 Max.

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

**Earlier training experiment.** The initial GGUF adapter went from 3/12 base passes to 6/12 after training on 40 functions. Excluding three tasks with overlapping rules gave 3/9 and 4/9. The exact two-sided paired test for the full comparison gave p = 0.25. The initial result belongs to the parent. Both released children together preserved 35 passes and added one across 50 repeated checks.

**A different experiment held weights fixed.** With project memory and a tool-output fix, fresh threads recalled changed filenames in 4/4 eligible cases versus 0/3 across both routes. Both runtimes completed 3/4 coding repairs by 600 seconds. Timing for this route changed from 989.6 s to 1,201.6 s, including one baseline timeout. The updated graph repair used 654.0 seconds. The updated route did more work and took longer.

The six team jobs used the same local model for different roles. The 5/6 score describes the whole application under one scenario per task. [Case data](https://github.com/Eldergenix/Martyn-Glimmer-30B-PTE-MLX-LoRA/tree/main/study) include failures. The team block is a baseline, with no claim of an optimization speedup.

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
