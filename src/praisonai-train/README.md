<div align="center">

# PraisonAI Train

**Fine-tune open models on your own examples, test them against the base model, and share them, with one config file.**

Unsloth inside. Text LLMs, vision, embeddings, rerankers, classifiers, speech, text-to-speech, image LoRAs and text-diffusion models. Plus agent training for [PraisonAI](https://github.com/MervinPraison/PraisonAI) agents.

[![PyPI](https://img.shields.io/pypi/v/praisonai-train?label=PyPI)](https://pypi.org/project/praisonai-train/)
[![Python](https://img.shields.io/pypi/pyversions/praisonai-train)](https://pypi.org/project/praisonai-train/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/MervinPraison/PraisonAI/blob/main/LICENSE)
[![Video](https://img.shields.io/badge/Watch-Fine--tune%20Qwen%204%20on%20a%20B300-red?logo=youtube)](https://youtu.be/VC47BpF_GM4)

</div>

<p align="center">
  <a href="https://diagram.praison.ai/play/#spec=dHlwZTogZmxvdwpsYWJlbDogIlByYWlzb25BSSBUcmFpbiB0YWtlcyB5b3VyIGV4YW1wbGVzIGFuZCBhIGNvbmZpZyBmaWxlLCB0cmFpbnMgYSBMb1JBLCB0ZXN0cyBpdCBhZ2FpbnN0IHRoZSBiYXNlIG1vZGVsLCB0aGVuIHNhdmVzIG9yIHNoYXJlcyBpdC4iCmV5ZWJyb3c6IFByYWlzb25BSSBUcmFpbiDCtyBvbmUgY29uZmlnLCBmaXZlIHN0ZXBzCm51bWJlcmVkOiB0cnVlCnN0ZXBzOgogIC0gdGl0bGU6IERhdGEKICAgIG5vdGU6ICJjaGF0IEpTT05MLCBBbHBhY2EsIEhGIGRhdGFzZXQiCiAgICBkZXNjcmlwdGlvbjogIk9uZSBleGFtcGxlIHBlciBsaW5lOiBtZXNzYWdlcyAoc3lzdGVtLCB1c2VyLCBhc3Npc3RhbnQpLCBvciBpbnN0cnVjdGlvbi9pbnB1dC9vdXRwdXQuIgogICAgY29kZTogInByYWlzb25haS10cmFpbiB2YWxpZGF0ZSBkYXRhLmpzb25sIC0tb3V0IGNsZWFuLmpzb25sIgogIC0gdGl0bGU6IENvbmZpZwogICAgbm90ZTogImNvbmZpZy55YW1sOiBtb2RlbCwgTG9SQSwgdGFzayIKICAgIGRlc2NyaXB0aW9uOiAiT25lIFlBTUwgZmlsZSBzZXRzIHRoZSBiYXNlIG1vZGVsLCBMb1JBIHJhbmssIGxlYXJuaW5nIHJhdGUgYW5kIHRoZSB0YXNrLiBDTEkgZmxhZ3Mgb3ZlcnJpZGUgaXQuIgogICAgY29kZTogInByYWlzb25haS10cmFpbiBsbG0gLWMgY29uZmlnLnlhbWwgLS1kcnktcnVuIgogIC0gdGl0bGU6IFRyYWluCiAgICBub3RlOiAiVW5zbG90aCBMb1JBLCBsb2NhbCBvciBvdmVyIFNTSCIKICAgIGRlc2NyaXB0aW9uOiAiUnVucyB0aGUgdHJhaW5lciBmb3IgdGhlIGNvbmZpZydzIHRhc2suIC0tcmVtb3RlLWhvc3QgdHJhaW5zIG9uIGEgR1BVIGJveCBvdmVyIFNTSC4iCiAgICBjb2RlOiAicHJhaXNvbmFpLXRyYWluIGxsbSAtYyBjb25maWcueWFtbCIKICAgIGhpZ2hsaWdodDogdHJ1ZQogIC0gdGl0bGU6IFRlc3QKICAgIG5vdGU6ICJiYXNlIC0-IHR1bmVkIG9uIGhlbGQtb3V0IHJvd3MiCiAgICBkZXNjcmlwdGlvbjogIlNjb3JlcyB0aGUgdHVuZWQgbW9kZWwgYW5kLCB3aXRoIC0tYmFzZSwgdGhlIGJhc2UgbW9kZWwgb24gdGhlIHNhbWUgcm93cy4iCiAgICBjb2RlOiAicHJhaXNvbmFpLXRyYWluIGV2YWwgLWMgY29uZmlnLnlhbWwgLS1iYXNlIgogIC0gdGl0bGU6IFNoYXJlCiAgICBub3RlOiAiSHVnZ2luZyBGYWNlLCBHR1VGLCBPbGxhbWEiCiAgICBkZXNjcmlwdGlvbjogIkV4cG9ydHMgYW4gYWxyZWFkeS10cmFpbmVkIG1vZGVsIHdpdGhvdXQgdHJhaW5pbmcgYWdhaW4uIgogICAgY29kZTogInByYWlzb25haS10cmFpbiBleHBvcnQgb2xsYW1hIC0tbW9kZWwtZGlyIGxvcmFfbW9kZWwgLS1vbGxhbWEgbXktbW9kZWwgLS1uby1wdXNoIgpiYWNrOiB7IGZyb206IDQsIHRvOiAxLCBsYWJlbDogIm5vdCBnb29kIGVub3VnaDogZml4IHRoZSBkYXRhIiB9" title="Open the interactive walkthrough">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/images/pipeline-dark.svg" />
      <img src="docs/images/pipeline-light.svg" alt="Five steps from left to right: 01 Data (chat JSONL, Alpaca, a Hugging Face dataset), 02 Config (config.yaml with the model, LoRA and task), 03 Train (Unsloth LoRA, here or over SSH, highlighted), 04 Test (base to tuned on held-out rows), 05 Share (Hugging Face, GGUF, Ollama). A dashed arrow goes back from Test to Data: not good enough, fix the data." width="880" />
    </picture>
  </a>
  <br />
  <sub>Click the diagram for an interactive walkthrough with the command for each step.</sub>
</p>

## Contents

- [A real run: Qwen 4 on one Nvidia B300](#a-real-run-qwen-4-on-one-nvidia-b300)
- [Install](#install)
- [Fine-tune a model in five steps](#fine-tune-a-model-in-five-steps)
- [What you can train](#what-you-can-train)
- [More options, one config key at a time](#more-options-one-config-key-at-a-time)
- [Train an agent (no GPU)](#train-an-agent-no-gpu)
- [All commands](#all-commands)
- [Dataset tooling](#dataset-tooling)
- [Learn from real agent runs](#learn-from-real-agent-runs)
- [How it fits the PraisonAI stack](#how-it-fits-the-praisonai-stack)
- [Development](#development)

## A real run: Qwen 4 on one Nvidia B300

A support-ticket router: read a customer ticket, pick the right team, and say when a real person must step in.
Qwen/Qwen4-35B-A3B was fine-tuned with PraisonAI Train on one Nvidia B300 (rented on Runpod), then tested on tickets it never saw.

<p align="center">
  <a href="https://diagram.praison.ai/play/#spec=dHlwZTogeHljaGFydApsYWJlbDogIk9uIG9uZSBOdmlkaWEgQjMwMCwgZmluZS10dW5lZCBRd2VuIDQgbWlzc2VkIDAgb2YgMTI5IHVyZ2VudCB0aWNrZXRzLCBhZ2FpbnN0IDE5IGZvciBwbGFpbiBRd2VuIDQsIGFuZCByYWlzZWQgZmV3ZXIgZmFsc2UgYWxhcm1zLiIKZXllYnJvdzogIlF3ZW40LTM1Qi1BM0Igb24gMXggQjMwMCDCtyBsb3dlciBpcyBiZXR0ZXIiCnRpdGxlOiAiUGxhaW4gdnMgZmluZS10dW5lZCBRd2VuIDQiCnhDYXRlZ29yaWVzOiBbIk1pc3NlZCB1cmdlbnQgKG9mIDEyOSkiLCAiRmFsc2UgYWxhcm1zICg2MDAgdGVzdCkiLCAiRmFsc2UgYWxhcm1zICgzMDAgaGFyZCkiXQp5UmFuZ2U6IFswLCAyMF0KeUxhYmVsOiBUaWNrZXRzCndpZHRoOiA3NjAKc2VyaWVzOgogIC0geyBraW5kOiBiYXIsIHRpdGxlOiBQbGFpbiBRd2VuIDQsIHZhbHVlczogWzE5LCA3LCA2XSB9CiAgLSB7IGtpbmQ6IGJhciwgdGl0bGU6IEZpbmUtdHVuZWQsIHZhbHVlczogWzAsIDEsIDBdIH0" title="Open the interactive chart">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/images/b300-result-dark.svg" />
      <img src="docs/images/b300-result-light.svg" alt="Bar chart, lower is better. Missed urgent tickets out of 129: plain Qwen 4 19, fine-tuned 0. False alarms on the 600-ticket test: 7 and 1. False alarms on the harder 300-ticket test: 6 and 0." width="760" />
    </picture>
  </a>
</p>

| Same unseen tickets, same rules, greedy decoding | Plain Qwen 4 | Fine-tuned | GPT-6.2 |
|---|---:|---:|---:|
| Urgent tickets missed (600-ticket test, 129 need a person) | 19 | **0** | not run |
| False alarms (600-ticket test) | 7 | **1** | not run |
| Right team (600-ticket test) | 90.2% | **96.8%** | not run |
| False alarms (harder 300-ticket test, 75 need a person) | 6 | **0** | 4 |
| Urgent tickets missed (harder 300-ticket test) | 0 | 0 | 0 |
| General knowledge (300 MMLU questions) | 74.0% | **75.7%** | not run |

<details>
<summary><b>The run in numbers, and the config it used</b></summary>

- **Model:** `Qwen/Qwen4-35B-A3B`, 16-bit (bf16) LoRA, no 4-bit
- **Data:** 5,787 chat examples (`messages`: the routing rules, the ticket, the right answer as JSON); 300 tickets kept for testing only
- **Training:** 362 steps in 541.8 s (about 9 minutes) on 1x B300, loss on the answers only; about $1.40 of GPU time at $9.29 an hour
- **Settings:** LoRA on attention only, `lora_r` 16, `lora_alpha` 16, batch 16, learning rate 2e-4, 1 epoch, `max_seq_length` 1024

```yaml
model_name: Qwen/Qwen4-35B-A3B
trust_remote_code: true
chat_template: own            # use the model's own chat template
enable_thinking: false        # train and answer without a thinking block
max_seq_length: 1024
dataset:
  - name: data/train_mix.jsonl
    shuffle: true
load_in_4bit: false           # 16-bit LoRA
finetune_vision_layers: false
finetune_language_layers: true
finetune_attention_modules: true
finetune_mlp_modules: false   # LoRA on attention only
lora_r: 16
lora_alpha: 16
lora_dropout: 0
num_train_epochs: 1
per_device_train_batch_size: 16
gradient_accumulation_steps: 1
learning_rate: 2.0e-4
warmup_steps: 10
optim: adamw_torch_fused
bf16: true
fp16: false
logging_steps: 5
report_to: none
seed: 3407
output_dir: runs/b300/outputs
final_model_dir: lora_qwen4
huggingface_save: false
ollama_save: false
```

One training example (one line of the JSONL file):

```json
{"messages": [{"role": "system", "content": "You route customer support tickets. Reply with JSON only: {team, escalate, reason}. ..."}, {"role": "user", "content": "Hey team, My order #49480 hasn't arrived after two weeks. All 80 seats in our business plan are blocked right now. Thanks."}, {"role": "assistant", "content": "{\"team\": \"shipping\", \"escalate\": true, \"reason\": \"enterprise outage\"}"}]}
```

Qwen 4 needs a newer transformers than unsloth pins. Install it last, without its dependencies:

```bash
pip install --no-deps "transformers>=5.26"
```

</details>

**▶ Watch the whole run, step by step:** [How to Fine-Tune Qwen 4 Step by Step (Nvidia B300): Real Results](https://youtu.be/VC47BpF_GM4)

## Install

```bash
# Agent training and dataset tools only (lightweight, no GPU)
pip install praisonai-train

# + fine-tuning on an NVIDIA GPU (torch, unsloth, trl, peft, ...)
pip install "praisonai-train[cuda]"

# + fine-tuning on an Apple Silicon Mac (unsloth's MLX path)
pip install "praisonai-train[mlx]"

# Or as part of the full PraisonAI stack (same commands as `praisonai train ...`)
pip install "praisonai[train]"
```

Each kind of model has its own extra, so you install only what you train. `[llm]`, the old name for `[cuda]`, still works.


| Extra | Installs | For `task:` |
|---|---|---|
| `[cuda]` | torch, unsloth, trl, peft, bitsandbytes, datasets (NVIDIA GPU) | text LLMs (default), `text-diffusion` |
| `[mlx]` | unsloth, unsloth_zoo[mlx], datasets (Apple Silicon) | text LLMs on a Mac |
| `[vision]` | same as `[cuda]` | image → text models |
| `[embedding]` | sentence-transformers, peft | `embedding` |
| `[reranker]` | sentence-transformers 6.3+, datasets, peft 0.19.1+ | `reranker` |
| `[classification]` | transformers with SentencePiece support, peft | `classification` |
| `[audio]` | transformers, peft, torchcodec (needs FFmpeg) | `speech` |
| `[tts]` | transformers, peft, snac, soundfile | `tts` |
| `[image]` | diffusers, peft, pillow | `image` |
| `[all]` | everything above | all of them |

For embedding training, an automatic `eval_size` split holds out complete anchors. Rows sharing
an anchor stay together, and retrieval evaluation counts all of their positive passages for that query.
Automatic evaluation is skipped when the requested holdout leaves too few distinct anchors
for both splits. Supply a separate `eval_queries` and `eval_corpus` to evaluate in that case.

Keep `[embedding]`, `[reranker]` and `[classification]` in their own virtual environment when the LLM environment pins
an older torch (such as `2.6.0+cu124` for a CUDA 12.4 driver): their newer transformers and sentence-transformers need
a newer torch. `praisonai-train llm -c config.yaml --dry-run` warns when a task's libraries are installed but fail to
import.

The reranker extra requires Transformers 5 and Hugging Face Hub 1.3 or later. Use a separate environment if another task pins older versions.

GPU machines often do better with the conda installer. It reads the CPU (`x86_64` or `aarch64`, e.g. DGX Spark) and
the GPU's compute capability and driver, picks the matching PyTorch CUDA wheels (cu128/cu130 for Blackwell, cu126/cu124
for older cards, CPU wheels without a GPU), and installs unsloth with its companions in one pip resolve:

```bash
setup-conda-env   # or: bash praisonai_train/setup/setup_conda_env.sh

# See what it would install on this machine, without installing anything
PRAISONAI_SETUP_DRY_RUN=1 bash praisonai_train/setup/setup_conda_env.sh
```

With plain pip, `pip install "praisonai-train[cuda]"` takes PyPI's newest torch, which may target a newer CUDA than
the driver (e.g. a cu130 wheel on a CUDA 12.x driver): `nvidia-smi` sees the GPU but `torch.cuda.is_available()` is
False. When `llm`, `infer` or `export` detects that mismatch, it names a wheel index when the GPU and driver match
a supported build. Use compatible PyTorch versions in the training environment, or run `setup-conda-env` to resolve
the stack. The installer warns before selecting CPU wheels when the driver is too old for the detected Blackwell GPU.

The `[cuda]` floors are unsloth 2026.12.5's own minimums, and `praisonai-train llm` checks them at start-up, so an
environment built with `--no-deps` or by hand fails with a message naming what to upgrade. There are no upper bounds:
a newer transformers installed on purpose (Qwen 4 needs `>=5.26`) is not refused.

**Upgrading on a CUDA 12.x driver.** Inside the existing training environment, save the installed
PyTorch package versions as pip constraints. This keeps the local CUDA version suffix (such as
`+cu124`) even if the wheel was installed from a direct URL:

```bash
python -m pip list --format=freeze | grep -Ei '^(torch|torchvision|torchaudio)==' > torch-pin.txt
grep -qi '^torch==' torch-pin.txt && python -m pip install -U "praisonai-train[cuda]" -c torch-pin.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Pip selects a training release compatible with these constraints, or reports a conflict when
the requested release needs another PyTorch build. To move to a newer CUDA build, update the
NVIDIA driver and rebuild the training environment with `setup-conda-env`.

## Fine-tune a model in five steps

The numbers match the diagram at the top.

**01 Data.** One example per line. Chat `messages` (system, user, assistant), ShareGPT `conversations`, or Alpaca
`instruction` / `input` / `output`. A Hugging Face dataset id works too. Check it first:

```bash
praisonai-train validate data/train.jsonl --out data/clean.jsonl
```

**02 Config.** One YAML file holds the model, the LoRA settings and the task. Start from the template in
[`praisonai_train/setup/config.yaml`](praisonai_train/setup/config.yaml), and print the settings the run will use
without training:

```bash
praisonai-train llm -c config.yaml --dry-run
```

Flags override the file: `--model`, `--method`, `--epochs`, `--max-steps`, `--learning-rate`, `--batch-size`,
`--grad-accum`, `--lora-r`, `--lora-alpha`, `--max-seq-length`, `--output-dir`, `--chat-template`.
`praisonai-train models qwen` lists the models the installed unsloth can load. A real run writes the resolved settings
to `./config.yaml` in the folder you run it from (an older, different file there is kept as `config.yaml.bak`).

**03 Train.** Here, or on a GPU box over SSH:

```bash
praisonai-train llm -c config.yaml
praisonai-train llm data/clean.jsonl --model unsloth/Qwen3-8B-unsloth-bnb-4bit --epochs 1

# On a remote GPU host from your ~/.ssh/config
praisonai-train remote preflight gpu-box
praisonai-train remote start gpu-box -c config.yaml -d data/clean.jsonl
```

Methods for text LLMs (`--method` or `method:`): `sft` (default), `cpt`, `dpo`, `orpo`, `grpo`, `rloo`, `cpo`, `kto`,
`reward` and `distill` (both described under [More options](#more-options-one-config-key-at-a-time)).

**04 Test.** Score the tuned model on rows it did not train on, next to the base model:

```bash
praisonai-train eval -c config.yaml --base --data data/test.jsonl -n 300 --out eval.json
praisonai-train infer "My order hasn't arrived after two weeks." -c config.yaml -d lora_model
```

**05 Share.** Publishing is off until you turn it on. Export an already-trained model without training again:

```bash
praisonai-train export hf     --model-dir lora_model --hf your-hf-username/my-model
praisonai-train export gguf   --model-dir lora_model --quant q4_k_m
praisonai-train export ollama --model-dir lora_model --ollama my-model --quant q4_k_m --no-push
```

Or set `huggingface_save`, `ollama_save` and `ollama_push` in the config (with `hf_model_name` / `ollama_model` set
to your own accounts) to publish when training ends.

## What you can train

<p align="center">
  <a href="https://diagram.praison.ai/play/#spec=dHlwZTogZmFuCmxhYmVsOiAiT25lIGNvbW1hbmQgdHJhaW5zIG1hbnkga2luZHMgb2YgbW9kZWw6IHRoZSB0YXNrIGtleSBpbiBjb25maWcueWFtbCBwaWNrcyB0aGUgdHJhaW5lci4iCnNvdXJjZToKICB0aXRsZTogcHJhaXNvbmFpLXRyYWluIGxsbSAtYyBjb25maWcueWFtbAogIG5vdGU6ICJ0YXNrOiBwaWNrcyB0aGUgdHJhaW5lciIKICBoaWdobGlnaHQ6IHRydWUKdGFyZ2V0c19leWVicm93OiAidGFzazogaW4gY29uZmlnLnlhbWwiCnRhcmdldHM6CiAgLSB0aXRsZTogVGV4dCBMTE0gKGRlZmF1bHQpCiAgICBub3RlOiAiU0ZULCBDUFQsIERQTywgT1JQTywgR1JQTywgUkxPTywgQ1BPLCBLVE8iCiAgICBiYWRnZTogR1BVLVRFU1RFRAogICAgc3RhdHVzOiBwYXNzCiAgLSB0aXRsZTogVmlzaW9uIChpbWFnZSAtPiB0ZXh0KQogICAgbm90ZTogInZpc2lvbjogdHJ1ZSBvciBhIFZMIG1vZGVsIgogIC0gdGl0bGU6IGVtYmVkZGluZwogICAgbm90ZTogInJldHJpZXZhbCBlbWJlZGRpbmdzLCBNYXRyeW9zaGthIgogICAgYmFkZ2U6IEdQVS1URVNURUQKICAgIHN0YXR1czogcGFzcwogIC0gdGl0bGU6IHRleHQtZGlmZnVzaW9uCiAgICBub3RlOiAiRGlmZnVzaW9uR2VtbWEsIExMYURBLCBEcmVhbSwgU0RBUiIKICAgIGJhZGdlOiBHUFUtVEVTVEVECiAgICBzdGF0dXM6IHBhc3MKICAtIHRpdGxlOiByZXJhbmtlcgogICAgbm90ZTogImNyb3NzLWVuY29kZXJzIgogICAgYmFkZ2U6IE5FVwogIC0gdGl0bGU6IGNsYXNzaWZpY2F0aW9uCiAgICBub3RlOiAic2luZ2xlLSBvciBtdWx0aS1sYWJlbCIKICAgIGJhZGdlOiBORVcKICAtIHRpdGxlOiBzcGVlY2gKICAgIG5vdGU6ICJXaGlzcGVyIHNwZWVjaC10by10ZXh0IgogICAgYmFkZ2U6IE5FVwogIC0gdGl0bGU6IHR0cwogICAgbm90ZTogIk9ycGhldXMsIENTTSwgTGxhc2EsIFNwYXJrLCBPdXRlVFRTIgogICAgYmFkZ2U6IE5FVwogIC0gdGl0bGU6IGltYWdlCiAgICBub3RlOiAiU0QsIFNEWEwsIFNEMywgRmx1eCwgUXdlbi1JbWFnZSBMb1JBIgogICAgYmFkZ2U6IE5FVw" title="Open the interactive walkthrough">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/images/tasks-dark.svg" />
      <img src="docs/images/tasks-light.svg" alt="One command, praisonai-train llm -c config.yaml, fans out to nine trainers picked by the task key: Text LLM (default), embedding and text-diffusion marked GPU-tested; Vision; and reranker, classification, speech, tts and image marked new." width="780" />
    </picture>
  </a>
</p>

The `task:` key in `config.yaml` picks the trainer. Leave it out for a text LLM. Every task trainer scores the base
model and the tuned one on held-out rows and saves both in `eval.json` next to the model.

| `task:` | Trains | Scored with | Status |
|---|---|---|---|
| *(none)* | Text LLMs with Unsloth: Qwen, Llama, Gemma, Mistral, ... SFT, CPT, DPO, ORPO, GRPO, RLOO, CPO, KTO | `praisonai-train eval` | GPU-tested (the B300 run above) |
| *(none)* + `vision: true` | Image → text models (image + caption data) | — | Available; Qwen 3.5 / Qwen 4 vision not yet proven |
| `embedding` | Sentence-embedding models for retrieval (MNRL, Matryoshka) | accuracy@1, NDCG@10, MRR@10, Recall@k | GPU-tested |
| `text-diffusion` | Text-diffusion LMs (DiffusionGemma, LLaDA, Dream, SDAR) via Unsloth | exact match, CER, token F1, JSON fields | GPU-tested\* |
| `reranker` | Cross-encoder rerankers on (query, passage) pairs | NDCG@10, MRR@10, MAP | New: unit-tested, not yet GPU-tested |
| `classification` | Text / text-pair classifiers, single- or multi-label (BERT, ModernBERT, LLMs) | accuracy, macro/micro F1 | New: unit-tested, not yet GPU-tested |
| `decision` | Unsloth decision models: score named choice / yes-no / score questions about a text, with calibrated confidence | accuracy, calibration error | New: unit-tested |
| `speech` | Speech-to-text: Whisper, any `AutoModelForSpeechSeq2Seq` | WER, CER | New: unit-tested, not yet GPU-tested |
| `tts` | Text-to-speech: Orpheus (SNAC), Sesame CSM, Llasa\*, Spark-TTS\*, OuteTTS\* | eval loss, optional ASR WER/CER | New: unit-tested, not yet GPU-tested |
| `image` | LoRA for text-to-image diffusion: SD 1.x/2.x, SDXL, SD3, Flux\*, Qwen-Image\*, Qwen-Image-2.1, Z-Image, PixArt\* | denoising loss, sample grids, optional CLIP score | New: unit-tested, not yet GPU-tested |

"Unit-tested" means the trainer passed tiny real runs on CPU with stand-in models; no full-size checkpoint has been
trained on a GPU with it yet. \*Merged after the 0.2.12 release (for text-diffusion: the fixes from its first GPU
run). Until the next release, install from GitHub:

```bash
pip install "praisonai-train[all] @ git+https://github.com/MervinPraison/PraisonAI.git@main#subdirectory=src/praisonai-train"
```

A task config is short. For example, Whisper speech-to-text:

```yaml
task: speech
model_name: openai/whisper-small
dataset: data/clips.jsonl     # columns: audio (path to each clip) + text
language: english
lora_r: 16                    # leave out for a full fine-tune
```

```bash
pip install "praisonai-train[audio]"
praisonai-train llm -c speech.yaml
```

Each trainer's config keys and data columns are listed at the top of its module:
[`embedding`](praisonai_train/train/embedding/trainer.py),
[`reranker`](praisonai_train/train/reranker/trainer.py),
[`classification`](praisonai_train/train/classification/trainer.py),
[`speech`](praisonai_train/train/speech/trainer.py),
[`tts`](praisonai_train/train/tts/trainer.py),
[`image`](praisonai_train/train/image/trainer.py),
[`text-diffusion`](praisonai_train/train/text_diffusion/trainer.py).
A new task is a new package with a `TASK` dict in its `__init__.py`
([`train/tasks.py`](praisonai_train/train/tasks.py)); nothing else changes.

## More options, one config key at a time

Each snippet is a piece of the same `config.yaml`. The checks named here run before any download or GPU time, so a
bad combination fails fast with a message. The code that does each check is named so you can read it.

### Methods that need more than a dataset: `reward`, `rloo`, `distill`

```yaml
# reward: train a reward model (a scorer). Data columns: chosen, rejected.
method: reward
model_name: Qwen/Qwen3-0.6B     # loaded as a sequence classifier with one score
# A reward model has no generate and no GGUF, so the GGUF and Ollama exports refuse it.
```

```yaml
# grpo and rloo: reinforcement learning scored by your own functions. Data column: prompt.
method: rloo                    # or grpo; rloo is REINFORCE leave-one-out
reward_funcs:                   # 'module:function', importable from where you run
  - myproject.rewards:contains_answer
```

```yaml
# distill: the student writes answers to your prompts and learns the teacher's token probabilities.
method: distill                 # data column: prompt
teacher_model: Qwen/Qwen3-8B    # required
```

`praisonai-train llm -c config.yaml --dry-run` resolves every `reward_funcs` path and names the ones that do not
import ([`rewards.py`](praisonai_train/rewards.py)). `distill`, `reward` and `rloo` do not run on Apple Silicon
(MLX), and `distill` is refused with `num_gpus` / `fsdp2`
([`train/llm/methods.py`](praisonai_train/train/llm/methods.py)).

### Apple Silicon (MLX)

```bash
pip install "praisonai-train[mlx]"      # unsloth + unsloth_zoo[mlx], Apple Silicon only
```

```yaml
backend: auto                   # auto (default) | cuda | mlx | cpu
```

`auto` picks MLX on an arm64 Mac when the extra is installed, CUDA with an NVIDIA GPU, else CPU. MLX runs
`sft`, `cpt`, `dpo`, `orpo`, `kto`, `cpo` and `grpo`; other methods say so and stop. 4-bit bitsandbytes, vLLM
(`fast_inference`), `gguf_file` and multi-GPU are CUDA only ([`train/backend.py`](praisonai_train/train/backend.py)).

### More than one GPU

```yaml
num_gpus: 4                     # data parallel: one process per GPU, run under torchrun
fsdp2: true                     # optional: shard the model with unsloth's FSDP2 (all visible GPUs, or num_gpus)
```

Needs at least 2 NVIDIA GPUs, the text LLM trainer (not `task:` or vision), no `fast_inference`, and not MIG
instances. With `fsdp2` only the LoRA adapter is saved: export a merged model or GGUF afterwards in a one-GPU run
([`launch.py`](praisonai_train/train/llm/launch.py), `distributed_plan`).

### Train on a GGUF base, and export the adapter as a GGUF

```yaml
model_name: unsloth/Qwen3-8B-GGUF
gguf_file: Qwen3-8B-Q4_K_M.gguf # the file inside model_name to load
gguf_packed: true               # keep it quantized (needs gguf_file); false dequantizes to 16-bit
gguf_lora: true                 # export the LoRA adapter itself as a GGUF, no merge
quantization_method: q8_0       # the adapter's GGUF type: f32, f16, bf16, q8_0 or auto (default f16)
```

`gguf_file` is refused with `fast_inference`, and `gguf_packed` also with `full_finetuning` and `load_in_fp8`.
`gguf_lora` is refused with `full_finetuning` (no adapter) and with `ollama_save` (Ollama needs a merged GGUF)
([`model_compat.py`](praisonai_train/train/llm/model_compat.py)).

### Precision: 4-bit, 8-bit, FP8, float8 training, layer offload

```yaml
load_in_4bit: nvfp4             # true | false | nvfp4 | mxfp4 | nf4  (a name stays a name)
# load_in_8bit: int8            # true | int8 (rotated int8 base) | bnb
# load_in_fp8: block            # true | block
# float8_training: true         # a 16-bit base trained with float8 matmuls; or a recipe name such as int8
# offload_layers: auto          # keep some layers in CPU memory to fit a bigger model; an integer or auto
```

Use one base precision. `float8_training` needs a 16-bit base, so the trainer switches 4-bit off for it. The values
go to unsloth as written, and unsloth 2026.12.5 refuses what the GPU cannot do
([`model_compat.py`](praisonai_train/train/llm/model_compat.py): `PRECISION_FORMATS`, `LOADER_KWARGS_ONLY`).

### Optimizers

```yaml
optim: muon_8bit                # default adamw_8bit; also muon, adamw_4bit_unsloth
# loraplus_lr_ratio: 16         # LoRA+ (sft and cpt only)
```

`optim` goes to the training arguments unchanged, so any name your transformers and unsloth versions know works.
`loraplus_lr_ratio` and `q_galore_config` need `method: sft` or `cpt` and cannot be used together.

### Image LoRAs: families

```yaml
task: image
model_name: Tongyi-MAI/Z-Image-Turbo   # or Qwen/Qwen-Image-2.1, black-forest-labs/FLUX.1-dev, ...
image_family: z-image                  # optional: the pipeline class in model_index.json picks it
resolution: 1024
```

`image_family` values: `sd`, `sdxl`, `sd3`, `flux`, `qwen-image`, `qwen-image-2.1`, `z-image`, `pixart` (or a
pipeline class name). These two were checked with diffusers 0.43.0, newer than the `[image]` extra's floor, so
upgrade diffusers for them. Qwen-Image-2.1 wants a `resolution` that is a
multiple of 32, and its VAE reads four channels, so photos get an opaque alpha channel. Z-Image-Turbo is distilled:
the sample images default to 8 steps and guidance 0, not 25 steps. Set `eval_inference_steps` and
`eval_guidance_scale` to change that ([`train/image/adapters.py`](praisonai_train/train/image/adapters.py)).

### Qwen 4: MTP drafter and `reasoning_effort`

```yaml
model_name: Qwen/Qwen4-35B-A3B
enable_thinking: true           # leave unset to use the model's default
reasoning_effort: high          # xhigh | high | low | off
```

Qwen 4 accepts exactly `xhigh`, `high`, `low` and `off`, and thinking on by default (`high`, with earlier thinking
kept). Any other value, or `enable_thinking: false` with an effort other than `off`, stops with a message naming the
allowed values. Other model families are not checked by this package: their own chat templates decide.

`praisonai-train serve` fetches the stock MTP drafter (a small second model that speeds up decoding) for a GGUF
model. For Qwen4-35B-A3B it is `unsloth/Qwen4-35B-A3B-GGUF`, `MTP/mtp-Qwen4-35B-A3B-<Q8_0|Q6_K|Q5_K|Q4_K|BF16>.gguf`:

```bash
praisonai-train serve --gguf model.gguf --base-model Qwen/Qwen4-35B-A3B   # 3 draft tokens for Qwen 4, else 2
praisonai-train serve --gguf model.gguf --spec-draft-n-max 2              # CPU, Apple Silicon, or several GPUs
```

GGUF files downloaded before 7 December 2026 carry the older MTP head. Update one in place with Unsloth's
`MTP/graft_mtp.py` (`hf download unsloth/Qwen4-35B-A3B-GGUF MTP/graft_mtp.py --local-dir .`, then
`python MTP/graft_mtp.py path/to/model-00001-of-0000N.gguf`); it writes only after a checksum check
([`_mtp.py`](praisonai_train/train/_mtp.py)).

### Model card and what is pushed

```yaml
model_card: auto                # auto (default) | off | path/to/README.md
hf_model_name: your-user/my-model
hf_private: true                # default
# allow_personal_info: true     # push even if the check below finds something
```

A saved model folder gets a `README.md` built from what the run knows (base model, method, data, scores, settings,
how to load it), with no local paths. `auto` replaces a card a library wrote, and keeps one you wrote by hand; `off`
writes none; a path copies your file instead ([`train/model_card.py`](praisonai_train/train/model_card.py)).

Hub uploads use checks for the export format. In task-trainer folders and merged LLM or vision exports,
eligible `.md`, `.json`, `.jinja`, `.yaml`, and `.yml` files up to 20 MiB are uploaded as scrubbed copies.
Matches in scanned `.txt`, `.py`, `.cfg`, or `.toml` files up to 20 MiB block the upload and identify the file
and line. Folder uploads exclude `training_args.bin`. GGUF uploads check string metadata, excluding keys
under `tokenizer.*`. A metadata read error blocks the upload by default.

`allow_personal_info: true`, `--allow-personal-info`, and `PRAISONAI_TRAIN_ALLOW_PERSONAL_INFO=1` allow an
otherwise blocked upload and emit a warning ([`_privacy.py`](praisonai_train/_privacy.py)). For text LLMs,
use `huggingface_save: true` with `hf_model_name` to upload the export. Training-time uploads via
`push_to_hub: true` require the personal-information override.

## Train an agent (no GPU)

Run your agent, grade the answer with an LLM judge, feed the suggestions back, repeat:

```bash
export OPENAI_API_KEY=...

# Up to three improvement iterations, LLM-as-judge
praisonai-train agents --input "Explain quantum entanglement to a 10-year-old" --iterations 3

# Same loop, but you give the feedback
praisonai-train agents --input "Explain AI" --human

# See what happened, then apply the best iteration and chat with the improved agent
praisonai-train list
praisonai-train show <session-id>
praisonai-train apply <session-id> --run "And what about Germany?"
```

> **Note:** `--iterations` sets the **maximum** number of loops. In LLM-as-judge mode, training **stops early** when
> an iteration scores **≥ 9.5**, so easy prompts may finish in one iteration. Pass `--no-early-stop` to run them all,
> or `--verbose` to see when it stops.

Python API:

```python
from praisonaiagents import Agent
from praisonai_train import AgentTrainer, TrainingScenario

agent = Agent(instructions="You are a helpful assistant.")
trainer = AgentTrainer(agent=agent, iterations=3)
trainer.add_scenario(TrainingScenario(id="demo", input_text="What is Python?"))
report = trainer.run()
report.print_summary()
```

## All commands

Run `praisonai-train <command> --help` for every option.

| Command | What it does |
|---|---|
| `llm` | Fine-tune a model; the config's `task:` picks the trainer (see [What you can train](#what-you-can-train)) |
| `eval` | Score a fine-tune on evaluation rows, optionally against its base model (`--base`) |
| `infer` | Generate once from a model you just trained |
| `export` | Export or publish an already-trained model (`hf`, `gguf`, `ollama`) without training again |
| `checkpoints` | List the checkpoints a run saved |
| `models` | List the models the installed unsloth can load (filter: `models gemma`) |
| `serve` | Serve or benchmark a trained GGUF model with MTP fast inference |
| `remote preflight` / `start` / `tail` / `status` / `fetch` / `stop` | Train on a remote GPU host over SSH |
| `agents` | Train an agent through iterative feedback loops |
| `list` / `show` / `apply` | Browse agent-training sessions and apply the best iteration |
| `generate` | Generate a synthetic instruction dataset from a teacher LLM |
| `dedup` | Deduplicate rows across many batch files with one MinHash index |
| `validate` | Quality-check a dataset (dedup, refusals, script purity, diversity) |
| `from-trials` | Export passing agent trials as a training dataset |
| `benchmark` | Measure and rank generation speed across LLM deployments |

## Dataset tooling

Build and quality-check instruction datasets, protocol-driven and YAML-configurable.

```bash
# Synthesize from a teacher LLM (recipe + diversity axes, JSON mode, dedup, resumable offsets)
praisonai-train generate --config generate.yaml
praisonai-train generate -r tamil -d gpt-6-luna -n 1000 -o data/tamil.jsonl

# Quality-check / filter (dedup, boilerplate & refusal, script purity, diversity metrics)
praisonai-train validate data/tamil.jsonl --out data/clean.jsonl
```

**Script purity is opt-in.** With `script_range` set, the QC filter drops outputs that fall below a purity floor for
that *target Unicode block*, e.g. `script_range: [2944, 3071]` for Tamil (U+0B80–U+0BFF, as in
`praisonai_train/setup/validate.yaml`) or `[65, 591]` for Latin. Without it, no language is assumed and the script
checks are skipped. Like `generate` and `dedup`, `validate` rewrites `--out` atomically and leaves an existing file
intact when zero rows survive.

Add a language/domain by registering a `Recipe`, or a new QC rule by registering a `RowCheck` (see
`praisonai_train/data/`), and they show up automatically.

## Learn from real agent runs

Verify → export → train → re-verify. Given a trials report (K scored attempts per case with captured trajectories),
`from-trials` keeps the passing attempts and writes a trainer-ready dataset, closing the loop from verification to
data generation. Use `TrialReport.save("trials.json")` to create the input file for the CLI. Run trials with
`capture_record=True` (the default) so the report includes the prompts and tool calls needed for export.

```bash
# 1) export the passing attempts as a ShareGPT dataset (+ provenance sidecar)
praisonai-train from-trials trials.json -o data/train.jsonl

# 2) fine-tune with the existing trainer, unchanged
praisonai-train llm data/train.jsonl

# 3) re-run the trials on the fine-tuned model and compare pass-rate to measure gain
```

```python
from praisonai_train.data import export_trials

summary = export_trials(
    report, "data/train.jsonl",
    only_passed=True,     # rejection sampling on the verifier (default)
    frontier_only=True,   # skip saturated / zero-pass cases (default)
)
print(summary)  # written / skipped_failed / skipped_tool_runs / skipped_no_text / ...
```

Selection defaults: unscored attempts are never candidates; `only_passed` keeps verifier-passed attempts;
`frontier_only` restricts to cases with `0 < pass_rate < 1` (saturated cases add near-duplicates of mastered
behaviour, zero-pass cases have nothing to export); tool-using runs are excluded by default (`--all`,
`--include-saturated` relax these). A `{out}.jsonl.meta.json` sidecar maps every line to its case id, attempt index
and score, and emission order is deterministic → reproducible files. Add `--qc` to run rows through the QC filter
(dedup, boilerplate/refusal, length, diversity); the script-purity check is skipped here since agent trajectories are
English by construction. To enable a script check for a language, pass `qc_cfg` to `export_trials` with a
`script_range` (and/or an explicit `script_drop`/`script_flag`); any of those keys opts back into the check with the
QC filter's own defaults. Use `--format alpaca` for instruction/input/output.

> **Honest selection:** `only_passed` is *rejection sampling*: it amplifies behaviour the agent already produces and
> inherits any bias in the scorer/judge that decided a run "passed". It cannot teach behaviour the agent never
> exhibited; treat it as reinforcing verified wins, not as an oracle.

## How it fits the PraisonAI stack

```
praisonaiagents  (core SDK)
   ├── praisonai-code   (terminal CLI)
   ├── praisonai-bot    (bots & gateway)
   └── praisonai-train  (this package)
        └── praisonai   (wrapper: installs everything)
```

- Depends only on `praisonaiagents`: no circular deps, installs standalone.
- With the full stack installed, the same commands are available as `praisonai train ...`.
- Old import paths (`praisonai.train.agents`, `python -m praisonai.train.llm.trainer`) keep working via wrapper shims.

## Development

```bash
# From the monorepo root
cd src/praisonai-train
PYTHONPATH="../praisonai-agents:." python -m pytest tests/unit/train -q

# Import-direction gate (train must not import the wrapper)
bash ../../scripts/check_c10_c14_imports.sh train
```

Boundary details: `src/praisonai/tests/PRAISONAI_TRAIN_MANIFEST.md`.

The diagrams are made with [PraisonAI Diagram](https://diagram.praison.ai/) from the YAML files in
[`docs/diagrams/`](docs/diagrams/). To redraw one after editing its YAML:

```bash
npx aidiagram-js svg docs/diagrams/pipeline.yaml --out-dir docs/images
```
