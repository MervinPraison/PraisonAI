# praisonai-train changelog

## Unreleased

### Changes
- `praisonai-train --version` (or `-V`) prints the installed version.
- `from-trials` and `dedup` keep an existing `--out` file when there is no row to write. Both then end with exit code 1; `dedup` ended with 0 before.

### Fixes
- `commit_message` is used for every upload of a push to Hugging Face, and `tags` appear on the model card. Merged models ignored both, and GGUF pushes ignored `tags`.

## 0.3.0

Released with `praisonai` 4.9.0, which requires `praisonai-train>=0.3.0`. Train 0.3.0 succeeds 0.2.18 and retains the single-device reranker fix for multi-GPU hosts (#7379) and SentencePiece support in the `[classification]` extra (#7380).

Install the CLI with LLM fine-tuning using `pip install "praisonai[train]"`. Add any task extras you need, for example `pip install "praisonai-train[reranker,classification]>=0.3.0"`.

## 0.2.17 (10 Dec 2026)

### New
- `praisonai-train serve --engine vllm|sglang MODEL --lora name=path ...` serves a base or merged model with LoRA adapters through vLLM (`vllm serve --enable-lora --lora-modules`) or SGLang (`--enable-lora --lora-paths`). `--max-lora-rank` is read from each adapter's `adapter_config.json` (rounded up to a rank vLLM accepts); an adapter whose base model differs is refused (`--skip-base-check` overrides). Also `--port`, `--gpu-memory-utilization`, `--host`, `--extra-arg`, and `--dry-run` (prints the exact command). A missing engine stops with the install command (`pip install "praisonai-train[vllm]"` / `[sglang]`); the engines are never imported. The default `--engine llamacpp` is unchanged.
- LoRA hot-swap on a running server: `praisonai-train serve lora load|unload --url URL --name N [--path P] [--engine vllm|sglang]`. Start the server with `--allow-hot-swap` (vLLM: sets `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`; SGLang: needs `SGLANG_ADMIN_API_KEY` in both shells).
- `praisonai-train from-docs FILES... --out data.jsonl --format qa|sft [--model M]` turns PDF, text, Markdown and HTML files into Q&A training rows with any OpenAI-compatible model (local Ollama by default). Answers not found in the document are dropped. `qa` writes Alpaca rows and `sft` writes chat rows; both load directly in `praisonai-train llm`. A `.meta.json` file records the run. PDFs need `pip install 'praisonai-train[docs]'`.
- `task: decision` trains Unsloth decision models (`FastDecisionModel` + `DecisionTrainer`; tested on CUDA, Apple Silicon not yet tested here): rows of `state`, `questions` (`choice`, `noul` yes/no, `score`) and `gold`. Gold answers are checked against their questions before the model loads, with the row number. Held-out rows score the base and tuned models and calibrate the confidences; `eval.json` has both.
- Vision RL: `praisonai-train llm` on a vision model accepts `method: grpo` (GRPO with Unsloth's `FastVisionModel` and TRL's `GRPOTrainer`). The prompt is the image plus the question, and `reward_funcs` (`builtin:` or `module:function`) read the `answer` column. GSPO is `importance_sampling_level: sequence`; `loss_type`, `epsilon`, `temperature` and the other named RL keys work as they do for text. Bad combinations are refused at config load: other methods (`dpo`, `rloo`, ...), RL keys on an `sft` run, missing rewards, eval keys that only apply to SFT, `fast_inference` with `finetune_vision_layers: true`, and a batch not divisible by `num_generations`.

### Changes
- QAT: `qat_scheme` (`int4`, `int8`, `int8-int4`, `phone-deployment`, `cactus`, `fp8-int4`, `fp8-fp8`, `nvfp4`, `mxfp8`) is checked when the config loads, and with LoRA it now goes to `get_peft_model` (Unsloth refuses it on `from_pretrained` unless `full_finetuning` is on). `torchao_save_dir: DIR` writes the torchao checkpoint after training (`DIR-torchao` for LoRA models); `praisonai-train export torchao --model-dir D --qat-scheme S` does it for an already-trained adapter.
- `praisonai-train export lmstudio --gguf FILE [--publisher praisonai] [--name N] [--models-dir D] [--force]` places a GGUF at `~/.lmstudio/models/<publisher>/<name>/<file>.gguf` (uses `lms import --copy` when `lms` is installed). It will not overwrite without `--force`.
- A compressed `save_method` (`fp8`, `mxfp4`, `nvfp4`, `mxfp8`) checks that `llmcompressor` imports before training starts. Before, unsloth installed it after training, and on transformers > 5.10.1 or torch > 2.12 it picked an old build that failed on import, so the merge failed after the whole run.
- `[classification]` installs transformers with SentencePiece support (#7380).

### Fixes
- Single-process reranker training uses one CUDA device on multi-GPU hosts, avoiding the cross-encoder loss crash caused by automatic DataParallel (#7379). For earlier releases, run with `CUDA_VISIBLE_DEVICES=0`.
- `praisonai-train llm --dry-run` checks `reward_funcs` in GRPO and RLOO configs. It reports missing rewards, unknown built-ins and malformed paths. Custom modules load only when training starts (#7341).
- `praisonai-train llm --dry-run` on an `embedding`, `reranker` or `classification` config warns when the task's libraries are installed but fail to import (a torch the environment pins), and the trainers say so instead of asking to install what is already there (#7342). Each task declares its libraries in `TASK["imports"]`.
- The CUDA driver mismatch message names the PyTorch wheel index for the driver and GPU (Blackwell gets cu128/cu130 only) (#7289).
- `[reranker]` now installs a Sentence Transformers version that supports LoRA and scores retrieved lists correctly when they contain one candidate or miss relevant documents. It requires Transformers 5 and Hugging Face Hub 1.3 or later.
- `task: text-diffusion` on a gated Hugging Face model without access names the model page and `hf auth login` / `HF_TOKEN` instead of a raw `OSError` (#7343).
- Embedding, reranker and classification trainers report a library that is installed but fails to import, with the installed torch version, instead of asking to install it again (#7342).

## 0.2.16 (10 Dec 2026)

### Changes
- GGUF export sets `VIRTUAL_ENV` to the running venv or conda env for the export call only, so unsloth's `uv pip install gguf ...` no longer stops with "No virtual environment found" in a `uv venv`. A system Python without pip and without the converter packages is refused up front with their names.
- The `[llm]` extra and conda installer include `gguf>=0.10.0`. Loading a `gguf_file` checks that requirement before asking Unsloth to load the model.
- The model card no longer prints "? training rows, ? held-out rows" when the run does not know the counts (text LLM runs); it names the dataset and stops.
- A completed `llm --remote-host` run prints a `praisonai-train remote fetch ...` command when it finds the saved model inside the run directory.
- `praisonai-train llm` now refuses `push_to_hub: true`, because it uploads every training checkpoint (training_args.bin, local paths) without the personal-info check. Use `huggingface_save: true` with `hf_model_name` (pushed through the check), or set `allow_personal_info: true` / `--allow-personal-info` to push anyway.
- Floors raised to `unsloth>=2026.12.5` and `unsloth_zoo>=2026.12.4` (main and Apple Silicon MLX lines); `preflight.FLOORS` follows.
- When Unsloth fails to import and PyTorch cannot see a GPU, `llm` training, `infer`, and `export` can report a CUDA major-version mismatch between PyTorch and the NVIDIA driver (#7289).
- When the installed TRL distillation config lacks `max_length`, training explains that `max_seq_length` does not cap the sequence and that `max_completion_length` bounds the student's answers.

### New
- Generate model cards by default for saved models across the training tasks. Cards include the base model, dataset, method, hyperparameters and available run facts, evaluation limits, samples and licensing information. Use `model_card: off` to disable generation or set a path to supply your own card (#7252, #7263, #7266, #7272).
- Checked Hub uploads scrub cards and configuration files, exclude `training_args.bin`, and flag personal information in other text files and GGUF metadata. This covers task trainers, merged text and vision models, GGUF exports and model cards. `allow_personal_info: true` or `--allow-personal-info` permits uploads that would otherwise be blocked. The explicit `push_to_hub` checkpoint path can upload `training_args.bin` when this override is enabled (#7268, #7275, #7280).
- Image LoRA for Z-Image (Turbo) and Qwen-Image-2.1 (`image_family: z-image | qwen-image-2.1`); both need `diffusers>=0.43.0` and are refused up front on an older one (#7264, #7279).
- Qwen4: `reasoning_effort` is checked against the chat encoder's values (`xhigh`, `high`, `low`, `off`) before training; the Qwen4-35B-A3B MTP drafter is known and Qwen4 serves with 3 draft tokens on one GPU (#7253, #7256).
- Image eval can add `subject_fidelity` (DINOv2) to eval.json (#7250).
- TTS eval keeps the base and tuned clips with an index, and scores 30 ASR samples by default (#7251).
- Continue training your own LoRA: `model_name` may be an earlier run's adapter folder; training continues that adapter with its own LoRA settings and says which config keys it ignored (#7314).
- GRPO/RLOO variants are named, checked top-level keys: `loss_type`, `importance_sampling_level`, `epsilon`, `epsilon_high`, `delta`, `scale_rewards`, `reward_weights`, `mask_truncated_completions`, `temperature`, `top_p`. A bad value is refused at config load with the allowed list.
- `env:` maps UNSLOTH_* flags (other names are refused) and `vllm_standby: true` sets `UNSLOTH_VLLM_STANDBY=1`. They are applied before unsloth is imported, and reach torchrun ranks and `--remote-host` runs.
- A mixture-of-experts model trains 16-bit LoRA when 4-bit was only the default (a NOTE says so). An explicit `load_in_4bit: true` is kept, with a warning.
- Built-in GRPO rewards: `reward_funcs: [builtin:correctness, builtin:int_answer, builtin:strict_format, builtin:soft_format, builtin:xml_count]` (`<reasoning>`/`<answer>` format, `answer` column), usable beside `module:function` paths.
- Inkling 2 Mini/Small: `reasoning_effort` is checked against what its chat template accepts (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or a number from 0.0 to 0.99) and the turn markers are known (`<|message_user|>` / `<|message_model|>`).
- Tool-calling SFT: a `tools` column (a list or a JSON string), assistant `tool_calls` and `tool` turns reach the chat template (`apply_chat_template(..., tools=...)`) instead of being dropped by the ShareGPT standardiser.
- Vision runs forward `float8_training` and `offload_layers` to unsloth like text runs do, and `float8_training` in `model_kwargs` turns the 4-bit default off.
- `--remote-host` with `num_gpus: N` expects N GPUs on the remote host unless `--remote-gpus` (or `remote.gpus`) says otherwise; before, preflight expected 1 and a short box failed later.
- LoRA base formats keep their value: `load_in_4bit: nvfp4 | mxfp4 | nf4`, `load_in_8bit: int8` (rotated int8 base), `load_in_fp8: block`. Before, each was read as false and 4-bit stayed on.
- `float8_training` (`true`, `int8`, `fp8_lora`, ...) and `offload_layers` (`auto` or a number) reach unsloth's loader as written; `offload_layers` also reaches `get_peft_model`. `float8_training` turns the 4-bit default off.
- Opt in to a bounded preview of actual SFT labels during training with `--preview-tokens` or `preview_tokens: true`.

### Fixes
- `method: cpt` runs on a base model that has no chat template (#7310).
- `num_gpus: 2` on a dense text model no longer crashes in DDP: `ddp_find_unused_parameters` defaults to false there (#7318).
- `--remote-python ~/venv/bin/python` works: a leading `~/` expands on the remote host (#7319).
- `env:` flags are checked before local and remote setup, and GRPO/RLOO option values must be finite (#7315, #7317).
- The image trainer caches latents a batch at a time instead of holding every full-size pixel tensor (a 5,000-image set no longer runs out of memory before training) (#7257).
- Image trainer progress lines are flushed, so a `nohup` log updates live (#7249).
- A Hub push with a compressed `save_method` (`fp8`, `mxfp4`, `nvfp4`, `mxfp8`, ...) uploads the quantized copy unsloth writes beside the merge, not the 16-bit merge, and the copy is no longer left in `output_dir`.
- Full continued pretraining (`method: cpt`, `full_finetuning: true`) skips the LoRA-only note about frozen embeddings.

## 0.2.15

### New
- `method: reward` trains a one-score reward model (a sequence classifier loaded through unsloth's FastModel) on chosen/rejected pairs. Chat, GGUF and Ollama exports are refused for it, and the desktop form offers it again (#7230).
- `method: distill` with `teacher_model` runs TRL's on-policy DistillationTrainer. GRPO needs no separate `PatchFastRL` call: unsloth applies it at import (#7236).
- Training runs through `unsloth_train`. New top-level keys `loraplus_lr_ratio` (LoRA+) and `q_galore_config` (Q-GaLore), for sft and cpt (#7231).
- Multi-GPU: `num_gpus: N` runs N ranks through torchrun, and `fsdp2: true` uses unsloth's native FSDP2. Every rank joins the final save (#7235).

### Fixes
- The CUDA-arch check passes ROCm builds, and `backend: cuda` on a host without CUDA gives a clear error (#7237).
- Merged exports keep unsloth's RAM budget inside the container's memory limit instead of refusing, and cgroup memory no longer counts reclaimable page cache as used (#7238).
- `gguf_lora: true` on the export command: LoRA outtypes (`auto`) are accepted, Ollama export is refused, and an adapter push prints no `ollama run` line (#7239).
- `train_on_responses_only: auto` stays off for a plain-text corpus; before, it masked every label (#7240).
- Login hints say `hf auth login`: huggingface_hub 1.x ships only `hf` (#7241).
- `praisonai-train train` writes the resolved config into the run folder, not `./config.yaml`, and `~` in `output_dir` is expanded. validate.yaml no longer defaults to a Tamil script check (#7233).
- Tests no longer depend on the host's transformers version or free disk (#7234, #7242).

## 0.2.14

### New
- Every training run keeps a timeline. A rerun skips the stages already done, a crash re-runs only the stage that failed, and classification resumes where it stopped (#7211). Embedding, reranker, speech, TTS and text-diffusion use the timeline too (#7212), and so does the image LoRA loop (#7214).
- `eval_dataset` for speech and TTS (#7215).
- LLM fine-tuning on Apple Silicon through unsloth's MLX path (#7216), and every task trains on a Mac (#7217).
- On a Mac (MLX): DPO, ORPO, KTO, CPO and GRPO; vision training; `infer` (#7221).
- The reranker is evaluated as a real top-k rerank over a retriever's results (#7220).
- Train a LoRA directly on a GGUF base with `gguf_file` / `gguf_packed`, and export the adapter as a GGUF with `gguf_lora: true` (#7228).
- MTP drafters are found for any model whose `unsloth/<model>-GGUF` repo publishes one, following unsloth's naming and precision rules (#7229).

### Fixes
- Media dataset paths and speech splits are honoured (#7208).
- Resume skips a checkpoint that a kill cut short mid-save (#7218).
- `backend` is a known config key; legacy defaults are fixed; a vision preflight check runs; the desktop form greys out Reward and adds an FP8 option (#7222).
- Preflight warns when the Hub kernels cache is on a noexec mount, or when offline with no cached kernel (#7223).
- A PyTorch build with no kernels for the GPU is refused, with a hint to rebuild `praison_env` (#7224).
- Merged 16-bit exports check memory and disk before merging (#7225).
- A Hub private storage-limit error is named and explained, the GGUF is kept on disk, and its size is printed before a private push (#7226).
