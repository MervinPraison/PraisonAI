# praisonai-train changelog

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
