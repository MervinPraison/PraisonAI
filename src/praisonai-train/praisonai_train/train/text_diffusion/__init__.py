"""Text-diffusion language-model fine-tuning (``task: text-diffusion``)."""

TASK = {
    "names": ("text-diffusion", "diffusion-lm", "dllm"),
    "trainer": "praisonai_train.train.text_diffusion.trainer",
    "needs_unsloth": True,  # unsloth's FastDiffusionModel + DiffusionTrainer
    "extra": "llm",
    "summary": "text-diffusion LMs (DiffusionGemma, LLaDA, Dream) via unsloth",
}
