"""Decision models (``task: decision``): unsloth's FastDecisionModel + DecisionTrainer."""

TASK = {
    "names": ("decision", "decisions", "decision-model"),
    "trainer": "praisonai_train.train.decision.trainer",
    "needs_unsloth": True,  # FastDecisionModel; runs on CUDA/XPU/CPU torch and Apple MLX
    "extra": "llm",
    "summary": "decision models: read a state, score named choice / yes-no / score questions",
}
