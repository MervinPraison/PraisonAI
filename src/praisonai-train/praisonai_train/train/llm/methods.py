"""Training methods: which TRL trainer and config each `method:` uses.

Kept in its own dependency-free module so the CLI can list the methods
without importing the trainer. Adding a method here is enough for the
trainer to import its classes (from trl or trl.experimental.<method>).
"""

TRAINING_METHODS = {
    "sft": {
        "trainer": "SFTTrainer", "config": "SFTConfig",
        "columns": (), "needs_ref_model": False,
        "summary": "supervised fine-tuning on completions",
    },
    "cpt": {
        # Continued pretraining. Same trainer as SFT, but the embedding layers
        # need their own, much lower learning rate -- which lives on
        # UnslothTrainer, not SFTTrainer (unsloth/trainer.py:445-524).
        "trainer": "UnslothTrainer", "config": "UnslothTrainingArguments",
        "columns": ("text",), "needs_ref_model": False,
        "summary": "continued pretraining on a raw-text corpus",
    },
    "dpo": {
        "trainer": "DPOTrainer", "config": "DPOConfig",
        "columns": ("prompt", "chosen", "rejected"), "needs_ref_model": True,
        "summary": "direct preference optimisation on chosen/rejected pairs",
    },
    "orpo": {
        "trainer": "ORPOTrainer", "config": "ORPOConfig",
        # ORPO folds the reference model into its loss, so there is none to hold.
        "columns": ("prompt", "chosen", "rejected"), "needs_ref_model": False,
        "summary": "odds-ratio preference optimisation, no reference model",
    },
    "grpo": {
        "trainer": "GRPOTrainer", "config": "GRPOConfig",
        # GRPO generates its own completions, so the corpus is prompts only.
        "columns": ("prompt",), "needs_ref_model": False,
        "needs_rewards": True,
        "summary": "group-relative policy optimisation, scored by reward functions",
    },
    "rloo": {
        "trainer": "RLOOTrainer", "config": "RLOOConfig",
        # REINFORCE leave-one-out: GRPO's inputs (prompts + reward functions),
        # a different advantage estimate.
        "columns": ("prompt",), "needs_ref_model": False,
        "needs_rewards": True,
        "summary": "REINFORCE leave-one-out, scored by reward functions",
        # unsloth's MLX backend runs SFT, CPT, DPO, ORPO, KTO, CPO and GRPO only.
        "mlx": False,
    },
    "reward": {
        "trainer": "RewardTrainer", "config": "RewardConfig",
        "columns": ("chosen", "rejected"), "needs_ref_model": False,
        "summary": "train a reward model on preference pairs",
        # TRL's RewardTrainer needs a sequence-classification model; loading
        # one through unsloth is not wired yet, so the run is refused up front
        # instead of after the model download.
        "unavailable": ("method: reward needs a sequence-classification model "
                        "(one score per answer); loading one is not supported yet. "
                        "Use method: dpo or orpo to learn from the same chosen/rejected pairs."),
    },
    "cpo": {
        "trainer": "CPOTrainer", "config": "CPOConfig",
        "columns": ("prompt", "chosen", "rejected"), "needs_ref_model": False,
        "summary": "contrastive preference optimisation, no reference model",
    },
    "kto": {
        "trainer": "KTOTrainer", "config": "KTOConfig",
        "columns": ("prompt", "completion", "label"), "needs_ref_model": True,
        "summary": "Kahneman-Tversky optimisation on thumbs-up/down labels",
    },
}
