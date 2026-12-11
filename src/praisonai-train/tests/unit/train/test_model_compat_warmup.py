"""warmup_kwargs: the warmup ratio under the name each args class accepts."""
from dataclasses import dataclass

from praisonai_train.train.llm.model_compat import warmup_kwargs


@dataclass
class OldArgs:  # transformers 4: warmup_ratio and integer warmup_steps
    output_dir: str = "o"
    warmup_ratio: float = 0.0
    warmup_steps: int = 0


@dataclass
class NewArgs:  # transformers 5: warmup_steps < 1 is a ratio
    output_dir: str = "o"
    warmup_steps: float = 0


@dataclass
class ChildOfNew(NewArgs):  # SFTConfig / DiffusionConfig / ST args build on it
    max_length: int = 1024


def test_old_args_keep_warmup_ratio():
    kw = warmup_kwargs(OldArgs, 0.1)
    assert kw == {"warmup_ratio": 0.1}
    OldArgs(**kw)


def test_new_args_get_the_ratio_as_float_warmup_steps():
    for cls in (NewArgs, ChildOfNew):
        kw = warmup_kwargs(cls, "0.05")
        assert kw == {"warmup_steps": 0.05}
        cls(**kw)


def test_no_ratio_sets_nothing():
    assert warmup_kwargs(NewArgs, None) == {}
