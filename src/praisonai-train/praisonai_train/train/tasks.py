"""Task registry: which trainer runs for each ``task:`` value.

A task is a package under ``praisonai_train.train`` whose ``__init__.py``
declares one literal ``TASK`` dict::

    TASK = {
        "names": ("embedding", "embeddings"),   # accepted `task:` values
        "trainer": "praisonai_train.train.embedding.trainer",
        "needs_unsloth": False,                 # True: run where unsloth is
        "extra": "embedding",                   # pip extra that installs it
        "summary": "sentence-embedding models for retrieval",
    }

The registry reads that dict from the file without importing the package, so
listing or routing tasks costs no heavy imports. Adding a task is a new
package; nothing here or in the launcher changes.

Each trainer module follows :class:`TaskTrainer` and ends with
``main = cli(MyTrainer, "what it trains")``.
"""
from __future__ import annotations

import argparse
import os
import ast
import difflib
import logging
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Protocol, Tuple, runtime_checkable

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parent
_PACKAGE = __name__.rsplit(".", 1)[0]


@runtime_checkable
class TaskTrainer(Protocol):
    """What every task trainer provides. ``train`` returns the run's report
    (the dict saved as ``eval.json``)."""

    config: dict

    def load_model(self): ...

    def load_dataset(self): ...

    def train(self) -> Mapping: ...


@dataclass(frozen=True)
class TaskSpec:
    name: str
    names: Tuple[str, ...]
    trainer: str
    needs_unsloth: bool = True
    extra: str = "llm"
    summary: str = ""
    # Modules the trainer imports; `llm --dry-run` tries them (issue #7342).
    imports: Tuple[str, ...] = ()


def normalise(task) -> str:
    return str(task or "").strip().lower().replace("_", "-")


def _declared(init: Path) -> Optional[dict]:
    """The literal ``TASK = {...}`` in ``init``, or None."""
    try:
        tree = ast.parse(init.read_text(encoding="utf-8"))
    except (OSError, SyntaxError) as exc:
        logger.warning("task registry: cannot read %s: %s", init, exc)
        return None
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and getattr(node.targets[0], "id", None) == "TASK"):
            return ast.literal_eval(node.value)
    return None


@lru_cache(maxsize=1)
def registry() -> Dict[str, TaskSpec]:
    """Every accepted ``task:`` value -> its :class:`TaskSpec`."""
    table: Dict[str, TaskSpec] = {}
    for init in sorted(_ROOT.glob("*/__init__.py")):
        decl = _declared(init)
        if not decl:
            continue
        pkg = init.parent.name
        names = tuple(normalise(n) for n in decl.get("names") or (pkg,))
        spec = TaskSpec(name=names[0], names=names,
                        trainer=decl.get("trainer") or f"{_PACKAGE}.{pkg}.trainer",
                        needs_unsloth=bool(decl.get("needs_unsloth", True)),
                        extra=decl.get("extra") or pkg,
                        summary=decl.get("summary", ""),
                        imports=tuple(decl.get("imports") or ()))
        for n in names:
            if n in table:
                raise ValueError(f"task name {n!r} is declared by both "
                                 f"{table[n].trainer} and {spec.trainer}")
            table[n] = spec
    return table


# ``task:`` values that mean the default LLM / vision trainers (or no task).
DEFAULT_TASKS = ("", "llm", "text", "vision")


def spec_for(task) -> Optional[TaskSpec]:
    """The task's spec, or None for the default LLM / vision trainers."""
    return registry().get(normalise(task))


def require(task) -> Optional[TaskSpec]:
    """Like :func:`spec_for`, but an unknown ``task:`` is an error instead of
    a silent LLM run (a typo such as ``embeding`` would train the wrong thing)."""
    name = normalise(task)
    spec = registry().get(name)
    if spec is not None or name in DEFAULT_TASKS:
        return spec
    known = sorted(set(registry()) | set(DEFAULT_TASKS[1:]))
    close = difflib.get_close_matches(name, known, n=1)
    hint = f" Did you mean {close[0]!r}?" if close else ""
    raise ValueError(f"Unknown task {task!r}.{hint} Known tasks: {', '.join(known)} "
                     "(leave task unset to fine-tune an LLM).")


def tasks() -> List[TaskSpec]:
    """One spec per task, in name order."""
    return sorted({s.name: s for s in registry().values()}.values(), key=lambda s: s.name)


def cli(trainer_cls: Callable, description: str) -> Callable[[Optional[List[str]]], None]:
    """``main(argv)`` for a trainer module: ``python -m <module> train --config F``."""

    def main(argv: Optional[List[str]] = None) -> None:
        parser = argparse.ArgumentParser(description=description)
        parser.add_argument("command", choices=["train"])
        parser.add_argument("--config", default="config.yaml")
        parser.add_argument("--allow-personal-info", action="store_true", help="Push despite personal info.")
        args = parser.parse_args(argv)
        if args.allow_personal_info:
            os.environ["PRAISONAI_TRAIN_ALLOW_PERSONAL_INFO"] = "1"
        try:
            trainer_cls(config_path=args.config).train()
        except (ValueError, RuntimeError) as exc:
            print(f"\nERROR: {exc}\n", file=sys.stderr)
            sys.exit(1)

    return main
