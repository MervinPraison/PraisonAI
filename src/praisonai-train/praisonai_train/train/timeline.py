"""A training run as a timeline of named stages that resumes where it stopped.

Each task trainer runs the same sections: base eval -> train -> tuned eval ->
save -> report -> push. ``<output_dir>/timeline.json`` records each section's
status and (JSON) result under a fingerprint of the config, so:

- running the same config again skips the sections already done (a finished
  run returns its report at once and only pushes to a new hub repo);
- a crash re-runs only the section that failed, and training itself resumes
  from its last checkpoint (``checkpoints/<fingerprint>/checkpoint-N``);
- a changed config (other than logging / saving / hub keys) starts afresh,
  and ``resume: false`` forces a fresh run.

Only the standard library is imported here.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import time
from typing import Any, Callable, Mapping, Optional

logger = logging.getLogger(__name__)

STATE_FILE = "timeline.json"
# A checkpoint folder is complete once its last file is written: the HF
# Trainer writes trainer_state.json after the weights, optimizer and rng; the
# image loop renames state.pt into place. A run killed mid-save leaves a folder
# without it, which resuming must skip.
COMPLETE_MARKERS = ("trainer_state.json", "state.pt")
# Keys that change neither the data nor the weights: a run with only these
# changed continues the same timeline.
VOLATILE_KEYS = frozenset({
    "resume", "output_dir", "logging_steps", "save_steps", "save_total_limit",
    "report_to", "hf_token", "hf_model_name", "hub_model_id", "push_to_hub", "hf_private",
})


def fingerprint(config: Mapping) -> str:
    stable = {k: v for k, v in config.items() if k not in VOLATILE_KEYS}
    blob = json.dumps(stable, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _plain(value):
    """``value`` as JSON would store it (floats for numpy/torch scalars)."""
    return json.loads(json.dumps(value, default=float))


class Timeline:
    """The stages of one run, persisted in ``run_dir/timeline.json``."""

    def __init__(self, run_dir: str, config: Mapping, resume: Optional[bool] = None):
        self.run_dir, self.fp = run_dir, fingerprint(config)
        self.path = os.path.join(run_dir, STATE_FILE)
        resume = config.get("resume", True) if resume is None else resume
        state = self._read() if resume else None
        if state and state.get("fingerprint") != self.fp:
            print(f"Config changed since the last run ({state.get('fingerprint')} -> "
                  f"{self.fp}): starting a fresh timeline.")
            state = None
        if state is None and os.path.isdir(self.checkpoint_dir):
            shutil.rmtree(self.checkpoint_dir)  # our own checkpoints of a run not resumed
        self.state = state or {"fingerprint": self.fp, "stages": {}}
        done = [n for n, s in self.state["stages"].items() if s.get("status") == "done"]
        if done:
            print(f"Resuming {self.path}: done {', '.join(done)}.")

    @property
    def checkpoint_dir(self) -> str:
        return os.path.join(self.run_dir, "checkpoints", self.fp)

    def last_checkpoint(self) -> Optional[str]:
        """The newest complete ``checkpoint-N`` folder of this config, or None
        (a folder a kill cut short mid-save is skipped, with a note)."""
        if not os.path.isdir(self.checkpoint_dir):
            return None
        steps = sorted((int(n.rsplit("-", 1)[1]) for n in os.listdir(self.checkpoint_dir)
                        if n.startswith("checkpoint-") and n.rsplit("-", 1)[1].isdigit()
                        and os.path.isdir(os.path.join(self.checkpoint_dir, n))), reverse=True)
        for step in steps:
            path = os.path.join(self.checkpoint_dir, f"checkpoint-{step}")
            if any(os.path.exists(os.path.join(path, m)) for m in COMPLETE_MARKERS):
                return path
            print(f"Skipping {path}: its save did not finish.")
        return None

    def done(self, name: str) -> bool:
        return self.state["stages"].get(name, {}).get("status") == "done"

    def result(self, name: str) -> Any:
        return self.state["stages"].get(name, {}).get("result")

    @property
    def finished(self) -> bool:
        return self.done("report")

    def run(self, name: str, fn: Callable[[], Any],
            restore: Optional[Callable[[Any], Any]] = None) -> Any:
        """Run stage ``name`` once. Done already: call ``restore(result)`` (to
        bring back what the stage left in memory, e.g. the trained weights) and
        return the stored result. A failure is recorded, then re-raised."""
        if self.done(name):
            if restore is not None:
                restore(self.result(name))
            return self.result(name)
        entry = {"status": "running", "started": time.time()}
        self.state["stages"][name] = entry
        self._write()
        try:
            result = _plain(fn())
        except BaseException as exc:
            entry.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:500],
                         ended=time.time())
            self._write()
            raise
        entry.update(status="done", result=result, ended=time.time())
        self._write()
        return result

    def _read(self) -> Optional[dict]:
        try:
            with open(self.path) as fh:
                state = json.load(fh)
            if (not isinstance(state, dict) or not isinstance(state.get("fingerprint"), str)
                    or not isinstance(state.get("stages"), dict)
                    or any(not isinstance(stage, dict) for stage in state["stages"].values())):
                raise ValueError("invalid timeline structure")
            return state
        except (OSError, ValueError) as exc:
            missing = isinstance(exc, FileNotFoundError)
            if os.path.isdir(self.checkpoint_dir) and (
                not missing or os.listdir(self.checkpoint_dir)
            ):
                raise ValueError(
                    f"Cannot resume from {self.path}: {exc}. Existing checkpoints "
                    "were preserved. Restore the timeline or set resume: false "
                    "to start a fresh run."
                ) from exc
            if not missing:
                logger.warning("Unreadable %s (%s): starting a fresh timeline.", self.path, exc)
            return None

    def _write(self) -> None:
        os.makedirs(self.run_dir, exist_ok=True)
        tmp = f"{self.path}.tmp"
        with open(tmp, "w") as fh:
            json.dump(self.state, fh, indent=2, default=float)
        os.replace(tmp, self.path)
