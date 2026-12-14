"""The run timeline: a rerun skips sections already done, a crash re-runs only
the section that failed, a changed config or ``resume: false`` starts afresh."""
import json

import pytest

from praisonai_train.train import _st_common as common
from praisonai_train.train.timeline import Timeline, fingerprint


class Boom(RuntimeError):
    pass


def _cfg(tmp_path, **kw):
    return {"model_name": "m", "dataset": "d", "seed": 1, "output_dir": str(tmp_path), **kw}


def test_fingerprint_ignores_logging_saving_and_hub_keys(tmp_path):
    base = _cfg(tmp_path)
    assert fingerprint(base) == fingerprint({**base, "logging_steps": 5, "save_steps": 9,
                                             "hf_token": "x", "resume": False})
    assert fingerprint(base) != fingerprint({**base, "learning_rate": 1e-3})


def test_crash_reruns_only_the_failed_section(tmp_path):
    calls = []

    def stage(name, fail=False):
        def fn():
            calls.append(name)
            if fail:
                raise Boom(name)
            return {"name": name}
        return fn

    tl = Timeline(str(tmp_path), _cfg(tmp_path))
    tl.run("a", stage("a"))
    with pytest.raises(Boom):
        tl.run("b", stage("b", fail=True))
    state = json.loads((tmp_path / "timeline.json").read_text())
    assert state["stages"]["a"]["status"] == "done"
    assert state["stages"]["b"]["status"] == "failed" and "Boom" in state["stages"]["b"]["error"]

    restored = []
    tl2 = Timeline(str(tmp_path), _cfg(tmp_path, logging_steps=3))  # volatile change: same run
    assert tl2.run("a", stage("a"), restore=restored.append) == {"name": "a"}
    assert tl2.run("b", stage("b")) == {"name": "b"}
    assert calls == ["a", "b", "b"] and restored == [{"name": "a"}]


def test_changed_config_or_resume_false_starts_afresh_and_drops_checkpoints(tmp_path):
    cfg = _cfg(tmp_path)
    tl = Timeline(str(tmp_path), cfg)
    for name in ("checkpoint-4", "checkpoint-12", "checkpoint-x"):
        (tmp_path / "checkpoints" / tl.fp / name).mkdir(parents=True)
        (tmp_path / "checkpoints" / tl.fp / name / "trainer_state.json").write_text("{}")
    tl.run("a", lambda: 1)
    assert Timeline(str(tmp_path), cfg).last_checkpoint().endswith("checkpoint-12")
    assert not Timeline(str(tmp_path), {**cfg, "learning_rate": 2.0}).done("a")
    fresh = Timeline(str(tmp_path), {**cfg, "resume": False})
    assert not fresh.done("a") and fresh.last_checkpoint() is None


def _stages(tmp_path, cfg, log, fail=None):
    tl = common.open_timeline(cfg)
    if tl.finished:
        return common.finish(tl, cfg)

    def step(name, value):
        def fn(*_):
            log.append(name)
            if name == fail:
                raise Boom(name)
            return value
        return fn

    return common.run_stages(tl, cfg, {"model": "m"}, fit=step("fit", {"global_step": 3}),
                             save=step("save", None), evaluate=step("eval", {"acc": 0.5}))


@pytest.mark.parametrize("fail", ["fit", "save"])
def test_run_stages_resume_after_a_crash(tmp_path, fail):
    cfg = _cfg(tmp_path)
    log = []
    with pytest.raises(Boom):
        _stages(tmp_path, cfg, log, fail=fail)
    first = list(log)
    log.clear()
    report = _stages(tmp_path, cfg, log)
    assert report["base"] == report["tuned"] == {"acc": 0.5}
    assert report["train"] == {"global_step": 3}
    if fail == "fit":  # base eval is not repeated; training (resumed) and the rest run
        assert first == ["eval", "fit"] and log == ["fit", "eval", "save"]
    else:  # fit only restores the weights; the tuned eval is not repeated
        assert first == ["eval", "fit", "eval", "save"] and log == ["fit", "save"]
    saved = json.loads((tmp_path / "final" / "eval.json").read_text())
    assert saved["tuned"] == {"acc": 0.5}
    log.clear()
    assert _stages(tmp_path, cfg, log) == report and log == []  # finished: nothing runs


def test_finished_run_pushes_once_per_repo(tmp_path, monkeypatch):
    pushed = []
    monkeypatch.setattr(common, "push_folder",
                        lambda out, repo, cfg: pushed.append(repo) or {"repo": repo})
    cfg = _cfg(tmp_path)
    _stages(tmp_path, cfg, [])
    _stages(tmp_path, {**cfg, "hf_model_name": "me/a"}, [])
    _stages(tmp_path, {**cfg, "hf_model_name": "me/a"}, [])
    _stages(tmp_path, {**cfg, "hf_model_name": "me/b", "push_to_hub": False}, [])
    assert pushed == ["me/a"]


def test_a_checkpoint_cut_short_mid_save_is_skipped(tmp_path):
    """Seen on a real kill -9: checkpoint-300 held only README.md."""
    tl = Timeline(str(tmp_path), _cfg(tmp_path))
    root = tmp_path / "checkpoints" / tl.fp
    (root / "checkpoint-200").mkdir(parents=True)
    (root / "checkpoint-200" / "trainer_state.json").write_text("{}")
    (root / "checkpoint-250").mkdir()
    (root / "checkpoint-250" / "state.pt").write_bytes(b"x")  # the image loop's marker
    (root / "checkpoint-300").mkdir()
    (root / "checkpoint-300" / "README.md").write_text("")
    assert tl.last_checkpoint().endswith("checkpoint-250")
    (root / "checkpoint-250" / "state.pt").unlink()
    assert tl.last_checkpoint().endswith("checkpoint-200")


@pytest.mark.parametrize("bad_state", ["{", "[]", '{"stages": []}'])
def test_corrupt_resume_metadata_never_discards_checkpoints(tmp_path, bad_state):
    cfg = _cfg(tmp_path)
    timeline = Timeline(str(tmp_path), cfg)
    checkpoint = tmp_path / "checkpoints" / timeline.fp / "checkpoint-5"
    checkpoint.mkdir(parents=True)
    marker = checkpoint / "trainer_state.json"
    marker.write_text("{}")
    (tmp_path / "timeline.json").write_text(bad_state)

    with pytest.raises(ValueError, match="timeline.json"):
        Timeline(str(tmp_path), cfg)

    assert marker.read_text() == "{}"
    assert (tmp_path / "timeline.json").read_text() == bad_state


@pytest.mark.parametrize("marker_name", ["trainer_state.json", "state.pt"])
def test_missing_resume_metadata_preserves_matching_checkpoints(tmp_path, monkeypatch, marker_name):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    cfg = _cfg(tmp_path)
    checkpoint = tmp_path / "checkpoints" / fingerprint(cfg) / "checkpoint-5"
    checkpoint.mkdir(parents=True)
    marker = checkpoint / marker_name
    marker.write_bytes(b"checkpoint")

    with pytest.raises(ValueError, match=r"Cannot resume from .*timeline\.json.*preserved"):
        common.open_timeline(cfg)

    assert marker.read_bytes() == b"checkpoint"
    assert not (tmp_path / "timeline.json").exists()
    fresh = common.open_timeline({**cfg, "resume": False})
    assert fresh.last_checkpoint() is None
    assert not checkpoint.exists()


def test_missing_timeline_with_empty_checkpoint_root_starts_fresh(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    cfg = _cfg(tmp_path)
    (tmp_path / "checkpoints" / fingerprint(cfg)).mkdir(parents=True)

    timeline = common.open_timeline(cfg)

    assert timeline.last_checkpoint() is None
    assert timeline.state == {"fingerprint": fingerprint(cfg), "stages": {}}
