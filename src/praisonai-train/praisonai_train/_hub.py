"""Options every Hugging Face push shares, in one place.

Three copies of "push this model to the Hub" existed — `train/llm/trainer.py`,
`train_vision.py` and `upload_vision.py` — and they had drifted:

* **None of them passed `private`.** Every model this tool uploaded became a
  PUBLIC repository, including one fine-tuned on private data. Unsloth accepts
  the flag (`save.py:2654`, `create_huggingface_repo(private=...)`); nothing here
  forwarded it.
* **Only the LLM copy translated a rejected token.** The vision copies had no
  error handling at all, so a 401 surfaced as a raw `HfHubHTTPError` traceback.
* **Only the LLM copy guarded its `rmtree`.** `upload_vision.py` deleted
  `config["hf_model_name"]` if a directory of that name existed, with no check
  that the value is a local path rather than a Hub repo id.

Default is private. Publishing is one click in the Hub UI; unpublishing
something already crawled is not.
"""

import contextlib
import os
import shutil


# Only these turn privacy OFF. Everything else -- including a near miss like
# "private", "y", "enabled", or a bare 5 -- stays private.
#
# The generic coercion failed OPEN: anything outside {true,1,yes,on} read as
# False and published the repo. For a flag whose entire purpose is "do not
# publish this", an unparseable value has to mean the safe thing, and it has to
# say so rather than deciding quietly.
_PUBLISH = {"false", "no", "0", "off", "n"}
_KEEP_PRIVATE = {"true", "yes", "1", "on", "y"}


def _is_private(value):
    if value is None:
        return True
    text = str(value).strip().lower()
    if text in _PUBLISH:
        return False
    if text in _KEEP_PRIVATE:
        return True
    print(f"WARNING: hf_private={value!r} is not a yes/no value; keeping the "
          "repository PRIVATE. Use hf_private: false to publish.")
    return True


def hub_push_kwargs(config, flag=None):
    """Keyword arguments common to `push_to_hub_merged` / `push_to_hub_gguf`.

    `flag` is accepted for callers that pass it and is not used: hf_private is the
    only yes/no value here, and `_is_private` reads it.
    """
    kwargs = {"token": os.getenv("HF_TOKEN")}
    # Deliberately NOT the generic coercion: see _is_private.
    kwargs["private"] = _is_private(config.get("hf_private"))
    kwargs.update(commit_kwargs(config))
    if config.get("tags") is not None:
        kwargs["tags"] = config["tags"]
    return kwargs


def clean_local_repo_dir(name):
    """Remove a stale LOCAL output directory before an export.

    Only when `name` is a plain directory name — never a namespaced Hub repo id
    like `user/model`, which must not be read as a path to delete.
    """
    if name and "/" not in str(name).strip("/") and os.path.isdir(name):
        shutil.rmtree(name)


def raise_hf_push_error(exc, repo):
    """Translate a Hub HTTP error into something a user can act on."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status == 401:
        raise RuntimeError(
            f"Hugging Face rejected the credentials for '{repo}' (401). Run "
            "`hf auth login`, or set HF_TOKEN to a token with write access."
        ) from exc
    if status == 403:
        raise RuntimeError(
            f"Hugging Face refused write access to '{repo}' (403). The repo must be "
            "under your own username or an org you can write to, and the token needs "
            "the write scope."
        ) from exc
    raise RuntimeError(f"Hugging Face upload to '{repo}' failed: {exc}") from exc


@contextlib.contextmanager
def hf_push_errors(repo):
    """Wrap a Hub push so a rejected token becomes actionable advice.

    The LLM trainer already translates 401/403; this lets the two vision paths
    share the same behaviour instead of surfacing a raw `HfHubHTTPError`.
    """
    from huggingface_hub.utils import HfHubHTTPError
    try:
        yield
    except HfHubHTTPError as exc:
        raise_hf_push_error(exc, repo)


def commit_kwargs(config):
    """``commit_message`` for an upload; empty when unset, so the Hub writes its own."""
    message = config.get("commit_message")
    text = "" if message is None else str(message).strip()
    if not text:
        return {}
    from praisonai_train import _privacy
    if not _privacy.allowed(config):
        text = _privacy.scrub(text)
    return {"commit_message": text}


def push_card(folder, repo, config=None):
    """Upload ``folder/README.md`` (the run's model card) to ``repo``.

    unsloth's merged / GGUF pushes upload a README of their own; this puts
    the run's card over it. ``tags`` of ``config`` are added, because the card
    may be from a training run that did not have them. False when there is no
    card to send."""
    config = config or {}
    path = os.path.join(str(folder or ""), "README.md")
    if not repo or not os.path.isfile(path):
        if repo and config.get("tags"):
            print(f"WARNING: tags were not sent: there is no model card at {path}.")
        return False
    from praisonai_train import _privacy
    from praisonai_train.train.model_card import add_tags
    with open(path, encoding="utf-8") as fh:
        card = _privacy.scrub(add_tags(fh.read(), config)).encode()
    from huggingface_hub import HfApi
    with hf_push_errors(repo):
        HfApi(token=os.getenv("HF_TOKEN")).upload_file(
            path_or_fileobj=card, path_in_repo="README.md", repo_id=repo, **commit_kwargs(config))
    return True


def push_merged(model, saver, repo, config, **save_kw):
    """unsloth's merged weights, saved to a temp folder beside the run, checked
    and scrubbed (see _privacy), then uploaded by us instead of push_to_hub_merged."""
    import tempfile
    from pathlib import Path
    from praisonai_train.train._st_common import push_folder
    base = config.get("output_dir") or "."
    os.makedirs(base, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=os.path.abspath(base)) as tmp, hf_push_errors(repo):
        # Keep both Unsloth's merge and its optional quantized sibling inside staging.
        target = Path(tmp) / "model"
        target.mkdir()
        model.save_pretrained_merged(str(target), saver, **save_kw)
        siblings = sorted(path for path in target.parent.glob("model-*") if path.is_dir())
        if len(siblings) > 1:
            names = ", ".join(path.name for path in siblings)
            raise RuntimeError(f"Unsloth produced multiple merged export candidates: {names}")
        folder = siblings[0] if siblings else target
        push_folder(str(folder), repo, {**config, "hf_private": _is_private(config.get("hf_private"))})


def upload_ggufs(paths, repo, config):
    """Upload GGUF files (metadata checked) and a Modelfile (scrubbed) to ``repo``."""
    from praisonai_train import _privacy
    for path in [p for p in paths if p.endswith(".gguf")]:
        _privacy.check_gguf(path, config)
    from huggingface_hub import HfApi  # Hub errors reach the caller as HfHubHTTPError
    api = HfApi(token=config.get("hf_token") or os.getenv("HF_TOKEN"))
    api.create_repo(repo, private=_is_private(config.get("hf_private")), exist_ok=True)
    commit_message = commit_kwargs(config).get("commit_message") or "Upload GGUF"
    for path in paths:
        body = path
        if not path.endswith(".gguf"):
            with open(path, encoding="utf-8") as fh:
                body = _privacy.scrub(fh.read()).encode()
        api.upload_file(path_or_fileobj=body, path_in_repo=os.path.basename(path), repo_id=repo,
                        commit_message=commit_message)


def push_gguf(model, saver, repo, config, **save_kw):
    """unsloth's GGUF export staged under output_dir, pushed by upload_ggufs (not push_to_hub_gguf)."""
    import tempfile
    base = config.get("output_dir") or "."
    os.makedirs(base, exist_ok=True)
    tmp = tempfile.mkdtemp(dir=base)
    try:
        from praisonai_train._uv_env import gguf_export_environment
        with gguf_export_environment():
            model.save_pretrained_gguf(tmp, saver, **save_kw)
        found = [os.path.join(d, f) for d in (tmp, f"{tmp}_gguf") if os.path.isdir(d) for f in sorted(
            os.listdir(d)) if (f.endswith(".gguf") and "intermediate" not in f) or f == "Modelfile"]
        if not any(p.endswith(".gguf") for p in found):
            raise RuntimeError("GGUF export finished but no .gguf was found to push.")
        with hf_push_errors(repo):
            upload_ggufs(found, repo, config)
    finally:
        for d in (tmp, f"{tmp}_gguf"):
            shutil.rmtree(d, ignore_errors=True)
