"""Zero-friction OpenShip onboarding: ``ship init`` and ``ship check``."""

from __future__ import annotations

import importlib.util
import os
import re
import shlex
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Tuple

from praisonaiagents.tools.path_safety import resolve_inside
from praisonai_code.ship import is_ship_disabled
from praisonai_code.ship.flow import ShipRefused
from praisonai_code.ship.review import EFFORTS, normalize_effort

_MODEL_SAFE_RE = re.compile(r"^[A-Za-z0-9._:/@-]{1,128}$")
_PROVIDER_DEFAULTS: Tuple[Tuple[str, str], ...] = (
    ("OPENAI_API_KEY", "gpt-6-luna"),
    ("ANTHROPIC_API_KEY", "claude-sonnet-5-5"),
    ("GEMINI_API_KEY", "gemini/gemini-3.8-flash"),
    ("OPENROUTER_API_KEY", "openrouter/openai/gpt-6-luna"),
)
_WORKFLOW_MODEL_RE = re.compile(r"(vars\.OPENSHIP_MODEL \|\| ')[^']*(')")
_API_KEY_VARS: Tuple[str, ...] = tuple(k for k, _ in _PROVIDER_DEFAULTS)
_PROVIDER_MODEL_MAP: Dict[str, str] = dict(_PROVIDER_DEFAULTS)

OPENSHIP_WORKFLOW_YAML = """\
name: OpenShip (Review, Steward & Policy)

on:
  pull_request:
    types: [opened, synchronize, reopened, ready_for_review, labeled]
  pull_request_target:
    types: [opened, synchronize, reopened, ready_for_review]
  pull_request_review:
    types: [submitted, dismissed]
  pull_request_review_comment:
    types: [created]
  issue_comment:
    types: [created]
  workflow_run:
    workflows: ["CI", "Tests", "Smoke"]
    types: [completed]

permissions:
  actions: read
  checks: read
  contents: write
  issues: write
  pull-requests: write
  statuses: write

env:
  # Works with ANY LLM provider supported by PraisonAI:
  # OpenAI (gpt-6-luna), Anthropic (claude-sonnet-4-6), Gemini (gemini/gemini-2.5-flash),
  # OpenRouter (openrouter/...), or self-hosted/local Ollama (ollama/qwen3.5:9b).
  OPENSHIP_MODEL: ${{ vars.OPENSHIP_MODEL || 'gpt-6-luna' }}
  OPENSHIP_EFFORT: ${{ vars.OPENSHIP_EFFORT || 'high' }}

jobs:
  # Pillar 1: Inline AI Code Review (auto on PR open/push + on-demand via `@praisonai review`; reads REVIEW.md from default branch)
  review:
    concurrency:
      group: openship-review-${{ github.event.pull_request.number || github.event.issue.number || github.run_id }}
      cancel-in-progress: true
    if: >-
      !endsWith(github.actor, '[bot]') &&
      (
        (github.event_name == 'pull_request' && github.event.action != 'labeled' && github.event.pull_request.head.repo.full_name == github.repository && !contains(github.event.pull_request.labels.*.name, 'openship-stop') && (vars.OPENSHIP_SKIP_DRAFTS != 'true' || !github.event.pull_request.draft)) ||
        (github.event_name == 'issue_comment' && github.event.issue.pull_request != null && contains(github.event.comment.body, '@praisonai review') && (github.event.comment.author_association == 'OWNER' || github.event.comment.author_association == 'MEMBER' || github.event.comment.author_association == 'COLLABORATOR'))
      )
    runs-on: ubuntu-latest
    steps:
      - name: Resolve PR metadata
        id: pr
        env:
          GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}
          GH_REPO: ${{ github.repository }}
        run: |
          PR_NUM="${{ github.event.pull_request.number || github.event.issue.number }}"
          echo "number=$PR_NUM" >> "$GITHUB_OUTPUT"
          HEAD_REF="$(gh pr view "$PR_NUM" --json headRefName --jq .headRefName)"
          HEAD_SHA="$(gh pr view "$PR_NUM" --json headRefOid --jq .headRefOid)"
          IS_FORK="$(gh pr view "$PR_NUM" --json isCrossRepository --jq .isCrossRepository)"
          echo "head_ref=$HEAD_REF" >> "$GITHUB_OUTPUT"
          echo "head_sha=$HEAD_SHA" >> "$GITHUB_OUTPUT"
          echo "is_fork=$IS_FORK" >> "$GITHUB_OUTPUT"

      - uses: actions/checkout@v4
        if: steps.pr.outputs.is_fork == 'false'
        with:
          ref: ${{ steps.pr.outputs.head_ref }}
          fetch-depth: 0

      - uses: actions/setup-python@v5
        if: steps.pr.outputs.is_fork == 'false'
        with:
          python-version: "3.12"

      - name: Install PraisonAI Code (OpenShip)
        if: steps.pr.outputs.is_fork == 'false'
        run: pip install --quiet praisonai-code

      - name: Run OpenShip inline self-review
        if: steps.pr.outputs.is_fork == 'false'
        env:
          GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}
          GH_REPO: ${{ github.repository }}
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
          ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
          GEMINI_API_KEY: ${{ secrets.GEMINI_API_KEY }}
          OPENROUTER_API_KEY: ${{ secrets.OPENROUTER_API_KEY }}
        run: |
          praisonai-code ship "${{ steps.pr.outputs.number }}" --effort "${{ env.OPENSHIP_EFFORT }}" --model "${{ env.OPENSHIP_MODEL }}" --post-review
          gh api "repos/${{ github.repository }}/statuses/${{ steps.pr.outputs.head_sha }}" -f state="success" -f context="openship/review" -f description="OpenShip self-review complete"

  # Pillar 2: PR Steward (fixes failing CI, merge conflicts, review threads & @praisonai directives; 3-try circuit breaker; never merges)
  steward:
    concurrency:
      group: openship-steward-${{ github.event.pull_request.number || github.event.issue.number || github.event.workflow_run.pull_requests[0].number || github.run_id }}
      cancel-in-progress: false
    if: >-
      !endsWith(github.actor, '[bot]') &&
      (
        (github.event_name == 'workflow_run' && github.event.workflow_run.conclusion == 'failure' && github.event.workflow_run.pull_requests[0].number != null) ||
        (github.event_name == 'pull_request_target' && github.event.pull_request.head.repo.full_name == github.repository && !contains(github.event.pull_request.labels.*.name, 'openship-stop') && (vars.OPENSHIP_SKIP_DRAFTS != 'true' || !github.event.pull_request.draft)) ||
        (github.event_name == 'pull_request_review_comment' && github.event.pull_request.head.repo.full_name == github.repository && !contains(github.event.pull_request.labels.*.name, 'openship-stop') && (github.event.comment.author_association == 'OWNER' || github.event.comment.author_association == 'MEMBER' || github.event.comment.author_association == 'COLLABORATOR')) ||
        (github.event_name == 'issue_comment' && github.event.issue.pull_request != null && contains(github.event.comment.body, '@praisonai') && !contains(github.event.comment.body, '@praisonai stop') && !contains(github.event.comment.body, '@praisonai review') && (github.event.comment.author_association == 'OWNER' || github.event.comment.author_association == 'MEMBER' || github.event.comment.author_association == 'COLLABORATOR'))
      )
    runs-on: ubuntu-latest
    steps:
      - name: Resolve PR number & head ref
        id: pr
        env:
          GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}
          GH_REPO: ${{ github.repository }}
          OPENSHIP_SKIP_DRAFTS: ${{ vars.OPENSHIP_SKIP_DRAFTS || 'false' }}
        run: |
          PR_NUM="${{ github.event.pull_request.number || github.event.issue.number || github.event.workflow_run.pull_requests[0].number }}"
          echo "number=$PR_NUM" >> "$GITHUB_OUTPUT"
          HEAD_REF="$(gh pr view "$PR_NUM" --json headRefName --jq .headRefName)"
          IS_FORK="$(gh pr view "$PR_NUM" --json isCrossRepository --jq .isCrossRepository)"
          IS_DRAFT="$(gh pr view "$PR_NUM" --json isDraft --jq .isDraft)"
          MERGEABLE="UNKNOWN"
          if [ "${{ github.event_name }}" = "pull_request_target" ]; then
            for _ in 1 2 3; do
              MERGEABLE="$(gh pr view "$PR_NUM" --json mergeable --jq .mergeable)"
              [ "$MERGEABLE" != "UNKNOWN" ] && break
              sleep 2
            done
          fi
          SHOULD_RUN="false"
          if [ "$IS_FORK" = "false" ]; then
            if [ "${{ github.event_name }}" != "pull_request_target" ] || [ "${{ github.event.action }}" = "ready_for_review" ] || [ "$MERGEABLE" = "CONFLICTING" ]; then
              if [ "$OPENSHIP_SKIP_DRAFTS" != "true" ] || [ "$IS_DRAFT" != "true" ] || [ "${{ github.event_name }}" = "issue_comment" ]; then
                SHOULD_RUN="true"
              fi
            fi
          fi
          echo "head_ref=$HEAD_REF" >> "$GITHUB_OUTPUT"
          echo "is_fork=$IS_FORK" >> "$GITHUB_OUTPUT"
          echo "should_run=$SHOULD_RUN" >> "$GITHUB_OUTPUT"

      - uses: actions/checkout@v4
        if: steps.pr.outputs.is_fork == 'false' && steps.pr.outputs.should_run == 'true'
        with:
          ref: ${{ steps.pr.outputs.head_ref }}
          token: ${{ secrets.OPENSHIP_GH_TOKEN || secrets.GITHUB_TOKEN }}
          fetch-depth: 0

      - uses: actions/setup-python@v5
        if: steps.pr.outputs.is_fork == 'false' && steps.pr.outputs.should_run == 'true'
        with:
          python-version: "3.12"

      - name: Install PraisonAI Code (OpenShip)
        if: steps.pr.outputs.is_fork == 'false' && steps.pr.outputs.should_run == 'true'
        run: pip install --quiet praisonai-code

      - name: Run one PR Steward cycle (stateless 3-attempt circuit breaker)
        if: steps.pr.outputs.is_fork == 'false' && steps.pr.outputs.should_run == 'true'
        env:
          GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}
          GH_REPO: ${{ github.repository }}
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
          ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
          GEMINI_API_KEY: ${{ secrets.GEMINI_API_KEY }}
          OPENROUTER_API_KEY: ${{ secrets.OPENROUTER_API_KEY }}
        run: |
          git config user.name "openship[bot]"
          git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
          praisonai-code steward "${{ steps.pr.outputs.number }}" --once --model "${{ env.OPENSHIP_MODEL }}"

  # Pillar 3: Declarative PR Approvals Policy Check (.praisonai/approvals.yml on default branch; observe or enforce)
  approvals:
    concurrency:
      group: openship-approvals-${{ github.event.pull_request.number || github.event.workflow_run.pull_requests[0].number || github.run_id }}
      cancel-in-progress: true
    if: >-
      (
        (github.event_name == 'pull_request' || github.event_name == 'pull_request_review') &&
        github.event.pull_request.head.repo.full_name == github.repository
      ) ||
      (
        github.event_name == 'workflow_run' &&
        github.event.workflow_run.pull_requests[0].number != null
      )
    runs-on: ubuntu-latest
    steps:
      - name: Resolve PR metadata
        id: pr
        env:
          GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}
          GH_REPO: ${{ github.repository }}
        run: |
          PR_NUM="${{ github.event.pull_request.number || github.event.workflow_run.pull_requests[0].number }}"
          echo "number=$PR_NUM" >> "$GITHUB_OUTPUT"
          BASE_REF="$(gh pr view "$PR_NUM" --json baseRefName --jq .baseRefName)"
          HEAD_SHA="$(gh pr view "$PR_NUM" --json headRefOid --jq .headRefOid)"
          IS_FORK="$(gh pr view "$PR_NUM" --json isCrossRepository --jq .isCrossRepository)"
          echo "base_ref=$BASE_REF" >> "$GITHUB_OUTPUT"
          echo "head_sha=$HEAD_SHA" >> "$GITHUB_OUTPUT"
          echo "is_fork=$IS_FORK" >> "$GITHUB_OUTPUT"
      - uses: actions/checkout@v4
        if: steps.pr.outputs.is_fork == 'false'
        with:
          fetch-depth: 0
      - uses: actions/setup-python@v5
        if: steps.pr.outputs.is_fork == 'false'
        with:
          python-version: "3.12"
      - name: Install PraisonAI Code (OpenShip)
        if: steps.pr.outputs.is_fork == 'false'
        run: pip install --quiet praisonai-code
      - name: Evaluate .praisonai/approvals.yml
        if: steps.pr.outputs.is_fork == 'false'
        env:
          GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}
          GH_REPO: ${{ github.repository }}
        run: |
          if git show "origin/${{ steps.pr.outputs.base_ref }}:.praisonai/approvals.yml" >/dev/null 2>&1; then
            set +e
            praisonai-code approvals "${{ steps.pr.outputs.number }}" --comment
            RC=$?
            set -e
            STATE="success"
            DESC="OpenShip approval policy satisfied"
            if [ "$RC" -ne 0 ]; then
              STATE="failure"
              DESC="OpenShip approval policy checks/approvals pending"
            fi
            gh api "repos/${{ github.repository }}/statuses/${{ steps.pr.outputs.head_sha }}" -f state="$STATE" -f context="openship/approvals" -f description="$DESC"
            exit "$RC"
          else
            echo "No .praisonai/approvals.yml on base branch; skipping policy check."
          fi
"""

APPROVALS_POLICY_YAML = """\
# Copy this file to .praisonai/approvals.yml on your default branch.
# OpenShip loads approval policy from the default branch so a PR cannot
# weaken its own rules.

mode: observe  # Switch to "enforce" once your team has verified rule matches

protected_paths:
  - ".praisonai/approvals.yml"
  - ".github/workflows/**"

rules:
  - name: core-source
    paths:
      - "src/**"
    seats: 1
    checks:
      - "unit-tests"

  - name: security-sensitive
    paths:
      - "security/**"
      - "**/auth/**"
    seats: 2
    reviewers:
      - "alice"
      - "bob"
    checks:
      - "unit-tests"
      - "security-scan"
"""

REVIEW_MD_TEMPLATE = """\
# Code Review Guidelines (OpenShip)

OpenShip reads this file from the default branch (`origin/<base>`) on every PR review.

## Always flag (important)
- Bugs, logic regressions, unhandled edge cases, and data-loss risks.
- Hard-coded secrets, path traversal, SSRF, SQL/command injection, or auth bypasses.
- Breaking public API changes without a backward-compatibility path.

## Skip
- Pure formatting or style preferences already enforced by linters.
"""


@dataclass
class ReadinessReport:
    git_installed: bool = True
    repo_root: Optional[Path] = None
    branch: str = ""
    disabled_reason: Optional[str] = None
    gh_installed: bool = False
    gh_authed: bool = False
    llm_env_vars: List[str] = field(default_factory=list)
    ollama_installed: bool = False
    ui_installed: bool = False
    has_workflow: bool = False
    has_policy: bool = False
    has_review_md: bool = False
    workflow_model_retiring: bool = False

    @property
    def has_llm(self) -> bool:
        return bool(self.llm_env_vars) or self.ollama_installed


@dataclass
class InitResult:
    repo_root: Path
    created: List[str] = field(default_factory=list)
    would_create: List[str] = field(default_factory=list)
    kept: List[str] = field(default_factory=list)
    model: str = "gpt-6-luna"
    readiness: ReadinessReport = field(default_factory=ReadinessReport)
    github_secrets: List[str] = field(default_factory=list)
    github_vars: Dict[str, str] = field(default_factory=dict)
    github_notes: List[str] = field(default_factory=list)


def default_model_for_env(env: Mapping[str, str]) -> str:
    """Choose a default LLM model matching the first configured provider API key."""
    for var, model in _PROVIDER_DEFAULTS:
        if (env.get(var) or "").strip():
            return model
    return "gpt-6-luna"


def _secret_var_for_model(model: str, env: Mapping[str, str]) -> Tuple[Optional[str], Optional[str]]:
    """Return ``(present_var, expected_var)`` for ``model`` without syncing a mismatched provider key."""
    low = (model or "").strip().lower()
    if low.startswith("ollama/"):
        return None, None
    preferred: Optional[str] = None
    if low.startswith("openrouter/"):
        preferred = "OPENROUTER_API_KEY"
    elif low.startswith("gemini/") or "gemini" in low:
        preferred = "GEMINI_API_KEY"
    elif low.startswith("anthropic/") or "claude" in low:
        preferred = "ANTHROPIC_API_KEY"
    elif low.startswith("openai/") or low.startswith(("gpt-", "o1", "o3", "o4")):
        preferred = "OPENAI_API_KEY"
    if preferred is not None:
        return (preferred if (env.get(preferred) or "").strip() else None), preferred
    for var in _API_KEY_VARS:
        if (env.get(var) or "").strip():
            return var, var
    return None, None


def render_workflow_yaml(model: Optional[str] = None, effort: str = "high") -> str:
    """Return ``openship.yml`` with optional validated default model and effort."""
    effort = normalize_effort(effort)
    text = OPENSHIP_WORKFLOW_YAML
    if model:
        cleaned = model.strip()
        if not _MODEL_SAFE_RE.match(cleaned):
            raise ValueError(f"invalid model name {model!r}")
        text = _WORKFLOW_MODEL_RE.sub(lambda m: f"{m[1]}{cleaned}{m[2]}", text, count=1)
    if effort != "high":
        text = text.replace("vars.OPENSHIP_EFFORT || 'high'", f"vars.OPENSHIP_EFFORT || '{effort}'", 1)
    return text


def _detect_repo_root(cwd: Path, run: Callable) -> Tuple[bool, Optional[Path], str]:
    try:
        proc = run(["git", "rev-parse", "--show-toplevel"], cwd=str(cwd), capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return False, None, ""
    if proc.returncode != 0 or not (proc.stdout or "").strip():
        return True, None, ""
    root = Path(proc.stdout.strip()).resolve()
    br = run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(root), capture_output=True, text=True, check=False)
    branch = (br.stdout or "").strip() if br.returncode == 0 else ""
    return True, root, branch


def check_readiness(
    cwd: Optional[Path] = None,
    *,
    run: Callable = subprocess.run,
    env: Optional[Mapping[str, str]] = None,
    which: Callable[[str], Optional[str]] = shutil.which,
    find_spec: Callable[[str], object] = importlib.util.find_spec,
) -> ReadinessReport:
    """Inspect local readiness across Terminal/CI, Visual Web UI, and GitHub Actions."""
    base = Path(cwd).expanduser().resolve() if cwd else Path.cwd().resolve()
    active_env = os.environ if env is None else env
    git_installed, repo_root, branch = _detect_repo_root(base, run)

    gh_installed = bool(which("gh"))
    gh_authed = False
    if gh_installed:
        try:
            auth = run(["gh", "auth", "status"], cwd=str(repo_root or base), capture_output=True, text=True, check=False)
            gh_authed = auth.returncode == 0
        except FileNotFoundError:
            gh_installed = False

    llm_vars = [k for k in _API_KEY_VARS if (active_env.get(k) or "").strip()]
    ollama_installed = bool(which("ollama"))
    ui_installed = find_spec("praisonaiui") is not None

    workflow = repo_root / ".github" / "workflows" / "openship.yml" if repo_root else None
    has_workflow = bool(workflow and workflow.is_file())
    # Earlier versions wrote this default; OpenAI retires the model on Jan 14, 2027.
    try:
        workflow_model_retiring = has_workflow and (
            "vars.OPENSHIP_MODEL || 'gpt-4o-mini'" in workflow.read_text(encoding="utf-8", errors="replace")
        )
    except OSError:  # an unreadable file must not hide the rest of the report
        workflow_model_retiring = False
    has_policy = bool(repo_root and (repo_root / ".praisonai" / "approvals.yml").is_file())
    has_review_md = bool(
        repo_root and ((repo_root / "REVIEW.md").is_file() or (repo_root / ".praisonai" / "REVIEW.md").is_file())
    )

    return ReadinessReport(
        git_installed=git_installed,
        repo_root=repo_root,
        branch=branch,
        disabled_reason=is_ship_disabled(),
        gh_installed=gh_installed,
        gh_authed=gh_authed,
        llm_env_vars=llm_vars,
        ollama_installed=ollama_installed,
        ui_installed=ui_installed,
        has_workflow=has_workflow,
        has_policy=has_policy,
        has_review_md=has_review_md,
        workflow_model_retiring=workflow_model_retiring,
    )


def format_readiness(report: ReadinessReport) -> str:
    """Format a compact, actionable checklist for Terminal/CI, Web UI, and GitHub."""
    mark = lambda ok: "[OK]" if ok else "[--]"
    lines = ["OpenShip readiness check:"]
    if report.disabled_reason:
        lines.append(f"  [!!] Kill switch active: {report.disabled_reason}")

    if not report.git_installed:
        repo_desc = "missing `git` CLI (install git first)"
    elif report.repo_root:
        repo_desc = f"{report.repo_root} (branch: {report.branch or 'detached'})"
    else:
        repo_desc = "not in a git repo"
    gh_desc = "authenticated" if report.gh_authed else ("installed, run `gh auth login`" if report.gh_installed else "missing `gh` CLI")
    llm_parts = list(report.llm_env_vars) + (["ollama"] if report.ollama_installed else [])
    llm_desc = ", ".join(llm_parts) if llm_parts else "none set (export OPENAI_API_KEY or install Ollama)"
    ui_desc = "ready (`praisonai-code ship ui`)" if report.ui_installed else 'install with `pip install "praisonai-code[ui]"`'
    wf_desc = ".github/workflows/openship.yml" if report.has_workflow else "missing (run `praisonai-code ship init`)"
    pol_desc = ".praisonai/approvals.yml" if report.has_policy else "optional (run `praisonai-code ship init`)"
    rev_desc = "REVIEW.md" if report.has_review_md else "optional (run `praisonai-code ship init`)"

    lines.extend([
        f"  {mark(bool(report.repo_root))} Git repo:       {repo_desc}",
        f"  {mark(report.gh_authed)} GitHub CLI:     {gh_desc}",
        f"  {mark(report.has_llm)} LLM provider:   {llm_desc}",
        f"  {mark(report.ui_installed)} Visual Web UI:  {ui_desc}",
        f"  {mark(report.has_workflow)} GitHub Actions: {wf_desc}",
        f"  {mark(report.has_policy)} Policy file:    {pol_desc}",
        f"  {mark(report.has_review_md)} Review guide:   {rev_desc}",
    ])

    next_steps: List[str] = []
    if not report.git_installed:
        next_steps.append("Install git (https://git-scm.com/downloads)")
    if not report.gh_authed:
        next_steps.append("gh auth login")
    if not report.has_llm:
        next_steps.append("export OPENAI_API_KEY=...  # or: ollama pull qwen3.5")
    if not report.has_workflow:
        next_steps.append("praisonai-code ship init   # add GitHub Actions + approvals.yml + REVIEW.md")
    else:
        secret_var = report.llm_env_vars[0] if report.llm_env_vars else "OPENAI_API_KEY"
        next_steps.append(f'printf "%s" "${secret_var}" | gh secret set {secret_var}   # once per GitHub repo')
        if secret_var != "OPENAI_API_KEY" or report.workflow_model_retiring:
            matched_model = _PROVIDER_MODEL_MAP[secret_var]
            step = f"gh variable set OPENSHIP_MODEL --body {shlex.quote(matched_model)}"
            if report.workflow_model_retiring:
                step += "   # gpt-4o-mini stops on Jan 14, 2027; skip if this repository or organization variable names another model"
            next_steps.append(step)
    if not report.ui_installed:
        next_steps.append('pip install "praisonai-code[ui]" && praisonai-code ship ui')
    else:
        next_steps.append("praisonai-code ship ui     # open visual dashboard at http://127.0.0.1:8765")

    lines.append("\nNext steps:")
    for step in next_steps:
        lines.append(f"  {step}")
    return "\n".join(lines)


def _sync_github_repo(
    repo_root: Path,
    *,
    model: str,
    effort: str,
    dry_run: bool,
    run: Callable,
    env: Mapping[str, str],
    which: Callable[[str], Optional[str]],
    result: InitResult,
) -> None:
    """Sync detected LLM API key secret (via stdin, never argv) and model/effort vars to GitHub."""
    secret_var, expected_var = _secret_var_for_model(model, env)
    vars_to_set: Dict[str, str] = {"OPENSHIP_MODEL": model, "OPENSHIP_EFFORT": effort}
    if dry_run:
        if secret_var:
            result.github_secrets.append(secret_var)
        elif expected_var:
            result.github_notes.append(f"{expected_var} not set locally for model {model}; skipped secret sync")
        elif not model.lower().startswith("ollama/"):
            result.github_notes.append("no local LLM API key found in environment (set one before syncing)")
        result.github_vars.update(vars_to_set)
        return
    if not which("gh"):
        raise ShipRefused("`gh` CLI is required for `--github` — install GitHub CLI and run `gh auth login`")
    auth = run(["gh", "auth", "status"], cwd=str(repo_root), capture_output=True, text=True, check=False)
    if auth.returncode != 0:
        raise ShipRefused("`gh` CLI is not authenticated — run `gh auth login` first")
    if secret_var:
        secret_val = (env.get(secret_var) or "").strip()
        proc = run(
            ["gh", "secret", "set", secret_var],
            cwd=str(repo_root),
            input=secret_val,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip() or f"exit {proc.returncode}"
            raise ShipRefused(f"failed to set GitHub secret {secret_var}: {detail}")
        result.github_secrets.append(secret_var)
    elif expected_var:
        result.github_notes.append(f"{expected_var} not set locally for model {model}; skipped `gh secret set`")
    elif not model.lower().startswith("ollama/"):
        result.github_notes.append("no local LLM API key env var detected; skipped `gh secret set`")
    for k, v in vars_to_set.items():
        proc = run(
            ["gh", "variable", "set", k, "--body", v],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip() or f"exit {proc.returncode}"
            raise ShipRefused(f"failed to set GitHub variable {k}: {detail}")
        result.github_vars[k] = v


def init_repo(
    cwd: Optional[Path] = None,
    *,
    dry_run: bool = False,
    github: bool = False,
    model: Optional[str] = None,
    effort: str = "high",
    run: Callable = subprocess.run,
    env: Optional[Mapping[str, str]] = None,
    which: Callable[[str], Optional[str]] = shutil.which,
    find_spec: Callable[[str], object] = importlib.util.find_spec,
) -> InitResult:
    """Scaffold GitHub Actions workflow, declarative policy, and REVIEW.md (idempotent)."""
    base = Path(cwd).expanduser().resolve() if cwd else Path.cwd().resolve()
    active_env = os.environ if env is None else env
    git_installed, repo_root, _ = _detect_repo_root(base, run)
    if not git_installed:
        raise ShipRefused("`git` is not installed or not on PATH — install git first")
    if repo_root is None:
        raise ShipRefused("not inside a git repository — run `git init` first")

    resolved_effort = normalize_effort(effort)
    resolved_model = model if model else default_model_for_env(active_env)
    workflow_content = render_workflow_yaml(model=resolved_model, effort=resolved_effort)
    targets: List[Tuple[str, str]] = [
        (".github/workflows/openship.yml", workflow_content),
        (".praisonai/approvals.yml", APPROVALS_POLICY_YAML),
    ]
    if not (repo_root / ".praisonai" / "REVIEW.md").is_file():
        targets.append(("REVIEW.md", REVIEW_MD_TEMPLATE))

    result = InitResult(repo_root=repo_root, model=resolved_model)
    for rel, content in targets:
        dest = Path(resolve_inside(repo_root, rel))
        if dest.exists():
            result.kept.append(rel)
            continue
        if dry_run:
            result.would_create.append(rel)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
        result.created.append(rel)

    if github:
        _sync_github_repo(
            repo_root,
            model=resolved_model,
            effort=resolved_effort,
            dry_run=dry_run,
            run=run,
            env=active_env,
            which=which,
            result=result,
        )

    result.readiness = check_readiness(
        repo_root, run=run, env=active_env, which=which, find_spec=find_spec
    )
    return result


def format_init_result(result: InitResult, *, dry_run: bool = False) -> str:
    """Render concise human output for ``ship init``."""
    lines = [f"OpenShip init ({result.repo_root}, default model: {result.model}):"]
    for rel in result.created:
        lines.append(f"  + created {rel}")
    for rel in result.would_create:
        lines.append(f"  ~ would create {rel}")
    for rel in result.kept:
        lines.append(f"  = kept existing {rel}")
    if not (result.created or result.would_create):
        lines.append("  All OpenShip files already exist (nothing overwritten).")
    verb = "would set" if dry_run else "synced"
    for name in result.github_secrets:
        lines.append(f"  + GitHub secret ({verb}): {name}")
    for k, v in result.github_vars.items():
        lines.append(f"  + GitHub variable ({verb}): {k}={v}")
    for note in result.github_notes:
        lines.append(f"  ! GitHub sync: {note}")
    lines.append("")
    readiness_text = format_readiness(result.readiness)
    if result.github_secrets and not dry_run:
        readiness_text = "\n".join(
            ln for ln in readiness_text.splitlines()
            if "gh secret set " not in ln and "gh variable set OPENSHIP_MODEL" not in ln
        )
    lines.append(readiness_text)
    if not dry_run and result.created:
        quoted_root = shlex.quote(str(result.repo_root))
        joined = " ".join(shlex.quote(p) for p in result.created)
        lines.append(
            f"  git -C {quoted_root} add {joined} && "
            f"git -C {quoted_root} commit -m 'chore: enable OpenShip' && "
            f"git -C {quoted_root} push"
        )
    return "\n".join(lines)
