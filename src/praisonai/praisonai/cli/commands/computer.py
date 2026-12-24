"""CLI commands for ``praisonai computer`` (doctor, permissions, start, replay, bench).

Lazy-imports ``typer`` cleanly and keeps ``doctor`` and ``bench --offline`` strictly zero-egress.
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import platform
import sys
import time
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)


def __getattr__(name: str) -> Any:
    """Keep names that used to be imported here available, without loading the engine at start-up."""
    if name == "ExecutionMode":
        from praisonai.computer.engine.latency import ExecutionMode

        return ExecutionMode
    if name == "detect_hardware_profile":
        from praisonai.computer.engine.local_profiles import detect_hardware_profile

        return detect_hardware_profile
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_ENV_KEY_NAMES: Sequence[str] = (
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "ANTHROPIC_API_KEY",
)


def _probe_macos_tcc_preflight() -> Dict[str, Optional[bool]]:
    """Non-prompting, zero-egress macOS TCC preflight checks via ``ctypes``."""
    screen_ok: Optional[bool] = None
    ax_ok: Optional[bool] = None

    try:
        cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        cg.CGPreflightScreenCaptureAccess.restype = ctypes.c_bool
        cg.CGPreflightScreenCaptureAccess.argtypes = []
        screen_ok = bool(cg.CGPreflightScreenCaptureAccess())
    except Exception as exc:
        logger.debug("CGPreflightScreenCaptureAccess probe unavailable: %s", exc)

    try:
        app_svc = ctypes.CDLL(
            "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
        )
        app_svc.AXIsProcessTrusted.restype = ctypes.c_bool
        app_svc.AXIsProcessTrusted.argtypes = []
        ax_ok = bool(app_svc.AXIsProcessTrusted())
    except Exception as exc:
        logger.debug("AXIsProcessTrusted probe unavailable: %s", exc)

    return {"screen_recording": screen_ok, "accessibility": ax_ok}


def _collect_env_key_presence() -> Dict[str, bool]:
    """Check presence of known cloud API key env vars (booleans only, never values)."""
    return {
        name: bool(os.environ.get(name, "").strip())
        for name in _ENV_KEY_NAMES
    }


def collect_doctor_report(*, ram_gb: Optional[float] = None) -> Dict[str, Any]:
    """Build a strictly zero-egress diagnostic report for ``computer doctor``."""
    from praisonai.computer.engine.local_profiles import detect_hardware_profile

    profile = detect_hardware_profile(ram_gb=ram_gb, probe_local_engines=False)
    sys_name = platform.system()
    socket_path = os.environ.get("PRAISONAI_COMPUTER_SOCKET", "").strip()
    bridge_available = bool(socket_path and os.path.exists(socket_path))
    env_keys = _collect_env_key_presence()

    # Zero-egress, non-prompting OS permission summary
    permissions: Dict[str, Any] = {
        "platform": sys_name,
        "screen_recording": "unknown",
        "accessibility": "unknown",
        "app_scope_enforced": True,
    }
    checks: List[Dict[str, Any]] = []

    if sys_name == "Darwin":
        tcc = _probe_macos_tcc_preflight()
        sr = tcc["screen_recording"]
        ax = tcc["accessibility"]
        permissions["screen_recording"] = (
            "granted" if sr is True else ("denied" if sr is False else "unknown")
        )
        permissions["accessibility"] = (
            "granted" if ax is True else ("denied" if ax is False else "unknown")
        )
        permissions["settings_hint"] = (
            "System Settings -> Privacy & Security -> Screen Recording & Accessibility"
        )
        checks.append(
            {
                "name": "macos_screen_recording",
                "ok": sr is True,
                "detail": f"CGPreflightScreenCaptureAccess={sr}",
                "fix": (
                    ""
                    if sr is True
                    else "Grant Screen Recording in System Settings -> Privacy & Security -> Screen Recording"
                ),
            }
        )
        checks.append(
            {
                "name": "macos_accessibility",
                "ok": ax is True,
                "detail": f"AXIsProcessTrusted={ax}",
                "fix": (
                    ""
                    if ax is True
                    else "Grant Accessibility in System Settings -> Privacy & Security -> Accessibility"
                ),
            }
        )
    elif sys_name == "Linux":
        has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        permissions["display_env"] = has_display
        checks.append(
            {
                "name": "linux_display_server",
                "ok": has_display,
                "detail": f"DISPLAY/WAYLAND_DISPLAY present={has_display}",
                "fix": "" if has_display else "Export DISPLAY or WAYLAND_DISPLAY (or use Xvfb / --driver mock)",
            }
        )
    else:
        checks.append(
            {
                "name": "os_permissions",
                "ok": True,
                "detail": f"platform={sys_name}",
                "fix": "",
            }
        )

    checks.append(
        {
            "name": "hardware_profile",
            "ok": profile.ram_gb >= 8.0,
            "detail": f"tier={profile.tier.value} ram_gb={profile.ram_gb} vlm={profile.recommended_vlm}",
            "fix": "" if profile.ram_gb >= 8.0 else "Use a cloud VLM or tiny_8gb local profile",
        }
    )
    checks.append(
        {
            "name": "desktop_bridge",
            "ok": bridge_available,
            "detail": f"configured={bool(socket_path)} reachable={bridge_available}",
            "fix": (
                ""
                if bridge_available
                else "Start PraisonAI Desktop bridge and set PRAISONAI_COMPUTER_SOCKET, or use --driver mock"
            ),
        }
    )

    present_keys = [name for name, present in env_keys.items() if present]
    checks.append(
        {
            "name": "api_keys",
            "ok": bool(present_keys),
            "detail": (
                f"present={','.join(present_keys)}"
                if present_keys
                else "no cloud API keys set (local Ollama mode supported)"
            ),
            "fix": (
                ""
                if present_keys
                else "Set OPENAI_API_KEY, GEMINI_API_KEY, or ANTHROPIC_API_KEY for cloud models, or run local Ollama"
            ),
        }
    )

    local_models: Dict[str, Any] = {
        "recommended_vlm": profile.recommended_vlm,
        "recommended_motor": profile.recommended_motor,
        "recommended_stt": profile.recommended_stt,
        "recommended_decider": profile.recommended_decider,
        "max_num_ctx": profile.max_num_ctx,
        "serialize_gpu_prefill": profile.serialize_gpu_prefill,
        "zero_egress": True,
    }

    next_steps: List[str] = []
    if not bridge_available:
        next_steps.append(
            "Desktop bridge socket not configured; use --driver mock for dry-run tests "
            "or start the PraisonAI Desktop bridge and set PRAISONAI_COMPUTER_SOCKET."
        )
    if profile.serialize_gpu_prefill:
        next_steps.append(
            f"Hardware tier {profile.tier.value} ({profile.ram_gb} GiB): GPUInferenceSemaphore "
            "will serialize STT + VLM prefill automatically."
        )

    return {
        "status": "ok",
        "os": {
            "system": sys_name,
            "release": platform.release(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
        },
        "ram_gb": profile.ram_gb,
        "hardware_profile": {
            **asdict(profile),
            "tier": profile.tier.value,
            "detected_engines": list(profile.detected_engines),
        },
        "permissions": permissions,
        "env_keys": env_keys,
        "checks": checks,
        "local_models": local_models,
        "desktop_bridge": {
            "configured": bool(socket_path),
            "socket_path": socket_path or None,
            "reachable": bridge_available,
        },
        "next_steps": next_steps,
    }


def collect_permissions_report(
    app_scope: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Return active SYSTEM_UI blocklist, privacy rules, and requested app scope."""
    from praisonai.computer.privacy import SENSITIVE_APP_NAMES, SENSITIVE_TITLE_PATTERNS
    from praisonai.computer.safety import SYSTEM_UI_BLOCKLIST, TERMINAL_AND_DEVTOOLS_APPS

    return {
        "app_scope": list(app_scope) if app_scope else [],
        "system_ui_blocklist": sorted(SYSTEM_UI_BLOCKLIST),
        "terminal_and_devtools_escalation": sorted(TERMINAL_AND_DEVTOOLS_APPS),
        "privacy_rules": {
            "sensitive_apps": sorted(SENSITIVE_APP_NAMES),
            "sensitive_title_patterns": list(SENSITIVE_TITLE_PATTERNS),
            "secret_scrubbing_enabled": True,
            "a11y_untrusted_header_enforced": True,
        },
    }


def run_replay_command(
    run_id: str,
    *,
    root_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Dry-run replay a persisted computer run journal without dispatching OS input."""
    from praisonai.computer.journal import ComputerRunJournal

    return ComputerRunJournal.replay_run(run_id, root_dir=root_dir)


def run_offline_benchmark(*, iterations: int = 100) -> Dict[str, Any]:
    """Run strictly offline, zero-egress micro-benchmarks for Computer Use hot paths."""
    from praisonaiagents.computer.protocols import (
        A11yNode,
        A11yTree,
        ComputerAction,
        NormPoint,
        NormRect,
    )
    from praisonai.computer.engine.latency import InstantCommandGrammar
    from praisonai.computer.frame_gate import FrameGate
    from praisonai.computer.perception.ax_diff import AXDiffEngine
    from praisonai.computer.perception.image_codec import encode_raw_to_png
    from praisonai.computer.safety import SafetyFirewall

    iters = max(1, int(iterations))
    grammar = InstantCommandGrammar()
    t0 = time.perf_counter()
    for _ in range(iters):
        grammar.parse("scroll down 250")
    t0_ms = ((time.perf_counter() - t0) * 1000.0) / iters

    fw = SafetyFirewall()
    act = ComputerAction(verb="click", point=NormPoint(200.0, 300.0), app_name="Safari")
    t0 = time.perf_counter()
    for i in range(iters):
        fw.repeat_guard.reset()
        fw.evaluate(act, frontmost_app="Safari", target_window_app="Safari", mode="drive")
    safety_ms = ((time.perf_counter() - t0) * 1000.0) / iters

    w, h = 64, 40
    raw_rgb = bytes((i % 256 for i in range(w * h * 3)))
    gate = FrameGate(grid_w=64, grid_h=40, use_numpy=False)
    t0 = time.perf_counter()
    for _ in range(iters):
        gate.evaluate(raw_rgb, w, h, pixel_format="rgb")
    fg_ms = ((time.perf_counter() - t0) * 1000.0) / iters

    ax_engine = AXDiffEngine()
    tree = A11yTree(
        nodes=(
            A11yNode(ref_id="btn-1", role="AXButton", name="Continue", bounds=NormRect(100, 100, 80, 40)),
            A11yNode(ref_id="txt-1", role="AXTextField", name="Search", bounds=NormRect(200, 100, 300, 40)),
        ),
        app_name="Safari",
        pid=1001,
    )
    t0 = time.perf_counter()
    for _ in range(iters):
        ax_engine.diff(tree)
    ax_ms = ((time.perf_counter() - t0) * 1000.0) / iters

    png_iters = max(1, min(iters, 20))
    t0 = time.perf_counter()
    for _ in range(png_iters):
        encode_raw_to_png(raw_rgb, w, h, pixel_format="rgb")
    png_ms = ((time.perf_counter() - t0) * 1000.0) / png_iters

    return {
        "status": "ok",
        "offline": True,
        "zero_egress": True,
        "iterations": iters,
        "benchmarks_ms": {
            "t0_grammar_parse_ms": round(t0_ms, 4),
            "safety_firewall_eval_ms": round(safety_ms, 4),
            "frame_gate_eval_ms": round(fg_ms, 4),
            "ax_diff_ms": round(ax_ms, 4),
            "png_encode_64x40_ms": round(png_ms, 4),
        },
    }


MAX_START_STEPS: int = 50


def run_start_session(
    *,
    mode: str = "guide",
    model: Optional[str] = None,
    driver: str = "auto",
    driver_name: Optional[str] = None,
    apps: Optional[Sequence[str]] = None,
    goal: str = "",
    max_steps: int = 1,
    ollama_base_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Initialize and smoke-verify a computer-use session, or run a bounded goal loop."""
    from praisonai.computer.drivers import create_driver
    from praisonai.computer.engine.latency import ExecutionMode
    from praisonai.computer.engine.local_profiles import detect_hardware_profile
    from praisonai.computer.tools import ComputerTools

    exec_mode = ExecutionMode(mode.strip().lower().replace("_", "-"))
    raw_driver = driver_name if driver_name is not None else driver
    driver_key = str(raw_driver or "auto").strip().lower()
    if driver_key == "python":
        driver_key = "auto"

    drv = create_driver(driver_key)
    goal_text = str(goal or "").strip()

    if not goal_text:
        tools = ComputerTools(
            mode=exec_mode,
            driver=drv,
            app_scope=list(apps) if apps else None,
            model=model,
            ollama_base_url=ollama_base_url,
        )
        observation = tools.observe_screen(include_a11y=True)
        stop_info = tools.stop_computer_session()

        return {
            "status": "ready",
            "mode": exec_mode.value,
            "model": model or detect_hardware_profile().recommended_vlm,
            "driver": driver_key,
            "app_scope": list(apps) if apps else [],
            "observation": observation,
            "shutdown": stop_info,
        }

    effective_model = model or detect_hardware_profile().recommended_vlm
    capped_steps = max(1, min(int(max_steps), MAX_START_STEPS))
    tools = ComputerTools(
        mode=exec_mode,
        driver=drv,
        app_scope=list(apps) if apps else None,
        model=effective_model,
        ollama_base_url=ollama_base_url,
    )

    # Reset repeat_guard cleanly at the start of each goal.
    if hasattr(tools.safety, "repeat_guard") and hasattr(tools.safety.repeat_guard, "reset"):
        tools.safety.repeat_guard.reset()

    steps: List[Dict[str, Any]] = []
    history: List[Dict[str, Any]] = []
    grounding_notes: List[str] = []
    last_observation: Dict[str, Any] = {}
    stop_reason = "max_steps_reached"

    for step_idx in range(1, capped_steps + 1):
        if tools.stopped:
            stop_reason = "preempted"
            break

        obs = tools.observe_screen(include_a11y=True)
        last_observation = obs if isinstance(obs, dict) else {"result": str(obs)}
        if last_observation.get("paused"):
            reason = str(last_observation.get("reason", "capture_paused"))
            steps.append(
                {
                    "step": step_idx,
                    "observation": last_observation,
                    "action": {
                        "success": False,
                        "blocked_reason": reason,
                        "message": f"Capture paused: {reason}",
                    },
                }
            )
            grounding_notes.append(f"step {step_idx}: capture paused ({reason})")
            stop_reason = f"capture_paused:{reason}"
            break

        act_res = tools.perform_action(goal_text)
        steps.append(
            {
                "step": step_idx,
                "observation": last_observation,
                "action": act_res,
            }
        )
        history.append(
            {
                "step": step_idx,
                "goal": goal_text,
                "frontmost_app": last_observation.get("frontmost_app", ""),
                "success": bool(act_res.get("success")),
                "delivered_via": act_res.get("delivered_via", ""),
                "blocked_reason": act_res.get("blocked_reason", ""),
                "message": act_res.get("message", ""),
            }
        )
        a11y_changed = (last_observation.get("a11y") or {}).get("changed")
        grounding_notes.append(
            f"step {step_idx}: app={last_observation.get('frontmost_app', '')} "
            f"a11y_changed={a11y_changed} outcome={act_res.get('delivered_via') or act_res.get('blocked_reason') or act_res.get('message')}"
        )

        if tools.stopped:
            stop_reason = "preempted"
            break
        if act_res.get("blocked_reason"):
            stop_reason = f"blocked:{act_res['blocked_reason']}"
            break
        if not act_res.get("success"):
            stop_reason = f"failed:{act_res.get('message', '')}"
            break

        msg = str(act_res.get("message", "")).strip().lower()
        verb_meta = str((act_res.get("metadata") or {}).get("verb", "")).strip().lower()
        if verb_meta == "stop" or msg in {"executed:stop", "[dry-run] stop", "[guide] stop"}:
            stop_reason = "completed"
            break

    stop_info = tools.stop_computer_session()
    telemetry_summary = (
        tools.telemetry.summary()
        if hasattr(tools.telemetry, "summary")
        else {}
    )

    return {
        "status": "blocked" if stop_reason.startswith("blocked:") else "completed",
        "stop_reason": stop_reason,
        "mode": exec_mode.value,
        "model": effective_model,
        "driver": driver_key,
        "app_scope": list(apps) if apps else [],
        "goal": goal_text,
        "max_steps": capped_steps,
        "steps": steps,
        "history": history,
        "grounding_notes": grounding_notes,
        "observation": last_observation,
        "telemetry": telemetry_summary,
        "shutdown": stop_info,
    }


def _resolve_target(explicit: Optional[str]) -> str:
    if explicit is not None:
        raw = explicit.strip().lower()
    else:
        raw = (os.environ.get("PRAISONAI_COMPUTER_TARGET") or "").strip().lower() or "local"
    if raw not in ("local", "desktop"):
        raise ValueError(f"Unsupported --target {raw!r}; expected 'local' or 'desktop'.")
    return raw


def _resolve_target_option(explicit: Optional[str]) -> str:
    try:
        return _resolve_target(explicit)
    except ValueError as exc:
        import typer  # type: ignore

        raise typer.BadParameter(str(exc), param_hint="'--target'") from exc


def _validate_desktop_candidate(path: str) -> Optional[List[str]]:
    """Validate a candidate ``praisonai-desktop`` CLI entrypoint across platforms."""
    if not path:
        return None
    expanded = os.path.normpath(os.path.expanduser(path))
    if not os.path.isfile(expanded):
        return None
    lower = expanded.lower()
    if lower.endswith(".py"):
        return [sys.executable, expanded]

    if sys.platform.startswith("win"):
        # Tauri GUI subsystem .exe has no console/CLI dispatch.
        if lower.endswith(".exe"):
            return None
        if lower.endswith((".cmd", ".bat")):
            real = os.path.realpath(expanded)
            sibling_cli = os.path.join(
                os.path.dirname(os.path.dirname(real)), "engine", "cli.py"
            )
            if not os.path.isfile(sibling_cli):
                alt_cli = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(expanded))),
                    "engine",
                    "cli.py",
                )
                if os.path.isfile(alt_cli):
                    sibling_cli = alt_cli
            if os.path.isfile(sibling_cli):
                py_candidates: List[str] = []
                env_py = (os.environ.get("PRAISONAI_PYTHON") or "").strip()
                if env_py:
                    py_candidates.append(os.path.normpath(os.path.expanduser(env_py)))
                appdata = (os.environ.get("APPDATA") or "").strip()
                if appdata:
                    py_candidates.append(
                        os.path.join(appdata, "PraisonAI", "venv", "Scripts", "python.exe")
                    )
                for py_cand in py_candidates:
                    if py_cand and os.path.isfile(py_cand):
                        return [py_cand, sibling_cli]
                return [sys.executable, sibling_cli]
            return [expanded]
        return [expanded]

    if sys.platform == "darwin":
        real = os.path.realpath(expanded)
        marker = f"{os.sep}Contents{os.sep}MacOS{os.sep}"
        if marker in real:
            bundle_root = real.split(marker, 1)[0]
            if bundle_root.endswith(".app"):
                # Only dispatch into an installed .app bundle that actually ships engine/cli.py
                # (pre-CLI-parity <=v4.9.4 bundles would otherwise launch the GUI window).
                bundled_cli = os.path.join(
                    bundle_root, "Contents", "Resources", "engine", "cli.py"
                )
                if not os.path.isfile(bundled_cli):
                    return None
        return [expanded]

    # Linux and other POSIX platforms
    real = os.path.realpath(expanded)
    parent_dir = os.path.dirname(real)
    if os.path.basename(parent_dir) == "bin":
        prefix = os.path.dirname(parent_dir)
        prefix_cli = os.path.join(prefix, "lib", "PraisonAI", "engine", "cli.py")
        system_cli = "/usr/lib/PraisonAI/engine/cli.py"
        if not (os.path.isfile(prefix_cli) or os.path.isfile(system_cli)):
            return None
    return [expanded]


def resolve_desktop_cli_command() -> Optional[List[str]]:
    """Locate the installed ``praisonai-desktop`` CLI entrypoint without network I/O."""
    import shutil

    override = (os.environ.get("PRAISONAI_DESKTOP_CLI") or "").strip()
    if override:
        resolved = _validate_desktop_candidate(override)
        if resolved is not None:
            return resolved

    which_name = (
        "praisonai-desktop.cmd"
        if sys.platform.startswith("win")
        else "praisonai-desktop"
    )
    on_path = shutil.which(which_name)
    if on_path:
        resolved = _validate_desktop_candidate(on_path)
        if resolved is not None:
            return resolved

    if sys.platform == "darwin":
        for app_bundle in (
            "/Applications/PraisonAI.app",
            os.path.expanduser("~/Applications/PraisonAI.app"),
        ):
            app_bin = os.path.join(app_bundle, "Contents", "MacOS", "praisonai-desktop")
            resolved = _validate_desktop_candidate(app_bin)
            if resolved is not None:
                return resolved
    elif sys.platform.startswith("win"):
        local_app = (os.environ.get("LOCALAPPDATA") or "").strip()
        if local_app:
            cmd_path = os.path.join(local_app, "PraisonAI", "bin", "praisonai-desktop.cmd")
            resolved = _validate_desktop_candidate(cmd_path)
            if resolved is not None:
                return resolved
    else:
        resolved = _validate_desktop_candidate("/usr/bin/praisonai-desktop")
        if resolved is not None:
            return resolved

    # Monorepo checkout fallback (never touches network).
    here = os.path.abspath(__file__)
    # .../src/praisonai/praisonai/cli/commands/computer.py -> .../src/praisonai-desktop/engine/cli.py
    src_dir = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(here))))
    )
    checkout_cli = os.path.join(src_dir, "praisonai-desktop", "engine", "cli.py")
    return _validate_desktop_candidate(checkout_cli)


def delegate_to_desktop_cli(cli_args: Sequence[str]) -> int:
    """Delegate a ``praisonai computer --target desktop`` call to ``praisonai-desktop``."""
    import subprocess

    cmd = resolve_desktop_cli_command()
    if not cmd:
        raise FileNotFoundError(
            "PraisonAI Desktop CLI was not found on PATH or in standard install locations. "
            "Install PraisonAI Desktop (e.g. `brew install --cask mervinpraison/tap/praisonai`) "
            "or omit `--target desktop` to run locally."
        )
    proc = subprocess.run([*cmd, *cli_args], check=False)
    return int(proc.returncode)


def _run_desktop_delegate(
    cli_args: Sequence[str],
    *,
    json_output: bool = False,
) -> int:
    """Delegate to ``praisonai-desktop`` and convert missing/unexec binary errors to exit 4."""
    import typer  # type: ignore

    try:
        return int(delegate_to_desktop_cli(cli_args))
    except (FileNotFoundError, OSError) as exc:
        if json_output:
            typer.echo(
                json.dumps(
                    {
                        "ok": False,
                        "code": "desktop_cli_not_found",
                        "error": str(exc),
                    },
                    indent=2,
                    sort_keys=True,
                ),
                err=True,
            )
        else:
            typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=4) from exc


def _build_typer_app() -> Any:
    try:
        import typer  # type: ignore
    except ImportError:
        return None

    typer_app = typer.Typer(
        name="computer",
        help="Real-time desktop visual guidance and computer-use agent",
        no_args_is_help=True,
    )

    @typer_app.command("doctor")
    def doctor_cmd(
        target: Optional[str] = typer.Option(
            None,
            "--target",
            help="Execution target: local (default, zero-egress) | desktop (live PraisonAI Desktop app).",
        ),
        json_output: bool = typer.Option(
            False,
            "--json",
            help="Emit machine-readable diagnostic JSON.",
        ),
    ) -> None:
        if _resolve_target_option(target) == "desktop":
            d_args = ["computer", "doctor"]
            if json_output:
                d_args.append("--json")
            raise typer.Exit(code=_run_desktop_delegate(d_args, json_output=json_output))
        report = collect_doctor_report()
        if json_output:
            typer.echo(json.dumps(report, indent=2, sort_keys=True))
            return
        typer.echo(
            f"praisonai computer doctor: status={report['status']} "
            f"os={report['os']['system']} ram={report['ram_gb']} GiB "
            f"tier={report['hardware_profile']['tier']}"
        )
        for chk in report.get("checks", []):
            mark = "OK" if chk.get("ok") else "WARN"
            typer.echo(f"  [{mark}] {chk.get('name')}: {chk.get('detail')}")
        for step in report["next_steps"]:
            typer.echo(f"  - {step}")

    @typer_app.command("permissions")
    def permissions_cmd(
        app_scope: Optional[List[str]] = typer.Option(
            None,
            "--app-scope",
            help="Restrict computer actions to one or more allowed application names.",
        ),
        show: bool = typer.Option(
            True,
            "--show/--no-show",
            help="Display active SYSTEM_UI blocklist and privacy rules.",
        ),
        target: Optional[str] = typer.Option(
            None,
            "--target",
            help="Execution target: local (default) | desktop (live PraisonAI Desktop TCC status).",
        ),
        json_output: bool = typer.Option(
            False,
            "--json",
            help="Emit permissions policy as JSON.",
        ),
    ) -> None:
        if _resolve_target_option(target) == "desktop":
            if app_scope:
                typer.echo(
                    "warning: --app-scope is ignored for `permissions --target desktop` "
                    "(Desktop reports OS TCC status; pass --app/--app-scope to `start`).",
                    err=True,
                )
            d_args = ["computer", "permissions"]
            if json_output:
                d_args.append("--json")
            raise typer.Exit(code=_run_desktop_delegate(d_args, json_output=json_output))
        report = collect_permissions_report(app_scope=app_scope)
        if json_output:
            typer.echo(json.dumps(report, indent=2, sort_keys=True))
            return
        if show:
            typer.echo(f"App scope: {report['app_scope'] or ['<unrestricted>']}")
            typer.echo(
                f"SYSTEM_UI blocklist ({len(report['system_ui_blocklist'])} entries): "
                + ", ".join(report["system_ui_blocklist"][:8])
                + (" ..." if len(report["system_ui_blocklist"]) > 8 else "")
            )
            typer.echo(
                f"Privacy rules: {len(report['privacy_rules']['sensitive_apps'])} sensitive apps, "
                f"{len(report['privacy_rules']['sensitive_title_patterns'])} title patterns"
            )

    @typer_app.command("start")
    def start_cmd(
        mode: str = typer.Option(
            "guide",
            "--mode",
            help="Execution mode: dry-run | guide | review | background | drive.",
        ),
        model: Optional[str] = typer.Option(
            None,
            "--model",
            help="Realtime or VLM model identifier (e.g. ollama/qwen3-vl:8b or qwen3-vl:8b).",
        ),
        driver: str = typer.Option(
            "auto",
            "--driver",
            help="Driver backend: auto | python | bridge | mock | host | docker | lume.",
        ),
        app_names: Optional[List[str]] = typer.Option(
            None,
            "--app",
            "--app-scope",
            help="Allowed app name(s) for app-scope enforcement (repeatable).",
        ),
        goal: str = typer.Option(
            "",
            "--goal",
            help="Optional natural-language desktop goal to run for up to --max-steps.",
        ),
        max_steps: Optional[int] = typer.Option(
            None,
            "--max-steps",
            min=1,
            max=MAX_START_STEPS,
            help=f"Maximum observe->act steps when --goal is provided (1..{MAX_START_STEPS}).",
        ),
        ollama_base_url: Optional[str] = typer.Option(
            None,
            "--ollama-base-url",
            help="Optional Ollama server URL (defaults to OLLAMA_HOST or http://127.0.0.1:11434).",
        ),
        allow_drive: bool = typer.Option(
            False,
            "--allow-drive",
            help="Confirm live OS input in non-interactive --mode drive (desktop target).",
        ),
        local_only: Optional[bool] = typer.Option(
            None,
            "--local-only/--no-local-only",
            help="Enforce or relax Local-Only Privacy Lock (desktop target).",
        ),
        target: Optional[str] = typer.Option(
            None,
            "--target",
            help="Execution target: local (default) | desktop (delegate to live PraisonAI Desktop app).",
        ),
        json_output: bool = typer.Option(
            False,
            "--json",
            help="Emit session startup result as JSON.",
        ),
    ) -> None:
        if _resolve_target_option(target) == "desktop":
            norm_mode = mode.strip().lower().replace("_", "-")
            if norm_mode not in ("guide", "review", "drive", "dry-run"):
                raise typer.BadParameter(
                    f"Unsupported --mode {mode!r} for --target desktop; "
                    "expected one of: guide, review, drive, dry-run.",
                    param_hint="'--mode'",
                )
            goal_text = goal.strip()
            driver_key = str(driver or "auto").strip().lower()
            if driver_key not in ("auto", "host", "docker", "lume"):
                raise typer.BadParameter(
                    f"Driver {driver!r} is not supported for --target desktop "
                    "(use auto, host, docker, or lume, or omit --target to run locally).",
                    param_hint="'--driver'",
                )
            for a in (app_names or []):
                if not a or not a.strip():
                    raise typer.BadParameter(
                        "App scope names must not be blank.",
                        param_hint="'--app'",
                    )
            if ollama_base_url:
                typer.echo(
                    "warning: --ollama-base-url is ignored for --target desktop "
                    "(Desktop manages its own Ollama configuration).",
                    err=True,
                )
            if goal_text:
                d_args: List[str] = ["computer", "task", "--mode", norm_mode]
                if max_steps is not None:
                    d_args.extend(["--max-steps", str(max_steps)])
                if model:
                    d_args.extend(["--model", model])
                if driver_key in ("host", "docker", "lume"):
                    d_args.extend(["--target", driver_key])
                for a in (app_names or []):
                    d_args.extend(["--scope", a])
                if local_only is True:
                    d_args.append("--local-only")
                elif local_only is False:
                    d_args.append("--no-local-only")
                if allow_drive:
                    d_args.append("--allow-drive")
                if json_output:
                    d_args.append("--json")
                d_args.extend(["--", goal_text])
            else:
                if model:
                    typer.echo(
                        "warning: --model is ignored for --target desktop when --goal is not provided.",
                        err=True,
                    )
                if max_steps is not None:
                    typer.echo(
                        "warning: --max-steps is ignored for --target desktop when --goal is not provided.",
                        err=True,
                    )
                if allow_drive:
                    typer.echo(
                        "warning: --allow-drive is ignored for --target desktop when --goal is not provided.",
                        err=True,
                    )
                d_args = ["computer", "session", "start", "--mode", norm_mode]
                if driver_key in ("host", "docker", "lume"):
                    d_args.extend(["--target", driver_key])
                for a in (app_names or []):
                    d_args.extend(["--scope", a])
                if local_only is True:
                    d_args.append("--local-only")
                elif local_only is False:
                    d_args.append("--no-local-only")
                if json_output:
                    d_args.append("--json")
            raise typer.Exit(code=_run_desktop_delegate(d_args, json_output=json_output))
        result = run_start_session(
            mode=mode,
            model=model,
            driver=driver,
            apps=app_names,
            goal=goal,
            max_steps=max_steps if max_steps is not None else 1,
            ollama_base_url=ollama_base_url,
        )
        if json_output:
            typer.echo(json.dumps(result, indent=2, sort_keys=True))
            return
        extra = f" steps={len(result['steps'])}" if "steps" in result else ""
        typer.echo(
            f"praisonai computer start: status={result['status']} "
            f"mode={result['mode']} driver={result['driver']} "
            f"model={result['model']}{extra}"
        )

    @typer_app.command("replay")
    def replay_cmd(
        run_id: str = typer.Argument(
            ...,
            help="Recorded Computer Use run ID to dry-run replay (never dispatches OS input).",
        ),
        root_dir: Optional[str] = typer.Option(
            None,
            "--root-dir",
            help="Optional custom runs root directory.",
        ),
        target: Optional[str] = typer.Option(
            None,
            "--target",
            help="Execution target: local (default) | desktop (fetch replay from live Desktop app).",
        ),
        json_output: bool = typer.Option(
            False,
            "--json",
            help="Emit structured replay timeline JSON.",
        ),
    ) -> None:
        if _resolve_target_option(target) == "desktop":
            if root_dir:
                typer.echo(
                    "warning: --root-dir is ignored for `replay --target desktop` "
                    "(Desktop reads runs from its own data directory).",
                    err=True,
                )
            d_args = ["computer", "runs", "replay"]
            if json_output:
                d_args.append("--json")
            d_args.extend(["--", run_id])
            raise typer.Exit(code=_run_desktop_delegate(d_args, json_output=json_output))
        data = run_replay_command(run_id, root_dir=root_dir)
        if json_output:
            typer.echo(json.dumps(data, indent=2, sort_keys=True))
            return
        typer.echo(
            f"praisonai computer replay: run_id={data['run_id']} dry_run={data['dry_run']} "
            f"events={data['event_count']} actions={data['action_count']} frames={data['frame_count']}"
        )

    @typer_app.command("bench")
    def bench_cmd(
        offline: bool = typer.Option(
            True,
            "--offline/--no-offline",
            help="Run strictly offline, zero-egress local micro-benchmarks.",
        ),
        iterations: int = typer.Option(
            100,
            "--iterations",
            min=1,
            max=5000,
            help="Iterations per benchmark.",
        ),
        target: Optional[str] = typer.Option(
            None,
            "--target",
            help="Execution target: local (default; benchmarks run locally only).",
        ),
        json_output: bool = typer.Option(
            False,
            "--json",
            help="Emit benchmark timings as JSON.",
        ),
    ) -> None:
        if target is not None and _resolve_target_option(target) == "desktop":
            raise typer.BadParameter(
                "Benchmarks run locally only; omit --target or pass --target local.",
                param_hint="'--target'",
            )
        if not offline:
            raise typer.BadParameter("Only --offline mode is supported for local micro-benchmarks.")
        data = run_offline_benchmark(iterations=iterations)
        if json_output:
            typer.echo(json.dumps(data, indent=2, sort_keys=True))
            return
        typer.echo(f"praisonai computer bench (offline, {data['iterations']} iters):")
        for k, v in data["benchmarks_ms"].items():
            typer.echo(f"  {k}: {v} ms")

    return typer_app


class _LazyTyperProxy:
    """Delays importing ``typer`` until the CLI app is actually invoked or inspected."""

    def __init__(self) -> None:
        self._app: Any = None

    def _resolve(self) -> Any:
        if self._app is None:
            self._app = _build_typer_app()
            if self._app is None:
                raise ImportError(
                    "typer is required to run the praisonai computer CLI. "
                    "Install with: pip install typer"
                )
        return self._app

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._resolve()(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._resolve(), name)


app = _LazyTyperProxy()


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint supporting both Typer and stdlib fallback."""
    resolved = _build_typer_app()
    if resolved is not None:
        import typer  # type: ignore

        try:
            import click  # type: ignore
        except ImportError:
            click = None  # type: ignore

        _tclick = getattr(typer, "_click", None)
        _tclick_excs = getattr(_tclick, "exceptions", None)
        _click_mod_excs = getattr(click, "exceptions", None)

        _exit_excs: tuple[Any, ...] = (typer.Exit,)
        if _click_mod_excs is not None and hasattr(_click_mod_excs, "Exit"):
            _exit_excs = (*_exit_excs, _click_mod_excs.Exit)
        if _tclick_excs is not None and hasattr(_tclick_excs, "Exit"):
            _exit_excs = (*_exit_excs, _tclick_excs.Exit)

        _click_excs: tuple[Any, ...] = (typer.BadParameter,)
        if _click_mod_excs is not None and hasattr(_click_mod_excs, "ClickException"):
            _click_excs = (*_click_excs, _click_mod_excs.ClickException)
        if _tclick_excs is not None and hasattr(_tclick_excs, "ClickException"):
            _click_excs = (*_click_excs, _tclick_excs.ClickException)

        try:
            if argv is not None:
                ret = resolved(args=list(argv), standalone_mode=False)
                if isinstance(ret, int) and not isinstance(ret, bool):
                    return ret
                return 0
            resolved()
        except _exit_excs as exc:
            return int(getattr(exc, "exit_code", 0))
        except _click_excs as exc:
            if hasattr(exc, "show"):
                exc.show()
            return int(getattr(exc, "exit_code", 1))
        except SystemExit as exc:
            if exc.code is None:
                return 0
            if isinstance(exc.code, int):
                return exc.code
            print(str(exc.code), file=sys.stderr)
            return 1
        return 0

    # Minimal stdlib fallback when typer is not installed
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args[0] if args else "doctor"
    if cmd == "doctor":
        print(json.dumps(collect_doctor_report(), indent=2, sort_keys=True))
        return 0
    if cmd == "permissions":
        print(json.dumps(collect_permissions_report(), indent=2, sort_keys=True))
        return 0
    if cmd == "start":
        print(json.dumps(run_start_session(mode="dry-run", driver="mock"), indent=2, sort_keys=True))
        return 0
    if cmd == "replay" and len(args) >= 2:
        print(json.dumps(run_replay_command(args[1]), indent=2, sort_keys=True))
        return 0
    if cmd == "bench":
        print(json.dumps(run_offline_benchmark(), indent=2, sort_keys=True))
        return 0
    raise SystemExit(f"Unknown command: {cmd!r}")


__all__ = [
    "app",
    "main",
    "collect_doctor_report",
    "collect_permissions_report",
    "run_start_session",
    "run_replay_command",
    "run_offline_benchmark",
]


if __name__ == "__main__":
    raise SystemExit(main())
