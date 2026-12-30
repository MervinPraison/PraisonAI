"""Enforce or refuse: a sandbox must not accept a policy it cannot keep.

A SecurityPolicy field that a backend has no way to enforce used to be
accepted and then ignored -- ``SecurityPolicy.strict()`` on a plain subprocess
reported COMPLETED for code that wrote files and opened sockets. A backend now
lists the restrictions it cannot provide and refuses them when it is built.
"""

from __future__ import annotations

from typing import List

from praisonaiagents.errors import PraisonAIError


class UnenforceablePolicyError(ValueError, PraisonAIError):
    """A SecurityPolicy asks for a restriction this sandbox backend cannot enforce."""


def require_enforceable(backend: str, problems: List[str], hint: str) -> None:
    """Raise UnenforceablePolicyError naming every field *backend* cannot keep."""
    if problems:
        raise UnenforceablePolicyError(
            f"{backend} cannot enforce SecurityPolicy({', '.join(problems)}). {hint}"
        )


def subprocess_problems(policy) -> List[str]:
    """Restrictions a plain host subprocess has no mechanism for."""
    return [
        f"{field}=False"
        for field in ("allow_network", "allow_file_write")
        if not getattr(policy, field, True)
    ]


def remote_problems(policy) -> List[str]:
    """Restrictions of a policy that the user wrote and no remote backend applies.

    A remote machine runs whatever it is sent: nothing there reads the policy.
    ``allow_subprocess`` is left out, as in Docker: a program that the code
    starts reaches nothing on that machine that the code itself doesn't.
    """
    if policy is None or getattr(policy, "_is_default", False):
        return []
    usual = type(policy)()
    problems = subprocess_problems(policy)
    problems += [f"{name}=[...]" for name in ("allowed_paths", "allowed_commands", "allowed_imports")
                 if getattr(policy, name)]
    problems += [f"{name}=[...]" for name in ("blocked_paths", "blocked_commands", "blocked_imports")
                 if getattr(policy, name) and set(getattr(policy, name)) != set(getattr(usual, name))]
    # 0 means no limit, as in Docker and subprocess
    if policy.max_output_size and policy.max_output_size not in (usual.max_output_size, type(policy).permissive().max_output_size):
        problems.append(f"max_output_size={policy.max_output_size}")
    return problems


def require_remote_enforceable(backend: str, config) -> None:
    """Refuse a policy that the user wrote when *backend*, a remote one, can't keep it."""
    require_enforceable(
        backend, remote_problems(getattr(config, "security_policy", None)),
        "The code runs on the remote machine, where the policy is not applied. "
        "Limit that machine itself, use a backend on this computer that applies them "
        "(sandbox_type='docker' for the network, file writes, commands and paths, "
        "'subprocess' for commands, paths and imports), or loosen these fields to accept it "
        "(SecurityPolicy.permissive() sets none of them).")
