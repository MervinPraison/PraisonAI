"""Run inside a target venv: dependency inventory for the given top-level distributions.

Prints JSON: installed dists, direct (mandatory) requirements of the top-level
dists with environment markers evaluated (and any extras selected at install), the transitive
set, and the installed files of the top-level dists (for LOC and duplication).
Uses only the stdlib plus pip's vendored ``packaging``.
"""
import json
import sys
from importlib import metadata

try:
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
except ImportError:
    from pip._vendor.packaging.requirements import Requirement
    from pip._vendor.packaging.utils import canonicalize_name

SEEDED = {"pip", "setuptools", "wheel", "psutil"}

tops = [canonicalize_name(x) for x in sys.argv[1].split(",") if x]
dists = {}
for d in metadata.distributions():
    name = canonicalize_name(d.metadata["Name"])
    dists[name] = d


def active_requires(dist, extras=frozenset()):
    """Requirements active for this environment with the given extras selected:
    (name, extras the requirement itself asks for)."""
    out = {}
    for r in dist.requires or []:
        req = Requirement(r)
        if req.marker is not None and not any(req.marker.evaluate({"extra": e}) for e in {"", *extras}):
            continue
        name = canonicalize_name(req.name)
        out[name] = out.get(name, frozenset()) | frozenset(req.extras)
    return out


# Extras selected at install time, e.g. pydantic-ai-slim[openai] (argv[2:] are the install specs).
top_extras = {t: frozenset() for t in tops}
for spec in sys.argv[2:]:
    with __import__("contextlib").suppress(Exception):
        req = Requirement(spec)
        n = canonicalize_name(req.name)
        if n in top_extras:
            top_extras[n] = top_extras[n] | frozenset(req.extras)

# Mandatory (#1): requirements of the top-level dists with no extras, environment
# markers evaluated. The extras selected at install are reported separately and
# followed when walking the installed graph (#8).
direct = {t: sorted(active_requires(dists[t])) for t in tops if t in dists}
with_extras = {t: sorted(active_requires(dists[t], top_extras[t])) for t in tops if t in dists and top_extras[t]}

# Resolved graph reachable from the top-level dists, following extras along each edge.
seen, done, stack = set(), set(), [(t, top_extras[t]) for t in tops]
while stack:
    n, ex = stack.pop()
    if (n, ex) in done or n not in dists:
        continue
    done.add((n, ex))
    seen.add(n)
    stack.extend(active_requires(dists[n], ex).items())

installed = sorted(set(dists) - SEEDED)
mandatory = sorted(set().union(*direct.values()) - set(tops)) if direct else []
transitive = sorted(seen - set(tops) - set(mandatory))
files = {}
for t in tops:
    if t in dists:
        fs = []
        for f in dists[t].files or []:
            p = str(f.locate())
            if p.endswith(".py"):
                fs.append(p)
        files[t] = fs
print(json.dumps({
    "top_level": tops,
    "versions": {n: dists[n].version for n in installed},
    "installed": installed,
    "direct_requirements": direct,
    "mandatory": mandatory,
    "selected_extras": {t: sorted(e) for t, e in top_extras.items() if e},
    "direct_requirements_with_selected_extras": with_extras,
    "transitive": transitive,
    "reachable": sorted(seen),
    "extraneous_installed": sorted(set(installed) - seen),
    "files": files,
}))
