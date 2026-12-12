"""Run inside a target venv: dependency inventory for the given top-level distributions.

Prints JSON: installed dists, direct (mandatory) requirements of the top-level
dists with environment markers evaluated and extras excluded, the transitive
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


def active_requires(dist):
    out = []
    for r in dist.requires or []:
        req = Requirement(r)
        if req.marker is not None and not req.marker.evaluate({"extra": ""}):
            continue
        out.append(canonicalize_name(req.name))
    return sorted(set(out))


direct = {}
for t in tops:
    if t in dists:
        direct[t] = active_requires(dists[t])

# resolved graph reachable from the top-level dists (mandatory edges only)
seen, stack = set(), list(tops)
while stack:
    n = stack.pop()
    if n in seen or n not in dists:
        continue
    seen.add(n)
    stack.extend(active_requires(dists[n]))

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
    "transitive": transitive,
    "reachable": sorted(seen),
    "extraneous_installed": sorted(set(installed) - seen),
    "files": files,
}))
