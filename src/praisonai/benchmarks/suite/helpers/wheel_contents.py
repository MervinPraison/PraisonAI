"""Rank a wheel's contents by compressed size (top-level package / subpackage)."""
import json
import sys
import zipfile
from collections import defaultdict

sizes = defaultdict(lambda: [0, 0, 0])
with zipfile.ZipFile(sys.argv[1]) as z:
    for f in z.infolist():
        key = "/".join(f.filename.split("/")[:2])
        sizes[key][0] += f.compress_size
        sizes[key][1] += f.file_size
        sizes[key][2] += 1
rows = sorted(({"path": k, "compressed": v[0], "uncompressed": v[1], "files": v[2]}
               for k, v in sizes.items()), key=lambda r: -r["compressed"])
print(json.dumps(rows[: int(sys.argv[2]) if len(sys.argv) > 2 else 15]))
