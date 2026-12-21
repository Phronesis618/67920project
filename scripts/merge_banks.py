"""Merge snapshot bank directories captured under one environment config into a new one.

Blobs are hard-linked (copied if linking fails) and rows deduplicated by sha256; every
source must carry the same ``config_sha256`` in ``bank_manifest.json``.
"""

import argparse
import json
import os
import shutil
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path


def merge(sources, output):
    if output.exists():
        raise SystemExit(f"{output} exists; choose a new directory")
    manifests = [json.loads((s / "bank_manifest.json").read_text()) for s in sources]
    shas = {m["config_sha256"] for m in manifests}
    if len(shas) != 1:
        raise SystemExit("Sources were captured under different environment configs")
    output.mkdir(parents=True)
    rows, seen = [], set()
    for source in sources:
        for row in json.loads((source / "bank.json").read_text()):
            if row["sha256"] in seen:
                continue
            seen.add(row["sha256"])
            # The snapshot and, if the row carries one, its saved LSTM memory.
            for name in filter(None, (row["file"], row.get("lstm_file"))):
                target = output / name
                if not target.exists():
                    try:
                        os.link(source / name, target)
                    except OSError:
                        shutil.copy2(source / name, target)
            rows.append(dict(row, merged_from=str(source)))
    (output / "bank.json").write_text(json.dumps(rows, indent=2) + "\n")
    manifest = {
        "config_sha256": shas.pop(),
        "created_utc": datetime.now(UTC).isoformat(),
        "sources": [str(s) for s in sources],
        "rows": len(rows),
        "by_battle": dict(Counter(f"battle{r['battle']}/map{r.get('map')}" for r in rows)),
    }
    (output / "bank_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    print(json.dumps(merge(args.sources, args.output)))


if __name__ == "__main__":
    main()
