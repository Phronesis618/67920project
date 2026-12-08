"""Copy a bank, moving chosen rows into their own area-weighting group.

With ``--area-weighting depth`` BattleReplay draws each ``checkpoint`` group equally often,
so a row given its own group label is drawn as often as a whole depth band. State files
are hard-linked (copied across filesystems); rows other than the chosen ones are unchanged.
``--keep-area-groups`` drops area rows (``battle`` 0) whose group is not listed; battle
rows are always kept. The manifest records which rows were regrouped or dropped and why. Start states only: nothing about
the recorded episode is replayed.
"""

import argparse
import hashlib
import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--files", nargs="*", default=[], help="State file names to regroup")
    p.add_argument("--group", help="New checkpoint label for those rows")
    p.add_argument("--keep-area-groups", nargs="+", help="Keep only these area groups")
    p.add_argument("--group-map", type=Path,
                   help="JSON {state file: group}: relabel every listed row (instead of --files)")  # fmt: skip
    p.add_argument("--reason", required=True)
    args = p.parse_args(argv)
    if args.output.exists():
        p.error("Output exists; choose a new directory")
    rows = json.loads((args.bank / "bank.json").read_text())
    manifest = json.loads((args.bank / "bank_manifest.json").read_text())
    if args.files and not args.group:
        p.error("--files needs --group")
    if args.group_map and args.files:
        p.error("Use --files or --group-map, not both")
    mapping = json.loads(args.group_map.read_text()) if args.group_map else {}
    if not args.group_map:
        mapping = {f: args.group for f in args.files}
    wanted = set(mapping)
    found = {r["file"] for r in rows} & wanted
    if found != wanted:
        p.error(f"Not in the bank: {sorted(wanted - found)}")
    args.output.mkdir(parents=True)
    out = []
    keep = set(args.keep_area_groups) if args.keep_area_groups else None
    dropped = 0
    for r in rows:
        group = mapping[r["file"]] if r["file"] in wanted else r.get("checkpoint")
        if keep is not None and r["battle"] == 0 and str(group) not in keep:
            dropped += 1
            continue
        try:
            os.link(args.bank / r["file"], args.output / r["file"])
        except OSError:
            shutil.copy2(args.bank / r["file"], args.output / r["file"])
        if r["file"] in wanted:
            r = dict(r, checkpoint=group, original_checkpoint=r.get("checkpoint"))
        out.append(r)
    (args.output / "bank.json").write_text(json.dumps(out, indent=2) + "\n")
    manifest = dict(
        manifest,
        regrouped={
            "source_bank": str(args.bank.resolve()),
            "files": sorted(wanted),
            "group": args.group,
            "group_map": str(args.group_map.resolve()) if args.group_map else None,
            "keep_area_groups": args.keep_area_groups,
            "dropped_area_rows": dropped,
            "reason": args.reason,
            "created_utc": datetime.now(UTC).isoformat(),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    )
    (args.output / "bank_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    groups = {}
    for r in out:
        if r["battle"] == 0:
            groups[str(r.get("checkpoint"))] = groups.get(str(r.get("checkpoint")), 0) + 1
    print(
        json.dumps(
            {"rows": len(out), "regrouped": len(wanted), "dropped": dropped, "area_groups": groups}
        )
    )


if __name__ == "__main__":
    main()
