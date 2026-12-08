"""Copy a poison bank and add overworld states with a living poisoned Pokemon as poison starts.

Rows come from area banks (e.g. capture_forest_starts.py output). Each chosen state is
restored and kept only if a party Pokemon is alive and poisoned and the bag holds an
antidote, exactly what BattleReplay's poison start requires. Added rows carry no
``prefix``: training starts the policy at the state itself (no forced actions), and the
episode ends on an overworld antidote cure or after ``max_actions``. State files are
hard-linked; every source must share the poison bank's ``config_sha256``. Start states
only: nothing about the recorded episode is replayed.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "project_work/v2"))
sys.path.insert(0, str(ROOT / "scripts"))


def link(src, dst):
    if dst.exists():  # rows may share a state file (e.g. one per prefix stage)
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("poison_bank", type=Path)
    p.add_argument("--sources", type=Path, nargs="+", required=True, help="Area banks")
    p.add_argument("--summary", type=Path, required=True, help="A route summary.json (env config)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-actions", type=int, default=512)
    p.add_argument("--reason", required=True)
    p.add_argument("--rom", type=Path, default=ROOT / "project_work/PokemonRed.gb")
    p.add_argument("--state", type=Path, default=ROOT / "project_work/has_pokedex_nballs.state")
    args = p.parse_args(argv)
    if args.output.exists():
        p.error("Output exists; choose a new directory")
    from battle_training import antidotes_held, poisoned_alive
    from capture_rollouts import make_env
    from failure_restart import restore

    manifest = json.loads((args.poison_bank / "bank_manifest.json").read_text())
    for s in args.sources:
        if json.loads((s / "bank_manifest.json").read_text())["config_sha256"] != manifest["config_sha256"]:
            p.error(f"{s} was captured under a different environment config")
    rows = json.loads((args.poison_bank / "bank.json").read_text())
    seen = {r["sha256"] for r in rows}
    added, skipped = [], {"not_poisoned": 0, "no_antidote": 0, "duplicate": 0}
    config = json.loads(args.summary.read_text())["config"]
    with tempfile.TemporaryDirectory() as scratch:
        env = make_env(config, scratch, str(args.rom), str(args.state))
        try:
            env.reset(seed=0)
            for s in args.sources:
                for r in json.loads((s / "bank.json").read_text()):
                    if not r.get("poisoned"):
                        skipped["not_poisoned"] += 1
                        continue
                    if r["sha256"] in seen:
                        skipped["duplicate"] += 1
                        continue
                    blob = (s / r["file"]).read_bytes()
                    if hashlib.sha256(blob).hexdigest() != r["sha256"]:
                        raise ValueError(f"{s / r['file']} hash mismatch")
                    restore(env, blob)
                    if not poisoned_alive(env):
                        skipped["not_poisoned"] += 1
                        continue
                    antidotes = antidotes_held(env)
                    if antidotes < 1:
                        skipped["no_antidote"] += 1
                        continue
                    seen.add(r["sha256"])
                    added.append((s, dict(
                        r, origin="area_capture", bank="poison", mode="overworld_state",
                        stage="overworld", split="train", poisoned=True, antidotes=antidotes,
                        max_actions=args.max_actions, source_bank=str(s.resolve()),
                    )))  # fmt: skip
        finally:
            env.close()
    args.output.mkdir(parents=True)
    for r in rows:
        link(args.poison_bank / r["file"], args.output / r["file"])
    for s, r in added:
        link(s / r["file"], args.output / r["file"])
    out = rows + [r for _, r in added]
    (args.output / "bank.json").write_text(json.dumps(out, indent=2) + "\n")
    manifest = dict(
        manifest,
        added_poison_starts={
            "source_poison_bank": str(args.poison_bank.resolve()),
            "sources": [str(s.resolve()) for s in args.sources],
            "added": len(added),
            "skipped": skipped,
            "max_actions": args.max_actions,
            "reason": args.reason,
            "created_utc": datetime.now(UTC).isoformat(),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    )
    (args.output / "bank_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"rows": len(out), "added": len(added), "skipped": skipped}))


if __name__ == "__main__":
    main()
