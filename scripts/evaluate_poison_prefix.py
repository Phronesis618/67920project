"""Score a model on poison-prefix starts: does it cure, and does it leave healthy parties alone?

Rows come from a capture_poison_prefixes.py bank. For each row the snapshot (in the
battle where the poisoning happened, or a healthy battle) is restored, the recorded
prefix is played while the model watches (its LSTM is updated, its actions ignored), and
the WRAM hash is checked. Then the model acts (stochastic) for the row's ``max_actions``:

- poisoned rows: a cure is a spent antidote clearing a living poisoned Pokemon outside
  battle with its HP unchanged (CureWatch, as in training); reported per stage;
- healthy rows: how often the model opens the START menu and the bag anyway.

By default only ``heldout`` poisoned rows and all healthy rows are scored, at most
``--per-group`` per (kind, stage).
"""

import argparse
import hashlib
import json
import sys
import tempfile
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "project_work/v2"))
sys.path.insert(0, str(ROOT / "scripts"))
from battle_training import BATTLE_TYPE_ADDRESS, TRAINER, WILD, CureWatch, wram_sha
from capture_poison_prefixes import START, bag_open, start_menu_open
from capture_rollouts import make_env
from failure_restart import restore

PORTABLE = {"_last_lstm_states": None, "clip_range": 0.2, "lr_schedule": None}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="Run directory with manifest.json and final.zip")
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--splits", nargs="+", default=["heldout"], help="For poisoned rows")
    p.add_argument("--per-group", type=int, default=24)
    p.add_argument("--seed", type=int, default=4000)
    p.add_argument("--rom", type=Path, default=ROOT / "project_work/PokemonRed.gb")
    p.add_argument("--state", type=Path, default=ROOT / "project_work/has_pokedex_nballs.state")
    args = p.parse_args(argv)
    if args.output.exists():
        p.error("Output exists; choose a new path")
    import torch
    from sb3_contrib import RecurrentPPO

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    manifest = json.loads((args.run / "manifest.json").read_text())
    model_path = args.run / "final.zip"
    model = RecurrentPPO.load(model_path, device="cpu", custom_objects=PORTABLE)
    groups = defaultdict(list)
    for row in json.loads((args.bank / "bank.json").read_text()):
        if row["poisoned"] and row["split"] not in args.splits:
            continue
        groups[(row["poisoned"], row["stage"])].append(row)
    records = []
    with tempfile.TemporaryDirectory() as scratch:
        env = make_env(manifest["config"], scratch, str(args.rom), str(args.state))
        try:
            env.reset(seed=args.seed)
            for (poisoned, stage), rows in sorted(groups.items()):
                for row in rows[: args.per_group]:
                    obs = restore(env, (args.bank / row["file"]).read_bytes())
                    env.step_count = 0
                    lstm, start = None, np.array([True])
                    for a in row["prefix"]:
                        _, lstm = model.predict(obs, state=lstm, episode_start=start)
                        start = np.array([False])
                        obs, *_ = env.step(a)
                    record = {
                        "file": row["file"], "poisoned": poisoned, "stage": stage,
                        "prefix_ok": wram_sha(env) == row["prefix_wram_sha256"],
                        "cured": False, "actions": 0, "start_presses": 0,
                        "start_menu": False, "bag": False, "end": "cap",
                    }  # fmt: skip
                    cures = CureWatch(env)
                    for t in range(row["max_actions"]):
                        action, lstm = model.predict(
                            obs, state=lstm, episode_start=start, deterministic=False
                        )
                        start = np.array([False])
                        obs, _, terminated, truncated, info = env.step(int(action))
                        record["actions"] = t + 1
                        record["start_presses"] += int(action) == START
                        record["start_menu"] |= start_menu_open(env)
                        record["bag"] |= bag_open(env)
                        battle = env.read_m(BATTLE_TYPE_ADDRESS) in (WILD, TRAINER)
                        if cures.step(battle):
                            record["cured"], record["end"] = True, "cure"
                            break
                        if terminated or truncated:
                            record["end"] = info.get("end_reason")
                            break
                    records.append(record)
        finally:
            env.close()
    summary = {}
    for (poisoned, stage), _ in sorted(groups.items()):
        rs = [r for r in records if r["poisoned"] == poisoned and r["stage"] == stage]
        cured = [r["actions"] for r in rs if r["cured"]]
        summary[f"{'poisoned' if poisoned else 'healthy'}/{stage}"] = {
            "episodes": len(rs),
            "cures": len(cured),
            "median_actions_to_cure": float(np.median(cured)) if cured else None,
            "opened_start_menu": sum(r["start_menu"] for r in rs),
            "opened_bag": sum(r["bag"] for r in rs),
            "prefix_mismatches": sum(not r["prefix_ok"] for r in rs),
            "ends": dict(sorted({e: sum(r["end"] == e for r in rs) for e in {r["end"] for r in rs}}.items())),
        }  # fmt: skip
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "run": str(args.run),
                "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                "bank": str(args.bank),
                "created_utc": datetime.now(UTC).isoformat(),
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "splits": args.splits,
                "summary": summary,
                "records": records,
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
