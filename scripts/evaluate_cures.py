"""Can a model cure poison with an antidote outside battle? Score it on natural saves.

Plays a run's ``final.zip`` (stochastic actions, fresh LSTM) on the poison curriculum
suite (``curricula/poison-20261125/suite.json``: natural poisoned saves, never edited in
RAM) through ``poison_curriculum.PoisonEnv``'s cure task, which counts a success only
when a living, poisoned Pokemon is cleared by a spent antidote with its HP unchanged.
Splits: ``train`` and ``heldout`` saves (poisoned) and ``healthy`` (no poison; a success
there would be a scoring error). ``--episodes`` per split, cycling through its saves;
each episode ends on success, a terminal rule event, or ``--max-steps`` actions.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "project_work/v2"))

PORTABLE = {"_last_lstm_states": None, "clip_range": 0.2, "lr_schedule": None}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="Run directory with manifest.json and final.zip")
    p.add_argument("--suite", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=12)
    p.add_argument("--max-steps", type=int, default=256)
    p.add_argument("--seed", type=int, default=3000)
    p.add_argument("--rom", type=Path, default=ROOT / "project_work/PokemonRed.gb")
    p.add_argument("--start-potions", type=int, help="Override the run's start items")
    args = p.parse_args(argv)
    if args.output.exists():
        p.error("Output exists; choose a new path")
    import torch
    from poison_curriculum import PoisonEnv
    from sb3_contrib import RecurrentPPO

    torch.set_num_threads(1)
    manifest = json.loads((args.run / "manifest.json").read_text())
    model_path = args.run / "final.zip"
    model = RecurrentPPO.load(model_path, device="cpu", custom_objects=PORTABLE)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scratch = args.output.with_suffix(".emulator")
    result = {
        "run": str(args.run),
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "suite": str(args.suite),
        "suite_sha256": hashlib.sha256(args.suite.read_bytes()).hexdigest(),
        "created_utc": datetime.now(UTC).isoformat(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "max_steps": args.max_steps,
        "splits": {},
    }
    for split in ("train", "heldout", "healthy"):
        config = dict(
            manifest["config"],
            task="cure",
            scenario_suite=str(args.suite),
            split=split,
            max_steps=args.max_steps,
            session_path=str(scratch / split),
            gb_path=str(args.rom),
            save_video=False,
            save_final_state=False,
        )
        if args.start_potions is not None:
            config["start_items"] = [[0x14, args.start_potions]] if args.start_potions else []
        env = PoisonEnv(config)
        records = []
        try:
            torch.manual_seed(args.seed)
            for episode in range(args.episodes):
                index = episode % len(env.scenarios)
                obs, info = env.reset(seed=args.seed + episode, options={"scenario_index": index})
                lstm, start = None, np.array([True])
                while True:
                    action, lstm = model.predict(
                        obs, state=lstm, episode_start=start, deterministic=False
                    )
                    start = np.array([False])
                    obs, _, terminated, truncated, info = env.step(int(action))
                    if terminated or truncated:
                        break
                records.append(
                    {
                        "scenario": info["scenario"],
                        "success": bool(info.get("is_success")),
                        "end_reason": info.get("end_reason"),
                        "steps": info.get("episode_steps"),
                        "antidotes_spent": info.get("antidotes_spent"),
                        "poisoned_alive": info.get("poisoned_alive"),
                    }
                )
        finally:
            env.close()
        result["splits"][split] = {
            "episodes": len(records),
            "cures": sum(r["success"] for r in records),
            "end_reasons": dict(Counter(r["end_reason"] for r in records)),
            "records": records,
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: {x: v[x] for x in ("episodes", "cures", "end_reasons")}
                      for k, v in result["splits"].items()}))  # fmt: skip


if __name__ == "__main__":
    main()
