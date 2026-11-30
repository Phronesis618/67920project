"""Can a parent win the bank's trainer fights, and does it matter what its memory holds?

Battle training starts every replay episode at a snapshot with a blank LSTM. This plays
each parent, without training, on the bank's trainer-entry snapshots that came from
recorded evaluations, under two memory conditions:

``blank``  the LSTM starts at zero, as in battle training;
``warm``   the LSTM state the parent reaches by observing the recorded episode up to the
           battle entry (its own predictions are discarded; the recorded actions drive
           the game), i.e. the memory it would carry into that fight on the route.

Both conditions start from the same restored snapshot with the same random seed, so the
LSTM state is the only difference. A fight ends when the trainer battle ends (``won``
if the enemy is at 0 HP, else ``left``), on a wipe or other episode end, or at ``--cap``
battle actions (``timeout``). Provenance (source directory, episode, step) comes from
``capture_battles.py``'s captures.json, joined to the bank by sha256; the replay is
checked step by step against the trace, and the captured state at entry must hash to
the bank blob.
"""

import argparse
import gzip
import hashlib
import json
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "project_work/v2"))
from battle_training import BATTLE_TYPE_ADDRESS, ENEMY_HP, TRAINER, load_bank
from failure_restart import capture, restore

BUTTONS = ("down", "left", "right", "up", "A", "B", "start")
CONDITIONS = ("blank", "warm")


def load_parents(paths):
    import torch
    from sb3_contrib import RecurrentPPO

    torch.set_num_threads(1)
    return [RecurrentPPO.load(Path(p) / "final.zip", device="cpu") for p in paths]


def make_env(config, scratch, rom, state):
    from red_gym_env_v2_nuzlocke import RedGymEnv

    return RedGymEnv(
        dict(
            config,
            session_path=scratch,
            gb_path=rom,
            init_state=state,
            save_video=False,
            save_final_state=False,
        )
    )


def warm_states(env, directory, targets, parents):
    """Replay ``directory``'s traces; return {sha256: [state per parent]} at each entry."""
    summary = json.loads((Path(directory) / "summary.json").read_text())
    wanted = defaultdict(dict)  # episode -> original_step -> row
    for row in targets:
        wanted[row["episode"]][row["original_step"]] = row
    found = {}
    for index, record in enumerate(summary["records"]):
        if index > max(wanted):
            break
        with gzip.open(Path(directory) / f"episode-{index:02d}-actions.jsonl.gz", "rt") as f:
            steps = [json.loads(line) for line in f]
        obs, _ = env.reset(seed=record["evaluation_seed"])
        observe = index in wanted
        states = [None] * len(parents)
        start = np.array([True])
        for row in steps:
            if observe:
                for i, model in enumerate(parents):
                    _, states[i] = model.predict(obs, state=states[i], episode_start=start)
                start = np.array([False])
            obs, reward, terminated, truncated, _ = env.step(BUTTONS.index(row["action"]))
            if (
                list(env.get_game_coords()) != row["position"]
                or env.read_m(BATTLE_TYPE_ADDRESS)
                != row.get("battle", env.read_m(BATTLE_TYPE_ADDRESS))
                or ("reward" in row and abs(reward - row["reward"]) > 1e-6)
            ):
                raise ValueError(f"{directory} episode {index} diverged at step {row['step']}")
            target = wanted.get(index, {}).get(row["step"])
            if target is not None:
                blob = capture(env, obs)
                if hashlib.sha256(blob).hexdigest() != target["sha256"]:
                    raise ValueError(f"{directory} episode {index} step {row['step']}: entry hash")
                found[target["sha256"]] = [
                    tuple(np.copy(part) for part in state) for state in states
                ]
            if terminated or truncated:
                break
    missing = {r["sha256"] for r in targets} - set(found)
    if missing:
        raise ValueError(f"{directory}: {len(missing)} entries not reached")
    return found


def play(env, model, blob, state, cap, seed):
    import torch

    torch.manual_seed(seed)
    env.reset(seed=0)  # as BattleReplay: reset, then load the snapshot over it
    obs = restore(env, blob)
    env.step_count = 0  # as BattleReplay: the original time limit does not apply
    start = np.array([state is None])
    presses, actions = Counter(), 0
    while True:
        action, state = model.predict(obs, state=state, episode_start=start, deterministic=False)
        start = np.array([False])
        obs, _, terminated, truncated, info = env.step(int(action))
        actions += 1
        presses[BUTTONS[int(action)]] += 1
        if terminated or truncated:
            result = {"wipe": "lost"}.get(info.get("end_reason"), info.get("end_reason"))
            break
        if env.read_m(BATTLE_TYPE_ADDRESS) != TRAINER:
            result = "won" if env.read_hp(ENEMY_HP) == 0 else "left"
            break
        if actions >= cap:
            result = "timeout"
            break
    return {"result": result, "actions": actions, "presses": dict(presses)}


def _worker(job):
    directory, targets, bank, parent_paths, rom, state, cap, seed = job
    config = json.loads((Path(directory) / "summary.json").read_text())["config"]
    parents = load_parents(parent_paths)
    out = []
    with tempfile.TemporaryDirectory() as scratch:
        env = make_env(config, scratch, rom, state)
        try:
            warm = warm_states(env, directory, targets, parents)
        except ValueError as error:
            env.close()
            return directory, [], str(error)
        env.close()
        env = make_env(config, scratch, rom, state)
        try:
            for row in targets:
                blob = (Path(bank) / row["file"]).read_bytes()
                fight_seed = seed + int(row["sha256"][:8], 16) % 100_000
                for p, model in enumerate(parents):
                    for condition in CONDITIONS:
                        initial = None if condition == "blank" else warm[row["sha256"]][p]
                        r = play(env, model, blob, initial, cap, fight_seed)
                        out.append(
                            dict(
                                r,
                                sha256=row["sha256"],
                                parent=p,
                                condition=condition,
                                recorded=row["recorded_outcome"],
                                recorded_length=row["battle_length"],
                                source_dir=directory,
                            )
                        )
        finally:
            env.close()
    return directory, out, None


def summarize(rows, cap):
    lines = []
    for p in sorted({r["parent"] for r in rows}):
        for c in CONDITIONS:
            sel = [r for r in rows if r["parent"] == p and r["condition"] == c]
            n = Counter(r["result"] for r in sel)
            won = sorted(r["actions"] for r in sel if r["result"] == "won")
            presses = Counter()
            for r in sel:
                presses.update(r["presses"])
            total = sum(presses.values()) or 1
            lines.append(
                {
                    "parent": p,
                    "condition": c,
                    "fights": len(sel),
                    "results": dict(n.most_common()),
                    "win_rate": round(n["won"] / len(sel), 3) if sel else None,
                    "won_within_256": sum(a <= 256 for a in won),
                    "won_within_1024": sum(a <= 1024 for a in won),
                    "won_median_actions": won[len(won) // 2] if won else None,
                    "press_share": {k: round(v / total, 3) for k, v in presses.most_common()},
                    "by_recorded": {
                        o: dict(Counter(r["result"] for r in sel if r["recorded"] == o))
                        for o in ("won", "lost", "stalled")
                    },
                }
            )
    return {"cap": cap, "summary": lines}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--captures", type=Path, required=True, help="captures.json")
    p.add_argument("--parents", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cap", type=int, default=4096)
    p.add_argument("--seed", type=int, default=7000)
    p.add_argument("--limit", type=int, default=0, help="Fights per run (0 = all), for smoke")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rom", type=Path, default=ROOT / "project_work/PokemonRed.gb")
    p.add_argument("--state", type=Path, default=ROOT / "project_work/has_pokedex_nballs.state")
    args = p.parse_args(argv)
    if args.output.exists():
        p.error("Choose a new output directory")
    rows, _ = load_bank(args.bank)
    provenance = {c["sha256"]: c for c in json.loads(args.captures.read_text())}
    targets = []
    for row in rows:
        if row["battle"] == TRAINER and row.get("origin") == "evaluation":
            c = provenance[row["sha256"]]
            targets.append(
                dict(
                    row,
                    episode=c["episode"],
                    original_step=c["original_step"],
                    source_dir=c["source_dir"],
                    recorded_outcome=c["outcome"],
                    battle_length=c["battle_length"],
                )
            )
    if args.limit:
        targets = targets[: args.limit]
    by_dir = defaultdict(list)
    for t in targets:
        by_dir[t["source_dir"]].append(t)
    jobs = [
        (
            d,
            ts,
            str(args.bank),
            [str(x) for x in args.parents],
            str(args.rom),
            str(args.state),
            args.cap,
            args.seed,
        )
        for d, ts in sorted(by_dir.items(), key=lambda kv: -len(kv[1]))
    ]
    args.output.mkdir(parents=True)
    results, errors = [], {}
    with ProcessPoolExecutor(args.workers) as pool:
        for directory, out, error in pool.map(_worker, jobs):
            results.extend(out)
            if error:
                errors[directory] = error
            print(f"{directory}: {len(out)} fights {error or ''}", flush=True)
    with (args.output / "fights.jsonl").open("w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    report = dict(
        summarize(results, args.cap),
        parents=[str(x) for x in args.parents],
        bank=str(args.bank),
        errors=errors,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["summary"], indent=1))


if __name__ == "__main__":
    main()
