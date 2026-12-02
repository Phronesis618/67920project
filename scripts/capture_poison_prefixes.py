"""Poison-cure starts that carry their own history: snapshot at the poisoning, plus a prefix.

A start in the bag menu with a fresh LSTM gives the policy no way to know a Pokemon is
poisoned (the "PSN" text is unreadable at half resolution). Each row here is instead a
snapshot taken in battle at the action a living Pokemon became poisoned, plus the
recorded actions (``prefix``) that replay deterministically from it: the parent's own
play to the end of that battle, then scripted menu presses. BattleReplay forces the
prefix (the policy's actions are ignored, rewards are zero) so the LSTM watches the
poisoning, the battle end and the menu opening before it acts. One poisoning gives three
rows, one per stage, the prefix ending:

- ``overworld``: at the first overworld action after the battle;
- ``start``: with the START menu open;
- ``bag``: with the bag (ITEM) open.

Healthy controls (``poisoned`` false) are built the same way from battles where nobody
was poisoned; they are for evaluation (does the policy open the menu needlessly?), not
training: an antidote used on a healthy Pokemon is not consumed, so there is nothing to
penalise. Every row records the WRAM hash at the end of its prefix, checked here by
replaying the prefix in a fresh emulator and again by BattleReplay at every start.
Rows from one in five seed snapshots (by hash) are marked ``split: heldout``.
"""

import argparse
import hashlib
import json
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "project_work/v2"))
sys.path.insert(0, str(ROOT / "scripts"))
from battle_training import (
    BATTLE_TYPE_ADDRESS,
    TRAINER,
    WILD,
    antidotes_held,
    poisoned_alive,
    snapshot_config_sha,
    wram_sha,
)
from capture_rollouts import make_env, seed_rows, sha1, write_bank, write_blob
from failure_restart import capture, restore

PORTABLE = {"_last_lstm_states": None, "clip_range": 0.2, "lr_schedule": None}
DOWN, UP, A, B, START = 0, 3, 4, 5, 6
CURSOR, MAX_ITEM, TOP_Y, LEFT_X = 0xCC26, 0xCC28, 0xCC24, 0xCC25


def battle_type(env):
    value = env.read_m(BATTLE_TYPE_ADDRESS)
    return value if value in (WILD, TRAINER) else 0


def menu(env):
    m = env.pyboy.memory
    return m[TOP_Y], m[LEFT_X], m[MAX_ITEM]


def start_menu_open(env):
    # The START menu box: top row 2, cursor column 11, seven entries (POKeDEX ... EXIT).
    return menu(env)[:2] == (2, 11)


def bag_open(env):
    return menu(env)[:2] == (4, 5)


def script_menus(env, actions):
    """From the overworld, open START then ITEM, appending presses to ``actions``.

    Returns the prefix lengths at which the START menu and the bag are open, or None
    if the menus did not respond as expected.
    """

    def press(a):
        actions.append(a)
        _, _, terminated, truncated, _ = env.step(a)
        return not (terminated or truncated)

    for _ in range(4):
        if not (press(B) and press(START)):
            return None
        if start_menu_open(env):
            break
    else:
        return None
    start_at = len(actions)
    for _ in range(8):
        cursor = env.pyboy.memory[CURSOR]
        if cursor == 2:
            break
        if not press(DOWN if cursor < 2 else UP):
            return None
    else:
        return None
    if not press(A) or not bag_open(env):
        return None
    return start_at, len(actions)


def rollout(job):
    (config, rom, state, model_path, seeds, rng_seed, count, max_actions, out, stage_caps,
     healthy_every) = job  # fmt: skip
    import torch
    from sb3_contrib import RecurrentPPO

    torch.set_num_threads(1)
    torch.manual_seed(rng_seed)
    rng = np.random.default_rng(rng_seed)
    model = RecurrentPPO.load(model_path, device="cpu", custom_objects=PORTABLE)
    rows, stats = [], Counter()
    with tempfile.TemporaryDirectory() as scratch:
        env = make_env(config, scratch, rom, state)
        try:
            for k in range(count):
                directory, seed = seeds[int(rng.integers(len(seeds)))]
                env.reset(seed=int(rng_seed * 1000 + k))
                obs = restore(env, (Path(directory) / seed["file"]).read_bytes())
                env.step_count = 0
                stats["rollouts"] += 1
                lstm, start = None, np.array([True])
                before = poisoned_alive(env)
                origin, actions, poisoned, kind = None, None, False, None
                healthy_ok = k % healthy_every == 0
                for t in range(max_actions):
                    action, lstm = model.predict(
                        obs, state=lstm, episode_start=start, deterministic=False
                    )
                    start = np.array([False])
                    action = int(action)
                    if actions is not None:
                        actions.append(action)
                    obs, _, terminated, truncated, info = env.step(action)
                    if terminated or truncated:
                        stats[f"lost_{info.get('end_reason')}"] += 1
                        origin = None
                        break
                    battle = battle_type(env)
                    now = poisoned_alive(env)
                    if origin is None and battle:
                        newly = now - before
                        if newly and antidotes_held(env) > 0:
                            origin = capture(env, obs)
                            actions, poisoned, kind, at = [], True, battle, t
                        elif healthy_ok and not now:
                            # Healthy control: the first in-battle action of a battle.
                            origin = capture(env, obs)
                            actions, poisoned, kind, at = [], False, battle, t
                    elif origin is not None and not battle:
                        break
                    before = now
                else:
                    origin = None
                    stats["unfinished"] += 1
                if origin is None:
                    continue
                alive = [m for m in env.read_party_mons() if m.hp > 0]
                if (
                    not alive
                    or antidotes_held(env) < 1
                    or bool(poisoned_alive(env)) != poisoned
                    or env.tracker.terminated
                ):
                    stats["dropped_after_battle"] += 1
                    continue
                stages = {"overworld": len(actions)}
                wram = {"overworld": wram_sha(env)}
                menus = script_menus(env, actions)
                if menus is None:
                    stats["menu_failed"] += 1
                else:
                    stages["start"], stages["bag"] = menus
                name, digest = write_blob(out, origin, f"psn{int(poisoned)}-b{kind}")
                heldout = int(hashlib.sha256(seed["file"].encode()).hexdigest(), 16) % 5 == 0
                for stage, length in stages.items():
                    rows.append(
                        {
                            "origin": "poison_prefix",
                            "bank": "poison",
                            "file": name,
                            "sha256": digest,
                            "battle": kind,
                            "map": env.get_game_coords()[2],
                            "mode": "prefix",
                            "anchor": "poisoning" if poisoned else "battle_action",
                            "poisoned": poisoned,
                            "stage": stage,
                            "prefix": actions[:length],
                            "prefix_wram_sha256": wram.get(stage),
                            "max_actions": stage_caps[stage],
                            "split": "heldout" if heldout else "train",
                            "seed_file": seed["file"],
                            "seed_source": directory,
                            "model": model_path,
                            "rollout": f"{rng_seed}-{k}",
                            "rollout_action": at,
                            "party_size": len(env.read_party_mons()),
                            "antidotes": antidotes_held(env),
                        }
                    )
                    stats[f"rows_{'poison' if poisoned else 'healthy'}_{stage}"] += 1
                # Hashes for the menu stages come from verification (replay to that length).
        finally:
            env.close()
    return rows, dict(stats)


def verify(job):
    """Replay each row's prefix from its snapshot; fill in or check the WRAM hash."""
    config, rom, state, out, rows = job
    checked, stats = [], Counter()
    with tempfile.TemporaryDirectory() as scratch:
        env = make_env(config, scratch, rom, state)
        try:
            env.reset(seed=0)
            for row in rows:
                restore(env, (Path(out) / row["file"]).read_bytes())
                ok = True
                for a in row["prefix"]:
                    _, _, terminated, truncated, _ = env.step(a)
                    if terminated or truncated:
                        ok = False
                        break
                digest = wram_sha(env)
                if ok and row["prefix_wram_sha256"] not in (None, digest):
                    ok = False
                if ok and row["stage"] == "start":
                    ok = start_menu_open(env)
                if ok and row["stage"] == "bag":
                    ok = bag_open(env)
                if ok and bool(poisoned_alive(env)) != row["poisoned"]:
                    ok = False
                stats["verified" if ok else "mismatch"] += 1
                if ok:
                    checked.append(dict(row, prefix_wram_sha256=digest))
        finally:
            env.close()
    return checked, dict(stats)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=Path, nargs="+", required=True, help="Bank or capture dirs")
    p.add_argument("--seed-battles", type=int, nargs="+", default=[1, 2])
    p.add_argument("--seed-maps", type=int, nargs="*", default=[51])
    p.add_argument("--models", type=Path, nargs="+", required=True, help="Run dirs")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rollouts", type=int, default=64, help="Per job")
    p.add_argument("--jobs", type=int, default=24)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--max-actions", type=int, default=1024, help="Per rollout")
    p.add_argument("--healthy-every", type=int, default=4, help="Healthy control rollouts")
    p.add_argument("--cap-overworld", type=int, default=512)
    p.add_argument("--cap-start", type=int, default=96)
    p.add_argument("--cap-bag", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rom", type=Path, default=ROOT / "project_work/PokemonRed.gb")
    p.add_argument("--state", type=Path, default=ROOT / "project_work/has_pokedex_nballs.state")
    args = p.parse_args(argv)
    if args.output.exists():
        p.error(f"{args.output} exists; choose a new directory")
    manifests = [json.loads((m / "manifest.json").read_text()) for m in args.models]
    config = manifests[0]["config"]
    config_sha = snapshot_config_sha(config, sha1(args.rom), sha1(args.state))
    for m in manifests:
        own = m.get("snapshot_config_sha256")  # battle_experiment runs record theirs
        if (own or snapshot_config_sha(m["config"], m["rom_sha1"], m["state_sha1"])) != config_sha:
            p.error("Models and assets disagree on the environment config")
    for source in args.seeds:
        listing = source / "bank_manifest.json"
        if not listing.exists():
            listing = source / "captures_manifest.json"
        if json.loads(listing.read_text())["config_sha256"] != config_sha:
            p.error(f"Seed source {source} was captured under another config")
    seeds = [
        s
        for s in seed_rows(args.seeds)
        if s[1]["battle"] in args.seed_battles
        and (not args.seed_maps or s[1].get("map") in args.seed_maps)
    ]
    if not seeds:
        p.error("No seeds left after filtering")
    print(json.dumps({"seeds": len(seeds)}), flush=True)
    args.output.mkdir(parents=True)
    rom, state = str(args.rom), str(args.state)
    caps = {"overworld": args.cap_overworld, "start": args.cap_start, "bag": args.cap_bag}
    jobs = [
        (config, rom, state, str(args.models[j % len(args.models)] / "final.zip"), seeds,
         args.seed * 100_000 + j, args.rollouts, args.max_actions, str(args.output), caps,
         args.healthy_every)
        for j in range(args.jobs)
    ]  # fmt: skip
    rows, stats = [], Counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for found, counts in pool.map(rollout, jobs):
            rows.extend(found)
            stats.update(counts)
            print(json.dumps(counts), flush=True)
    chunks = [rows[i :: args.workers] for i in range(args.workers)]
    checked = []
    with ProcessPoolExecutor(args.workers) as pool:
        for found, counts in pool.map(
            verify, [(config, rom, state, str(args.output), c) for c in chunks if c]
        ):
            checked.extend(found)
            stats.update({f"verify_{k}": v for k, v in counts.items()})
    # One row per (snapshot, stage); write_bank dedupes by sha256, so key rows uniquely.
    for row in checked:
        row["row_id"] = f"{row['sha256'][:16]}-{row['stage']}"
    unique = {r["row_id"]: r for r in checked}
    by = Counter(
        f"{'poison' if r['poisoned'] else 'healthy'}/{r['stage']}/{r['split']}"
        for r in unique.values()
    )
    extra = {
        "kind": "poison_prefix",
        "seeds": [str(s) for s in args.seeds],
        "seed_count": len(seeds),
        "models": [str(m) for m in args.models],
        "rollout_stats": dict(stats),
        "rows_by_stage": dict(by),
        "arguments": json.loads(json.dumps(vars(args), default=str)),
    }
    write_bank(args.output, list(unique.values()), config_sha, extra, key="row_id")
    print(json.dumps({"stats": dict(stats), "rows": dict(by)}, indent=1))


if __name__ == "__main__":
    main()
