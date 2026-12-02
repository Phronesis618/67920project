"""Grow multi-Pokemon battle and poison starts by playing parents from natural snapshots.

Recorded play rarely reaches either situation: a battle fought with two or more Pokemon
needs a legal catch first, and walking while poisoned is under 1% of overworld play.
This restores natural seed snapshots (bank rows from ``build_battle_bank.py`` or
``capture_battles.py`` captures), plays a parent policy from each with its stochastic
actions and a fresh LSTM, and captures:

- ``multi``: every battle entry while the party holds two or more Pokemon;
- ``poison``: the overworld while a living Pokemon is poisoned and the bag holds an
  antidote, at the first such action after a battle (or after the start) and every
  ``--poison-stride`` actions while it lasts, up to ``--poison-per-spell`` per spell.

``--seed-min-party`` keeps only seeds whose restored party is at least that large.
Each output is a bank directory (``bank.json``, ``bank_manifest.json`` with the
environment ``config_sha256``, blobs named by content hash) for battle_experiment
``--multi-bank`` / ``--poison-bank``. Nothing here trains or changes a model.
"""

import argparse
import hashlib
import json
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "project_work/v2"))
from battle_training import (
    BATTLE_TYPE_ADDRESS,
    TRAINER,
    WILD,
    antidotes_held,
    poisoned_alive,
    snapshot_config_sha,
)
from failure_restart import capture, restore

PORTABLE = {"_last_lstm_states": None, "clip_range": 0.2, "lr_schedule": None}


def sha1(path):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def seed_rows(sources):
    """[(directory, row)] from bank directories (bank.json) or capture dirs (captures.json)."""
    out = []
    for source in sources:
        source = Path(source)
        listing = source / "bank.json"
        if not listing.exists():
            listing = source / "captures.json"
        for row in json.loads(listing.read_text()):
            out.append((str(source), row))
    return out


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


def write_blob(directory, blob, prefix):
    digest = hashlib.sha256(blob).hexdigest()
    name = f"{prefix}-{digest[:16]}.pkl.gz"
    target = Path(directory) / name
    if not target.exists():
        temporary = target.with_suffix(f".{digest[16:24]}.tmp")
        temporary.write_bytes(blob)
        temporary.replace(target)
    return name, digest


def filter_seeds(job):
    """Seeds (indices) whose restored party has at least ``min_party`` members."""
    config, rom, state, seeds, min_party = job
    keep = []
    with tempfile.TemporaryDirectory() as scratch:
        env = make_env(config, scratch, rom, state)
        try:
            env.reset(seed=0)
            for index, (directory, row) in seeds:
                blob = (Path(directory) / row["file"]).read_bytes()
                if hashlib.sha256(blob).hexdigest() != row["sha256"]:
                    raise ValueError(f"Seed hash mismatch: {row['file']}")
                restore(env, blob)
                if len(env.read_party_mons()) >= min_party:
                    keep.append(index)
        finally:
            env.close()
    return keep


def rollout(job):
    (config, rom, state, model_path, seeds, rng_seed, count, max_actions, out_multi,
     out_poison, poison_stride, poison_per_spell) = job  # fmt: skip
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
                lstm, start = None, np.array([True])
                previous = env.read_m(BATTLE_TYPE_ADDRESS)
                spell_actions, spell_captures = None, 0
                common = {
                    "origin": "rollout",
                    "seed_file": seed["file"],
                    "seed_source": directory,
                    "model": model_path,
                    "rollout": f"{rng_seed}-{k}",
                }
                stats["rollouts"] += 1
                for t in range(max_actions):
                    action, lstm = model.predict(
                        obs, state=lstm, episode_start=start, deterministic=False
                    )
                    start = np.array([False])
                    obs, _, terminated, truncated, info = env.step(int(action))
                    if terminated or truncated:
                        stats[f"end_{info.get('end_reason')}"] += 1
                        break
                    battle = env.read_m(BATTLE_TYPE_ADDRESS)
                    battle = battle if battle in (WILD, TRAINER) else 0
                    party = env.read_party_mons()
                    where = env.get_game_coords()[2]
                    if out_multi and battle and not previous and len(party) >= 2:
                        name, digest = write_blob(out_multi, capture(env, obs), f"multi{battle}")
                        rows.append(
                            dict(
                                common,
                                bank="multi",
                                file=name,
                                sha256=digest,
                                battle=battle,
                                map=where,
                                mode="transition",
                                anchor="battle_entry",
                                party_size=len(party),
                                catchable=bool(env.tracker.encounter_catchable)
                                if battle == WILD
                                else None,
                                rollout_action=t,
                            )
                        )
                        stats[f"multi_battle{battle}"] += 1
                    poisoned = not battle and poisoned_alive(env) and antidotes_held(env) > 0
                    if not poisoned:
                        spell_actions, spell_captures = None, 0
                    elif out_poison:
                        spell_actions = 0 if spell_actions is None else spell_actions + 1
                        if spell_actions % poison_stride == 0 and spell_captures < poison_per_spell:
                            name, digest = write_blob(out_poison, capture(env, obs), "poison")
                            lead = party[0]
                            rows.append(
                                dict(
                                    common,
                                    bank="poison",
                                    file=name,
                                    sha256=digest,
                                    battle=0,
                                    map=where,
                                    mode="tail",
                                    anchor="poisoned_overworld",
                                    party_size=len(party),
                                    lead_hp=lead.hp,
                                    lead_max_hp=lead.max_hp,
                                    lead_level=lead.level,
                                    antidotes=antidotes_held(env),
                                    spell_action=spell_actions,
                                    rollout_action=t,
                                )
                            )
                            spell_captures += 1
                            stats["poison"] += 1
                    previous = battle
        finally:
            env.close()
    return rows, dict(stats)


def write_bank(directory, rows, config_sha, extra, key="sha256"):
    unique = list({r[key]: r for r in rows}.values())
    (directory / "bank.json").write_text(json.dumps(unique, indent=2) + "\n")
    manifest = dict(
        config_sha256=config_sha,
        created_utc=datetime.now(UTC).isoformat(),
        rows=len(unique),
        by_battle=dict(Counter(f"battle{r['battle']}/map{r['map']}" for r in unique)),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        **extra,
    )
    (directory / "bank_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=Path, nargs="+", required=True, help="Bank or capture dirs")
    p.add_argument("--seed-min-party", type=int, default=1)
    p.add_argument("--seed-battles", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--seed-maps", type=int, nargs="*", default=[])
    p.add_argument("--models", type=Path, nargs="+", required=True, help="Parent run dirs")
    p.add_argument("--multi-output", type=Path)
    p.add_argument("--poison-output", type=Path)
    p.add_argument("--rollouts", type=int, default=64, help="Per job")
    p.add_argument("--jobs", type=int, default=24)
    p.add_argument("--max-actions", type=int, default=3072)
    p.add_argument("--poison-stride", type=int, default=48)
    p.add_argument("--poison-per-spell", type=int, default=4)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rom", type=Path, default=ROOT / "project_work/PokemonRed.gb")
    p.add_argument("--state", type=Path, default=ROOT / "project_work/has_pokedex_nballs.state")
    args = p.parse_args(argv)
    if not (args.multi_output or args.poison_output):
        p.error("Pass --multi-output and/or --poison-output")
    for out in (args.multi_output, args.poison_output):
        if out is not None and out.exists():
            p.error(f"{out} exists; choose a new directory")
    manifests = [json.loads((m / "manifest.json").read_text()) for m in args.models]
    config = manifests[0]["config"]
    rom_sha, state_sha = sha1(args.rom), sha1(args.state)
    config_sha = snapshot_config_sha(config, rom_sha, state_sha)
    for m in manifests:
        if snapshot_config_sha(m["config"], m["rom_sha1"], m["state_sha1"]) != config_sha:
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
    rom, state = str(args.rom), str(args.state)
    if args.seed_min_party > 1:
        chunks = [list(enumerate(seeds))[i :: args.workers] for i in range(args.workers)]
        with ProcessPoolExecutor(args.workers) as pool:
            keep = sorted(
                i
                for found in pool.map(
                    filter_seeds,
                    [(config, rom, state, c, args.seed_min_party) for c in chunks if c],
                )
                for i in found
            )
        seeds = [seeds[i] for i in keep]
    if not seeds:
        p.error("No seeds left after filtering")
    print(json.dumps({"seeds": len(seeds)}), flush=True)
    for out in (args.multi_output, args.poison_output):
        if out is not None:
            out.mkdir(parents=True)
    jobs = [
        (
            config,
            rom,
            state,
            str(args.models[j % len(args.models)] / "final.zip"),
            seeds,
            args.seed * 100_000 + j,
            args.rollouts,
            args.max_actions,
            args.multi_output and str(args.multi_output),
            args.poison_output and str(args.poison_output),
            args.poison_stride,
            args.poison_per_spell,
        )
        for j in range(args.jobs)
    ]
    rows, stats = [], Counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for found, counts in pool.map(rollout, jobs):
            rows.extend(found)
            stats.update(counts)
            print(json.dumps(counts), flush=True)
    extra = {
        "seeds": [str(s) for s in args.seeds],
        "seed_count": len(seeds),
        "seed_min_party": args.seed_min_party,
        "seed_battles": args.seed_battles,
        "seed_maps": args.seed_maps,
        "models": [str(m) for m in args.models],
        "rollout_stats": dict(stats),
        "arguments": json.loads(json.dumps(vars(args), default=str)),
    }
    summary = {}
    for name, out in (("multi", args.multi_output), ("poison", args.poison_output)):
        if out is not None:
            summary[name] = write_bank(out, [r for r in rows if r["bank"] == name], config_sha,
                                       extra)["by_battle"]  # fmt: skip
    print(json.dumps({"stats": dict(stats), "banks": summary}, indent=1))


if __name__ == "__main__":
    main()
