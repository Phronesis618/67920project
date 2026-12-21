"""Grow Pokemon Center start states from rollouts in which the policy heals by itself.

A Center heal is rare in recorded play (2 in 7,543 route evaluations, ~1 in 20k training
episodes), so no route trace offers the states around one. This restores area seed rows
(e.g. the Pewter rows of a post-forest bank, with their saved LSTM memory), plays one
model from each with its own stochastic actions, and keeps the rollouts in which the
party is healed at a Pokemon Center: out of battle on a Center map, every Pokemon at full
HP, at least one having just gained HP with level and max HP unchanged. Of each such
rollout it saves, as area rows:

- ``heal_pre``: the overworld states ``--pre-offsets`` actions before the heal that were
  already inside the Center with HP below full (walking to / at the nurse);
- ``heal_post``: the states ``--post-offsets`` actions after the heal while still inside
  the Center at full HP (when the thing to do is leave).

Every row carries the playing model's LSTM memory at that point (as attach_lstm_states.py
stores it), ``area_maps``/``max_actions`` of the seed, and ``checkpoint`` set to its group
so ``--area-weighting depth`` draws each group as one. Start states only: no recorded
action reaches training and no reward changes. Nothing here trains or changes a model.
"""

import argparse
import hashlib
import io
import json
import sys
import tempfile
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "project_work/v2"))
sys.path.insert(0, str(ROOT / "scripts"))
from capture_rollouts import PORTABLE, make_env, seed_rows, sha1, write_blob, write_bank

CENTERS = (41, 58)  # Viridian, Pewter Pokemon Centers


def party_hp(env):
    return [(m.hp, m.max_hp, m.level) for m in env.read_party_mons()]


def healed(before, after):
    """A Center heal between two party readings: same Pokemon (level, max HP), all full
    now, and at least one gained HP."""
    if not before or len(before) != len(after):
        return False
    if any((b[1], b[2]) != (a[1], a[2]) for b, a in zip(before, after)):
        return False
    return all(a[0] == a[1] for a in after) and any(a[0] > b[0] for b, a in zip(before, after))


def memory_blob(states):
    buffer = io.BytesIO()
    np.savez(
        buffer,
        pi_h=states.pi[0][:, 0].cpu().numpy(),
        pi_c=states.pi[1][:, 0].cpu().numpy(),
        vf_h=states.vf[0][:, 0].cpu().numpy(),
        vf_c=states.vf[1][:, 0].cpu().numpy(),
    )
    return buffer.getvalue()


def seed_memory(directory, row, shape):
    import torch as th
    from sb3_contrib.common.recurrent.type_aliases import RNNStates

    if not row.get("lstm_file"):
        z = th.zeros(shape)
        return RNNStates((z, z.clone()), (z.clone(), z.clone())), True
    blob = (Path(directory) / row["lstm_file"]).read_bytes()
    if hashlib.sha256(blob).hexdigest() != row["lstm_sha256"]:
        raise ValueError(f"Seed LSTM hash mismatch: {row['lstm_file']}")
    with np.load(io.BytesIO(blob)) as z:
        t = {k: th.as_tensor(z[k]).unsqueeze(1) for k in ("pi_h", "pi_c", "vf_h", "vf_c")}
    return RNNStates((t["pi_h"], t["pi_c"]), (t["vf_h"], t["vf_c"])), False


def rollout(job):
    (config, rom, state, model_path, model_sha, seeds, rng_seed, count, max_actions, output,
     pre_offsets, post_offsets, stay_cap) = job  # fmt: skip
    import torch as th
    from failure_restart import capture, restore
    from sb3_contrib import RecurrentPPO

    from battle_training import BATTLE_TYPE_ADDRESS, TRAINER, WILD

    th.set_num_threads(1)
    th.manual_seed(rng_seed)
    rng = np.random.default_rng(rng_seed)
    model = RecurrentPPO.load(model_path, device="cpu", custom_objects=PORTABLE)
    policy = model.policy
    shape = (policy.lstm_actor.num_layers, 1, policy.lstm_actor.hidden_size)
    keep = max(pre_offsets)
    rows, stats = [], Counter()
    with tempfile.TemporaryDirectory() as scratch:
        env = make_env(config, scratch, rom, state)
        try:
            for k in range(count):
                directory, seed = seeds[int(rng.integers(len(seeds)))]
                env.reset(seed=int(rng_seed * 1000 + k))
                blob = (Path(directory) / seed["file"]).read_bytes()
                if hashlib.sha256(blob).hexdigest() != seed["sha256"]:
                    raise ValueError(f"Seed hash mismatch: {seed['file']}")
                obs = restore(env, blob)
                if hasattr(env, "apply_start_items"):
                    env.apply_start_items()  # as BattleReplay does for snapshot rows
                env.step_count = 0
                states, start = seed_memory(directory, seed, shape)
                area = tuple(seed.get("area_maps", (seed["map"],)))
                common = {
                    "origin": "heal_rollout",
                    "battle": 0,
                    "mode": "post_forest",
                    "area_maps": list(area),
                    "max_actions": seed.get("max_actions", 4096),
                    "seed_file": seed["file"],
                    "seed_source": directory,
                    "model": model_path,
                    "rollout": f"{rng_seed}-{k}",
                    "lstm_model_sha256": model_sha,
                }
                stats["rollouts"] += 1
                recent = deque(maxlen=keep + 1)  # (t, blob, memory, where, hp)
                before = party_hp(env)
                heal_at, pending = None, []
                for t in range(max_actions):
                    tensor, _ = policy.obs_to_tensor(obs)
                    with th.no_grad():
                        action, _, _, states = policy.forward(
                            tensor, states, th.tensor([float(start)])
                        )
                    start = False
                    obs, _, terminated, truncated, info = env.step(int(action))
                    if terminated or truncated:
                        stats[f"end_{info.get('end_reason')}"] += 1
                        break
                    battle = env.read_m(BATTLE_TYPE_ADDRESS) in (WILD, TRAINER)
                    where = env.get_game_coords()[2]
                    now = party_hp(env)
                    if not battle and where not in area:
                        stats["end_left_area"] += 1
                        if heal_at is not None:
                            stats["left_after_heal"] += 1
                            stats["actions_heal_to_leave"] += t - heal_at
                        break
                    inside = not battle and where in CENTERS
                    if inside and heal_at is None and healed(before, now):
                        heal_at = t
                        stats["heals"] += 1
                        stats[f"heals_map{where}"] += 1
                        for t0, b, mem, w, hp in recent:
                            if t - t0 in pre_offsets and w in CENTERS and any(h < m for h, m, _ in hp):
                                pending.append(("heal_pre", t0, b, mem, w, hp))
                    if heal_at is not None and t - heal_at > max(post_offsets) + stay_cap:
                        stats["stayed_after_heal"] += 1
                        break
                    if heal_at is not None and t - heal_at in post_offsets and inside:
                        pending.append(("heal_post", t, capture(env, obs), memory_blob(states),
                                        where, now))  # fmt: skip
                    if inside and heal_at is None:
                        recent.append((t, capture(env, obs), memory_blob(states), where, now))
                    elif heal_at is None:
                        recent.clear()  # pre rows only from one unbroken stay inside
                    before = now
                for group, t0, b, mem, w, hp in pending:
                    name, digest = write_blob(output, b, group)
                    digest_m = hashlib.sha256(mem).hexdigest()
                    mem_name = f"lstm-{digest_m[:16]}.npz"
                    (Path(output) / mem_name).write_bytes(mem)
                    rows.append(
                        dict(
                            common,
                            file=name,
                            sha256=digest,
                            map=w,
                            checkpoint=group,
                            party=[[h, m] for h, m, _ in hp],
                            rollout_action=t0,
                            heal_action=heal_at,
                            lstm_file=mem_name,
                            lstm_sha256=digest_m,
                        )
                    )
                    stats[f"rows_{group}"] += 1
        finally:
            env.close()
    return rows, dict(stats)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=Path, nargs="+", required=True, help="Bank dirs")
    p.add_argument("--seed-maps", type=int, nargs="+", default=[2, 58])
    p.add_argument("--model", type=Path, required=True, help="Run dir (manifest.json)")
    p.add_argument("--checkpoint", type=Path, help="Play this zip instead of final.zip")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rollouts", type=int, default=32, help="Per job")
    p.add_argument("--jobs", type=int, default=28)
    p.add_argument("--workers", type=int, default=28)
    p.add_argument("--max-actions", type=int, default=4096)
    p.add_argument("--pre-offsets", type=int, nargs="+", default=[4, 16, 48, 128])
    p.add_argument("--post-offsets", type=int, nargs="+", default=[8, 32])
    p.add_argument("--stay-cap", type=int, default=1024,
                   help="End a rollout this many actions after its last post row if it has not left")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rom", type=Path, default=ROOT / "project_work/PokemonRed.gb")
    p.add_argument("--state", type=Path, default=ROOT / "project_work/has_pokedex_nballs.state")
    args = p.parse_args(argv)
    if args.output.exists():
        p.error(f"{args.output} exists; choose a new directory")
    if min(args.pre_offsets) < 1 or min(args.post_offsets) < 1:
        p.error("Offsets must be positive")
    from battle_training import snapshot_config_sha

    manifest = json.loads((args.model / "manifest.json").read_text())
    config = manifest["config"]
    if (sha1(args.rom), sha1(args.state)) != (manifest["rom_sha1"], manifest["state_sha1"]):
        p.error("Model and assets disagree")
    # As battle_experiment: a run trained on snapshot rows records the bank's config hash.
    config_sha = manifest.get("snapshot_config_sha256") or snapshot_config_sha(
        config, manifest["rom_sha1"], manifest["state_sha1"]
    )
    for source in args.seeds:
        if json.loads((source / "bank_manifest.json").read_text())["config_sha256"] != config_sha:
            p.error(f"Seed bank {source} was captured under another config")
    seeds = [s for s in seed_rows(args.seeds) if s[1]["battle"] == 0 and s[1]["map"] in args.seed_maps]
    if not seeds:
        p.error("No seeds")
    model_path = args.checkpoint or args.model / "final.zip"
    model_sha = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
    print(json.dumps({"seeds": len(seeds), "model_sha256": model_sha}), flush=True)
    args.output.mkdir(parents=True)
    jobs = [
        (config, str(args.rom), str(args.state), str(model_path), model_sha, seeds,
         args.seed * 100_000 + j, args.rollouts, args.max_actions, str(args.output),
         tuple(args.pre_offsets), tuple(args.post_offsets), args.stay_cap)  # fmt: skip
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
        "model": str(model_path),
        "model_sha256": model_sha,
        "rollout_stats": dict(stats),
        "rows_by_checkpoint": dict(Counter(r["checkpoint"] for r in rows)),
        "arguments": json.loads(json.dumps(vars(args), default=str)),
        "lstm_states": {"model_sha256": model_sha, "attached": len(rows),
                        "note": "Memory of the playing model at each row, from the seed's saved memory."},  # fmt: skip
    }
    write_bank(args.output, rows, config_sha, extra)
    print(json.dumps({"stats": dict(stats), "rows": extra["rows_by_checkpoint"]}, indent=1))


if __name__ == "__main__":
    main()
