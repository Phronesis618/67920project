"""Capture Viridian Forest start states at several depths from existing route evaluations.

Each trace directory (diagnose_forest.py output: summary.json plus per-episode action
logs) is replayed in its original episode order with the recorded buttons; every step's
position, battle type and party HP/status must match the log, or the rest of that trace
is skipped. When an episode first reaches a depth checkpoint on the forest's maze path
(navigation-graph distance to Brock at or below the threshold), standing in the overworld
just after a move with a living party, the emulator and rule/reward state are saved as an
area start (``battle`` 0, ``map`` 51).

Training restores these as start states only (BattleReplay area pool: the episode ends on
leaving the forest or after ``max_area_actions``). No recorded action reaches the policy:
there are no forced actions and no imitation targets.

``--post-forest`` captures instead the first overworld move onto Route 2 north, Pewter
City, the Pewter Pokemon Center and the Pewter Gym after the episode's forest arrival.
These rows carry ``area_maps`` (Route 2 north, Pewter and its buildings) and
``max_actions``, so a start in town may walk into the Center or the gym and fight there;
it ends on leaving those maps, a wipe, beating Brock, or the action cap.
"""

import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "project_work/v2"))
sys.path.insert(0, str(ROOT / "scripts"))
from failure_restart import capture, restore

FOREST = 51
BUTTONS = ("down", "left", "right", "up", "A", "B", "start")
CHECKPOINTS = (210, 195, 180, 165, 150, 135, 120, 105)
# Route 2 (north of the forest), its gate, Diglett's Cave entrance and trade house; Pewter
# City, Museum floors, Gym, Nidoran house, Mart, speech house, Pokemon Center.
POST_FOREST_MAPS = (47, 13, 46, 48, 2, 52, 53, 54, 55, 56, 57, 58)
POST_CHECKPOINTS = {"route2_north": 13, "pewter": 2, "pewter_center": 58, "pewter_gym": 54}


def distances():
    graph = json.loads((ROOT / "project_work/v2/navigation_graph.json").read_text())
    return graph["distances"]["brock"]


def read_actions(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def select(actions, dist, checkpoints=CHECKPOINTS):
    """{checkpoint: action index} where the episode first reaches each depth.

    The capture point is an overworld step in the forest just after a move (so no menu is
    open), with a living party, before the last step of the episode."""
    out = {}
    for i in range(1, len(actions) - 1):
        a, prev = actions[i], actions[i - 1]
        x, y, m = a["position"]
        if m != FOREST or a["battle"] != 0 or a["position"] == prev["position"]:
            continue
        if not any(p["hp"] > 0 for p in a["party"]):
            continue
        d = dist.get(f"{m},{x},{y}")
        if d is None:
            continue
        for c in checkpoints:
            if d <= c and c not in out:
                out[c] = i
    return out


def select_post(actions):
    """{label: action index} of the first overworld move onto each POST_CHECKPOINTS map
    after the episode's first forest step, with a living party, before the last step."""
    forest = next((i for i, a in enumerate(actions) if a["position"][2] == FOREST), None)
    out = {}
    if forest is None:
        return out
    for i in range(forest + 1, len(actions) - 1):
        a, prev = actions[i], actions[i - 1]
        if a["battle"] != 0 or a["position"] == prev["position"]:
            continue
        if not any(p["hp"] > 0 for p in a["party"]):
            continue
        for label, m in POST_CHECKPOINTS.items():
            if a["position"][2] == m and label not in out:
                out[label] = i
    return out


def dense(actions, dist, max_distance, stride):
    """Every ``stride``-th capturable step (as in ``select``) at depth <= ``max_distance``."""
    keep = []
    for i in range(1, len(actions) - 1):
        a, prev = actions[i], actions[i - 1]
        x, y, m = a["position"]
        if m != FOREST or a["battle"] != 0 or a["position"] == prev["position"]:
            continue
        if not any(p["hp"] > 0 for p in a["party"]):
            continue
        d = dist.get(f"{m},{x},{y}")
        if d is not None and d <= max_distance:
            keep.append(i)
    return keep[::stride]


def lineage_sha(summary):
    manifest = json.loads((Path(summary["source_run"]) / "manifest.json").read_text())
    return manifest.get("snapshot_config_sha256")


def plan(
    traces,
    dist,
    config_sha,
    per_checkpoint,
    seed,
    dense_max=None,
    dense_stride=8,
    episode=None,
    after_step=None,
    post_forest=False,
):
    """[(trace, {episode: {index: checkpoint}})] balanced per checkpoint.

    With ``dense_max``, every ``dense_stride``-th capturable step at depth <= ``dense_max``
    is taken instead (labelled checkpoint ``dense_max``), up to ``per_checkpoint``.
    ``episode`` keeps only that episode index; ``after_step`` only steps after that step."""
    checkpoints = (
        tuple(POST_CHECKPOINTS) if post_forest else (dense_max,) if dense_max is not None else CHECKPOINTS
    )
    rng = np.random.default_rng(seed)
    candidates, skipped = defaultdict(list), Counter()
    for trace in traces:
        try:
            summary = json.loads((trace / "summary.json").read_text())
        except (OSError, json.JSONDecodeError):
            skipped["unreadable"] += 1
            continue
        if not summary.get("records") or lineage_sha(summary) != config_sha:
            skipped["other_config"] += 1
            continue
        for k, record in enumerate(summary["records"]):
            if not record.get("forest_arrival") or (episode is not None and k != episode):
                continue
            path = trace / f"episode-{k:02d}-actions.jsonl.gz"
            if not path.exists():
                continue
            actions = read_actions(path)
            if post_forest:
                for c, i in select_post(actions).items():
                    candidates[c].append((str(trace), k, i))
                continue
            if dense_max is not None:
                for i in dense(actions, dist, dense_max, dense_stride):
                    if after_step is not None and actions[i]["step"] <= after_step:
                        continue
                    candidates[dense_max].append((str(trace), k, i))
                continue
            for c, i in select(actions, dist).items():
                candidates[c].append((str(trace), k, i))
    chosen = defaultdict(lambda: defaultdict(dict))
    counts = {}
    for c in checkpoints:
        pool = candidates[c]
        order = rng.permutation(len(pool))[:per_checkpoint]
        counts[c] = {"available": len(pool), "chosen": len(order)}
        for j in order:
            trace, k, i = pool[j]
            chosen[trace][k][i] = c
    return [(Path(t), dict(e)) for t, e in chosen.items()], counts, dict(skipped)


def replay(job):
    """Replay one trace in order; save the chosen steps. Returns (rows, stats)."""
    trace, wanted, output, rom, state, post_max_actions = job
    from diagnose_forest import ForestObserver

    summary = json.loads((trace / "summary.json").read_text())
    stats = Counter()
    rows = []
    with tempfile.TemporaryDirectory() as scratch:
        config = dict(summary["config"], session_path=scratch, gb_path=str(rom),
                      init_state=str(state), save_video=False)  # fmt: skip
        env = ForestObserver(config)
        try:
            for k in range(max(wanted) + 1):
                record = summary["records"][k]
                env.reset(seed=record["evaluation_seed"])
                actions = read_actions(trace / f"episode-{k:02d}-actions.jsonl.gz")
                for i, a in enumerate(actions):
                    obs, _, terminated, truncated, _ = env.step(BUTTONS.index(a["action"]))
                    now = env.snapshot()
                    same = (
                        now["position"] == a["position"]
                        and now["battle"] == a["battle"]
                        and [(m["hp"], m["status"]) for m in now["party"]]
                        == [(m["hp"], m["status"]) for m in a["party"]]
                    )
                    if not same:
                        stats["mismatch_traces"] += 1
                        stats["mismatch_at_episode"] = k
                        return rows, dict(stats)
                    stats["verified_steps"] += 1
                    c = wanted.get(k, {}).get(i)
                    if c is not None:
                        blob = capture(env, obs)
                        digest = hashlib.sha256(blob).hexdigest()
                        post = isinstance(c, str)
                        name = (f"post-{c}" if post else f"forest-d{c:03d}") + f"-{digest[:16]}.pkl.gz"
                        (output / name).write_bytes(blob)
                        poisoned = any(m["status"] & 8 and m["hp"] > 0 for m in now["party"])
                        x, y, m_ = a["position"]
                        row = {
                            "file": name, "sha256": digest, "battle": 0, "map": m_,
                            "mode": "post_forest" if post else "forest_depth", "checkpoint": c,
                            "distance": distances_cache.get(f"{m_},{x},{y}"),
                            "position": a["position"], "party": [(m["hp"], m["max_hp"]) for m in now["party"]],
                            "poisoned": poisoned, "source_trace": str(trace), "episode": k,
                            "original_step": a["step"], "source_end_reason": record["info"]["end_reason"],
                        }  # fmt: skip
                        if post:
                            row.update(area_maps=list(POST_FOREST_MAPS), max_actions=post_max_actions)
                        rows.append(row)
                        stats["captured"] += 1
                    if terminated or truncated:
                        break
                stats["episodes_replayed"] += 1
        finally:
            env.close()
    return rows, dict(stats)


distances_cache = distances()


def check_restore(output, rows, rom, state, config):
    """Every saved state restores to the recorded position, in the overworld."""
    from capture_rollouts import make_env

    with tempfile.TemporaryDirectory() as scratch:
        env = make_env(config, scratch, str(rom), str(state))
        try:
            env.reset(seed=0)
            for row in rows:
                restore(env, (output / row["file"]).read_bytes())
                if list(env.get_game_coords()) != row["position"] or env.read_m(0xD057) != 0:
                    raise ValueError(f"{row['file']} does not restore to its recorded state")
        finally:
            env.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--traces", type=Path, nargs="+", required=True, help="diagnose_forest outputs")
    p.add_argument("--bank", type=Path, required=True, help="Main bank: its config sha is required")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--per-checkpoint", type=int, default=30)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dense-max-distance", type=int, help="Dense mode: all depths <= this")
    p.add_argument("--dense-stride", type=int, default=8, help="Dense mode: every n-th step")
    p.add_argument("--episode", type=int, help="Only this episode index of each trace")
    p.add_argument("--after-step", type=int, help="Only steps after this one")
    p.add_argument("--group", help="Checkpoint label for the captured rows (default: depth)")
    p.add_argument("--trace-timeout", type=float, default=5400, help="Seconds for all traces")
    p.add_argument("--post-forest", action="store_true", help="Route 2 north / Pewter starts")
    p.add_argument("--post-max-actions", type=int, default=4096, help="Action cap of those starts")
    p.add_argument("--rom", type=Path, default=ROOT / "project_work/PokemonRed.gb")
    p.add_argument("--state", type=Path, default=ROOT / "project_work/has_pokedex_nballs.state")
    args = p.parse_args(argv)
    if args.output.exists():
        p.error("Output exists; choose a new directory")
    config_sha = json.loads((args.bank / "bank_manifest.json").read_text())["config_sha256"]
    jobs, counts, skipped = plan(
        args.traces,
        distances_cache,
        config_sha,
        args.per_checkpoint,
        args.seed,
        args.dense_max_distance,
        args.dense_stride,
        args.episode,
        args.after_step,
        args.post_forest,
    )
    print(json.dumps({"plan": counts, "skipped_traces": skipped, "traces": len(jobs)}), flush=True)
    args.output.mkdir(parents=True)
    rows, stats = [], Counter()
    # One process per trace (a hung worker cannot stall the rest), each with a deadline.
    with Pool(args.workers, maxtasksperchild=1) as pool:
        pending = [
            (t, pool.apply_async(replay, ((t, w, args.output, args.rom, args.state, args.post_max_actions),)))
            for t, w in jobs
        ]
        start = time.monotonic()
        for trace, result in pending:
            try:
                r, s = result.get(timeout=max(1.0, args.trace_timeout - (time.monotonic() - start)))
            except mp.TimeoutError:
                stats["timed_out_traces"] += 1
                print(json.dumps({"timed_out": str(trace)}), flush=True)
                continue
            rows += r
            stats.update({k: v for k, v in s.items() if k != "mismatch_at_episode"})
            print(json.dumps({"done": str(trace), "captured": len(r), **s}), flush=True)
        pool.terminate()
    # The same model evaluated on the same seeds in two campaigns yields identical states.
    unique = {}
    for r in rows:
        unique.setdefault(r["sha256"], r)
    stats["duplicates_dropped"] = len(rows) - len(unique)
    if args.group:
        rows_ = [
            dict(r, checkpoint=args.group, original_checkpoint=r["checkpoint"])
            for r in unique.values()
        ]
        unique = {r["sha256"]: r for r in rows_}
    rows = sorted(unique.values(), key=lambda r: (str(r["checkpoint"]), r["file"]))
    if rows:
        first = json.loads((Path(rows[0]["source_trace"]) / "summary.json").read_text())["config"]
        check_restore(args.output, rows, args.rom, args.state, first)
    (args.output / "bank.json").write_text(json.dumps(rows, indent=2) + "\n")
    manifest = {
        "config_sha256": config_sha,
        "config_sha_basis": "training lineage's recorded snapshot_config_sha256 (each trace's "
        "source run), required equal to the main bank's",
        "created_utc": datetime.now(UTC).isoformat(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "checkpoints": list(POST_CHECKPOINTS)
        if args.post_forest
        else [args.dense_max_distance]
        if args.dense_max_distance
        else list(CHECKPOINTS),
        "dense": {"max_distance": args.dense_max_distance, "stride": args.dense_stride}
        if args.dense_max_distance
        else None,
        "plan": counts,
        "skipped_traces": skipped,
        "replay_stats": dict(stats),
        "rows": len(rows),
        "rows_by_checkpoint": dict(Counter(str(r["checkpoint"]) for r in rows)),
        "filters": {"episode": args.episode, "after_step": args.after_step, "group": args.group},
        "supervision": "none: start states only; no recorded actions are replayed in training",
    }
    (args.output / "bank_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("rows_by_checkpoint", "replay_stats")}))


if __name__ == "__main__":
    main()
