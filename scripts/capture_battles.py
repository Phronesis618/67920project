"""Snapshot every trainer and wild battle in recorded evaluations, whatever its outcome.

Failure banks only keep states from failed episodes, so their starts skew to low HP
and poison. This replays evaluation diagnostics (``summary.json`` plus
``episode-NN-actions.jsonl.gz``) and captures each battle at entry and every
``--stride`` battle actions, labelled with how that battle actually ended: ``won``
(left the battle with the enemy at 0 HP), ``caught`` (wild only: party plus box grew),
``fled`` (left otherwise), ``lost`` (wipe), ``stalled`` (episode hit its time limit
mid-battle) or another episode end reason such as a rule violation. Wild captures also
record ``catchable``, the rule tracker's verdict on whether catching is legal. A directory's episodes are replayed in order in one environment, since PyBoy
carries state across save loads; every step is checked against the trace's position,
battle type and reward, and a directory that diverges is skipped and reported.
Output: blobs named by content hash, ``captures.json`` rows and ``captures_manifest.json``
with the environment ``config_sha256``, for ``build_battle_bank.py --trainer-captures``.
"""

import argparse
import gzip
import hashlib
import json
import os
import sys
import tempfile
import uuid
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "project_work/v2"))
from battle_training import BATTLE_TYPE_ADDRESS, ENEMY_HP, TRAINER, WILD, snapshot_config_sha
from failure_restart import capture
from memory_addresses import BOX_COUNT_ADDRESS, PARTY_SIZE_ADDRESS

BUTTONS = ("down", "left", "right", "up", "A", "B", "start")


def sha1(path):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def lead_fraction(env):
    mons = env.read_party_mons()
    return round(mons[0].hp / mons[0].max_hp, 4) if mons and mons[0].max_hp else 0.0


def owned(env):
    return env.read_m(PARTY_SIZE_ADDRESS) + env.read_m(BOX_COUNT_ADDRESS)


def outcome(env, battle, in_battle, ended, info):
    if not in_battle and not ended:
        if owned(env) > battle["owned"]:
            return "caught"
        return "won" if env.read_hp(ENEMY_HP) == 0 else "fled"
    reason = info.get("end_reason")
    return {"wipe": "lost", "time_limit": "stalled"}.get(reason, reason or "unknown")


def write_blob(output, blob, prefix):
    digest = hashlib.sha256(blob).hexdigest()
    target = output / f"{prefix}-eval-{digest[:16]}.pkl.gz"
    if not target.exists():
        # Identical states recur across directories; a unique temp name keeps
        # concurrent workers writing the same blob from colliding.
        temporary = target.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex}.tmp")
        temporary.write_bytes(blob)
        temporary.replace(target)
    return target.name, digest


def capture_episodes(env, directory, output, stride=64, kinds=(WILD, TRAINER)):
    """Replay one diagnostics directory in ``env``; return capture rows."""
    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text())
    rows = []
    for index, record in enumerate(summary["records"]):
        trace = directory / f"episode-{index:02d}-actions.jsonl.gz"
        if not trace.exists():
            break
        with gzip.open(trace, "rt") as f:
            steps = [json.loads(line) for line in f]
        env.reset(seed=record["evaluation_seed"])
        battle, pending = None, []
        for row in steps:
            before = env.read_m(BATTLE_TYPE_ADDRESS)
            obs, reward, terminated, truncated, info = env.step(BUTTONS.index(row["action"]))
            if (
                list(env.get_game_coords()) != row["position"]
                or env.read_m(BATTLE_TYPE_ADDRESS)
                != row.get("battle", env.read_m(BATTLE_TYPE_ADDRESS))
                or ("reward" in row and abs(reward - row["reward"]) > 1e-6)
            ):
                raise ValueError(f"{directory} episode {index} diverged at step {row['step']}")
            ended = terminated or truncated
            kind = env.read_m(BATTLE_TYPE_ADDRESS)
            in_battle = battle is not None and kind == battle["kind"]
            if battle is None and kind in kinds and kind != before:
                in_battle = True
                battle = {
                    "kind": kind,
                    "owned": owned(env),
                    "start_step": row["step"],
                    "entry_hp_fraction": lead_fraction(env),
                    "actions": 0,
                }
            if battle is not None and in_battle:
                battle["actions"] += 1
                if not ended and (battle["actions"] - 1) % stride == 0:
                    name, digest = write_blob(output, capture(env, obs), f"battle{kind}")
                    pending.append(
                        {
                            "file": name,
                            "sha256": digest,
                            "battle": kind,
                            "catchable": bool(env.tracker.encounter_catchable)
                            if kind == WILD
                            else None,
                            "map": env.get_game_coords()[2],
                            "mode": "transition" if battle["actions"] == 1 else "tail",
                            "anchor": "battle_entry" if battle["actions"] == 1 else "mid_battle",
                            "battle_actions_before": battle["actions"] - 1,
                            "hp_fraction": lead_fraction(env),
                            "entry_hp_fraction": battle["entry_hp_fraction"],
                            "original_step": row["step"],
                            "source_dir": str(directory),
                            "episode": index,
                            "battle_start_step": battle["start_step"],
                        }
                    )
            if battle is not None and (not in_battle or ended):
                result = outcome(env, battle, in_battle, ended, info)
                for r in pending:
                    r.update(
                        outcome=result,
                        battle_length=battle["actions"],
                        lead_actions=battle["start_step"] + battle["actions"] - r["original_step"],
                        end_reason=info.get("end_reason") if ended else "battle_over",
                    )
                rows.extend(pending)
                battle, pending = None, []
            if ended:
                break
    return rows


def _worker(job):
    directory, output, stride, rom, state, kinds = job
    summary = json.loads((Path(directory) / "summary.json").read_text())
    from red_gym_env_v2_nuzlocke import RedGymEnv

    with tempfile.TemporaryDirectory() as scratch:
        env = RedGymEnv(
            dict(
                summary["config"],
                session_path=scratch,
                gb_path=rom,
                init_state=state,
                save_video=False,
                save_final_state=False,
            )
        )
        try:
            return directory, capture_episodes(env, directory, Path(output), stride, kinds), None
        except ValueError as error:
            return directory, [], str(error)
        finally:
            env.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("diagnostics", type=Path, nargs="+", help="Directories with summary.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stride", type=int, default=64)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--battles", choices=("wild", "trainer"), nargs="+", default=["wild", "trainer"])
    p.add_argument("--rom", type=Path, default=ROOT / "project_work/PokemonRed.gb")
    p.add_argument("--state", type=Path, default=ROOT / "project_work/has_pokedex_nballs.state")
    args = p.parse_args(argv)
    if args.stride < 1:
        p.error("stride must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        p.error("Choose an empty output directory")
    rom_sha, state_sha = sha1(args.rom), sha1(args.state)
    shas = {}
    for d in args.diagnostics:
        config = json.loads((d / "summary.json").read_text())["config"]
        shas[str(d)] = snapshot_config_sha(config, rom_sha, state_sha)
    if len(set(shas.values())) != 1:
        p.error("Diagnostics use different environment configs; capture one config at a time")
    args.output.mkdir(parents=True, exist_ok=True)
    kinds = tuple({"wild": WILD, "trainer": TRAINER}[b] for b in args.battles)
    jobs = [
        (str(d), str(args.output), args.stride, str(args.rom), str(args.state), kinds)
        for d in args.diagnostics
    ]
    rows, errors = [], {}
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(_worker, jobs))
    else:
        results = [_worker(job) for job in jobs]
    for directory, found, error in results:
        rows.extend(found)
        if error:
            errors[directory] = error
    unique = list({r["sha256"]: r for r in rows}.values())
    (args.output / "captures.json").write_text(json.dumps(unique, indent=2) + "\n")

    def label(r):
        legality = "" if r["catchable"] is None else "/catchable" if r["catchable"] else "/illegal"
        return f"battle{r['battle']}{legality}/{r['outcome']}"

    counts = Counter(f"{label(r)}/{r['anchor']}" for r in unique)
    battles = Counter(label(r) for r in unique if r["anchor"] == "battle_entry")
    manifest = {
        "config_sha256": next(iter(shas.values())),
        "created_utc": datetime.now(UTC).isoformat(),
        "stride": args.stride,
        "sources": sorted(shas),
        "diverged": errors,
        "battles_by_outcome": dict(sorted(battles.items())),
        "captures": dict(sorted(counts.items())),
        "selected": len(unique),
    }
    (args.output / "captures_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("battles_by_outcome", "captures", "selected")}))
    if errors:
        print(json.dumps({"diverged": errors}), file=sys.stderr)


if __name__ == "__main__":
    main()
